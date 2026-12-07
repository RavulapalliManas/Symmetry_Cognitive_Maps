"""Train matched cue-aware pRNN arms as one eager torch.func ensemble on AWS.

Arms share initialization, path draws, initial states and injected noise per
seed. Only the auxiliary objective changes: weight zero, shared local field,
or cue-dependent signed field. The core remains pRNN_th. Its input has 149
observation channels, including two explicit cue channels, and 5 action
channels. Dropout is zero so the cue cannot disappear by accident. Pixel
prediction loss uses the first 147 output channels; cue outputs have no loss.

Task prediction uses the current core-returned state h_t, not a future state.
The auxiliary loss excludes t=0 and uses t=1..T-k-1. Training selects room-A
training paths only. Export processes the terminal observation once with
speed zero and its true heading; it never resets the state after the cue.

Numerical memory bound before allocation: models x B x (T+k*max(T-k,1))
x H x 4 bytes x 32 saved tensors, plus models x (H^2+308*H) x 4 x 12
parameter/optimizer copies and 3 dataset copies. This is a conservative plan,
not measured RSS. CUDA allocator fraction is enforced; the launcher owns the
total process memory cap. A real-time signal bounds setup/training; checkpoint
flush runs after the training alarm stops. The launcher must bound total
process lifetime, including that flush. No convergence claim is made.
"""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
import zipfile

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.func import functional_call, grad_and_value, stack_module_state, vmap

from project5_symmetry.experiments import context_reuse as cr
from project5_symmetry.training import ensemble as ens
from utils.Architectures import load_prnn_state_dict, pRNN_th, prnn_state_dict
from utils.thetaRNN import LayerNormRNNCellEager

ARMS = ('prediction', 'shared', 'conflict')
TRAINABLE = tuple('core.' + name for name in ens.TRAINABLE) + ('task_head.weight', 'task_head.bias')


class CueTaskPRNN(nn.Module):
    def __init__(self, core, task_head):
        super().__init__()
        self.core, self.task_head = core, task_head

    def forward(self, obs, act, state, noise_main, noise_roll):
        pred, h, target = self.core(obs, act, state=state, noise_main=noise_main, noise_roll=noise_roll)
        return pred[..., :147], h, target[..., :147], self.task_head(h)


def build(seed=0, hidden_size=256, k=5, trunc=64, device='cpu'):
    torch.manual_seed(seed)
    core = pRNN_th(obs_size=149, act_size=5, hidden_size=hidden_size, k=k,
                   cell=LayerNormRNNCellEager, dropp=0., trunc=trunc,
                   neuralTimescale=2, predOffset=0, hidden_init_sigma=.1)
    return CueTaskPRNN(core, nn.Linear(hidden_size, 1)).to(device)


def loss_terms(pred, target, task_pred, labels, selector, weight):
    pixel = F.mse_loss(pred, target)
    # labels[:,t] is a target at the same time as h[:,t]. No future shift.
    current = (labels[:, 1:task_pred.shape[1]] * selector).sum(-1)
    task = F.mse_loss(task_pred[:, 1:, 0], current)
    return pixel + weight * task, (pixel, task)


def batch_indices(data, seeds, batch_size, step):
    pool = np.flatnonzero(cr.split_masks(data)['train'])
    if not len(pool):
        raise ValueError('no room-A training episodes')
    return np.stack([ids for seed in seeds
                     for ids in [np.random.default_rng([seed, step, 914]).choice(pool, batch_size)] * len(ARMS)])


def make_batch(data, seeds, batch_size, step, hidden_size=256, k=5, noise_std=.03, device='cpu'):
    ids = batch_indices(data, seeds, batch_size, step)
    obs = torch.as_tensor(data['obs'][ids], device=device)
    act = torch.as_tensor(data['act_enc'][ids], device=device)
    labels = torch.as_tensor(cr.target_values(data)[ids], dtype=torch.float32, device=device)
    states, mains, rolls = [], [], []
    for seed in seeds:
        generator = torch.Generator(device=device).manual_seed(1000003 * seed + step + 70000)
        state = .1 * torch.rand(batch_size, hidden_size, generator=generator, device=device)
        nm = noise_std * torch.randn(batch_size, act.shape[2], hidden_size, generator=generator, device=device)
        nr = noise_std * torch.randn(batch_size, k, act.shape[2] - k, hidden_size,
                                     generator=generator, device=device)
        for _ in ARMS:
            states.append(state); mains.append(nm); rolls.append(nr)
    return dict(obs=obs, act=act, targets=labels, episode_ids=ids, state=torch.stack(states),
                noise_main=torch.stack(mains), noise_roll=torch.stack(rolls))


def arm_controls(seeds, task_weight, device):
    return (torch.tensor([[1., 0.], [1., 0.], [0., 1.]] * len(seeds), device=device),
            torch.tensor([0., task_weight, task_weight] * len(seeds), device=device))


def stack_ensemble(models, batch):
    for i, model in enumerate(models):
        with torch.no_grad():
            model(*(batch[key][i] for key in ('obs', 'act', 'state', 'noise_main', 'noise_roll')))
    stacked, _ = stack_module_state(models)
    params = {key: value.detach().requires_grad_(key in TRAINABLE) for key, value in stacked.items()}
    # Keep buffers unbatched and the base real: pRNN ties cell/output parameters.
    return params, dict(models[0].named_buffers()), copy.deepcopy(models[0])


def make_grad_fn(base, buffers):
    def loss(params, obs, act, targets, selector, weight, state, noise_main, noise_roll):
        pred, _, target, task = functional_call(base, (params, buffers),
                                                (obs, act, state, noise_main, noise_roll))
        return loss_terms(pred, target, task, targets, selector, weight)
    return vmap(grad_and_value(loss, has_aux=True), in_dims=(0,) * 9, randomness='error')


def make_optimizer(params, batch_size):
    core = {key.removeprefix('core.'): value for key, value in params.items() if key.startswith('core.')}
    opt = ens.stacked_rmsprop(core, batch_size)
    hidden_size = params['core.W'].shape[-1]
    opt.add_param_group(dict(params=[params['task_head.weight'], params['task_head.bias']],
                             lr=ens.GLOBAL_LR * hidden_size ** -.5, weight_decay=0.))
    return opt


def _atomic_torch(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, path)


def save_checkpoint(path, net, meta, step, status):
    _atomic_torch(path, dict(model={key: value.detach().cpu().clone()
                                   for key, value in prnn_state_dict(net.core).items()},
                             task_head={key: value.detach().cpu().clone()
                                        for key, value in net.task_head.state_dict().items()},
                             meta=meta, step=step, status=status))


def load_checkpoint(path_or_payload, device='cpu'):
    payload = (torch.load(path_or_payload, map_location='cpu', weights_only=False)
               if isinstance(path_or_payload, (str, Path)) else path_or_payload)
    meta = payload['meta']
    if meta.get('obs_size') != 149 or meta.get('arch') != 'CueTaskPRNN':
        raise ValueError('requires a CueTaskPRNN checkpoint with 149 observation channels')
    net = build(meta['seed'], meta['hidden_size'], meta['k'], meta['trunc'], device)
    load_prnn_state_dict(net.core, payload['model'])
    net.task_head.load_state_dict(payload['task_head'])
    return net.eval(), payload


def full_hidden(net, data, device='cpu', batch_size=8, max_mem_mb=2048):
    """Use B=1 recurrence for reproducible export, with chunked episode access.

    h[t] consumes obs[t] and act[t]; terminal act is speed0 plus true heading.
    batch_size controls I/O chunks, not the recurrence's matrix shape.
    """
    n, t, _ = data['obs'].shape
    h = net.core.rnn.cell.hidden_size
    cr._bound(n * t * h * 4 + 3 * batch_size * t * (h + 154) * 4, max_mem_mb)
    hidden = np.empty((n, t, h), np.float32)
    net = net.to(device).eval()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            for episode in range(start, min(start + batch_size, n)):
                obs = torch.as_tensor(data['obs'][episode:episode + 1], device=device)
                act = torch.as_tensor(data['act_enc'][episode:episode + 1], device=device)
                terminal = torch.zeros(1, 1, 5, device=device)
                hd = torch.as_tensor(data['heading'][episode:episode + 1, -1], device=device).long()
                terminal[:, 0, 1:] = F.one_hot(hd, 4).float()
                act = torch.cat((act, terminal), 1)
                states = net.core._forward_main_trajectory(obs, act, state=torch.zeros(1, h, device=device))
                hidden[episode:episode + 1] = states.cpu().numpy()
    return hidden


def export_hidden(net, data, path, device='cpu', batch_size=8, max_mem_mb=2048):
    hidden = full_hidden(net, data, device, batch_size, max_mem_mb)
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, hidden=hidden, episode_id=data['episode_id'],
                            data_sha256=np.array(cr.data_digest(data)))
    os.replace(temporary, path)
    return hidden


def _json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    os.replace(tmp, path)


class TrainingDeadline(TimeoutError):
    pass


def _alarm(signum, frame):
    raise TrainingDeadline('hard training deadline reached')


def planned_bytes(args):
    s, b, t, h, k = 3 * len(args.seeds), args.batch_size, args.steps, args.hidden_size, args.k
    dataset = 4 * (args.n_train + args.n_test) * (t + 1) * (149 * 4 + 64) * 3
    graph = s * b * (t + k * max(t - k, 1)) * h * 4 * 32
    params = s * (h * h + 308 * h) * 4 * 12
    return dataset + graph + params


def train(args):
    if min(args.hidden_size, args.steps, args.batch_size, args.n_train, args.n_test,
           args.n_steps, args.checkpoint_every, args.max_seconds, args.max_gpu_mem_gb,
           args.max_disk_mb, args.threads, args.log_every) <= 0 or args.steps <= args.k + 1 or args.k < 0:
        raise ValueError('positive resource/count limits and steps > k+1 are required')
    if (not args.seeds or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0
            or not math.isfinite(args.task_weight) or args.task_weight < 0
            or not math.isfinite(args.noise_std) or args.noise_std < 0):
        raise ValueError('seeds must be unique/nonnegative; task weight and noise must be finite/nonnegative')
    memory = planned_bytes(args)
    cr._bound(memory, args.max_mem_mb)
    snapshot_bytes = 3 * len(args.seeds) * (args.hidden_size ** 2 + 308 * args.hidden_size) * 4
    saves = math.ceil(args.n_steps / args.checkpoint_every) + 3
    cr._bound(snapshot_bytes * saves, args.max_disk_mb)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == 'cuda':
        if device.index is None:
            device = torch.device('cuda', torch.cuda.current_device())
        properties = torch.cuda.get_device_properties(device)
        if 'L4' not in properties.name.split():
            raise ValueError(f'this pilot requires an NVIDIA L4; found {properties.name}')
        total = properties.total_memory
        limit = int(args.max_gpu_mem_gb * 1024 ** 3)
        if memory > limit:
            raise ValueError(f'planned CUDA memory {memory} bytes exceeds device limit {limit}')
        torch.cuda.set_per_process_memory_fraction(min(limit / total, 1.), device)
        torch.cuda.reset_peak_memory_stats(device)
    # Parent/launcher owns the process's total-RSS cap. Array estimates are
    # checked here; RLIMIT_AS is unsafe with CUDA's reserved virtual mappings.
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, check=False)
    config.update(source_revision=revision.stdout.strip() if revision.returncode == 0 else 'not recorded',
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  torch_version=torch.__version__, planned_array_bytes=memory,
                  device_name=properties.name if device.type == 'cuda' else 'cpu',
                  sources=['https://docs.pytorch.org/tutorials/intermediate/ensembling.html'],
                  task_times='current hidden indices 1..T-k-1; t=0 excluded',
                  selection='fixed update budget; no held-out checkpoint selection',
                  dropout_p=0., terminal_export='speed0 and true heading at terminal obs; zero initial hidden',
                  export_inference_shape='one episode per recurrence; batch_size controls I/O chunks only')
    root = Path(__file__).resolve().parents[2]
    config['dependency_sha256'] = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in ('utils/Architectures.py', 'utils/thetaRNN.py',
                     'project5_symmetry/training/ensemble.py',
                     'project5_symmetry/experiments/context_reuse.py')}
    _json(out / 'config.json', config)
    start = time.monotonic()
    seconds = float(args.max_seconds)
    if args.deadline_utc:
        deadline = datetime.fromisoformat(args.deadline_utc.replace('Z', '+00:00'))
        if deadline.tzinfo is None:
            raise ValueError('deadline-utc requires an explicit timezone')
        seconds = min(seconds, (deadline - datetime.now(timezone.utc)).total_seconds())
    status = dict(status='starting', step=0, planned_steps=args.n_steps)
    _json(out / 'status.json', status)
    previous = signal.signal(signal.SIGALRM, _alarm)
    params, base, metas, spec = None, None, None, [(arm, seed) for seed in args.seeds for arm in ARMS]
    step, completed = 0, 0

    def save_all(label, checkpoint_status):
        if params is None or metas is None:
            return
        core_params = {key.removeprefix('core.'): value for key, value in params.items() if key.startswith('core.')}
        for index, ((arm, seed), meta) in enumerate(zip(spec, metas)):
            core_sd = {key: value.cpu() for key, value in ens.unstack_state_dict(core_params, index).items()}
            head_sd = {key: params['task_head.' + key][index].detach().cpu().clone() for key in ('weight', 'bias')}
            path = out / arm / f'seed_{seed:02d}' / f'ckpt_{label}.pt'
            _atomic_torch(path, dict(model=core_sd, task_head=head_sd, meta=meta,
                                     step=completed, status=checkpoint_status))

    try:
        if seconds <= 0:
            raise TrainingDeadline('deadline elapsed before data generation')
        signal.setitimer(signal.ITIMER_REAL, seconds)
        data = cr.prepare(args.n_train, args.n_test, args.steps, args.data_seed, args.max_mem_mb)
        with (out / 'paired.npz.tmp').open('wb') as stream:
            np.savez_compressed(stream, **data)
        os.replace(out / 'paired.npz.tmp', out / 'paired.npz')
        digest = cr.data_digest(data)
        config['data_sha256'] = digest
        _json(out / 'config.json', config)
        models = [build(seed, args.hidden_size, args.k, args.steps, device) for arm, seed in spec]
        first = make_batch(data, args.seeds, args.batch_size, 0, args.hidden_size, args.k, args.noise_std, device)
        params, buffers, base = stack_ensemble(models, first)
        del models, first
        optimizer = make_optimizer(params, args.batch_size)
        grad_fn = make_grad_fn(base, buffers)
        selectors, weights = arm_controls(args.seeds, args.task_weight, device)
        metas = [dict(config, arch='CueTaskPRNN', obs_size=149, act_size=5,
                      hidden_size=args.hidden_size, k=args.k, trunc=args.steps,
                      hidden_init_sigma=.1, pred_offset=0, arm=arm, seed=seed,
                      task_weight=0. if arm == 'prediction' else args.task_weight,
                      data_sha256=digest, runner='eager_vmap_context_reuse') for arm, seed in spec]
        save_all(0, 'init')
        with (out / 'train_log.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=('step', 'arm', 'seed', 'loss', 'pixel_loss',
                                                        'task_loss', 'grad_norm', 'elapsed_seconds'))
            writer.writeheader(); stream.flush()
            for step in range(1, args.n_steps + 1):
                b = make_batch(data, args.seeds, args.batch_size, step, args.hidden_size, args.k,
                               args.noise_std, device)
                grads, (loss, (pixel, auxiliary)) = grad_fn(params, b['obs'], b['act'], b['targets'],
                                                           selectors, weights, b['state'], b['noise_main'], b['noise_roll'])
                values = torch.stack((loss, pixel, auxiliary)).detach().cpu().numpy()
                if not np.isfinite(values).all():
                    raise FloatingPointError(f'nonfinite loss at update {step}')
                clipped = {key: grads[key] for key in TRAINABLE}
                norms = ens.clip_per_slice(clipped, keys=TRAINABLE)
                if not torch.isfinite(norms).all():
                    raise FloatingPointError(f'nonfinite gradient at update {step}')
                optimizer.zero_grad(set_to_none=True)
                ens.apply_grads(params, clipped, keys=TRAINABLE)
                # Defer the alarm across the mutating optimizer call. A partial
                # checkpoint must not contain half an RMSprop update.
                old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
                try:
                    optimizer.step()
                    completed = step
                finally:
                    signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
                if step == 1 or step % args.log_every == 0 or step == args.n_steps:
                    for index, (arm, seed) in enumerate(spec):
                        writer.writerow(dict(step=step, arm=arm, seed=seed, loss=float(values[0, index]),
                                              pixel_loss=float(values[1, index]), task_loss=float(values[2, index]),
                                              grad_norm=float(norms[index].detach().cpu()), elapsed_seconds=time.monotonic() - start))
                    stream.flush()
                    status.update(status='running', step=completed, elapsed_seconds=time.monotonic() - start)
                    _json(out / 'status.json', status)
                    print(f'update {step}/{args.n_steps}; mean pixel loss {values[1].mean():.6g}', flush=True)
                if step % args.checkpoint_every == 0:
                    save_all(step, 'checkpoint')
                del grads, clipped, b
        status['status'] = 'completed'
    except TrainingDeadline as exc:
        status.update(status='deadline', reason=str(exc))
    except BaseException as exc:
        status.update(status='failed', reason=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        save_all('final' if status['status'] == 'completed' else f'partial_{completed}',
                 'final' if status['status'] == 'completed' else 'partial')
        status.update(step=completed, elapsed_seconds=time.monotonic() - start)
        if device.type == 'cuda':
            status['peak_cuda_allocated_bytes'] = torch.cuda.max_memory_allocated(device)
        _json(out / 'status.json', status)
    return status


def evaluate_checkpoint(args):
    args.out.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(args.data) as archive:
        cr._bound(3 * sum(info.file_size for info in archive.infolist()), args.max_mem_mb)
    with np.load(args.data, allow_pickle=False) as saved:
        data = {key: saved[key] for key in saved.files}
    net, payload = load_checkpoint(args.checkpoint, args.device)
    if payload['meta']['data_sha256'] != cr.data_digest(data):
        raise ValueError('checkpoint data_sha256 differs from supplied data')
    hidden = export_hidden(net, data, args.out / 'hidden.npz', args.device, args.batch_size, args.max_mem_mb)
    # The learned head has no evaluation-time fitting. The context-blind oracle
    # predicts the exact local field for shared and zero for balanced conflict.
    target = cr.target_values(data)
    masks = cr.split_masks(data)
    with torch.no_grad():
        head = net.task_head(torch.as_tensor(hidden, device=args.device)).squeeze(-1).cpu().numpy()
    task_id = 1 if payload['meta']['arm'] == 'conflict' else 0
    y = target[..., task_id]
    train_mean = float(y[masks['train'], 1:].mean())
    blind = target[..., 0] if task_id == 0 else np.zeros_like(y)
    summaries = []
    with (args.out / 'head_predictions.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=('episode_id', 'path_id', 'room', 'context', 'lag',
                                                   'target', 'prediction', 'train_mean', 'context_blind'))
        writer.writeheader()
        for split in ('within', 'transfer'):
            ids = np.flatnonzero(masks[split])
            for episode in ids:
                for lag in range(1, y.shape[1]):
                    writer.writerow(dict(episode_id=int(data['episode_id'][episode]), path_id=int(data['path_id'][episode]),
                                          room=int(data['room'][episode]), context=int(data['context'][episode]), lag=lag,
                                          target=float(y[episode, lag]), prediction=float(head[episode, lag]),
                                          train_mean=train_mean, context_blind=float(blind[episode, lag])))
            summaries.append(dict(split=split, arm=payload['meta']['arm'], seed=payload['meta']['seed'],
                                  task=cr.TASKS[task_id], step=payload['step'], n=len(ids) * (y.shape[1] - 1),
                                  n_paths=len(np.unique(data['path_id'][ids])),
                                  mse=float(np.square(head[ids, 1:] - y[ids, 1:]).mean()),
                                  train_mean_mse=float(np.square(train_mean - y[ids, 1:]).mean()),
                                  context_blind_mse=float(np.square(blind[ids, 1:] - y[ids, 1:]).mean())))
    with (args.out / 'head_summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0])); writer.writeheader(); writer.writerows(summaries)
    _json(args.out / 'config.json', dict(checkpoint=str(args.checkpoint), meta=payload['meta'],
                                        data_sha256=cr.data_digest(data), hidden_shape=list(hidden.shape),
                                        head_trained=payload['meta']['task_weight'] > 0,
                                        export_inference_shape='one episode per recurrence; batch_size controls I/O chunks only',
                                        boundary='prediction arm head is untrained; zero-state noise-free export'))
    return dict(status='completed')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    fit = sub.add_parser('train')
    fit.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    fit.add_argument('--hidden-size', type=int, default=256)
    fit.add_argument('--k', type=int, default=5)
    fit.add_argument('--steps', type=int, default=64)
    fit.add_argument('--n-train', type=int, default=128)
    fit.add_argument('--n-test', type=int, default=64)
    fit.add_argument('--data-seed', type=int, default=0)
    fit.add_argument('--n-steps', type=int, default=20000)
    fit.add_argument('--checkpoint-every', type=int, default=2000)
    fit.add_argument('--log-every', type=int, default=100)
    fit.add_argument('--task-weight', type=float, default=1.)
    fit.add_argument('--noise-std', type=float, default=.03)
    fit.add_argument('--max-seconds', type=float, default=3600)
    fit.add_argument('--deadline-utc')
    fit.add_argument('--max-gpu-mem-gb', type=float, default=20.)
    fit.add_argument('--max-disk-mb', type=int, default=4096)
    fit.add_argument('--threads', type=int, default=4)
    score = sub.add_parser('evaluate')
    score.add_argument('--checkpoint', type=Path, required=True)
    score.add_argument('--data', type=Path, required=True)
    for command in (fit, score):
        command.add_argument('--out', type=Path, required=True)
        command.add_argument('--device', default='cuda' if command is fit else 'cpu')
        command.add_argument('--batch-size', type=int, default=8)
        command.add_argument('--max-mem-mb', type=int, default=2048)
    args = parser.parse_args(argv)
    return train(args) if args.command == 'train' else evaluate_checkpoint(args)


if __name__ == '__main__':
    result = main()
    raise SystemExit(0 if result['status'] == 'completed' else 2)
