"""Approximate-symmetry schedule, enumeration and bounded ensemble training.

Run as a module from the repository root. No training starts in `plan` or `enumerate`.
Training keeps a compact bank of state/action paths; float views, cue gates and pixel
noise are generated on each draw. The unchanged pRNN carries state across truncation
boundaries through its existing detach operation. Every trajectory starts afresh.
Memory estimate: 4*S*B*T*H*32 + 4*S*H*(H+300)*8 bytes plus the path bank.
The factor 32 reserves recurrent intermediates; --max-mem-gb rejects oversized jobs.
"""
import argparse
import copy
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.func import functional_call, grad_and_value, stack_module_state, vmap
from torch import nn
from torch.nn import functional as F

from project5_symmetry.environments.overfolding import Condition, Maze, conditions
from project5_symmetry.training import ensemble as ens
from utils.Architectures import pRNN_th, load_prnn_state_dict
from utils.thetaRNN import LayerNormRNNCellEager


def build_schedule(below, near, above, capacity_weight=1.):
    grid = conditions()
    if any(n not in grid or grid[n].dial != 'landmark' for n in (below, near, above)):
        raise ValueError('below, near and above must name landmark conditions')
    if len({below, near, above}) != 3:
        raise ValueError('select three distinct landmark conditions after enumeration/pilot')
    rows = []
    def add(block, name, count, **kw):
        config = kw.pop('condition', asdict(grid[name]))
        tag = kw.pop('tag', name)
        for seed in range(count):
            row = dict(id=f'{block}/{tag}/seed_{seed:02d}', block=block, condition=config,
                       seed=seed, k=5, hidden_size=500, trunc=200, length=600,
                       n_steps=80000, room_weight=0., noise_std=.03,
                       checkpoint_every=0, source=None)
            row.update(kw)
            if block == 'unlearning':
                row['source'] = f'capacity/weight_{capacity_weight:g}/seed_{seed:02d}/ckpt_final.pt'
            rows.append(row)
    for name in (below, near, above):
        add('pilot', name, 4)
    for name in grid:
        add('sweep', name, 8, checkpoint_every=2000 if name in ('baseline', near, above) else 0)
    for weight in (.1, 1.):
        add('capacity', 'baseline', 8, tag=f'weight_{weight:g}', room_weight=weight)
    for name in ('baseline', above):
        add('unlearning', name, 8, checkpoint_every=5000)
    for name in (below, near, above):
        for k in (1, 20):
            add('horizon', name, 4, tag=f'{name}_k{k}', k=k)
        for size in (100, 2000):
            add('size', name, 4, tag=f'{name}_h{size}', hidden_size=size)
    for trunc in (50, 800):
        add('truncation', near, 4, tag=f'{near}_t{trunc}', trunc=trunc, length=max(600, 2*trunc))
    for name in ('baseline', near):
        add('hidden_noise', name, 4, noise_std=0.)
    add('signal', 'baseline', 8, tag='rotation', condition=asdict(Condition(name='rotation', mode='rotation')))
    add('signal', 'baseline', 8, tag='const', condition=asdict(Condition(name='const', hd_mode='const')))
    return rows


class TrainingModel(nn.Module):
    """Existing pRNN and optional auxiliary readout; no recurrent architecture change."""
    def __init__(self, row):
        super().__init__()
        self.core = pRNN_th(147, 5, k=row['k'], hidden_size=row['hidden_size'],
                            cell=LayerNormRNNCellEager, dropp=.15, trunc=row['trunc'],
                            neuralTimescale=2, predOffset=0, hidden_init_sigma=.1)
        self.room = nn.Linear(row['hidden_size'], 2)

    def forward(self, obs, act, state, noise_main, noise_roll, anchors):
        core = self.core
        _, target, _ = core.restructure_inputs(obs, act, anchor_idx=anchors)
        h = core._forward_main_trajectory(core.droplayer(obs), act, noise_main=noise_main, state=state)
        pred = core._rollout_from_anchors(h, act, anchors, noise_roll=noise_roll)
        return pred, target[:, :, :len(anchors)], self.room(h)


def path_bank(maze, n_paths, length, rng):
    """Compact offline paths, with the original policy and uniform starting states."""
    actions = rng.choice(4, (n_paths, length), p=maze.probs)
    states = np.empty((n_paths, length+1), dtype=np.int64)
    states[:, 0] = rng.integers(len(maze.states), size=n_paths)
    for t in range(length):
        states[:, t+1] = maze.next[states[:, t], actions[:, t]]
    return states, actions


def train(rows, out_root, batch_size=8, n_paths=10000, max_mem_gb=2., device='cuda',
          compile_model=False, source_root=None, step_limit=None, length_override=None):
    """One homogeneous vmap job. Output directories must be absent (one writer)."""
    rows = copy.deepcopy(rows)
    if step_limit is not None:
        for r in rows:
            r['n_steps'] = step_limit
    if length_override is not None:
        for r in rows:
            r['length'] = length_override
    signature = lambda r: (r['k'], r['hidden_size'], r['trunc'], r['length'], r['n_steps'])
    if not rows or len({signature(r) for r in rows}) != 1:
        raise ValueError('each job must share k, hidden_size, truncation, length and steps')
    k, H, trunc, T, steps = signature(rows[0]); S, B = len(rows), batch_size
    if T <= k or min(S, B, n_paths, steps) <= 0:
        raise ValueError('positive sizes and length > k are required')
    estimate = 4*S*B*T*H*32+4*S*H*(H+300)*8+S*n_paths*(2*T+1)*8
    if estimate > max_mem_gb*1e9:
        raise MemoryError(f'estimated {estimate} bytes exceeds --max-mem-gb; reduce ensemble/batch/path count')
    print(json.dumps(dict(estimated_bytes=estimate, cap_bytes=max_mem_gb*1e9, n_models=S)), flush=True)
    out_root = Path(out_root)
    for row in rows:
        target = out_root/row['id']
        if target.exists():
            raise FileExistsError(f'{target}: refusing to overwrite an existing run')
    models, banks, mazes, old = [], [], [], []
    for row in rows:
        torch.manual_seed(row['seed'])
        model = TrainingModel(row).to(device)
        source = None
        if row['source']:
            if source_root is None:
                raise ValueError('unlearning requires --source-root with capacity checkpoints')
            source = torch.load(Path(source_root)/row['source'], map_location=device, weights_only=False)
            if source['meta'].get('room_weight', 0) <= 0:
                raise ValueError('unlearning source is not a capacity checkpoint')
            load_prnn_state_dict(model.core, source['model'])
            model.room.load_state_dict(source['room_readout'])
        old.append(source)
        models.append(model)
        maze = Maze(Condition(**row['condition'])); mazes.append(maze)
        # Separate stream from evaluation and cue/noise draws.
        banks.append(path_bank(maze, n_paths, T, np.random.default_rng(10_000+row['seed'])))
    tables = [(torch.tensor(m.views, dtype=torch.float32, device=device),
               torch.tensor(m.room, device=device), torch.tensor(m.heading_code, dtype=torch.float32, device=device))
              for m in mazes]
    rngs = [np.random.default_rng(20_000+r['seed']) for r in rows]
    def batch():
        oo, aa, yy = [], [], []
        for row, bank, table, rng in zip(rows, banks, tables, rngs):
            idx = rng.integers(n_paths, size=B)
            state_ids = torch.as_tensor(bank[0][idx], device=device)
            actions = torch.as_tensor(bank[1][idx], device=device)
            views, room, headings = table
            obs = views[state_ids].clone()
            c = row['condition']
            gate = torch.rand((B, T+1), device=device) < c['q']
            obs += (gate & (room[state_ids] == 1)).unsqueeze(-1)*c['epsilon']
            obs += torch.randn_like(obs)*c['sigma']
            act = torch.cat([(actions == 2).unsqueeze(-1).float(), headings[state_ids[:, :-1]]], -1)
            oo.append(obs); aa.append(act); yy.append(room[state_ids[:, :-1]])
        return torch.stack(oo), torch.stack(aa), torch.stack(yy)
    anchors = torch.arange(min(32, T-k), device=device)
    obs, act, labels = batch()
    state = torch.rand(S, B, H, device=device)*.1
    nm = torch.zeros(S, B, T, H, device=device)
    nr = torch.zeros(S, B, k, len(anchors), H, device=device)
    for i, model in enumerate(models):
        with torch.no_grad():
            model(obs[i], act[i], state[i], nm[i], nr[i], anchors)
    params, _ = stack_module_state(models)
    buffers = dict(models[0].named_buffers())
    base = copy.deepcopy(models[0])
    core_params = {key.removeprefix('core.'): value for key, value in params.items() if key.startswith('core.')}
    opt = ens.stacked_rmsprop(core_params, B)
    opt.add_param_group(dict(params=[params['room.weight'], params['room.bias']],
                            lr=ens.GLOBAL_LR*H**-.5, weight_decay=0.))
    trainable = tuple('core.'+name for name in ens.TRAINABLE)+('room.weight', 'room.bias')
    # Preserve recurrent RMSprop accumulators across objective removal.
    if any(source is not None for source in old):
        if not all(source is not None for source in old):
            raise ValueError('do not batch continuations with fresh models')
        for name in trainable:
            if name.startswith('room.'):
                continue
            states = [source['optimizer_state'][name] for source in old]
            opt.state[params[name]] = {key: torch.stack([s[key].to(device) for s in states])
                                      if key != 'step' else states[0][key].to(device)
                                      for key in states[0]}
    weights = torch.tensor([r['room_weight'] for r in rows], device=device)
    noise_scale = torch.tensor([r['noise_std'] for r in rows], device=device)[:, None, None, None]
    def loss_fn(p, o, a, y, st, main_noise, roll_noise, w, ai):
        pred, target, logits = functional_call(base, (p, buffers), (o, a, st, main_noise, roll_noise, ai))
        pred_loss = F.mse_loss(pred, target)
        mask = y >= 0
        ce = F.cross_entropy(logits.reshape(-1, 2), y.clamp_min(0).reshape(-1), reduction='none').reshape(y.shape)
        room_loss = (ce*mask).sum()/mask.sum().clamp_min(1)
        return pred_loss+w*room_loss, (pred_loss, room_loss)
    gfn = vmap(grad_and_value(loss_fn, has_aux=True), in_dims=(0, 0, 0, 0, 0, 0, 0, 0, None), randomness='different')
    if compile_model:
        gfn = torch.compile(gfn)
    for row in rows:
        directory = out_root/row['id']; directory.mkdir(parents=True)
        (directory/'config.json').write_text(json.dumps(row, indent=2))
    def save(step):
        for i, row in enumerate(rows):
            meta = dict(obs_size=147, k=k, hidden_size=H, trunc=trunc, pred_offset=0,
                        dropout_p=.15, hidden_init_sigma=.1, seed=row['seed'], noise_std=row['noise_std'],
                        mode=row['condition']['mode'], hd_mode=row['condition']['hd_mode'],
                        room_weight=row['room_weight'], overfolding=row['condition'], length=T,
                        n_steps=steps, n_paths=n_paths, batch_size=B, runner='run_overfolding',
                        source=row['source'], block=row['block'], run_id=row['id'])
            optim = {}
            for name in trainable:
                optim[name] = {key: (value.detach().cpu().clone() if key == 'step' else value[i].detach().cpu().clone())
                               for key, value in opt.state.get(params[name], {}).items()}
            ck = dict(step=step, meta=meta, model=ens.unstack_state_dict(core_params, i),
                      room_readout={key: params['room.'+key][i].detach().cpu().clone() for key in ('weight', 'bias')},
                      optimizer_state=optim)
            name = 'ckpt_final.pt' if step == 'final' else f'ckpt_{step}.pt'
            torch.save(ck, out_root/row['id']/name)
    save(0)
    start = time.monotonic()
    for step in range(1, steps+1):
        obs, act, labels = batch()
        anchors = torch.randperm(T-k, device=device)[:min(32, T-k)].sort().values
        st = torch.rand(S, B, H, device=device)*.1
        nm = torch.randn(S, B, T, H, device=device)*noise_scale
        nr = torch.randn(S, B, k, len(anchors), H, device=device)*noise_scale.unsqueeze(-1)
        grads, (_, (prediction, room_loss)) = gfn(params, obs, act, labels, st, nm, nr, weights, anchors)
        grads = {key: value.clone() for key, value in grads.items()}
        ens.clip_per_slice(grads, keys=trainable)
        opt.zero_grad(set_to_none=True)
        ens.apply_grads(params, grads, keys=trainable)
        opt.step()
        if step == 1 or step % 200 == 0 or step == steps:
            for i, row in enumerate(rows):
                with (out_root/row['id']/'training.jsonl').open('a') as f:
                    f.write(json.dumps(dict(step=step, prediction_loss=prediction[i].item(),
                                            room_loss=room_loss[i].item(), elapsed=time.monotonic()-start))+'\n')
            print(f'step {step}/{steps}: prediction_loss={prediction.detach().cpu().tolist()}', flush=True)
        if any(r['checkpoint_every'] and step % r['checkpoint_every'] == 0 for r in rows):
            save(step)
    save('final')
    return [str(out_root/r['id']/'ckpt_final.pt') for r in rows]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='command', required=True)
    en = sub.add_parser('enumerate'); en.add_argument('--out', required=True)
    en.add_argument('--k', type=int, default=5); en.add_argument('--loss-floor', type=float)
    en.add_argument('--plan', help='enumerate edited manifest conditions and their actual horizons')
    plan = sub.add_parser('plan'); plan.add_argument('--out', required=True)
    for name in ('below', 'near', 'above'):
        plan.add_argument('--'+name, required=True)
    tr = sub.add_parser('train'); tr.add_argument('--plan', required=True); tr.add_argument('--out', required=True)
    tr.add_argument('--block', required=True); tr.add_argument('--ids', nargs='+')
    tr.add_argument('--ensemble-size', type=int, default=1); tr.add_argument('--batch-size', type=int, default=8)
    tr.add_argument('--n-paths', type=int, default=10000); tr.add_argument('--max-mem-gb', type=float, default=2.)
    tr.add_argument('--device', default='cuda'); tr.add_argument('--compile', action='store_true')
    tr.add_argument('--source-root'); tr.add_argument('--smoke-steps', type=int); tr.add_argument('--smoke-length', type=int)
    a = ap.parse_args()
    torch.set_num_threads(2)
    if a.command == 'enumerate':
        entries = [(c, a.k) for c in conditions().values()]
        if a.plan:
            entries = []
            seen = {}
            for row in json.loads(Path(a.plan).read_text()):
                key = (row['condition']['name'], row['k'])
                if key in seen and seen[key] != row['condition']:
                    raise ValueError(f'conflicting condition definitions for {key}')
                if key not in seen:
                    entries.append((Condition(**row['condition']), row['k']))
                    seen[key] = row['condition']
        with Path(a.out).open('x') as f:
            json.dump([Maze(c).value(k, a.loss_floor) for c, k in entries], f, indent=2)
    elif a.command == 'plan':
        rows = build_schedule(a.below, a.near, a.above)
        with Path(a.out).open('x') as f:
            json.dump(rows, f, indent=2)
        print(f'{len(rows)} network runs; pilot selections are explicit in the manifest')
    else:
        if a.ensemble_size <= 0:
            raise ValueError('--ensemble-size must be positive')
        rows = [r for r in json.loads(Path(a.plan).read_text()) if r['block'] == a.block
                and (a.ids is None or r['id'] in a.ids)]
        if not rows:
            raise ValueError('no matching plan rows')
        groups = {}
        for r in rows:
            key = (r['k'], r['hidden_size'], r['trunc'], r['length'], bool(r['source']))
            groups.setdefault(key, []).append(r)
        for group in groups.values():
            for i in range(0, len(group), a.ensemble_size):
                train(group[i:i+a.ensemble_size], a.out, batch_size=a.batch_size, n_paths=a.n_paths,
                      max_mem_gb=a.max_mem_gb, device=a.device, compile_model=a.compile,
                      source_root=a.source_root, step_limit=a.smoke_steps, length_override=a.smoke_length)


if __name__ == '__main__':
    main()
