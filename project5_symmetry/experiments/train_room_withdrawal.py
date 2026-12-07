#!/usr/bin/env python3
"""Continue archived round-3 room experiments, with a common optimizer reset.

P_to_P: prediction-trained parent, prediction-only continuation.
R_to_P: room-report-trained parent, prediction-only continuation.
R_to_R: the same report-trained parent, maintained room-report supervision.

CPU only. Run inside the authorized host's managed service and hard memory cap.
Packed data bytes = n_paths * (201*147 + 200*5*2 + 200*8).
Graph estimate = batch_size * 200 * 500 * 4 * 16 bytes. One model loads at a
time; the default estimate reserves another 768 MiB for Python/PyTorch/weights.
--max-mem-gb checks this estimate and process RSS; the service must enforce the
hard limit. --stop-epoch is absolute; this process also stops within one hour.

The protocol JSON names existing parent checkpoints and disjoint fresh NPZ
banks. source_training_sha256 contains the complete original training-bank
inventory. Each split records its directory, generation_seed and files with
name/sha256. Parent entries record path/sha256/source_revision/source_updates.
No missing parent is replaced by a newly trained or initialized start.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from project5_symmetry.experiments import run_round3_train as r3
from utils.Architectures import load_prnn_state_dict, prnn_state_dict

ARMS = {'P_to_P': ('prediction', 0.0), 'R_to_P': ('reported', 0.0), 'R_to_R': ('reported', 1.0)}
SPLITS = ('train', 'validation', 'test')
STREAM = 910_000


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def rss_bytes():
    # Linux RSS, not RLIMIT_AS: PyTorch reserves virtual address space separately.
    return int(Path('/proc/self/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')


def check_budget(deadline, max_bytes):
    if time.time() >= deadline:
        raise TimeoutError('absolute continuation deadline reached')
    if rss_bytes() > max_bytes:
        raise MemoryError('continuation RSS exceeds --max-mem-gb')


def continuation_loss(pred, target, logits, room, report_weight):
    """Report diagnostics cannot send gradients when report supervision is off."""
    prediction = F.mse_loss(pred, target)
    active_logits = logits if report_weight else logits.detach()
    mask = room >= 0
    ce = F.cross_entropy(active_logits.reshape(-1, 2), room.clamp_min(0).reshape(-1),
                         reduction='none').reshape(room.shape)
    report = (ce * mask).sum() / mask.sum().clamp_min(1)
    total = prediction + report_weight * report if report_weight else prediction
    return total, prediction, report


def reset_optimizer(net, batch_size):
    """Discard parent accumulators in every arm; retain the original RMSprop groups."""
    net.zero_grad(set_to_none=True)
    return r3.make_optimizer(net, batch_size)


def reset_stream(seed):
    torch.manual_seed(STREAM + seed)
    np.random.seed(STREAM + seed)
    random.seed(STREAM + seed)


def load_parent(spec, seed, reported):
    path = Path(spec['path'])
    if not path.is_file():
        raise FileNotFoundError(f'missing archived parent checkpoint: {path}')
    if sha256(path) != spec['sha256']:
        raise ValueError(f'parent checkpoint sha256 mismatch: {path}')
    if not spec.get('source_revision') or spec['source_updates'] <= 0:
        raise ValueError('parent requires recorded source_revision and positive source_updates')
    ck = torch.load(path, map_location='cpu', weights_only=False)
    meta = ck['meta']
    arm = 'roomaux' if reported else 'base_tr'
    expected = r3.meta_for(arm, seed, meta['batch_size'], 200, spec['source_updates'], 'unused')
    keys = ('obs_size', 'k', 'trunc', 'hidden_size', 'F', 'noise_std', 'dropout_p', 'hidden_init_sigma',
            'pred_offset', 'n_steps', 'arm', 'group', 'seed', 'mode', 'store', 'train_store',
            'path_len', 'anchors', 'room_weight', 'hdwalk')
    for key in keys:
        if meta.get(key) != expected[key]:
            raise ValueError(f'incompatible parent {key}: {meta.get(key)!r} != {expected[key]!r}')
    if ck['step'] not in ('final', spec['source_updates']):
        raise ValueError('parent step does not match declared source_updates')
    if r3.K != 5:
        raise ValueError('round-3 module horizon was modified; require a fresh process with k=5')
    net = r3.build(arm, seed)
    load_prnn_state_dict(net.core, ck['model'], strict=True)
    net.head.load_state_dict(ck['room_readout'], strict=True)
    return net.train(), meta


def validate_protocol(protocol, max_bytes, deadline=float('inf')):
    if protocol['schema'] != 'room_withdrawal_v1' or protocol['environment'] != 'compartment/translation':
        raise ValueError('require original connected-room translation protocol')
    if not protocol.get('source_revision') or not protocol['pairs'] or not protocol['source_training_sha256']:
        raise ValueError('missing source revision, paired endpoints, or original training inventory')
    seeds = [pair['seed'] for pair in protocol['pairs']]
    if len(seeds) != len(set(seeds)):
        raise ValueError('duplicate paired initialization seed')
    for pair in protocol['pairs']:
        for key in ('source_updates', 'source_revision'):
            if pair['prediction'][key] != pair['reported'][key]:
                raise ValueError(f'paired parents differ in {key}')
    split_seeds = [protocol['splits'][s]['generation_seed'] for s in SPLITS]
    if len(set(split_seeds)) != len(SPLITS):
        raise ValueError('fresh splits must use distinct generation seeds')
    seen = set(protocol['source_training_sha256'])
    n_paths = 0
    for split in SPLITS:
        info = protocol['splits'][split]
        directory = Path(info['directory'])
        names = [record['name'] for record in info['files']]
        if not names or len(names) != len(set(names)):
            raise ValueError(f'{split}: empty or duplicate file inventory')
        if set(names) != {p.name for p in directory.glob('traj_*.npz')}:
            raise ValueError(f'{split}: file inventory differs from directory')
        for record in info['files']:
            check_budget(deadline, max_bytes)
            path = directory / record['name']
            if path.name != record['name'] or sha256(path) != record['sha256']:
                raise ValueError(f'{split}: file hash or name mismatch: {path}')
            if record['sha256'] in seen:
                raise ValueError(f'{split}: trajectory overlap with another split or parent training')
            seen.add(record['sha256'])
            with np.load(path) as z:
                if z['obs'].shape != (201, 147) or z['act_enc'].shape != (200, 5) or z['pos'].shape != (201, 2):
                    raise ValueError(f'incompatible original trajectory schema: {path}')
                if not all(np.isfinite(z[key]).all() for key in ('obs', 'act_enc', 'pos')):
                    raise ValueError(f'nonfinite trajectory: {path}')
                if not np.equal(z['pos'], np.floor(z['pos'])).all():
                    raise ValueError(f'nonintegral physical room positions: {path}')
            n_paths += 1
    packed_bytes = n_paths * (201 * 147 + 200 * 5 * 2 + 200 * 8)
    if packed_bytes + 768 * 1024 ** 2 >= max_bytes:
        raise MemoryError('packed split banks exceed memory estimate; reduce registered bank sizes before launch')
    return packed_bytes


@torch.no_grad()
def evaluate(net, split_info, batch_size, deadline, max_bytes):
    """Fixed complete split; held-out values never select updates or checkpoints."""
    store = r3.LeanStore(split_info['directory'], 'translation')
    total_squared, repeat_squared, n_values, report_sum, correct, n_room = 0., 0., 0, 0., 0, 0
    room_counts = [0, 0]
    was_training = net.training
    net.eval()
    # Preserve the training stream. Every arm sees identical evaluation randomness.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(920_000 + int(split_info['generation_seed']))
        for start in range(0, store.n, batch_size):
            check_budget(deadline, max_bytes)
            stop = min(start + batch_size, store.n)
            obs, act, room = store.obs_u8[start:stop].float() / 255., store.act[start:stop].float(), store.room[start:stop]
            state, nm, nr, anchors = r3.draw_noise(None, stop - start, 200, 32, torch.device('cpu'))
            # Native deterministic evaluation: training noise is disabled, dropout is off.
            pred, target, logits = net(obs, act, anchors, state, nm.zero_(), nr.zero_())
            total_squared += (pred - target).square().sum().item()
            repeat = obs[:, anchors].unsqueeze(1).expand_as(target)
            repeat_squared += (repeat - target).square().sum().item()
            n_values += target.numel()
            mask = room >= 0
            count = int(mask.sum())
            if count:
                report_sum += F.cross_entropy(logits[mask], room[mask], reduction='sum').item()
                correct += int((logits[mask].argmax(-1) == room[mask]).sum())
            n_room += count
            for label in (0, 1):
                room_counts[label] += int((room == label).sum())
    net.train(was_training)
    return {'prediction_mse': total_squared / n_values, 'repeat_observation_mse': repeat_squared / n_values,
            'prediction_values': n_values, 'paths': store.n, 'room_steps': n_room, 'room_counts': room_counts,
            'fixed_head_ce': report_sum / n_room if n_room else None,
            'fixed_head_accuracy': correct / n_room if n_room else None,
            'head_is_refitted': False, 'evaluation_noise_std': 0.0}


def save_checkpoint(path, net, optimizer, updates, parent, parent_meta, config, weight):
    meta = parent_meta | {'runner': 'room_withdrawal_cpu', 'arm': config['arm'], 'room_weight': weight,
                          'n_steps': parent['source_updates'] + updates, 'continuation_updates': updates}
    ck = {'step': updates, 'continuation_updates': updates, 'model': prnn_state_dict(net.core),
          'room_readout': net.head.state_dict(), 'meta': meta, 'parent': parent, 'parent_meta': parent_meta,
          'optimizer': optimizer.state_dict(), 'rng': {'torch': torch.get_rng_state(),
          'numpy': np.random.get_state(), 'python': random.getstate()}, 'config': config}
    temporary = path.with_suffix('.pt.tmp')
    torch.save(ck, temporary)
    os.replace(temporary, path)


def run(args):
    started = time.time()
    if not math.isfinite(args.stop_epoch) or args.threads < 1:
        raise ValueError('require a finite absolute deadline and a positive thread count')
    deadline = min(float(args.stop_epoch), started + 3600)
    max_bytes = int(args.max_mem_gb * 1024 ** 3)
    if args.updates < 1 or args.batch_size < 1 or args.save_every < 1 or not 0 < args.max_mem_gb <= 2:
        raise ValueError('require positive updates/batch/save interval and a memory cap no larger than 2 GiB')
    protocol = json.loads(Path(args.protocol).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    rows = [{'seed': pair['seed'], 'arm': arm, 'status': 'notstarted', 'updates': 0}
            for pair in protocol['pairs'] for arm in ARMS]
    status = {'schema': 'room_withdrawal_status_v1', 'started_epoch': started,
              'stop_epoch': deadline, 'registered_arms': len(rows), 'arms': rows}
    write_json(out / 'status.json', status)
    write_json(out / 'protocol.json', protocol)
    config = vars(args) | {'stop_epoch': deadline, 'optimizer_boundary': 'reset_in_all_arms',
                          'source_sha256': {str(p): sha256(p) for p in
                          (Path(__file__), Path(r3.__file__),
                           Path(__file__).resolve().parents[2] / 'utils/Architectures.py')},
                          'torch_version': torch.__version__}
    write_json(out / 'config.json', config)
    torch.set_num_threads(args.threads)
    try:
        packed = validate_protocol(protocol, max_bytes, deadline)
        graph = args.batch_size * 200 * 500 * 4 * 16
        if packed + graph + 768 * 1024 ** 2 >= max_bytes:
            raise MemoryError('batch graph plus packed banks exceed conservative memory estimate')
        for pair in protocol['pairs']:
            for arm, (parent_key, weight) in ARMS.items():
                row = next(r for r in rows if r['seed'] == pair['seed'] and r['arm'] == arm)
                check_budget(deadline, max_bytes)
                save = None
                row['status'] = 'running'
                write_json(out / 'status.json', status)
                arm_out = out / arm / f'seed_{pair["seed"]:02d}'
                arm_out.mkdir(parents=True, exist_ok=False)
                net, parent_meta = load_parent(pair[parent_key], pair['seed'], parent_key == 'reported')
                if args.batch_size != parent_meta['batch_size']:
                    raise ValueError('continuation batch_size must match the archived scientific configuration')
                opt = reset_optimizer(net, args.batch_size)
                store = r3.LeanStore(protocol['splits']['train']['directory'], 'translation')
                reset_stream(pair['seed'])
                arm_config = config | {'arm': arm, 'seed': pair['seed'], 'train_stream_seed': STREAM + pair['seed']}
                save = lambda name: save_checkpoint(arm_out / name, net, opt, row['updates'],
                                                   pair[parent_key], parent_meta, arm_config, weight)
                save('ckpt_0.pt')
                for endpoint in (0, args.updates):
                    if endpoint:
                        for update in range(1, endpoint + 1):
                            check_budget(deadline, max_bytes)
                            obs, act, room = store.batch(args.batch_size)
                            state, nm, nr, anchors = r3.draw_noise(None, args.batch_size, 200, 32, torch.device('cpu'))
                            pred, target, logits = net(obs, act, anchors, state, nm, nr)
                            loss, pl, rl = continuation_loss(pred, target, logits, room, weight)
                            if not torch.isfinite(loss):
                                raise FloatingPointError('nonfinite continuation loss')
                            opt.zero_grad(set_to_none=True)
                            loss.backward()
                            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                            opt.step()
                            row['updates'] = update
                            with (arm_out / 'training.jsonl').open('a') as handle:
                                handle.write(json.dumps({'update': update, 'prediction_mse': pl.item(),
                                              'report_ce': rl.item(), 'gradient_norm': float(norm),
                                              'elapsed_seconds': time.time() - started}) + '\n')
                            if update % args.save_every == 0:
                                save(f'ckpt_{update}.pt')
                                write_json(out / 'status.json', status)
                    for split in ('validation', 'test'):
                        result = evaluate(net, protocol['splits'][split], args.batch_size, deadline, max_bytes)
                        with (arm_out / 'evaluation.jsonl').open('a') as handle:
                            handle.write(json.dumps(result | {'update': endpoint, 'split': split}) + '\n')
                save('ckpt_final.pt')
                row['status'] = 'completed'
                row['elapsed_seconds'] = time.time() - started
                write_json(out / 'status.json', status)
                del net, opt, store, pred, target, logits, loss, pl, rl
                save = None
    except Exception as exc:
        status['error'] = f'{type(exc).__name__}: {exc}'
        for row in rows:
            if row['status'] == 'running':
                row['status'] = 'censored' if isinstance(exc, TimeoutError) else 'failed'
                row['error'] = status['error']
                write_json(out / 'status.json', status)
                if locals().get('save') is not None:
                    try:
                        save('ckpt_censored.pt' if isinstance(exc, TimeoutError) else 'ckpt_failed.pt')
                    except Exception as checkpoint_error:
                        row['failure_checkpoint_error'] = f'{type(checkpoint_error).__name__}: {checkpoint_error}'
        write_json(out / 'status.json', status)
        print(status['error'], flush=True)
        return 2 if isinstance(exc, TimeoutError) else 1
    status['finished_epoch'] = time.time()
    write_json(out / 'status.json', status)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--updates', type=int, required=True)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--max-mem-gb', type=float, default=2.)
    parser.add_argument('--stop-epoch', type=float, required=True)
    parser.add_argument('--save-every', type=int, default=100)
    args = parser.parse_args()

    def terminate(signum, frame):
        raise TimeoutError(f'managed service signal {signum}')

    signal.signal(signal.SIGTERM, terminate)
    raise SystemExit(run(args))


if __name__ == '__main__':
    main()
