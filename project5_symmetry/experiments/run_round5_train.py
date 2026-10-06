#!/usr/bin/env python3
"""Round 5 training (program/DESIGN_round5_graded_20261006.md): graded room-report rate, translated two-room maze.

Arms (translation, j3_comp settings and j3_comp initial weights, seeds 20-25, one vmap ensemble of 30 networks):
  base_tr     room-report weight 0 (round-3 base_tr rerun, p = 0)
  room_p008   room-report cross-entropy on a random fraction p = 0.008 of room-interior steps
  room_p040   p = 0.04
  room_p200   p = 0.2
  roomaux     p = 1 (round-3 roomaux rerun)
The arms differ only in p (tests/project5_symmetry/test_round5_train.py).

Sparse room report. On each draw, room-interior steps are kept with probability p (u < p, u ~ U(0,1) from a
per-network generator KEEP_STREAM + seed, so the kept sets are nested across arms of one seed: p = 0.008 is a subset
of p = 0.04 is a subset of p = 0.2). The loss sums the cross-entropy over KEPT steps and divides by the count of ALL
room-interior steps:
    room_loss = sum_{kept} ce / #room_steps
so the expected room-report gradient scales with p. (Round 3's loss divides by the masked count; with a sparse mask
that would keep the total weight and change only the noise.) At p = 1 the loss is round 3's, bit for bit (tested).
Dropped room steps are encoded as room = -2 so the denominator still counts them; -1 marks steps outside the rooms.

Everything else is run_round3_train (R3Net, store, noise, RMSprop groups, per-model clipping, checkpoints
0, 2k, 8k, 32k, final). Hidden noise, dropout, anchors and path draws come from the global stream
(TRAIN_STREAM + min seed) as in round 3 and are not paired across arms.

Peak memory, CPU (one process): uint8 views 10,000 x 201 x 147 = 296 MB + act 20 MB + room 16 MB + per network
~38 MB graph + ~350 MB torch: < 1 GB at S = 2. GPU: round 3's S = 24 ensemble peaked at 7.4 GB; S = 30 is
estimated at < 10 GB on a 48 GB L40S.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from project5_symmetry.experiments import run_round3_train as r3
from project5_symmetry.experiments.run_ensemble_sweep import _enable_tf32
from project5_symmetry.training import ensemble as ens

KEEP_STREAM = 70_000
ROOM = dict(r3.ARMS['base_tr'])                     # translation, store compartment/translation, T 200, 32 anchors
ARMS = {
    'base_tr':   dict(ROOM, room_weight=0.0, room_p=0.0),
    'room_p008': dict(ROOM, room_weight=1.0, room_p=0.008),
    'room_p040': dict(ROOM, room_weight=1.0, room_p=0.04),
    'room_p200': dict(ROOM, room_weight=1.0, room_p=0.2),
    'roomaux':   dict(ROOM, room_weight=1.0, room_p=1.0),
}


def sparsify(room, u, p):
    """Room labels with dropped room-interior steps set to -2. room: (..., B, T) long, u: same shape, p: scalar."""
    drop = (room >= 0) & ~(u < p)
    return torch.where(drop, torch.full_like(room, -2), room)


def losses(pred, target, logits, room, room_weight):
    """r3.losses with the sparse room report: numerator over kept steps, denominator over all room steps."""
    pred_loss = F.mse_loss(pred, target)
    kept = room >= 0
    in_room = room != -1
    ce = F.cross_entropy(logits.reshape(-1, 2), room.clamp_min(0).reshape(-1), reduction='none').reshape(room.shape)
    room_loss = (ce * kept).sum() / in_room.sum().clamp_min(1)
    return pred_loss + room_weight * room_loss, pred_loss, room_loss


def parse_ensemble(items):
    spec = []
    for it in items:
        arm, _, seeds = it.partition(':')
        lo, _, hi = seeds.partition('-')
        spec += [(arm, s) for s in range(int(lo), int(hi or lo) + 1)]
    for arm, _ in spec:
        if arm not in ARMS:
            raise ValueError(arm)
    return spec


def build(arm, seed, device='cpu'):
    return r3.build('base_tr', seed, device)          # same init for every arm of a seed (j3_comp translation)


def meta_for(arm, seed, B, Tlen, n_steps, runner):
    m = r3.meta_for('base_tr', seed, B, Tlen, n_steps, runner)
    c = ARMS[arm]
    return m | {'arm': arm, 'room_weight': c['room_weight'], 'room_p': c['room_p'], 'keep_stream': KEEP_STREAM + seed,
                'room_loss_norm': 'all_room_steps'}


def make_grad_fn(base, buffers):
    from torch.func import functional_call, grad_and_value, vmap

    def loss_fn(p, obs, act, room, w, state, nm, nr, aidx):
        pred, target, logits = functional_call(base, (p, buffers), (obs, act, aidx, state, nm, nr))
        total, pl, rl = losses(pred, target, logits, room, w)
        return total, (pl, rl)
    return vmap(grad_and_value(loss_fn, has_aux=True), in_dims=(0, 0, 0, 0, 0, 0, 0, 0, None),
                randomness='different')


def train_ensemble(a):
    from torch.func import stack_module_state
    device = torch.device(a.device)
    _enable_tf32(device)
    torch.set_num_threads(a.threads)
    spec = parse_ensemble(a.ensemble)
    S, B = len(spec), a.batch_size
    outs = [Path(a.out) / arm / f'seed_{s:02d}' for arm, s in spec]
    for o in outs:
        if o.exists():
            raise FileExistsError(f'{o}: refusing to overwrite (one writer per output)')
    store = r3.LeanStore(Path(a.data_root) / ROOM['store'], ROOM['mode'], limit=a.n_paths, device=device)
    Tlen, A = store.act.shape[1], ROOM['anchors']
    print(f'ensemble S={S} B={B} T={Tlen} anchors={A} steps={a.n_steps} device={device} '
          f'p={[ARMS[arm]["room_p"] for arm, _ in spec]}', flush=True)
    nets = [build(arm, s, device) for arm, s in spec]
    torch.manual_seed(r3.TRAIN_STREAM + min(s for _, s in spec))
    gkeep = [torch.Generator(device=device).manual_seed(KEEP_STREAM + s) for _, s in spec]
    ps = [ARMS[arm]['room_p'] for arm, _ in spec]
    weights = torch.tensor([ARMS[arm]['room_weight'] for arm, _ in spec], device=device)

    def batch():
        o, ac, r = zip(*(store.batch(B) for _ in spec))
        r = [sparsify(ri, torch.rand(ri.shape, generator=g, device=device), p) for ri, g, p in zip(r, gkeep, ps)]
        return torch.stack(o), torch.stack(ac), torch.stack(r)

    obs, act, room = batch()
    state, nm, nr, aidx = r3.draw_noise(S, B, Tlen, A, device)
    for i, n in enumerate(nets):
        n.eval()
        with torch.no_grad():
            n(obs[i], act[i], aidx, state[i], nm[i], nr[i])
        n.train()
    params, _ = stack_module_state(nets)
    buffers = dict(nets[0].named_buffers())
    base = copy.deepcopy(nets[0]).train()
    leaves = {k: v.detach().requires_grad_(k in r3.TRAINABLE) for k, v in params.items()}
    core = {k.removeprefix('core.'): v for k, v in leaves.items() if k.startswith('core.')}
    opt = ens.stacked_rmsprop(core, batch_size=B)
    opt.add_param_group(dict(params=[leaves['head.weight'], leaves['head.bias']],
                             lr=ens.GLOBAL_LR * r3.HIDDEN_SIZE ** -0.5, weight_decay=0.0))
    gfn = make_grad_fn(base, buffers)
    if a.compile != 'none':
        gfn = torch.compile(gfn, mode=a.compile)
    metas = [meta_for(arm, s, B, Tlen, a.n_steps, 'round5_gpu_vmap') for arm, s in spec]
    logs = [{'steps': [], 'loss': [], 'pred_loss': [], 'room_loss': [], 'kept_frac': []} for _ in spec]

    def save(step):
        for i, (o, m) in enumerate(zip(outs, metas)):
            sd = ens.unstack_state_dict({k.removeprefix('core.'): v for k, v in leaves.items()
                                         if k.startswith('core.')}, i)
            hd = {'weight': leaves['head.weight'][i].detach().clone().cpu(),
                  'bias': leaves['head.bias'][i].detach().clone().cpu()}
            r3.save_ckpt(o, step, {k: v.cpu() for k, v in sd.items()}, hd, m)

    def dump(extra=None):
        for o, lg, m in zip(outs, logs, metas):
            with open(o / 'training_log.json', 'w') as f:
                json.dump(lg | {'meta': m} | (extra or {}), f)

    save(0)
    t0 = time.perf_counter()
    for step in range(1, a.n_steps + 1):
        obs, act, room = batch()
        state, nm, nr, aidx = r3.draw_noise(S, B, Tlen, A, device)
        grads, (tot, (pl, rl)) = gfn(leaves, obs, act, room, weights, state, nm, nr, aidx)
        grads = {k: grads[k].clone() for k in r3.TRAINABLE}
        ens.clip_per_slice(grads, max_norm=1.0, keys=r3.TRAINABLE)
        opt.zero_grad(set_to_none=True)
        ens.apply_grads(leaves, grads, keys=r3.TRAINABLE)
        opt.step()
        if step == 1:
            mem = torch.cuda.max_memory_allocated() / 1e9 if device.type == 'cuda' else r3.rss_mb() / 1e3
            print(f'first step (incl. compile) {time.perf_counter() - t0:.0f}s peak {mem:.1f} GB', flush=True)
        if step % a.log_every == 0 or step == 1:
            v = torch.stack([tot, pl, rl]).detach().cpu().tolist()
            if not all(np.isfinite(x) for row in v for x in row):
                raise FloatingPointError(f'non-finite loss at step {step}')
            kept = ((room >= 0).flatten(1).sum(1) / (room != -1).flatten(1).sum(1).clamp_min(1)).cpu().tolist()
            for i, lg in enumerate(logs):
                lg['steps'].append(step); lg['loss'].append(v[0][i]); lg['pred_loss'].append(v[1][i])
                lg['room_loss'].append(v[2][i]); lg['kept_frac'].append(kept[i])
        if step % 1000 == 0 or step == a.n_steps:
            el = time.perf_counter() - t0
            print(f'step {step:>6}/{a.n_steps} mean pred loss {float(pl.detach().mean()):.5f} {el / step * 1000:.1f} '
                  f'ms/step eta {(a.n_steps - step) * el / step / 60:.0f} min', flush=True)
            dump()
        if step in r3.KEEP_CKPTS:
            save(step)
    save('final')
    tot_s = time.perf_counter() - t0
    dump({'hours': tot_s / 3600, 'ms_per_ensemble_step': tot_s / a.n_steps * 1000})
    print(f'DONE {a.n_steps} steps in {tot_s / 60:.1f} min ({tot_s / a.n_steps * 1000:.1f} ms/step, S={S})', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ensemble', nargs='+', required=True, help='arm:lo-hi ...')
    ap.add_argument('--out', required=True)
    ap.add_argument('--data-root', required=True, help='dir holding compartment/<store>')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--n-steps', type=int, default=80_000)
    ap.add_argument('--n-paths', type=int, default=None, help='limit the store (smoke tests only)')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--log-every', type=int, default=40)
    ap.add_argument('--compile', default='none', choices=['default', 'none'])
    train_ensemble(ap.parse_args())


if __name__ == '__main__':
    main()
