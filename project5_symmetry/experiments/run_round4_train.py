#!/usr/bin/env python3
"""Round 4 training (program/DESIGN_round4_cue_20261006.md): rotated two-room maze, room-B tint cue.

Arms (rotation, j3_comp settings and j3_comp initial weights, seeds 20-25):
  cue         true heading during training
  cue_hdwalk  during training only, the heading one-hot comes from an independent path of the same store
              (round-3 hdwalk, run_round3_train.swap_heading); evaluation uses the true heading
The two arms differ only in 'hdwalk' (tests/project5_symmetry/test_round4_train.py).

Cue, on every training draw, identical code for both arms:
    obs = base_u8 / 255 + TINT * inB + SIGMA * N(0, 1)       (per pixel, per step, per draw)
base_u8 = the untinted 8-bit rotation store (exact: renders are k/255; checked at load), inB = agent cell in room B
(label_rooms(pos, 'rotation') == 1, on all T+1 observations). The tint is added in float AFTER the 8-bit decode, so
nothing rounds it; TINT = 7/255 is itself 8-bit exact, so an evaluation that bakes the cue into an 8-bit store gets
the same tint. Single-view d' = TINT * sqrt(147) / SIGMA = 6.657. The nominal d' = 6 tint (0.024744) would round to
6/255 (d' 5.705) in any 8-bit path; 7/255 is the smallest 8-bit tint with d' >= 6
(analysis/round4_cue_enumeration.py: single-view room identification by enumeration).

Pairing: path indices and pixel noise come from a per-network generator seeded DATA_STREAM + seed, so cue s and
cue_hdwalk s see the same paths, the same cue and the same pixel noise; the donor headings come from a separate
generator (DONOR_STREAM + seed, as round 3). Hidden noise, dropout and anchors come from the global stream
(TRAIN_STREAM + min seed) as in round 3 and are not paired.

Everything else is run_round3_train (R3Net with a weight-0 room readout, losses, RMSprop groups, per-model clipping,
vmap ensemble, checkpoints 0, 2k, 8k, 32k, final).

Peak memory, CPU (one process): uint8 views 10,000 x 201 x 147 = 296 MB + act float16 20 MB + room/mask 32 MB +
per network the autograd graph ~ T x B x 500 x 4 B x ~12 = 38 MB + ~350 MB torch: < 1 GB at S = 2, B = 8. With
--n-paths 64 (dry run) the store is < 3 MB. GPU: round 3's S = 24 ensemble peaked at 7.4 GB; S = 12 is below that.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from project5_symmetry.analysis.run_compartments import label_rooms
from project5_symmetry.experiments import run_round3_train as r3
from project5_symmetry.experiments.run_ensemble_sweep import HIDDEN_SIZE, OBS, T, _enable_tf32
from project5_symmetry.experiments.run_hd_invariance import build_models_k
from project5_symmetry.experiments.run_multi import torch_seed
from project5_symmetry.training import ensemble as ens
from utils.Architectures import prnn_state_dict

SIGMA = 0.05
TINT = 7.0 / 255.0
TINT_NOMINAL = 6.0 * SIGMA / math.sqrt(OBS)       # design's d' = 6 before 8-bit rounding
CUE = dict(mode='rotation', store='compartment/rotation', trunc=T, anchors=32, room_weight=0.0,
           tint=TINT, sigma=SIGMA)
ARMS = {'cue': dict(CUE, hdwalk=False), 'cue_hdwalk': dict(CUE, hdwalk=True)}
KEEP_CKPTS = r3.KEEP_CKPTS                          # 0, 2000, 8000, 32000 (+ final)
TRAIN_STREAM, DONOR_STREAM = r3.TRAIN_STREAM, r3.DONOR_STREAM
DATA_STREAM = 70_000                                # per-network paths + pixel noise, shared by the two arms of a seed


def d_prime(tint, sigma=SIGMA):
    return tint * math.sqrt(OBS) / sigma


def effective_tint(tint):
    """The tint after an 8-bit store: round(255 * tint) / 255."""
    return round(255.0 * tint) / 255.0


def apply_cue(obs, in_b, tint, sigma, gen):
    """obs (..., T+1, 147) float in [0, 1]; in_b (..., T+1) bool. Same function for every arm."""
    noise = torch.randn(obs.shape, generator=gen, device=obs.device, dtype=obs.dtype)
    return obs + tint * in_b.unsqueeze(-1).to(obs.dtype) + sigma * noise


class CueStore:
    """run_round3_train.LeanStore plus the room-B mask on all T+1 observations; refuses a tinted or noisy base."""

    def __init__(self, data_dir, limit=None, device='cpu'):
        files = sorted(glob.glob(str(Path(data_dir) / 'traj_*.npz')))[:limit]
        if not files:
            raise FileNotFoundError(data_dir)
        z = np.load(files[0])
        n, t1 = len(files), z['obs'].shape[0]
        self.obs_u8 = torch.empty(n, t1, z['obs'].shape[1], dtype=torch.uint8)
        self.act = torch.empty(n, t1 - 1, 5, dtype=torch.float16)
        self.room = torch.empty(n, t1 - 1, dtype=torch.long)
        self.in_b = torch.empty(n, t1, dtype=torch.bool)
        err = 0.0
        for i, f in enumerate(files):
            z = np.load(f)
            ob = torch.from_numpy(z['obs']).clamp_(0.0, 1.0)
            u = torch.round(ob * 255.0)
            err = max(err, float((ob - u / 255.0).abs().max()))
            self.obs_u8[i] = u.to(torch.uint8)
            self.act[i] = torch.from_numpy(z['act_enc']).to(torch.float16)
            room = label_rooms(z['pos'].astype(np.int64), 'rotation')[0]
            self.room[i] = torch.from_numpy(room[:-1])
            self.in_b[i] = torch.from_numpy(room == 1)
        if err > 1e-6:
            raise ValueError(f'{data_dir}: base views are not 8-bit exact (max err {err:.2e}); refusing a tinted '
                             'or noisy base store')
        self.obs_u8, self.act, self.room, self.in_b = (x.to(device) for x in (self.obs_u8, self.act, self.room,
                                                                               self.in_b))
        self.n, self.device = n, torch.device(device)

    def batch(self, B, tint, sigma, gen_data, gen_donor=None):
        idx = torch.randint(self.n, (B,), generator=gen_data, device=self.device)
        obs = apply_cue(self.obs_u8[idx].float().mul_(1.0 / 255.0), self.in_b[idx], tint, sigma, gen_data)
        act = self.act[idx].float()
        if gen_donor is not None:
            donor = torch.randint(self.n, (B,), generator=gen_donor, device=self.device)
            act = r3.swap_heading(act, self.act[donor].float())
        return obs, act, self.room[idx]


def build(arm, seed, device='cpu'):
    """R3Net with j3_comp's rotation init (identical to run_round3_train.build('base_rot' | 'hdwalk', seed))."""
    c = ARMS[arm]
    core = build_models_k([torch_seed({'group': 'compartment', 'name': c['mode'], 'seed': seed})],
                          torch.device('cpu'), r3.K)[0]
    core.rnn.trunc = c['trunc']
    return r3.R3Net(core, nn.Linear(HIDDEN_SIZE, 2)).to(device)


def parse_ensemble(items):
    spec = []
    for it in items:
        arm, _, seeds = it.partition(':')
        lo, _, hi = seeds.partition('-')
        if arm not in ARMS:
            raise ValueError(arm)
        spec += [(arm, s) for s in range(int(lo), int(hi or lo) + 1)]
    if len(set(spec)) != len(spec):
        raise ValueError('duplicate network in ensemble')
    return spec


def make_generators(spec, device):
    data = [torch.Generator(device=device).manual_seed(DATA_STREAM + s) for _, s in spec]
    donor = [torch.Generator(device=device).manual_seed(DONOR_STREAM + s) if ARMS[a]['hdwalk'] else None
             for a, s in spec]
    return data, donor


def ensemble_batch(spec, store, B, gens_data, gens_donor):
    o, ac, r = zip(*(store.batch(B, ARMS[a]['tint'], ARMS[a]['sigma'], gd, gw)
                     for (a, _), gd, gw in zip(spec, gens_data, gens_donor)))
    return torch.stack(o), torch.stack(ac), torch.stack(r)


def meta_for(arm, seed, B, Tlen, n_steps, runner):
    c = ARMS[arm]
    return {'obs_size': OBS, 'k': r3.K, 'trunc': c['trunc'], 'hidden_size': HIDDEN_SIZE, 'F': 7, 'batch_size': B,
            'noise_std': r3.NOISE_STD, 'dropout_p': r3.DROPOUT_P, 'hidden_init_sigma': r3.HIDDEN_INIT_SIGMA,
            'pred_offset': r3.PRED_OFFSET, 'n_steps': n_steps, 'runner': runner, 'arm': arm, 'group': 'compartment',
            'seed': seed, 'mode': c['mode'], 'store': c['store'], 'train_store': c['store'], 'path_len': Tlen,
            'anchors': c['anchors'], 'room_weight': c['room_weight'], 'hdwalk': c['hdwalk'],
            'tint': c['tint'], 'sigma': c['sigma'], 'd_prime': d_prime(c['tint'], c['sigma']),
            'cue_rule': 'obs = u8/255 + tint * (label_rooms(pos, rotation) == 1) + sigma * N(0,1), every draw',
            'data_stream': DATA_STREAM + seed, 'donor_stream': DONOR_STREAM + seed if c['hdwalk'] else None,
            'design': 'program/DESIGN_round4_cue_20261006.md'}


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
    store = CueStore(Path(a.data_root) / CUE['store'], limit=a.n_paths, device=device)
    Tlen, A = store.act.shape[1], CUE['anchors']
    print(f'ensemble S={S} B={B} T={Tlen} anchors={A} steps={a.n_steps} device={device} paths={store.n} '
          f'tint={TINT:.6f} sigma={SIGMA} d_prime={d_prime(TINT):.3f}', flush=True)
    nets = [build(arm, s, device) for arm, s in spec]
    torch.manual_seed(TRAIN_STREAM + min(s for _, s in spec))
    gens_data, gens_donor = make_generators(spec, device)
    weights = torch.tensor([ARMS[arm]['room_weight'] for arm, _ in spec], device=device)
    warm = torch.Generator(device=device).manual_seed(0)       # warm-up batch: not from any training stream
    obs, act, room = ensemble_batch(spec, store, B, [warm] * S, [None] * S)
    state, nm, nr, aidx = r3.draw_noise(S, B, Tlen, A, device)
    for i, n in enumerate(nets):           # materialise the lazy Toeplitz buffers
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
                             lr=ens.GLOBAL_LR * HIDDEN_SIZE ** -0.5, weight_decay=0.0))
    gfn = r3.make_ensemble_grad_fn(base, buffers)
    if a.compile != 'none':
        gfn = torch.compile(gfn, mode=a.compile)
    metas = [meta_for(arm, s, B, Tlen, a.n_steps, 'round4_gpu_vmap') for arm, s in spec]
    logs = [{'steps': [], 'loss': [], 'pred_loss': [], 'room_loss': []} for _ in spec]

    def save(step):
        for i, (o, m) in enumerate(zip(outs, metas)):
            sd = ens.unstack_state_dict(core, i)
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
        obs, act, room = ensemble_batch(spec, store, B, gens_data, gens_donor)
        state, nm, nr, aidx = r3.draw_noise(S, B, Tlen, A, device)
        grads, (tot, (pl, rl)) = gfn(leaves, obs, act, room, weights, state, nm, nr, aidx)
        grads = {k: grads[k].clone() for k in r3.TRAINABLE}
        ens.clip_per_slice(grads, max_norm=1.0, keys=r3.TRAINABLE)
        opt.zero_grad(set_to_none=True)
        ens.apply_grads(leaves, grads, keys=r3.TRAINABLE)
        opt.step()
        if step == 1:
            mem = torch.cuda.max_memory_allocated() / 1e9 if device.type == 'cuda' else r3.rss_mb() / 1e3
            print(f'first step (incl. compile) {time.perf_counter() - t0:.0f}s peak {mem:.2f} GB', flush=True)
        if step % a.log_every == 0 or step == 1:
            v = torch.stack([tot, pl, rl]).detach().cpu().tolist()
            if not all(np.isfinite(x) for row in v for x in row):
                raise FloatingPointError(f'non-finite loss at step {step}')
            for i, lg in enumerate(logs):
                lg['steps'].append(step); lg['loss'].append(v[0][i]); lg['pred_loss'].append(v[1][i])
                lg['room_loss'].append(v[2][i])
        if step % 1000 == 0 or step == a.n_steps:
            el = time.perf_counter() - t0
            print(f'step {step:>6}/{a.n_steps} mean pred loss {float(pl.detach().mean()):.5f} '
                  f'{el / step * 1000:.1f} ms/step eta {(a.n_steps - step) * el / step / 60:.0f} min', flush=True)
            dump()
        if step in KEEP_CKPTS:
            save(step)
    save('final')
    tot_s = time.perf_counter() - t0
    dump({'hours': tot_s / 3600, 'ms_per_ensemble_step': tot_s / a.n_steps * 1000})
    print(f'DONE {a.n_steps} steps in {tot_s / 60:.1f} min ({tot_s / a.n_steps * 1000:.1f} ms/step, S={S})',
          flush=True)


def check_init(ckpt_dir, seeds):
    """Initial weights of both arms against j3_comp's ckpt_0.pt (rotation)."""
    for s in seeds:
        ref = torch.load(Path(ckpt_dir) / f'seed_{s:02d}' / 'ckpt_0.pt', map_location='cpu', weights_only=False)
        for arm in ARMS:
            mine = prnn_state_dict(build(arm, s).core)
            bad = [k for k in ref['model'] if not torch.equal(ref['model'][k], mine[k])]
            print(f'init {arm} s{s} vs j3_comp: {"IDENTICAL" if not bad else "DIFFERS in " + str(bad)}', flush=True)
            if bad:
                raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ensemble', nargs='+', help='arm:lo-hi ...')
    ap.add_argument('--out')
    ap.add_argument('--data-root', help='dir holding compartment/rotation')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--n-steps', type=int, default=80_000)
    ap.add_argument('--n-paths', type=int, default=None, help='limit the store (smoke tests only)')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--log-every', type=int, default=40)
    ap.add_argument('--compile', default='none', choices=['default', 'none'])
    ap.add_argument('--check-init', default=None, help='j3_comp compartment/rotation dir; compare seeds 20-25 and exit')
    a = ap.parse_args()
    if a.check_init:
        torch.set_num_threads(a.threads)
        check_init(a.check_init, range(20, 26))
        return
    if not (a.ensemble and a.out and a.data_root):
        ap.error('--ensemble, --out and --data-root are required')
    train_ensemble(a)


if __name__ == '__main__':
    main()
