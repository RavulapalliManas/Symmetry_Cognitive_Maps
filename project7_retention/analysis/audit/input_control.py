#!/usr/bin/env python3
"""EXPLORATORY input-only control for inheritance (independent review, parent, ledger "Adversarial review", 22 Nov 2026).

Per timed world (the 40 worlds of T_timing_strength): the same strength measure (timing_strength.strength:
cross-fitted residual class-mean energy of the registered latent per class over total variance; L from the jackknife;
S* = max(S, L)) on
  input_k        a window of the last k network inputs, x_{t-k+1..t}, concatenated (no recurrence; k = 1, 5, 20), in two
                 variants: observation columns only ('obs') and observations with actions ('obs_act');
  step0_seed     the ckpt_0 hidden state h_t of each original network of the world (registered seeds),
all on the same rows: held-out paths of the world's training policy (half of timing.PATHS, smaller if the k = 20 window
would exceed WINDOW_BYTES), steps t >= 19 of each path (so every window is complete), torch seed 0 for the hidden pass.
h_t is the state after the inputs up to t (core(obs, act) main trajectory; the latent class is that of state t); the
input window ends at the same index t of the encoded inputs (an offset of one step between the two would not matter
for k >= 5).
If the input-only strengths match the step-0 network strengths, the step-0 code is input decodability, not a held code.
CLI: input_control.py --manifest M --experiments Y3 Y3b2 --out FILE.jsonl     (appends one row per world; resumes)
     k = 1 follow-up: --ks 1 --full-paths --variants obs (every step t >= 0; registered path counts)
Peak memory: the k = 20 window, rows x 20 x input width x 4 bytes <= WINDOW_BYTES (400 MB), with float64 variance and
class sums in 20,000-row chunks; one hidden array at a time (Y3 200 x 195 x 500 x 4 bytes = 78 MB). Bound 1.6 GB.
"""
from __future__ import annotations

import argparse
import csv
import json
import resource
import time
from pathlib import Path

import numpy as np

from project7_retention.analysis.audit import repchange as rc
from project7_retention.analysis.audit import timing as tm
from project7_retention.analysis.audit import timing_cohort as tco
from project7_retention.analysis.audit import timing_strength as ts

KS = (1, 5, 20)
T0 = max(KS) - 1
WINDOW_BYTES = 400e6


def windows(Z, k, t_idx):
    """(n * len(t_idx), k * d) float32: rows x_{t-k+1..t} for t in t_idx, path-major."""
    n, _, d = Z.shape
    out = np.empty((n, len(t_idx), k * d), np.float32)
    for j in range(k):
        out[:, :, j * d:(j + 1) * d] = Z[:, t_idx - (k - 1 - j)]
    return out.reshape(n * len(t_idx), k * d)


def measure(X, cls, g, path, nc):
    m = rc.distinction_measures(X, X, cls, g, path, nc)
    return dict(ts.strength(m, tco.tot_var(X)), n_classes=m.get('n_classes'), dim=int(X.shape[1]))


def world_row(exp, world_name, runs, window_bytes=WINDOW_BYTES, ks=KS, full_paths=False, variants=('obs', 'obs_act')):
    core0, _, cfg = rc.load_core(Path(runs[0]), 0)
    world = rc.cached_world(exp, cfg, Path('.'))
    n_def, T = tm.paths_for(exp)
    encs0 = rc.encode_batches(world, *rc.run_paths(world, cfg.get('policy', 'random_walk'), 2, T))
    d_in = encs0[0][0].shape[-1] + encs0[0][1].shape[-1]
    t0_ = max(ks) - 1
    n_paths = n_def if full_paths else int(min(n_def // 2, window_bytes // (max(ks) * d_in * 4 * (T - core0.k - t0_))))
    st, ac = rc.run_paths(world, cfg.get('policy', 'random_walk'), n_paths, T)
    encs = rc.encode_batches(world, st, ac)
    obs = np.concatenate([o.numpy() for o, _ in encs])
    act = np.concatenate([a.numpy() for _, a in encs])
    Tl = T - core0.k
    t_idx = np.arange(t0_, Tl)
    lat = rc.EXP_LATENTS[exp][0]
    cls_state, g, nc = rc.latent_arrays(world, lat, st[:, :Tl])
    cls = cls_state[:, t_idx].ravel()
    path = np.repeat(np.arange(n_paths), len(t_idx))
    out = dict(experiment=exp, world=world_name, window_bytes=window_bytes, ks=list(ks), full_paths=full_paths, n_paths=n_paths, T=T, rows=int(len(cls)), d_obs=int(obs.shape[-1]),
               d_act=int(act.shape[-1]), input={}, step0={})
    for variant, Z in (('obs', obs[:, :Tl]), ('obs_act', np.concatenate([obs[:, :Tl], act[:, :Tl]], -1))):
        if variant not in variants:
            continue
        for k in ks:
            X = windows(Z.astype(np.float32), k, t_idx)
            out['input'][f'{variant}_k{k}'] = measure(X, cls, g, path, nc)
            del X
    del obs, act
    for run in runs:
        core, _, c = rc.load_core(Path(run), 0)
        H = rc.hidden_many([core], world, st, ac, 0)[0]
        X = H[:, t_idx].reshape(-1, H.shape[-1])
        out['step0'][str(c['seed'])] = measure(X, cls, g, path, nc)
        del H, X, core
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--experiments', nargs='+', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--window-bytes', type=float, default=WINDOW_BYTES,
                    help='k = 20 window budget; 2e8 for Y3/Y3b2 (the 4e8 run was killed at the 1,900 MiB cap, 22 Nov 2026)')
    ap.add_argument('--ks', type=int, nargs='+', default=list(KS))
    ap.add_argument('--full-paths', action='store_true', help='timing.PATHS path counts (k = 1 follow-up, 22 Nov 2026)')
    ap.add_argument('--variants', nargs='+', default=['obs', 'obs_act'])
    a = ap.parse_args()
    P = tm.predictors()
    rows = [r for r in csv.DictReader(open(a.manifest)) if r['experiment'] in a.experiments and r['complete'] == 'True'
            and r['registered_seed'] == 'True' and P.get(r['world'], {}).get('delay') is not None
            and r['figure'] in ('fig4', 'fig6')]
    by = {}
    for r in sorted(rows, key=lambda r: int(r['seed'])):
        by.setdefault((r['experiment'], r['world']), []).append(r['run'])
    done = {json.loads(l)['world'] for l in open(a.out)} if a.out.exists() else set()
    for (exp, w), runs in sorted(by.items()):
        if w in done:
            continue
        t0 = time.time()
        res = world_row(exp, w, runs, a.window_bytes, tuple(a.ks), a.full_paths, tuple(a.variants))
        res['seconds'] = round(time.time() - t0, 1)
        res['peak_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
        with open(a.out, 'a') as f:
            f.write(json.dumps(res, default=float) + '\n')


if __name__ == '__main__':
    main()
