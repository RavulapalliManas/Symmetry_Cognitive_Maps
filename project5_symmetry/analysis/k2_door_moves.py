#!/usr/bin/env python3
"""EXPLORATORY (not declared): is the near-door retention advantage at matched lag explained by fewer moves since the
last informative input? Reads bisim_predictions.npz plus the trajectory store (positions); no model is loaded.

Per state: moves = number of steps in (t - since_last, t] where the position changed; disp = city-block distance
between the position at t - since_last and at t. Excess = 1[net correct] - 1[memoryless correct], as k2_door_lag.py.
Contrast near (door distance <= 2) vs far (>= 5) inside strata of exact lag (11-25) x moves bin; the stratum
difference is averaged with weights min(n_near, n_far), per network; sign test over networks.
Peak memory: 60,000-150,000 states x a few int64 vectors, one trajectory file at a time: < 50 MB.
usage: k2_door_moves.py --npz FILE --data DIR --out DIR
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

ap = argparse.ArgumentParser()
ap.add_argument('--npz', required=True); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--lags', default='11,25')
ap.add_argument('--prefix', default='seed_', help='score networks whose key starts with this')
ap.add_argument('--networks', default=None, help='comma list; overrides --prefix')
a = ap.parse_args()
z = dict(np.load(a.npz))
files = sorted(Path(a.data).glob('traj_*.npz'))
tid, t, lag = z['tid'], z['t'], z['since_last']
moves = np.empty(len(t), int); disp = np.empty(len(t), int)
for j in np.unique(tid):
    P = np.load(files[int(j)])['pos']
    ch = np.r_[0, (np.abs(np.diff(P, axis=0)).sum(1) > 0).astype(int)]   # ch[s] = moved into step s
    cs = np.cumsum(ch)
    m = np.where(tid == j)[0]
    s0 = t[m] - lag[m]
    moves[m] = cs[t[m]] - cs[s0]
    disp[m] = np.abs(P[t[m]] - P[s0]).sum(1)
room, dist = z['room'], z['dist']
mem = (z['mem_logit'] == room).astype(float)
nets = a.networks.split(',') if a.networks else [k for k in z if k.startswith(a.prefix)]
assert all(n in z and n not in ('room', 'room_') for n in nets), nets
l0, l1 = map(int, a.lags.split(','))
near, far = dist <= 2, dist >= 5
lines = [f'networks {len(nets)}; lags {l0}-{l1}',
         f'moves since informative input: near median {np.median(moves[near & (lag >= l0) & (lag <= l1)])}, '
         f'far median {np.median(moves[far & (lag >= l0) & (lag <= l1)])}']
mb = np.digitize(moves, [3, 6, 9, 12, 15, 20])
for name, strat in (('lag only', lambda m: lag), ('lag x moves bin', lambda m: lag * 10 + mb),
                    ('lag x displacement', lambda m: lag * 100 + np.minimum(disp, 20))):
    S = strat(None)
    diffs = []
    for n in nets:
        ex = (z[n] == room).astype(float) - mem
        num = den = 0.0
        for s in np.unique(S[(lag >= l0) & (lag <= l1)]):
            mn, mf = near & (S == s), far & (S == s)
            if mn.sum() >= 5 and mf.sum() >= 5:
                w = min(mn.sum(), mf.sum()); num += w * (ex[mn].mean() - ex[mf].mean()); den += w
        diffs.append(num / den)
    d = np.array(diffs); k = int((d > 0).sum())
    lines.append(f'{name}: near-far mean {d.mean():.3f} (min {d.min():.3f}, max {d.max():.3f}), {k}/{len(d)} positive, '
                 f'sign p {binomtest(k, len(d)).pvalue:.3g}, wilcoxon p {wilcoxon(d).pvalue:.3g}, matched weight {den:.0f}')
Path(a.out).mkdir(parents=True, exist_ok=True)
np.savez(Path(a.out) / 'moves.npz', moves=moves, disp=disp)
(Path(a.out) / f'k2_door_moves_{"list" if a.networks else a.prefix}{a.lags.replace(",", "-")}.txt').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
