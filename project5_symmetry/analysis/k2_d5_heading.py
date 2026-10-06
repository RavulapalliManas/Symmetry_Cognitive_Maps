#!/usr/bin/env python3
"""EXPLORATORY (not declared): is the small positive realized-d5 contrast (control C3/D3) carried by heading?
At step t the state knows its heading. Facing = one forward move along the current heading lowers the door distance.
Contrast excess(d5=1) - excess(d5=0) among near-door states (door distance <= 2) at lags > 20, overall and within
facing strata (weighted by the smaller count), per network; Wilcoxon across networks.
Excess = 1[net correct] - 1[memoryless correct], as k2_door_lag.py. Reads bisim_predictions-style npz + store.
Peak memory < 50 MB. usage: k2_d5_heading.py --npz F --data DIR --networks a,b,... --out FILE
"""
import argparse
import sys
from collections import deque
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from project5_symmetry.analysis.ceiling_exact import build_world, make_world_env  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--npz', required=True); ap.add_argument('--data', required=True)
ap.add_argument('--networks', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args()
inner = build_world(make_world_env('translation'))['inner']
cells = set(inner.passable)
d = {dr: 0 for dr in (inner.door_a, inner.door_b)}; q = deque(d)
while q:
    r, c = q.popleft()
    for nb in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
        if nb in cells and nb not in d:
            d[nb] = d[(r, c)] + 1; q.append(nb)
STEP = {0: (0, 1), 1: (1, 0), 2: (0, -1), 3: (-1, 0)}       # MiniGrid heading -> (d_row, d_col)
z = dict(np.load(a.npz))
files = sorted(Path(a.data).glob('traj_*.npz'))
tid, t = z['tid'], z['t']
facing = np.zeros(len(t), int); dchk = np.zeros(len(t), int); closer = np.zeros(len(t), int)
for j in np.unique(tid):
    f = np.load(files[int(j)]); P, Hd = f['pos'], f['heading']
    # act[t] (input to the state at t) moves the agent from t to t+1: closer = that move lowers the door distance
    dn = np.array([d.get((int(p[1]), int(p[0])), 99) for p in P])
    for i in np.where(tid == j)[0]:
        col, row = P[t[i]]; dr, dc = STEP[int(Hd[t[i]])]
        nb = (int(row) + dr, int(col) + dc)
        here = d[(int(row), int(col))]; dchk[i] = here
        facing[i] = int(nb in d and d[nb] < here)
        closer[i] = int(dn[t[i] + 1] < here)
assert np.array_equal(dchk, z['dist']), 'door distance does not match the stored dist'
room, d5 = z['room'], z['d5']
mem = (z['mem_logit'] == room).astype(float)
sel = (z['dist'] <= 2) & (z['since_last'] > 20)
L = [f'near & lag>20 states {sel.sum()}; P(d5=1 | facing) = {d5[sel & (facing == 1)].mean():.3f}, '
     f'P(d5=1 | not facing) = {d5[sel & (facing == 0)].mean():.3f}; d5=1 states facing: '
     f'{facing[sel & (d5 == 1)].mean():.3f}; median lag d5=1 {np.median(z["since_last"][sel & (d5 == 1)])}, '
     f'd5=0 {np.median(z["since_last"][sel & (d5 == 0)])}; P(d5=1 | next move closer) = {d5[sel & (closer == 1)].mean():.3f}, '
     f'P(d5=1 | not) = {d5[sel & (closer == 0)].mean():.3f}']
over, within, fac, lagm = [], [], [], []
for n in a.networks.split(','):
    ex = (z[n] == room).astype(float) - mem
    over.append(ex[sel & (d5 == 1)].mean() - ex[sel & (d5 == 0)].mean())
    num = den = 0.0
    for fv in (0, 1):
        m1, m0 = sel & (d5 == 1) & (facing == fv), sel & (d5 == 0) & (facing == fv)
        if m1.sum() >= 5 and m0.sum() >= 5:
            w = min(m1.sum(), m0.sum()); num += w * (ex[m1].mean() - ex[m0].mean()); den += w
    within.append(num / den)
    num = den = 0.0
    lag = z['since_last']
    for lv in np.unique(lag[sel]):
        for fv in (0, 1):
            m1 = sel & (d5 == 1) & (closer == fv) & (lag == lv); m0 = sel & (d5 == 0) & (closer == fv) & (lag == lv)
            if m1.sum() >= 3 and m0.sum() >= 3:
                w = min(m1.sum(), m0.sum()); num += w * (ex[m1].mean() - ex[m0].mean()); den += w
    lagm.append(num / den)
    fac.append(ex[sel & (facing == 1)].mean() - ex[sel & (facing == 0)].mean())
for name, v in (('d5 contrast, overall', over), ('d5 contrast, within facing strata', within),
                ('d5 contrast, within exact lag x next-move-closer strata', lagm),
                ('facing contrast (facing - not), near & lag>20', fac)):
    v = np.array(v)
    L.append(f'{name}: mean {v.mean():.4f} (min {v.min():.4f}, max {v.max():.4f}), {(v > 0).sum()}/{len(v)} positive, '
             f'Wilcoxon p {wilcoxon(v).pvalue:.3g}')
Path(a.out).write_text('\n'.join(L) + '\n'); print('\n'.join(L))
