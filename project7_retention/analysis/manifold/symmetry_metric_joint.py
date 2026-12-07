"""Ledger section 81, post hoc amendment. Run in robust_20261124/EM/ED: python symmetry_metric_joint.py OUT.csv"""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '4'
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import ed_lib as L


def z(a): return (a - a.mean()) / a.std()


def cd(o, e, iu):
    G = o @ e.T; G = (G + G.T) / 2; g = np.diag(G)
    return (g[:, None] + g[None] - 2 * G)[iu]


R, P = [], {}
for row in L.inventory():
    fam, cond, seed, _, _ = row
    f = L.OUT / 'nets' / f'{fam}__{cond}__s{seed}.npz'
    if fam != 'Y1' or 'hex' in cond or not f.exists(): continue
    if cond not in P:
        w = L.world_cfg(row)[0]; p = np.zeros((324, 2)); p[w.latents['position'].label] = w.pose[:, :2]; P[cond] = p - p.mean(0)
    X = P[cond]; iu = np.triu_indices(324, 1); Q = [X]
    for _ in range(3): Q.append(np.c_[-Q[-1][:, 1], Q[-1][:, 0]])
    d = [np.linalg.norm(X[:, None] - q[None], axis=2) for q in Q]
    D = [d[0], np.minimum(d[0], d[2]), np.min(d, 0)]
    r = np.linalg.norm(X, axis=1); wd = 8.5 - np.abs(X).max(1)
    zf = np.load(f); V = z(rankdata(cd(zf['vo'].astype(float), zf['ve'].astype(float), iu)))
    M = np.c_[[z(rankdata(q[iu].round(9))) for q in D] + [V, z(V ** 2)] +
              [z(rankdata(np.abs(a[:, None] - a[None])[iu].round(9))) for a in (r, wd)]].T
    def fit(y, **k):
        y = z(rankdata(y)); b = np.linalg.lstsq(M, y, rcond=None)[0]
        R.append(dict(cond=cond, seed=seed, **k, D1=b[0], D2=b[1], D4=b[2], R2=1 - ((y - M @ b) ** 2).mean()))
    for s in L.STEPS: fit(cd(zf[f'o{s}'].astype(float), zf[f'e{s}'].astype(float), iu), step=s, code='net')
    if seed == 20:
        rng = np.random.default_rng(1); F = rng.normal(size=(2, 400)) / 4; ph = rng.uniform(0, 6.283, 400)
        cs = [np.cos(q @ F + ph) for q in Q]
        for n, c in dict(p1=cs[0], p2=(cs[0] + cs[2]) / 2, p4=sum(cs) / 4, mix12=np.c_[cs[0], (cs[0] + cs[2])/1.414]).items():
            fit(cd(c + rng.normal(size=c.shape) * .05, c + rng.normal(size=c.shape) * .05, iu), step=-1, code=n)
pd.DataFrame(R).to_csv(sys.argv[1], index=False)
