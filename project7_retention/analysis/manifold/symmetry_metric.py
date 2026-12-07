"""Ledger section 81. Quotient metric and twin displacement from stored split-half place codes.
Run in robust_20261124/EM/ED on cpu-angad: python symmetry_metric.py OUT_DIR. Peak below 0.5 GB."""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '4'
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import ed_lib as L

out = Path(sys.argv[1]); out.mkdir(exist_ok=True)
EXPECT = dict(Y1_s1_harmonic1=1, Y1_s2_full=1, Y1_s4_harmonic1=1, Y1_s2_harmonic2=2, Y1_s4_harmonic2=2,
              Y1_s4_harmonic4=4, Y1_hexC3_harmonic3=3, Y1_hexC6_harmonic3=3)


def cells(w):
    lab, K = w.latents['position'].label, w.latents['position'].K
    p = np.zeros((K, 2))
    p[lab] = w.pose[:, :2]
    return p


def xy(p, hexa):
    q = np.c_[p[:, 0] + p[:, 1] / 2, p[:, 1] * np.sqrt(3) / 2] if hexa else p.copy()
    return q - q.mean(0)


def rot(X, a):
    c, s = np.cos(a), np.sin(a)
    return X @ np.array([[c, s], [-s, c]])


def perm(X, Y):
    """index of Y[i] in X; every cell must map onto a cell"""
    d = np.linalg.norm(X[None] - Y[:, None], axis=2)
    assert d.min(1).max() < 1e-6
    return d.argmin(1)


def xd2(o, e):
    """cross-half squared distance matrix"""
    G = o @ e.T; G = (G + G.T) / 2; g = np.diag(G)
    return g[:, None] + g[None] - 2 * G


def pr(a, b):
    return np.corrcoef(a, b)[0, 1]


def partial(a, b, c):
    ab, ac, bc = pr(a, b), pr(a, c), pr(b, c)
    return (ab - ac * bc) / np.sqrt((1 - ac ** 2) * (1 - bc ** 2))


def metric(D, X, n, Dv, iu):
    r = {}
    y, v = rankdata(D[iu]), rankdata(Dv[iu])
    for H in [h for h in (1, 2, 3, 4, 6) if n % h == 0]:
        DH = np.min([np.linalg.norm(X[:, None] - rot(X, 2 * np.pi * k / H)[None], axis=2) for k in range(H)], 0)
        t = rankdata(DH[iu].round(9))
        r[H] = (pr(y, t), partial(y, t, v))
    return r


def displacement(o, e, g, X, blocks, fixed):
    """d(x)=z(x)-z(gx), bases restricted to one member of each pair where the exchange is free"""
    do, de = o - o[g], e - e[g]
    base = np.arange(len(o)) if fixed else np.where(X[:, 0] >= 0)[0]
    E = (do * de).sum(1)[base]; raw = ((do ** 2).sum(1)[base] + (de ** 2).sum(1)[base]) / 2
    num = den = 0.
    b = blocks[base]
    for k in np.unique(b):          # one block held out; its twins stay out of the fit too
        te = base[b == k]
        tr = np.setdiff1d(base[b != k], g[te])
        _, _, Vt = np.linalg.svd(np.r_[do[tr], de[tr]], full_matrices=False)
        a = Vt[0]
        num += ((do[te] @ a) * (de[te] @ a)).sum(); den += (do[te] * de[te]).sum()
    n = np.sqrt(np.maximum((do * de).sum(1), 1e-12))
    C = (do @ de.T + de @ do.T) / 2 / np.outer(n, n)
    dist = np.linalg.norm(X[:, None] - X[None], axis=2)
    same = np.ix_(base, base)
    nb = (np.abs(dist[same] - 1) < 1e-6)
    prof = {}
    if fixed:
        r = np.linalg.norm(X, axis=1); th = np.arctan2(X[:, 1], X[:, 0])
        big = r > 0.4 * r.max()
        dth = np.abs(np.angle(np.exp(1j * (th[:, None] - th[None])))) * 180 / np.pi
        rr = np.abs(r[:, None] - r[None]) < 2
        for lo in range(0, 180, 30):
            m = big[:, None] & big[None] & rr & (dth >= lo) & (dth < lo + 30) & ~np.eye(len(X), dtype=bool)
            # cosine of the summed products, so weak places do not divide by noise
            P = (do @ de.T + de @ do.T) / 2
            prof[f'cos{lo}'] = P[m].sum() / np.outer(n, n)[m].sum()
        prof['radius_rho'] = pr(rankdata(r[base]), rankdata(E))
        prof['inner_outer'] = E[r < 0.35 * r.max()].mean() / E[r > 0.65 * r.max()].mean()
    P = ((do @ de.T + de @ do.T) / 2)[same]
    return dict(rel=E.mean() / raw.mean(), axis_share=num / den, nb_cos=P[nb].sum() / np.outer(n, n)[same][nb].sum(),
                nb_cos_p05=np.quantile(C[same][nb], .05), energy=E.mean(),
                frac_total=E.mean() / (2 * 2 * ((o - o.mean(0)) * (e - e.mean(0))).sum(1).mean()), **prof)


A, B = [], []
worlds = {}
for row in L.inventory():
    fam, cond, seed, _, _ = row
    f = L.OUT / 'nets' / f'{fam}__{cond}__s{seed}.npz'
    if fam == 'G1' or not f.exists():
        continue
    if cond not in worlds:
        worlds[cond] = cells(L.world_cfg(row)[0])
    p = worlds[cond]; hexa = 'hex' in cond; arena = fam == 'Y1'
    if arena:
        X = xy(p, hexa); keep = np.arange(len(X)); n = 6 if hexa else 4
        g = perm(X, rot(X, np.pi)); blocks = (np.floor((X[:, 0] + 20) / 3).astype(int) * 100 + np.floor((X[:, 1] + 20) / 3).astype(int))
    else:
        inroom = (p[:, 0] >= 9) & (p[:, 0] <= 14) & (((p[:, 1] >= 2) & (p[:, 1] <= 7)) | ((p[:, 1] >= 15) & (p[:, 1] <= 20)))
        keep = np.where(inroom)[0]; assert len(keep) == 72
        q = p[keep]; left = q[:, 1] < 10
        Y = np.where(left[:, None], q + [0, 13], q - [0, 13]) if 'translation' in cond else np.array([23., 22.]) - q
        g = perm(q, Y); X = np.c_[q[:, 1] - 11, q[:, 0] - 11.5]
        blocks = (np.floor(q[:, 0] / 2).astype(int) * 100 + np.floor((q[:, 1] + (q[:, 1] >= 15)) / 2).astype(int))
    z = np.load(f)
    steps = sorted(int(k[1:]) for k in z.files if k[1:].isdigit())
    fixed = arena
    for s in steps:
        o, e = z[f'o{s}'][keep].astype(float), z[f'e{s}'][keep].astype(float)
        if not np.isfinite(o + e).all() if o.shape == e.shape else True:
            bad = ~np.isfinite(o + e).all(1); print('unvisited', cond, seed, s, bad.sum()); continue
        if arena:
            vo, ve = z['vo'].astype(float), z['ve'].astype(float)
            iu = np.triu_indices(len(X), 1)
            for H, (r, pa) in metric(xd2(o, e), X, n, xd2(vo, ve), iu).items():
                A.append(dict(cond=cond, seed=seed, step=s, H=H, rho=r, partial=pa, expect=EXPECT[cond]))
            if s in (0, 80000):
                B.append(dict(cond=cond, seed=seed, step=s, code='net', **displacement(o, e, g, X, blocks, True)))
        else:
            B.append(dict(cond=cond, seed=seed, step=s, code='net', **displacement(o, e, g, X, blocks, False)))
    if seed == 20:                  # known answers
        rng = np.random.default_rng(0)
        F = rng.normal(size=(2, 300)) / 4; ph = rng.uniform(0, 2 * np.pi, 300)
        def noisy(Z): return [Z + rng.normal(size=Z.shape) * .05 * Z.std() for _ in range(2)]
        base = np.cos(X @ F + ph)
        if arena:
            iu = np.triu_indices(len(X), 1); vo, ve = z['vo'].astype(float), z['ve'].astype(float)
            for H in [h for h in (1, 2, 3, 4, 6) if n % h == 0]:
                Z = np.mean([np.cos(rot(X, 2 * np.pi * k / H) @ F + ph) for k in range(H)], 0)
                for HH, (r, pa) in metric(xd2(*noisy(Z)), X, n, xd2(vo, ve), iu).items():
                    A.append(dict(cond=cond, seed=-H, step=-1, H=HH, rho=r, partial=pa, expect=H))
        B.append(dict(cond=cond, seed=-1, step=-1, code='position', **displacement(*noisy(base), g, X, blocks, fixed)))
        sh = (base + base[g]) / 2; lab = np.where(X[:, 0] + 1e-3 * X[:, 1] > 0, 1., -1.)[:, None] * rng.normal(size=300)
        B.append(dict(cond=cond, seed=-1, step=-1, code='label', **displacement(*noisy(sh + lab), g, X, blocks, fixed)))
pd.DataFrame(A).to_csv(out / 'symmetry_metric.csv', index=False)
pd.DataFrame(B).to_csv(out / 'symmetry_displacement.csv', index=False)
