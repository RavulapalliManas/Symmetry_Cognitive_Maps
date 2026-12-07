"""Ledger section 81, factorial. Run in robust_20261124/EM/ED: python symmetry_metric_factorial.py LANE NLANES OUT_DIR.
Peak about 1.5 GB (40,000 x 500 x 4 B states plus float64 copies)."""
import sys, glob, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from ed_lib import *
import torch
torch.set_num_threads(4)
lane, nl, out = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]); out.mkdir(exist_ok=True)
ok = {f'Y1_s{g}_{h}' for g in (1, 2, 4) for h in ('full', 'harmonic1', 'harmonic2', 'harmonic4')}
rows = []
for p in sorted(glob.glob(str(RES / 'gpu_mirror_*/runs/**/seed_*/config.json'), recursive=True)):
    if '/Y1' not in p: continue
    d = json.loads(Path(p).read_text())
    if d.get('world') in ok and (Path(p).parent / 'ckpt_80000.pt').exists():
        rows.append(('cohortA' if 'cohortA' in p else 'orig', d['world'], int(d['seed']), str(Path(p).parent)))
rows = sorted(set(rows))
if lane == 0: print(pd.DataFrame(rows).groupby([0, 1])[2].apply(list).to_string(), flush=True)


def z(a): return (a - a.mean()) / a.std()


def cd(o, e, iu):
    o, e = np.asarray(o, float), np.asarray(e, float)
    G = o @ e.T; G = (G + G.T) / 2; g = np.diag(G)
    return (g[:, None] + g[None] - 2 * G)[iu]


R = []
for coh, cond, seed, rd in rows[lane::nl]:
    row = ('Y1', cond, seed, rd, 'p7')
    w, cfg = world_cfg(row); NH[0] = 4; patch()
    I = C.Inputs(cfg, w, N_PATHS, T); st = I.st[:, :I.read]
    lab, K = w.latents['position'].label, w.latents['position'].K
    half = np.repeat(np.arange(N_PATHS) % 2 == 0, I.read); hd = w.pose[st.ravel(), 2]; l_ = lab[st.ravel()]
    B_ = [(lo, b) + I.encode(lo, b) for lo, b in I.batches()]
    code = lambda X: (cell_code(X[half], l_[half], hd[half], K)[0], cell_code(X[~half], l_[~half], hd[~half], K)[0])
    Vall = np.concatenate([x for _, _, x, _ in B_])                 # paths x time x view
    V = Vall[:, :I.read].reshape(-1, Vall.shape[-1])
    F = []
    for k in range(1, 6):
        s = np.minimum(np.arange(I.read) + k, Vall.shape[1] - 1)
        F.append(Vall[:, s].reshape(-1, Vall.shape[-1]))
    vc = code(V); fc = [code(x) for x in F]; fo, fe = [np.concatenate([c[i] for c in fc], 1) for i in (0, 1)]
    p = np.zeros((K, 2)); p[lab] = w.pose[:, :2]; X = p - p.mean(0); iu = np.triu_indices(K, 1); Q = [X]
    for _ in range(3): Q.append(np.c_[-Q[-1][:, 1], Q[-1][:, 0]])
    d = [np.linalg.norm(X[:, None] - q[None], axis=2) for q in Q]; D = [d[0], np.minimum(d[0], d[2]), np.min(d, 0)]
    r = np.linalg.norm(X, axis=1); wd = 8.5 - np.abs(X).max(1)
    v, fu = z(rankdata(cd(*vc, iu))), z(rankdata(cd(fo, fe, iu)))
    M = np.c_[[z(rankdata(q[iu].round(9))) for q in D] + [v, z(v ** 2)] + [z(rankdata(np.abs(a[:, None] - a[None])[iu].round(9))) for a in (r, wd)]].T
    M2 = np.c_[M, fu, z(fu ** 2)]
    for step in (0, 80000):
        core = load_core(row, cfg, step)
        H = np.concatenate([C.forward(core, x[:, :I.T], a, b)[:, :I.read].numpy() for lo, b, x, a in B_]).reshape(-1, 500)
        y = z(rankdata(cd(*code(H), iu)))
        for nm, m in (('base', M), ('future', M2)):
            b = np.linalg.lstsq(m, y, rcond=None)[0]
            R.append(dict(cohort=coh, cond=cond, seed=seed, step=step, fit=nm, D1=b[0], D2=b[1], D4=b[2], R2=1 - ((y - m @ b) ** 2).mean()))
    print(coh, cond, seed, round(C.rss_mb()), flush=True)
    pd.DataFrame(R).to_csv(out / f'factorial_{lane}.csv', index=False)
(out / f'DONE_fact_{lane}').touch()
