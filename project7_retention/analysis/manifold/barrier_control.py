"""Ledger section 82 barrier control. Run in robust_20261124/EM/ED: python barrier_control.py OUT.csv"""
import sys
import pandas as pd
from geometry_census import *
DV = None
W = {}
for w in ('g1_box_18', 'g1_barrier_18'):
    rd = [j for j in jobs() if j[0] == w][0][2]; W[w] = prep(rd)
def key(wn): _, w, I, K, xy, cell, hd = W[wn]; return xy, cell, hd, I
free = {}
for wn in W:                        # pose -> True if a forward command moved the agent
    xy, cell, hd, I = key(wn); d = {}
    for p in range(NP):
        for t in range(T):
            if I.ac[p, t] == 2: d[(*xy[cell[p, t]].astype(int), hd[p, t])] = cell[p, t] != cell[p, t + 1]
    free[wn] = d
A, B = free['g1_box_18'], free['g1_barrier_18']
def wallfar(pose, d):             # forward stays free in the box for 3 steps
    return True
KIND = {k: ('barrier' if A[k] and not B[k] else 'outer' if not A[k] and not B[k] else 'free' if A[k] and B[k] else None) for k in set(A) & set(B)}
xy, cell, hd, I = key('g1_box_18'); dv = []
for h in range(4):
    m = (hd[:, :-1] == h) & (cell[:, :-1] != cell[:, 1:]); dv.append((xy[cell[:, 1:]][m] - xy[cell[:, :-1]][m]).mean(0))
dv = np.array(dv); print({k: list(KIND.values()).count(k) for k in ('barrier', 'outer', 'free')}, dv.tolist())
R = []
for wn, seed, rd in jobs():
    if wn not in W: continue
    cfg, w, I, K, xy, cell, hd = prep(rd); r = I.read; c = cell[:, :r].ravel(); half = np.repeat(np.arange(NP) % 2 == 0, r)
    B_ = [(lo, b) + I.encode(lo, b) for lo, b in I.batches()]
    for step in (0, 80000):
        core = C.load(rd, str(step))[0]
        H3 = torch.cat([C.forward(core, x[:, :T], a, b) for lo, b, x, a in B_]); H = H3[:, :r].numpy().reshape(-1, 500).astype(float)
        mu, sd = H.mean(0), H.std(0) + 1e-4; tr = half; M = tabs((H[tr] - mu) / sd, c[tr], np.zeros(tr.sum(), int), K, 1)[0][:, 0]; idx = np.where(np.isfinite(M).all(1))[0]; M = M[idx]
        def dc(h): z = (h.numpy() - mu) / sd; return idx[((M ** 2).sum(1)[None] - 2 * z @ M.T).argmin(1)]
        P, Tt, kd = [], [], []
        for p in range(1, NP, 2):
            for t in range(20, r - 1):
                if cell[p, t] == cell[p, t + 1] and hd[p, t] == hd[p, t + 1]:
                    k = KIND.get((*xy[cell[p, t]].astype(int), hd[p, t]))
                    if k: P.append(p); Tt.append(t); kd.append(k)
        P, Tt, kd = map(np.array, (P, Tt, kd)); h = H3[P, Tt]; q = hd[P, Tt]
        act = np.zeros((len(P), 5), np.float32); act[:, 0] = 1; act[np.arange(len(P)), 1 + q] = 1
        assert np.allclose(np.concatenate([a for *_, a in B_])[P, Tt][:, 1:], act[:, 1:])
        s = [dc(h)]
        for _ in range(4):
            with torch.no_grad(): h, _ = core.rnn.cell(torch.cat([torch.zeros(len(P), 147), torch.from_numpy(act)], 1), torch.zeros(len(P), 500), (h, 0))
            s.append(dc(h))
        dsp = ((xy[s[4]] - xy[cell[P, Tt]]) * dv[q]).sum(1)
        for k in ('barrier', 'outer', 'free'):
            m = kd == k; R.append(dict(world=wn, seed=seed, step=step, kind=k, n=int(m.sum()), disp=float(dsp[m].mean()), moved=float((dsp[m] >= 1).mean()), start_err=float(np.linalg.norm(xy[s[0][m]] - xy[cell[P, Tt]][m], axis=1).mean())))
df = pd.DataFrame(R); df.to_csv(sys.argv[1], index=False)
print(df.groupby(['kind', 'world', 'step']).agg(['median', 'min', 'max'])[['n', 'disp', 'moved', 'start_err']].round(2).to_string())
