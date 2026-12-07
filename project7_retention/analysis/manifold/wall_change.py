"""Ledger section 86 W1 (anchors and measures of cross_influence.py). Run in robust_20261124/EM/ED: python wall_change.py OUTDIR W_CROSS_RUNS W_OWN_RUNS LANE NLANES
Peak: 600 paths x 200 x 500 x 4 B = 240 MB states, x3 working copies."""
import sys
import pandas as pd
import geometry_census as g
from geometry_census import *
g.NP = NP = 600
import ed_lib as L
OUT = Path(sys.argv[1]); OUT.mkdir(exist_ok=True)


def z(a): return (a - a.mean()) / a.std()


def setup(rd):
    cfg, w, I, K, xy, cell, hd = prep(rd)
    B_ = [(lo, b) + I.encode(lo, b) for lo, b in I.batches()]
    return dict(I=I, K=K, xy=np.round(xy, 6), cell=cell, hd=hd, B=B_, r=I.read, key={tuple(map(int, p)): i for i, p in enumerate(xy)},
                half=np.repeat(np.arange(NP) % 2 == 0, I.read), x=np.concatenate([b[2] for b in B_]))


def codes(W, H3):
    r = W['r']; H = H3[:, :r].numpy().reshape(-1, 500).astype(float); c = W['cell'][:, :r].ravel(); h = W['hd'][:, :r].ravel(); half = W['half']
    Pa = np.nanmean(tabs(H[half], c[half], h[half], W['K'], 4)[0], 1); Pb = np.nanmean(tabs(H[~half], c[~half], h[~half], W['K'], 4)[0], 1)
    mu, sd = H.mean(0), H.std(0) + 1e-4
    M = tabs((H[half] - mu) / sd, c[half], np.zeros(half.sum(), int), W['K'], 1)[0][:, 0]; idx = np.where(np.isfinite(M).all(1))[0]; M = M[idx]; m2 = (M ** 2).sum(1)[None]
    dc = lambda a: idx[(m2 - 2 * ((a - mu) / sd) @ M.T).argmin(1)]
    te = np.random.default_rng(0).choice(np.where(~half)[0], 4000, False)
    p = dc(H[te]); acc = float((p == c[te]).mean()); e = float(np.linalg.norm(W['xy'][p] - W['xy'][c[te]], axis=1).mean())
    return Pa, Pb, dc, acc, e


def viewcode(W):
    r = W['r']; x = W['x'][:, :r].reshape(-1, W['x'].shape[-1]); c = W['cell'][:, :r].ravel(); h = W['hd'][:, :r].ravel()
    return np.nanmean(tabs(x, c, h, W['K'], 4)[0], 1)


def run(core, W): return torch.cat([C.forward(core, x[:, :T], a, b) for lo, b, x, a in W['B']])


def spacing(Pa, Pb, W, vtest, vtrain):
    A = graph(W['cell'], W['xy'], W['K'])[0]; i, j = np.where(np.triu(A))
    ok = np.isfinite(Pa[i] + Pb[i] + Pa[j] + Pb[j] + (vtrain[i] + vtrain[j]).sum(1)[:, None] + (vtest[i] + vtest[j]).sum(1)[:, None]).all(1); i, j = i[ok], j[ok]
    d = ((Pa[i] - Pa[j]) * (Pb[i] - Pb[j])).sum(1); f = lambda v: ((v[i] - v[j]) ** 2).sum(1)
    X = [f(vtest), f(vtrain)]; b = ols(d, X); return float(b[0]), float(b[1]), float(np.corrcoef(rankdata(X[0]), rankdata(X[1]))[0, 1])


def move(v, Wa, Wb):     # values by cell of Wa arranged by cells of Wb
    return np.array([v[Wa['key'][tuple(map(int, p))]] if tuple(map(int, p)) in Wa['key'] else np.full(v.shape[1:], np.nan) for p in Wb['xy']])


R = []
# ---- A
names = ('g1_box_18', 'g1_barrier_18'); J = [j for j in jobs() if j[0] in names]; W = {w: setup([j for j in J if j[0] == w][0][2]) for w in names}
fr, vw = {}, {}
for n in names:
    q, d, v = W[n], {}, {}
    for p in range(NP):
        for t in range(T):
            k = (*q['xy'][q['cell'][p, t]].astype(int), int(q['hd'][p, t])); v[k] = q['x'][p, t]
            if q['I'].ac[p, t] == 2: d[k] = q['cell'][p, t] != q['cell'][p, t + 1]
    fr[n], vw[n] = d, v
a, b = fr[names[0]], fr[names[1]]
KIND = {k: ('barrier' if a[k] and not b[k] else 'outer' if not a[k] and not b[k] else 'free' if a[k] and b[k] else None) for k in set(a) & set(b)}
SAMEV = {k for k in set(vw[names[0]]) & set(vw[names[1]]) if np.array_equal(vw[names[0]][k], vw[names[1]][k])}
q = W[names[0]]; dv = np.array([(q['xy'][q['cell'][:, 1:]] - q['xy'][q['cell'][:, :-1]])[(q['hd'][:, :-1] == h) & (q['cell'][:, :-1] != q['cell'][:, 1:])].mean(0) for h in range(4)])
print({k: list(KIND.values()).count(k) for k in ('barrier', 'outer', 'free')}, len(SAMEV), dv.tolist(), flush=True)
VC = {n: viewcode(W[n]) for n in names}
for test in names:          # anchors
    q = W[test]; F, Aw = [], []
    for p in range(1, NP, 2):
        for t in range(20, q['r'] - 8):
            c0 = tuple(q['xy'][q['cell'][p, t]].astype(int)); h = int(q['hd'][p, t])
            if q['I'].ac[p, t] == 2:
                k = KIND.get((*c0, h))
                if k: F.append((p, t, h, h, 0, k))
            tg = (h + 2) % 4; pp = int(q['hd'][p, t + 1])
            if pp in ((h + 1) % 4, (h + 3) % 4) and q['cell'][p, t + 1] == q['cell'][p, t] and (*c0, h) in SAMEV:
                k = KIND.get((*c0, tg)); n_ = 0
                while t - n_ >= 0 and (*q['xy'][q['cell'][p, t - n_]].astype(int), int(q['hd'][p, t - n_])) in SAMEV: n_ += 1
                if k: Aw.append((p, t, tg, pp, n_, k))
    q['anch'] = dict(face=F, away=Aw)
    print(test, {m: pd.Series([x[-1] for x in v]).value_counts().to_dict() for m, v in q['anch'].items()}, flush=True)


def oh(s, h): o = np.zeros((len(h), 5), np.float32); o[:, 0] = s; o[np.arange(len(h)), 1 + h] = 1; return torch.from_numpy(o)


S = []
NETS = []
for arm, root in (('cross', sys.argv[2]), ('own', sys.argv[3])):
    for cf in sorted(glob.glob(root + '/*/seed_*/config.json')): NETS.append((arm, json.loads(Path(cf).read_text()), Path(cf).parent))
lane, nl = int(sys.argv[4]), int(sys.argv[5])
from project7_retention.training import train as T_
for arm, cfg, rd in NETS[lane::nl]:
    test, seed = cfg['world'], cfg['seed']; other = names[1 - names.index(test)]; parent = None; q = W[test]
    for step in sorted(int(p.stem[5:]) for p in rd.glob('ckpt_*.pt') if p.stem[5:].isdigit()):
        core = T_.build_net(147, 5, 5, 500, 0).core; core.load_state_dict(torch.load(rd / f'ckpt_{step}.pt', map_location='cpu', weights_only=False)['model'], strict=False); core.eval()
        H3 = run(core, q); Pa, Pb, dc, acc, err = codes(q, H3); m = (Pa + Pb) / 2; parent = m if parent is None else parent
        base = dict(arm=arm, world=test, seed=seed, step=step)
        s1, s2, cc = spacing(Pa, Pb, q, VC[test], move(VC[other], W[other], q))
        bd = np.array([c for c in {(k[0], k[1]) for k, v in KIND.items() if v == 'barrier'}]); dist = np.linalg.norm(q['xy'][:, None] - bd[None], axis=2).min(1); o = dict(base, acc=acc, err=err, sp_new=s1, sp_old=s2)
        for nm, lo, hi in (('near', 0, 2), ('far', 5, 99)):
            u = (dist >= lo) & (dist < hi) & np.isfinite(m).all(1) & np.isfinite(parent).all(1); x, y = m[u] - m[u].mean(0), parent[u] - parent[u].mean(0); ac = (x.std(0) > 1e-3) & (y.std(0) > 1e-3)
            o['corr_' + nm] = float(np.median((x * y).sum(0)[ac] / np.sqrt((x ** 2).sum(0) * (y ** 2).sum(0))[ac]))
        S.append(o)
        for md, An in q['anch'].items():
            p, t, tg, pp, n_, k = map(np.array, zip(*An)); h = H3[p, t]; seq = [oh(1, tg)] * 4 if md == 'face' else [oh(0, pp), oh(1, tg)] + [oh(1, tg)] * 4
            for ac in seq:
                with torch.no_grad(): h, _ = core.rnn.cell(torch.cat([torch.zeros(len(p), 147), ac], 1), torch.zeros(len(p), 500), (h, 0))
            end = dc(h.numpy()); ds = ((q['xy'][end] - q['xy'][q['cell'][p, t]]) * dv[tg]).sum(1)
            for kk in ('barrier', 'outer', 'free'):
                u = k == kk; R.append(dict(base, anchor=md, kind=kk, n=int(u.sum()), disp=float(ds[u].mean())))
    print(arm, test, seed, flush=True)
    pd.DataFrame(R).to_csv(OUT / f'wall_boundary_{lane}.csv', index=False); pd.DataFrame(S).to_csv(OUT / f'wall_codes_{lane}.csv', index=False)
