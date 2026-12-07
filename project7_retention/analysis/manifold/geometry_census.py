"""Ledger section 82. Run in robust_20261124/EM/ED: python geometry_census.py LANE NLANES OUT | --planted.
Peak: 60,000 x 500 x 8 B = 240 MB states, x3 working copies, under 2 GB."""
import sys, glob, json, warnings
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from scipy.sparse.csgraph import shortest_path
from ed_lib import C, RES
import torch
torch.set_num_threads(4); warnings.simplefilter('ignore')
NP, T, SUB = 300, 200, (5, 10, 25, 50, 100, 250, 500)
DXY = None


def jobs():
    r = []
    for p in sorted(glob.glob(str(RES / 'gpu_mirror_*/runs/G*/*/seed_*/config.json'))):
        rd = Path(p).parent; c = json.loads(Path(p).read_text()); w = c['world']
        if any(s in w for s in ('timescaled', 'x4', 'lee', 'g3_rectangle')) or not (rd / 'ckpt_80000.pt').exists(): continue
        r.append((w, int(c['seed']), str(rd)))
    r = sorted(r); seen = {}
    for x in r: seen.setdefault(x[:2], x)
    return [seen[k] for k in sorted(seen)]


def graph(cell, xy, K):
    A = np.zeros((K, K), bool)
    a, b = cell[:, :-1].ravel(), cell[:, 1:].ravel(); m = a != b
    A[a[m], b[m]] = True; A |= A.T
    D = shortest_path(A.astype(float), unweighted=True)
    deg = A.sum(1)
    wall = np.where(deg < 4)[0]
    Dw = D[:, wall].min(1) if len(wall) else np.zeros(K)
    opp = np.zeros(K, bool)
    for i in np.where(deg == 2)[0]:
        u = np.where(A[i])[0]; opp[i] = np.abs(xy[u[0]] + xy[u[1]] - 2 * xy[i]).sum() < 1e-6
    feat = dict(corner=(deg == 2) & ~opp, corridor=(deg == 2) & opp, deadend=deg == 1, wallside=deg == 3)
    nd = np.array([deg[A[i]].min() if deg[i] else 9 for i in range(K)])
    feat['junction'] = (deg >= 3) & (nd <= 2)
    return A, D, deg, Dw, feat


def tabs(H, c, h, K, nh):
    k = c * nh + h; n = np.bincount(k, minlength=K * nh).astype(float)
    import scipy.sparse as sp
    S = sp.csr_matrix((np.ones(len(k)), (k, np.arange(len(k)))), shape=(K * nh, len(k))) @ H
    return np.where(n[:, None] > 0, S / np.maximum(n, 1)[:, None], np.nan).reshape(K, nh, -1), n.reshape(K, nh)


def info(H, c, h, half, K, nh):
    Ta, na = tabs(H[half], c[half], h[half], K, nh); Tb, nb = tabs(H[~half], c[~half], h[~half], K, nh)
    ok = (na.min(1) > 0) & (nb.min(1) > 0)
    A, B = Ta[ok], Tb[ok]
    def parts(X):
        g = X.mean((0, 1), keepdims=True); p = X.mean(1, keepdims=True) - g; d = X.mean(0, keepdims=True) - g
        return p, d, X - g - p - d
    (pa, da, ia), (pb, db, ib) = parts(A), parts(B)
    v = [(x * y).mean((0, 1)) for x, y in ((pa, pb), (da, db), (ia, ib))]
    tot = H.var(0)
    act = tot > 1e-8
    s = np.array([x[act].sum() for x in v]) / tot[act].sum()
    u = np.clip(v[0], 0, None)[act]; u = np.sort(u); n = len(u)
    gini = float((2 * np.arange(1, n + 1) - n - 1).dot(u) / (n * u.sum())) if u.sum() > 0 else np.nan
    pl = np.clip(v[0], 0, None) / np.maximum(tot, 1e-8)
    mixed = float(((v[0] > .05 * tot) & (v[1] > .05 * tot))[act].mean())
    Pa, Pb = np.nanmean(Ta, 1), np.nanmean(Tb, 1)
    lo = float(np.sort(u)[::-1][:max(1, n // 10)].sum() / max(u.sum(), 1e-12))
    return dict(v_place=s[0], v_head=s[1], v_inter=s[2], v_rest=1 - s.sum(), gini_place=gini, top10=lo, active=float(act.mean()), mixed=mixed, cells_ok=float(ok.mean())), Pa, Pb, pl, v[0]


def decode(H, c, half, D, pl, K, rng):
    tr, te = np.where(half)[0], np.where(~half)[0]; te = rng.choice(te, min(3000, len(te)), False)
    mu, sd = H[tr].mean(0), H[tr].std(0) + 1e-4
    Z = (H - mu) / sd
    M = tabs(Z[tr], c[tr], np.zeros(len(tr), int), K, 1)[0][:, 0]; ok = np.isfinite(M).all(1); idx = np.where(ok)[0]; M = M[ok]
    def err(u):
        a, b = Z[te][:, u], M[:, u]
        d = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T
        e = D[c[te], idx[d.argmin(1)]]; return float(np.median(e)), float(e.mean()), float((e == 0).mean())
    out = {}; order = np.argsort(-pl)
    for n in SUB:
        r = [err(rng.choice(H.shape[1], n, False)) for _ in range(3 if n < 500 else 1)]
        out[f'rand{n}'] = float(np.mean([x[1] for x in r])); out[f'top{n}'] = err(order[:n])[1]
    out['full_median'], out['full_mean'], out['full_acc'] = err(np.arange(H.shape[1])); out['no_top10'] = err(order[H.shape[1] // 10:])[1]
    out['rand_drop10'] = err(rng.permutation(H.shape[1])[H.shape[1] // 10:])[1]
    return out, (mu, sd, M, idx)


def ols(y, X):
    z = lambda a: (rankdata(a) - rankdata(a).mean()) / (rankdata(a).std() + 1e-9)
    b = np.linalg.lstsq(np.c_[[z(x) for x in X]].T, z(y), rcond=None)[0]; return b


def modes(A):
    L = np.diag(A.sum(1).astype(float)) - A; w, V = np.linalg.eigh(L); return w, V


def spec(Pa, Pb, V, ok):
    a, b = Pa - np.nanmean(Pa, 0), Pb - np.nanmean(Pb, 0); a, b = np.where(ok[:, None], a, 0), np.where(ok[:, None], b, 0)
    p = ((V.T @ a) * (V.T @ b)).sum(1)[1:]; t = p.sum(); n = len(p)
    return {f'low{q}': float(p[:max(1, n * q // 100)].sum() / t) for q in (5, 20)}


def typed(P, feat, V, rng):
    """units whose map correlates with a geometric indicator above graph-spectrum-preserving surrogates"""
    X = P - P.mean(0); sd = X.std(0); good = sd > 1e-6; X = X[:, good]; n = np.sqrt((X ** 2).sum(0)); out = {}
    for k, f in feat.items():
        if not 4 <= f.sum() <= len(f) / 2: continue
        t = f - f.mean(); t = t / np.linalg.norm(t)
        obs = t @ X / n; cf = V.T @ X; tv = V.T @ t
        s = rng.choice([-1., 1.], (200, len(t))); nul = (s * tv) @ cf / n     # same spectrum, random signs
        out['ft_' + k] = float((obs > np.quantile(nul, .99, axis=0)).mean()); out['ftneg_' + k] = float((obs < np.quantile(nul, .01, axis=0)).mean())
    return out


def local(Pa, Pb, A, deg, Dw, vm, occ, peak, K):
    i, j = np.where(np.triu(A)); fin = np.isfinite(Pa[i] + Pb[i] + Pa[j] + Pb[j]).all(1); i, j = i[fin], j[fin]
    d = ((Pa[i] - Pa[j]) * (Pb[i] - Pb[j])).sum(1); dv = ((vm[i] - vm[j]) ** 2).sum(1)
    b = ols(d, [np.minimum(Dw[i], Dw[j]), deg[i] + deg[j], dv, occ[i] + occ[j]])
    o = {f'mag_{k}': float(x) for k, x in zip(('wall', 'open', 'view', 'occ'), b)}
    wallside = (np.minimum(Dw[i], Dw[j]) <= 0); o['mag_wall_ratio'] = float(d[wallside].mean() / d[~wallside].mean()) if (~wallside).sum() > 10 else np.nan
    vc = np.array([((vm[k] - vm[A[k]]) ** 2).sum(1).mean() if A[k].any() else np.nan for k in range(K)]); g = np.isfinite(vc)
    dens = np.bincount(peak, minlength=K).astype(float)
    for nm, y in (('dens', dens), ('rate', np.nanmean((Pa + Pb) / 2, 1))):
        m = g & np.isfinite(y); b = ols(y[m], [Dw[m], deg[m], vc[m], occ[m]]); o |= {f'{nm}_{k}': float(x) for k, x in zip(('wall', 'open', 'view', 'occ'), b)}
    return o


def offline(core, B_, st, ac, cell, xy, hd, D, A, dec, read, rng):
    mu, sd, M, idx = dec; out = {}
    Mz = torch.from_numpy(M).float(); m2 = (Mz ** 2).sum(1)
    def dc(H):
        z = (torch.from_numpy(H).float() - torch.from_numpy(mu).float()) / torch.from_numpy(sd).float()
        s = z.shape[:-1]; z = z.reshape(-1, z.shape[-1]); return idx[(m2[None] - 2 * z @ Mz.T).argmin(1).numpy()].reshape(s)
    x, a = B_[0][2], B_[0][3]; Hw = C.forward(core, x[:, :T], a, 0)
    x1, a1 = B_[1][2], B_[1][3]; Hw1 = C.forward(core, x1[:, :T], a1, 1)
    HH = torch.cat([Hw, Hw1]); AA = torch.from_numpy(np.concatenate([a, a1])); n = len(HH); S = cell[:n]; ACT = ac[:n]
    step = {}
    res = []
    for t0 in (30, 75, 120):
        h = HH[:, t0]; hs = [h.numpy()]
        for k in range(1, 41):
            with torch.no_grad():
                h, _ = core.rnn.cell(torch.cat([torch.zeros(n, x.shape[-1]), AA[:, t0 + k]], 1), torch.zeros(n, h.shape[1]), (h, 0))
            hs.append(h.numpy())
        res.append((t0, dc(np.stack(hs, 1))))
    dirv = {}
    for k in (0, 1, 5, 10, 20, 40):
        e = np.concatenate([D[r[:, k], S[:, t0 + k]] for t0, r in res]); s0 = np.concatenate([D[S[:, t0], S[:, t0 + k]] for t0, r in res])
        out[f'off_err{k}'] = float(e.mean()); out[f'off_static{k}'] = float(s0.mean())
    # heading unit vector from observed free forward moves
    for h_ in range(4):
        m = (hd[:, :-1] == h_) & (cell[:, :-1] != cell[:, 1:]); dirv[h_] = (xy[cell[:, 1:]][m] - xy[cell[:, :-1]][m]).mean(0)
    dv = np.array([dirv[i] for i in range(4)])
    for lo, hi in ((1, 5), (6, 15), (16, 40)):
        fr, bl, dr = [], [], []
        for t0, r in res:
            for k in range(lo, hi):
                t = t0 + k; f = ACT[:, t] == 2; mv = S[:, t] != S[:, t + 1]
                # positions are read before and after the command of step t took effect: r[:,k] at state t, r[:,k+1] at state t+1
                p = ((xy[r[:, k + 1]] - xy[r[:, k]]) * dv[hd[:n, t]]).sum(1)
                fr.append(p[f & mv]); bl.append(p[f & ~mv])
        fr, bl = np.concatenate(fr), np.concatenate(bl)
        out[f'wall_free{lo}'] = float(fr.mean()); out[f'wall_blocked{lo}'] = float(bl.mean()) if len(bl) else np.nan; out[f'n_blocked{lo}'] = len(bl)
    # dead reckoning without walls at 20 steps, euclidean
    t0 = 75; pos = xy[S[:, t0]].copy()
    for k in range(20): pos += (ACT[:, t0 + k] == 2)[:, None] * dv[hd[:n, t0 + k]]
    out['dead_err20'] = float(np.linalg.norm(pos - xy[S[:, t0 + 20]], axis=1).mean()); out['off_eucl20'] = float(np.linalg.norm(xy[res[1][1][:, 20]] - xy[S[:, t0 + 20]], axis=1).mean())
    g = torch.Generator().manual_seed(82)
    for sg in (0.03, 0.3):
        h = HH[:, 100]; seq = []
        for _ in range(150):
            with torch.no_grad(): h, _ = core.rnn.cell(torch.zeros(n, x.shape[-1] + a.shape[-1]), sg * torch.randn(n, h.shape[1], generator=g), (h, 0))
            seq.append(dc(h.numpy()))
        q = np.stack(seq, 1)[:, 10:]; d = D[q[:, :-1], q[:, 1:]].ravel(); nm = f'sp{sg}'
        mv = d > 0; out[nm + '_stay'] = float((~mv).mean()); out[nm + '_adj'] = float((d[mv] <= 1).mean()) if mv.sum() > 20 else np.nan
        out[nm + '_adj2'] = float((d[mv] <= 2).mean()) if mv.sum() > 20 else np.nan
        a_, b_ = q[:, :-1].ravel()[mv], q[:, 1:].ravel()[mv]
        nl = D[a_, rng.permutation(b_)] if mv.sum() > 20 else np.array([np.nan]); out[nm + '_adj_null'] = float((nl[nl > 0] <= 1).mean()); out[nm + '_adj2_null'] = float((nl[nl > 0] <= 2).mean())
        out[nm + '_cover'] = float(len(np.unique(q)) / len(xy)); out[nm + '_cover1'] = float(np.mean([len(np.unique(s)) for s in q]))
    return out


def prep(rd):
    c = json.loads((Path(rd) / 'config.json').read_text()); w = C.world_of(c); I = C.Inputs(c, w, NP, T)
    lab, K = w.latents['position'].label, w.latents['position'].K; xy = np.zeros((K, 2)); xy[lab] = w.pose[:, :2]
    st, rdn = I.st, I.read; cell, hd = lab[st], w.pose[st, 2]
    return c, w, I, K, xy, cell, hd


def analyse(H, c, h, half, K, graphs, xy, vm, occ, rng):
    A, D, deg, Dw, feat = graphs
    o, Pa, Pb, pl, vp = info(H, c, h, half, K, 4)
    d, dec = decode(H, c, half, D, pl, K, rng); o |= d
    ok = np.isfinite(Pa).all(1) & np.isfinite(Pb).all(1)
    w, V = modes(A); o |= spec(Pa, Pb, V, ok)
    P = np.where(ok[:, None], (Pa + Pb) / 2, np.nanmean((Pa + Pb) / 2, 0)); act = vp > 1e-8
    o |= typed(P[:, act], feat, V, rng); o |= local(Pa, Pb, A, deg, Dw, vm, occ, np.nanargmax(P[:, act], 0), K)
    return o, dec, V


def main(lane, nl, out):
    out.mkdir(exist_ok=True)
    J = jobs()
    if lane == 0: print(len(J), len({j[0] for j in J}), flush=True)
    for wn, seed, rd in J[lane::nl]:
        f = out / f'{wn}__s{seed}.json'
        if f.exists(): continue
        cfg, w, I, K, xy, cell, hd = prep(rd); r = I.read
        G = graph(cell, xy, K); c, h = cell[:, :r].ravel(), hd[:, :r].ravel(); half = np.repeat(np.arange(NP) % 2 == 0, r)
        B_ = [(lo, b) + I.encode(lo, b) for lo, b in I.batches()]
        Vv = np.concatenate([x[:, :r].reshape(-1, x.shape[-1]) for _, _, x, _ in B_]); va, _ = tabs(Vv[half], c[half], h[half], K, 4); vb, _ = tabs(Vv[~half], c[~half], h[~half], K, 4)
        va, vb = np.nanmean(va, 1), np.nanmean(vb, 1); vm = np.nan_to_num((va + vb) / 2); occ = np.bincount(c, minlength=K) / len(c)
        rows = []
        for step in (0, 80000):
            rng = np.random.default_rng(seed * 10 + (step > 0))
            core = C.load(rd, str(step))[0]
            H = np.concatenate([C.forward(core, x[:, :T], a, b)[:, :r].numpy() for lo, b, x, a in B_]).reshape(-1, 500).astype(float)
            o, dec, V = analyse(H, c, h, half, K, G, xy, vm, occ, rng)
            if not rows: vs = spec(va, vb, V, np.isfinite(va).all(1) & np.isfinite(vb).all(1))
            o |= {'view_' + k: x for k, x in vs.items()} | offline(core, B_, I.st, I.ac, cell, xy, hd, G[1], G[0], dec, r, rng)
            rows.append(dict(world=wn, seed=seed, step=step, K=K, diam=float(np.nanmax(G[1][np.isfinite(G[1])])), deg=float(G[2].mean()), deadends=int(G[4]['deadend'].sum()), **o)); del H
        f.write_text(json.dumps(rows)); print(wn, seed, K, round(rows[1]['full_acc'], 3), round(C.rss_mb()), flush=True)
    (out / f'DONE_{lane}').touch()


def planted(out):
    for wn in ('g1_box_18', 'g5_tree_s0'):
        rd = [j for j in jobs() if j[0] == wn][0][2]; cfg, w, I, K, xy, cell, hd = prep(rd); r = I.read; G = graph(cell, xy, K)
        c, h = cell[:, :r].ravel(), hd[:, :r].ravel(); half = np.repeat(np.arange(NP) % 2 == 0, r); rng = np.random.default_rng(1)
        ctr = rng.choice(K, 500); sig = 2. if K > 200 else 1.5
        M = np.exp(-G[1][:, ctr] ** 2 / (2 * sig ** 2)); cor = np.where(G[4]['corner'])[0]
        nf = 100; M2 = M.copy(); M2[:, :nf] = np.exp(-G[1][:, cor].min(1)[:, None] ** 2 / 2)
        for nm, m in (('bumps', M), ('corners100of500', M2), ('heading_only', None)):
            X = (m[c] if m is not None else np.eye(4)[h] @ rng.normal(size=(4, 500))) + .05 * rng.normal(size=(len(c), 500))
            o, _, _ = analyse(X, c, h, half, K, G, xy, rng.normal(size=(K, 5)), np.bincount(c, minlength=K) / len(c), rng)
            print(wn, nm, {k: round(v, 3) for k, v in o.items() if k in ('v_place', 'v_head', 'v_inter', 'v_rest', 'gini_place', 'full_median', 'full_acc', 'rand25', 'low5', 'low20', 'mag_wall', 'dens_wall') or k.startswith('ft_')}, flush=True)


if __name__ == '__main__':
    planted(None) if sys.argv[1] == '--planted' else main(int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]))
