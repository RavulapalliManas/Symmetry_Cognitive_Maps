#!/usr/bin/env python3
"""Erased or overlaid: room identity inside the rooms (EXPERIMENT_LEDGER.md, section "Erased or overlaid"). Eight
translated-room networks of P1 (j3_comp translation seeds 20-27, ckpt_80000; ckpt_0 for the step-0 reference). No training
of networks. Reuses p1 (oracle anchors, nulls, decode_all, score_bins, h0 order) and causal_geometry (inputs, network).

Instruments
 1 pooled linear: p1.decode_all 'logit' on interior anchors, scored per lag range as p1_aggregate (natural rows, rho).
 2 twin-path difference: path B = the same actions on the twin states perm[st] (same h0); views from bridge.encode of
   perm[st]. B's inputs differ from A's only at non-silent side views; the lag since the last input difference equals
   oracle lag_d on every anchor (checked here per network). d = ||h_A - h_B||, median per range, divided by the median
   distance between the (cell, heading) mean states of 4-adjacent interior cells, same heading, same range (nb).
   Floors: A rerun with the same inputs and h0 (float), A with another h0 draw (A').
 3 sparse coding: top-k SAE, M_LAT latents, trained on the states of paths 0-399 (no anchor path), k fixed by stage
   ksel; (a) L1 logistic on codes per range, path-held-out, C by inner 3-fold; (b) best single latent, chosen by AUC
   on the training folds, AUC on the test fold.
 4 MLP (256 units, alpha by an inner split) per range; kNN-15 on (cell, heading)-centred states per range.
Known answers on the interior states (and the SAE training states): K1a s*sign(room)*v_key, v_key random unit; K1b the
same with v_key inside a random 4-dimensional subspace (used for the gate only if K1a's pooled linear exceeds 0.6); K2
labels shuffled within (key, lag bin); K3 s*sign(room)*u, one u. s = nb (pooled over ranges 4-50) / 3.

Stages: collect (states, per network and step) -> ksel (seed 20) -> score (per network and condition) -> aggregate.
No file is overwritten.

Peak memory. collect: anchors interior 33,264 x 500 x 4 B x 2 (A, B) = 133 MB; SAE states 500 x 195 x 500 x 4 B = 195 MB;
per chunk 4 forwards of 100 x 200 x 500 x 4 B = 160 MB; oracle (light) 10 MB; torch 350 MB. Bound 1.0 GB.
score: states as above 330 MB (B freed after d), step-0 interior states 67 MB, SAE states planted in place 195 MB and
their standardised training copy 156 MB; SAE 2 x 2048 x 500 x 4 B = 8 MB with Adam x3; minibatch
1024 x 2048 x 4 B x 4 = 34 MB; codes of one range <= 12,000 x 2048 x 4 B = 98 MB, x2 for scaling = 196 MB; MLP on
<= 12,000 x 500; torch 350 MB. Bound 1.5 GB; measured 1.99 GB before B and the step-0 extras were freed
(seed 20, K3), so the stated bound is 2.0 GB and the measured peak is reported per job.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project7_retention.analysis.symmetry_followup import common as C  # noqa: E402
from project7_retention.analysis.symmetry_followup import p1  # noqa: E402

import argparse  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

OUT = C.P / 'overlay'
RANGES = [(4, 10), (11, 15), (16, 20), (21, 30), (31, 50)]
SAE_TRAIN, SAE_VAL = range(0, 4), range(4, 5)     # chunks of 100 donor paths (paths 0-399, 400-499)
M_LAT, KS = 2048, (8, 16, 32)
EPOCHS, BS, LR = 15, 1024, 1e-3
CONDS = ('real', 'K1a', 'K1b', 'K2', 'K3')
SEEDS = tuple(range(20, 28))


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def range_of(lag):
    out = np.full(len(lag), -1)
    for i, (lo, hi) in enumerate(RANGES):
        out[(lag >= lo) & (lag <= hi)] = i
    return out


# ---------------------------------------------------------------- collect
def stage_collect(a):
    import torch
    from project7_retention.analysis import causal_geometry as cg
    from project7_retention.analysis import retention_l4 as r4
    from project7_retention.training import bridge
    torch.set_num_threads(4)
    f = OUT / 'states' / f's{a.seed}_{a.step}.npz'
    f.parent.mkdir(parents=True, exist_ok=True)
    if f.exists():
        raise FileExistsError(f)
    t0 = time.time()
    o = p1.load_oracle(light=True)
    n = len(o['t'])
    world, _ = r4.heldout_world('rooms_translation')
    perm, tab = cg.twin_perm(world)
    lay = bridge.layout(world)
    core, seed, kind, ck, init_sigma, ident = cg.load_network(str(C.tr_ckpt(a.seed, a.step)), world)
    assert seed == a.seed and int(ck['step']) == a.step
    H = core.rnn.cell.hidden_size
    gi = np.flatnonzero(o['group'] == 0)
    pos_i = np.full(n, -1); pos_i[gi] = np.arange(len(gi))
    hA, hB = np.zeros((len(gi), H), np.float32), np.zeros((len(gi), H), np.float32)
    dAB, dAp, dRe = np.full(n, np.nan, np.float32), np.full(n, np.nan, np.float32), np.full(n, np.nan, np.float32)
    lag_in = np.full(n, -2, np.int32)
    by = {}
    for i, p in enumerate(o['path']):
        by.setdefault(int(p) // 100, []).append(i)
    gen = torch.Generator().manual_seed(seed + 7)          # p1's h0 order
    gen2 = torch.Generator().manual_seed(seed + 1007)     # A': another h0 draw
    sae_x, sae_s = [], []
    n_re = 0

    def fwd(v, act, h0):
        with torch.no_grad():
            return core._forward_main_trajectory(torch.from_numpy(v[:, :cg.T1]), torch.from_numpy(act), state=h0).numpy()
    for c in range(p1.N_PATHS // 100):
        h0 = torch.rand(100, H, generator=gen) * init_sigma
        h0b = torch.rand(100, H, generator=gen2) * init_sigma
        sae = c in SAE_TRAIN or c in SAE_VAL
        if c not in by and not sae:
            continue
        st, _, views, act = cg.heldout_inputs(world, lay, c * 100, 100)
        HA = fwd(views, act, h0)
        if sae and a.step == 80000:
            sae_x.append(HA[:, :cg.T_READ].reshape(-1, H)); sae_s.append(st[:, :cg.T_READ].reshape(-1))
        if c not in by:
            continue
        _, ac = bridge.paths(world, 100, cg.T1, (bridge.HELDOUT_STREAM,), start=c * 100)
        eB = bridge.encode(world, lay, perm[st], ac, bridge.HELDOUT_STREAM, 0)
        if not np.array_equal(eB['act'], act):
            raise SystemExit('twin actions differ')
        vB = eB['u8'].astype(np.float32) * np.float32(1 / 255)
        HB, HA2 = fwd(vB, act, h0), fwd(views, act, h0b)
        diff = (np.abs(views - vB) > 0).any(2)
        ix = np.array(by[c]); pp, tt = o['path'][ix].astype(int) - c * 100, o['t'][ix].astype(int)
        dAB[ix] = np.linalg.norm(HA[pp, tt] - HB[pp, tt], axis=1)
        dAp[ix] = np.linalg.norm(HA[pp, tt] - HA2[pp, tt], axis=1)
        for j, (p_, t_) in zip(ix, zip(pp, tt)):
            d = np.flatnonzero(diff[p_, :t_ + 1])
            lag_in[j] = t_ - d[-1] if len(d) else -1
        if n_re < 10:
            HR = fwd(views, act, h0)
            dRe[ix] = np.linalg.norm(HA[pp, tt] - HR[pp, tt], axis=1); n_re += 1
        k_ = ix[o['group'][ix] == 0]
        if len(k_):
            p_, t_ = o['path'][k_].astype(int) - c * 100, o['t'][k_].astype(int)
            hA[pos_i[k_]], hB[pos_i[k_]] = HA[p_, t_], HB[p_, t_]
        del HA, HB, HA2
    arr = dict(gi=gi, hA=hA, hB=hB, dAB=dAB, dAp=dAp, dRe=dRe, lag_in=lag_in)
    if sae_x:
        X = np.concatenate(sae_x); S = np.concatenate(sae_s)
        arr |= dict(sae_x=X, sae_state=S, sae_path=np.repeat(np.arange(len(sae_x) * 100), cg.T_READ))
    with open(f, 'xb') as fh:
        np.savez(fh, **arr)
    doc = dict(seed=a.seed, step=a.step, ckpt_sha256=cg._sha(C.tr_ckpt(a.seed, a.step)), n_anchor=n, n_interior=len(gi),
               lag_in_equals_lag_d=float(np.mean(lag_in == o['lag_d'])), n_rerun=int(np.isfinite(dRe).sum()),
               max_rerun=float(np.nanmax(dRe)), seconds=time.time() - t0, peak_rss_mb=peak(), script=cg._sha(__file__))
    f.with_suffix('.json').write_text(json.dumps(doc, indent=1))
    print(json.dumps(doc), flush=True)


# ---------------------------------------------------------------- SAE
def train_sae(X, k, seed, m=M_LAT, epochs=EPOCHS):
    """Top-k SAE on rows of X (standardised by the training mean and the root mean squared norm). Unit-norm decoder rows."""
    import torch
    torch.manual_seed(seed)
    mu = X.mean(0)
    sc = float(np.sqrt(((X - mu) ** 2).sum(1).mean()))
    Xn = torch.from_numpy(((X - mu) / sc).astype(np.float32))
    H = X.shape[1]
    Wd = torch.randn(m, H); Wd /= Wd.norm(dim=1, keepdim=True)
    Wd = Wd.requires_grad_(); We = Wd.detach().T.clone().requires_grad_()
    be, bd = torch.zeros(m, requires_grad=True), torch.zeros(H, requires_grad=True)
    opt = torch.optim.Adam([We, Wd, be, bd], lr=LR)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for b in torch.randperm(len(Xn), generator=g).split(BS):
            x = Xn[b]
            v, i = torch.topk((x - bd) @ We + be, k, dim=1)
            z = torch.zeros(len(x), m).scatter(1, i, torch.relu(v))
            loss = ((z @ Wd + bd - x) ** 2).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                Wd /= Wd.norm(dim=1, keepdim=True)
    return dict(mu=mu, sc=sc, We=We.detach(), Wd=Wd.detach(), be=be.detach(), bd=bd.detach(), k=k)


def sae_codes(sae, X, chunk=4096):
    import torch
    out = np.zeros((len(X), sae['We'].shape[1]), np.float32)
    with torch.no_grad():
        for lo in range(0, len(X), chunk):
            x = torch.from_numpy(((X[lo:lo + chunk] - sae['mu']) / sae['sc']).astype(np.float32))
            v, i = torch.topk((x - sae['bd']) @ sae['We'] + sae['be'], sae['k'], dim=1)
            out[lo:lo + chunk] = torch.zeros(len(x), out.shape[1]).scatter(1, i, torch.relu(v)).numpy()
    return out


def sae_fvu(sae, X):
    Z = sae_codes(sae, X)
    Xh = Z @ sae['Wd'].numpy() + sae['bd'].numpy()
    Xn = (X - sae['mu']) / sae['sc']
    return float(((Xh - Xn) ** 2).sum() / ((Xn - Xn.mean(0)) ** 2).sum()), float(np.mean(Z.max(0) <= 0))


def stage_ksel(a):
    f = OUT / 'ksel.json'
    if f.exists():
        raise FileExistsError(f)
    z = np.load(OUT / 'states' / 's20_80000.npz')
    X, path = z['sae_x'], z['sae_path']
    tr, va = X[path < 400], X[path >= 400]
    res = {}
    for k in KS:
        t0 = time.time()
        s = train_sae(tr, k, 0)
        fv, dead = sae_fvu(s, va)
        res[k] = dict(fvu_val=fv, dead_val=dead, seconds=time.time() - t0)
        print(k, res[k], flush=True)
    best = res[KS[-1]]['fvu_val']
    chosen = next(k for k in KS if res[k]['fvu_val'] <= best + 0.02)
    f.write_text(json.dumps(dict(rule='smallest k with held-out FVU <= FVU(k=32) + 0.02', res=res, k=chosen,
                                 peak_rss_mb=peak()), indent=1))
    print('k', chosen, flush=True)


# ---------------------------------------------------------------- probes
def neighbour_dist(h, key, cell, rng_ix):
    """Median distance between (cell, heading) mean states of 4-adjacent interior cells, same heading, inside each range
    (keys with >= 5 rows). Returns per range and pooled (median over ranges 4-50 of all pairs)."""
    from project7_retention.analysis import side_retention as sr
    W = sr.WIDTH
    out, allp = [], []
    for r in range(len(RANGES)):
        m = rng_ix == r
        means = {}
        for kk in np.unique(key[m]):
            s = m & (key == kk)
            if s.sum() >= 5:
                means[int(kk)] = h[s].mean(0)
        d = []
        for kk, v in means.items():
            c, hd = divmod(kk, 4)
            i, j = divmod(c, W)
            for di, dj in ((0, 1), (1, 0)):
                k2 = ((i + di) * W + (j + dj)) * 4 + hd
                if k2 in means:
                    d.append(float(np.linalg.norm(v - means[k2])))
        out.append(float(np.median(d)) if d else np.nan)
        allp += d
    return out, float(np.median(allp))


def folds(tid, X):
    from sklearn.model_selection import GroupKFold
    return list(GroupKFold(n_splits=5).split(X, groups=tid))


def train_rows(tr, natural, room, cell, rng):
    t = tr[natural[tr]]
    return t[p1.s2().balanced(room[t], cell[t], rng)]


def probe_range(Xraw, Z, room, cell, key, tid, natural, seed, which):
    """Path-held-out predictions inside one range: 'l1' (codes Z), 'mlp' (states), 'knn_c' (centred states), and the
    single-latent AUC on the test folds (mean over folds)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, GroupShuffleSplit
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from scipy.stats import rankdata
    rng = np.random.default_rng(seed)
    pred = {w: np.full(len(room), -1, np.int8) for w in which}
    aucs, l1C, mlpA = [], [], []
    for tr_, te in folds(tid, Xraw):
        tr = train_rows(tr_, natural, room, cell, rng)
        if len(np.unique(room[tr])) < 2 or len(tr) < 60:
            continue
        if 'l1' in which:
            sc = StandardScaler(with_mean=False).fit(Z[tr])
            Zt, Ze = sc.transform(Z[tr]), sc.transform(Z[te])
            best = None
            for Cc in (0.01, 0.1, 1.0):
                acc = []
                for a_, b_ in GroupKFold(n_splits=3).split(Zt, groups=tid[tr]):
                    mdl = LogisticRegression(penalty='l1', solver='liblinear', C=Cc, max_iter=500).fit(Zt[a_], room[tr][a_])
                    acc.append(np.mean(mdl.predict(Zt[b_]) == room[tr][b_]))
                if best is None or np.mean(acc) > best[0]:
                    best = (np.mean(acc), Cc)
            l1C.append(best[1])
            pred['l1'][te] = LogisticRegression(penalty='l1', solver='liblinear', C=best[1], max_iter=500).fit(Zt, room[tr]).predict(Ze)
            # single latent: AUC on the training rows (rank formula), best |AUC - 0.5|, oriented; AUC on the test fold
            def auc_cols(M, y):
                R = rankdata(M, axis=0)
                n1 = y.sum(); n0 = len(y) - n1
                return (R[y == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)
            a_tr = auc_cols(Z[tr], room[tr])
            j = int(np.argmax(np.abs(a_tr - 0.5)))
            te_b = te[p1.s2().balanced(room[te], cell[te], rng)]
            if len(np.unique(room[te_b])) == 2:
                a_te = auc_cols(Z[te_b][:, [j]], room[te_b])[0]
                aucs.append(a_te if a_tr[j] >= 0.5 else 1 - a_te)
        if 'mlp' in which:
            sc = StandardScaler().fit(Xraw[tr])
            Xt, Xe = sc.transform(Xraw[tr]), sc.transform(Xraw[te])
            a_, b_ = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(Xt, groups=tid[tr]))
            best = None
            for al in (1e-3, 1e-1):
                mdl = MLPClassifier((256,), alpha=al, max_iter=150, random_state=seed).fit(Xt[a_], room[tr][a_])
                acc = np.mean(mdl.predict(Xt[b_]) == room[tr][b_])
                if best is None or acc > best[0]:
                    best = (acc, al)
            mlpA.append(best[1])
            pred['mlp'][te] = MLPClassifier((256,), alpha=best[1], max_iter=150, random_state=seed).fit(Xt, room[tr]).predict(Xe)
        if 'knn_c' in which:
            Xc = p1.center(Xraw, key, tr)
            sc = StandardScaler().fit(Xc[tr])
            pred['knn_c'][te] = KNeighborsClassifier(15, weights='distance').fit(sc.transform(Xc[tr]), room[tr]).predict(sc.transform(Xc[te]))
    return pred, (float(np.mean(aucs)) if aucs else np.nan), dict(l1_C=l1C, mlp_alpha=mlpA)


def plant(cond, seed, nkeys, H, s):
    """Per-key planted directions (nkeys, H) with norm s, or one direction; None for real and K2."""
    rng = np.random.default_rng([seed, 0x0E1, CONDS.index(cond)])
    if cond == 'K1a':
        V = rng.standard_normal((nkeys, H))
    elif cond == 'K1b':
        Q, _ = np.linalg.qr(rng.standard_normal((H, 4)))
        V = rng.standard_normal((nkeys, 4)) @ Q.T
    elif cond == 'K3':
        V = np.repeat(rng.standard_normal((1, H)), nkeys, 0)
    else:
        return None
    return (s * V / np.linalg.norm(V, axis=1, keepdims=True)).astype(np.float32)


def stage_score(a):
    import torch
    from project7_retention.analysis import causal_geometry as cg
    from project7_retention.analysis import retention_l4 as r4
    from project7_retention.analysis import side_retention as sr
    torch.set_num_threads(4)
    f = OUT / 'scores' / f's{a.seed}_{a.cond}.json'
    f.parent.mkdir(parents=True, exist_ok=True)
    if f.exists():
        raise FileExistsError(f)
    t0 = time.time()
    k = json.loads((OUT / 'ksel.json').read_text())['k']
    o = p1.load_oracle(light=True)
    null = dict(np.load(p1.OUT / 'nulls.npz'))
    z = dict(np.load(OUT / 'states' / f's{a.seed}_80000.npz'))
    z0f = np.load(OUT / 'states' / f's{a.seed}_0.npz')
    z0 = {q: z0f[q] for q in ('hA', 'dAB')}
    gi = z['gi']
    room = o['label'].astype(int)[gi]; cell = o['cell'][gi]; key = o['key'][gi]; tid = o['path'][gi].astype(int)
    lag = o['lag_d'][gi]; nat = o['natural'][gi].astype(bool); rix = range_of(lag)
    hA, hB = z['hA'], z['hB']
    H = hA.shape[1]
    nb, nb_pool = neighbour_dist(hA, key, cell, rix)
    s = nb_pool / 3
    nkeys = int(o['key'].max()) + 1
    V = plant(a.cond, a.seed, nkeys, H, s)
    sgn = (2.0 * room - 1)[:, None].astype(np.float32)
    if V is not None:
        hA = hA + sgn * V[key]
        hB = hB - sgn * V[key]                      # the twin is in the other room
    dAB = np.linalg.norm(hA - hB, axis=1) if V is not None else z['dAB'][gi]
    del hB; z.pop('hB')
    if a.cond == 'K2':                               # shuffle within (key, P1 lag bin)
        rng = np.random.default_rng([a.seed, 0xA2])
        b = p1.bin_of(lag); room = room.copy()
        for g in np.unique(key * 100 + b):
            m = np.flatnonzero(key * 100 + b == g)
            room[m] = room[rng.permutation(m)]
    # SAE states (planted on interior side states with the same directions)
    X, St, Pth = z.pop('sae_x'), z['sae_state'], z['sae_path']
    world, _ = r4.heldout_world('rooms_translation')
    _, tab = cg.twin_perm(world)
    if V is not None:
        on = (tab['ctype'][St] == 0)
        loc = tab['loc'][St]
        kk = (loc[:, 0] * sr.WIDTH + loc[:, 1]) * 4 + world.pose[St, 2].astype(int)
        X[on] += (2.0 * tab['label'][St[on]] - 1)[:, None].astype(np.float32) * V[kk[on]]
    sae = train_sae(X[Pth < 400], k, a.seed)
    fvu, dead = sae_fvu(sae, X[Pth >= 400])
    del X
    rows = []
    base = dict(seed=a.seed, cond=a.cond, s=s, nb_pool=nb_pool, sae_k=k, sae_fvu_val=fvu, sae_dead_val=dead)
    # instrument 1: pooled linear on the interior (p1.decode_all), scored per range as p1_aggregate
    lab_all = np.full(len(o['t']), -1); lab_all[gi] = room
    pl = p1.decode_all(hA, room, cell, key, tid, p1.bin_of(lag), nat, 0, ('logit',))['logit']
    pred_full = np.full(len(o['t']), -1, np.int8); pred_full[gi] = pl
    sub = np.zeros(len(o['t']), bool); sub[gi] = nat
    bound = o['bound']
    for ri, (lo, hi) in enumerate(RANGES):
        lb = np.where((o['lag_d'] >= lo) & (o['lag_d'] <= hi), 0, -1)
        sc = p1.score_bins({'logit': pred_full}, null, np.where(lab_all >= 0, lab_all, 0), o['cell'], bound, lb, sub, 11,
                           [(lo, hi)], o['lag_d'])[0]
        rows.append(base | dict(group='interior', lo=lo, hi=hi, instrument='linear_pooled', value=sc.get('rho_logit'),
                                acc=sc.get('R_logit'), F=sc.get('F'), B=sc.get('B'), n=sc['n_scored']))
    # instrument 2: twin difference, normalised
    nb0, _ = neighbour_dist(z0['hA'], key, cell, rix)
    for ri, (lo, hi) in enumerate(RANGES):
        m = (rix == ri) & nat
        r_ = base | dict(group='interior', lo=lo, hi=hi, n=int(m.sum()), nb=nb[ri], nb_step0=nb0[ri])
        if a.cond == 'K2':
            rows.append(r_ | dict(instrument='twin_d', value=float(np.nanmedian(z['dRe'][gi][m]) / nb[ri]), note='A vs A rerun'))
            rows.append(r_ | dict(instrument='twin_d_Aprime', value=float(np.median(z['dAp'][gi][m]) / nb[ri])))
        else:
            rows.append(r_ | dict(instrument='twin_d', value=float(np.median(dAB[m]) / nb[ri]), d_raw=float(np.median(dAB[m]))))
            if a.cond == 'real':
                rows.append(r_ | dict(instrument='twin_d_step0', value=float(np.median(z0['dAB'][gi][m]) / nb0[ri])))
                rows.append(r_ | dict(instrument='floor_rerun', value=float(np.nanmedian(z['dRe'][gi][m]) / nb[ri]),
                                      n=int(np.isfinite(z['dRe'][gi][m]).sum())))
                rows.append(r_ | dict(instrument='floor_Aprime', value=float(np.median(z['dAp'][gi][m]) / nb[ri])))
    if a.cond == 'real':                             # door and arm, descriptive (instrument 2 only)
        for g, gname in ((1, 'door'), (2, 'arm')):
            for ri, (lo, hi) in enumerate(RANGES):
                m = (o['group'] == g) & o['natural'].astype(bool) & (o['lag_d'] >= lo) & (o['lag_d'] <= hi)
                if m.sum():
                    rows.append(base | dict(group=gname, lo=lo, hi=hi, n=int(m.sum()), instrument='twin_d_over_interior_nb',
                                            value=float(np.median(z['dAB'][m]) / nb[ri]),
                                            step0=float(np.median(z0['dAB'][m]) / nb0[ri])))
    # instruments 3 and 4 per range
    for ri, (lo, hi) in enumerate(RANGES):
        m = np.flatnonzero(rix == ri)
        Zr = sae_codes(sae, hA[m])
        pred, auc, hyp = probe_range(hA[m], Zr, room[m], cell[m], key[m], tid[m], nat[m], a.seed, ('l1', 'mlp', 'knn_c'))
        del Zr
        for w in pred:
            full = np.full(len(o['t']), -1, np.int8); full[gi[m]] = pred[w]
            sc = p1.score_bins({w: full}, null, np.where(lab_all >= 0, lab_all, 0), o['cell'], bound,
                               np.where((o['lag_d'] >= lo) & (o['lag_d'] <= hi), 0, -1), sub, 11, [(lo, hi)], o['lag_d'])[0]
            rows.append(base | dict(group='interior', lo=lo, hi=hi, instrument={'l1': 'sae_l1', 'mlp': 'mlp', 'knn_c': 'knn_centred'}[w],
                                    value=sc.get(f'rho_{w}'), acc=sc.get(f'R_{w}'), F=sc.get('F'), B=sc.get('B'), n=sc['n_scored'],
                                    hyper=json.dumps(hyp.get('l1_C' if w == 'l1' else 'mlp_alpha', []))))
        rows.append(base | dict(group='interior', lo=lo, hi=hi, instrument='sae_single_auc', value=auc, n=len(m)))
        print(a.cond, lo, hi, [(r['instrument'], round(r['value'], 3) if r['value'] == r['value'] else None)
                               for r in rows if r['lo'] == lo and r['group'] == 'interior'], flush=True)
    f.write_text(json.dumps(dict(rows=rows, seconds=time.time() - t0, peak_rss_mb=peak(), script=cg._sha(__file__)), indent=1,
                            default=float))


# ---------------------------------------------------------------- aggregate
GATED = ('sae_l1', 'mlp', 'knn_centred')


def stage_aggregate(a):
    import csv
    out = C.REPO / 'project7_retention/reports/data/room_overlay.csv'
    if out.exists():
        raise FileExistsError(out)
    rows = []
    for cond in CONDS:
        for seed in SEEDS:
            f = OUT / 'scores' / f's{seed}_{cond}.json'
            if f.exists():
                rows += json.loads(f.read_text())['rows']
    late = [(21, 30), (31, 50)]
    get = lambda cond, ins, seed, lo, grp='interior': next((r['value'] for r in rows if r['cond'] == cond and r['instrument'] == ins  # noqa: E731
                                                            and r['seed'] == seed and r['lo'] == lo and r['group'] == grp), np.nan)
    # gates (median over networks, both late ranges)
    med = lambda cond, ins, lo: float(np.nanmedian([get(cond, ins, s, lo) for s in SEEDS]))  # noqa: E731
    k1 = 'K1a' if all(med('K1a', 'linear_pooled', lo) <= 0.6 for lo, _ in late) else 'K1b'
    gate = dict(K1_variant=k1, K1_linear_pooled=[med(k1, 'linear_pooled', lo) for lo, _ in late])
    passed = {}
    for ins in GATED + ('sae_single_auc',):
        chance = 0.5 if ins == 'sae_single_auc' else 0.0
        hit = 0.75 if ins != 'sae_single_auc' else 0.8
        k1v = [med(k1, ins, lo) for lo, _ in late]; k3v = [med('K3', ins, lo) for lo, _ in late]
        k2v = [med('K2', ins, lo) for lo, _ in late]
        ok = all(v >= hit for v in k1v + k3v) and all(abs(v - chance) <= (0.05 if chance else 0.1) for v in k2v)
        passed[ins] = ok
        gate[ins] = dict(K1=k1v, K3=k3v, K2=k2v, passed=ok)
    k1d = [med(k1, 'twin_d', lo) for lo, _ in late]; k2d = [med('K2', 'twin_d', lo) for lo, _ in late]
    realfloor = [med('real', 'floor_rerun', lo) for lo, _ in late]
    gate['twin_d'] = dict(K1=k1d, K2_rerun=k2d, K3=[med('K3', 'twin_d', lo) for lo, _ in late])
    # registered decision
    per = []
    for s in SEEDS:
        d4 = get('real', 'twin_d', s, 4)
        dl = [get('real', 'twin_d', s, lo) for lo, _ in late]
        d0 = [get('real', 'twin_d_step0', s, lo) for lo, _ in late]
        fl = [get('real', 'floor_rerun', s, lo) for lo, _ in late]
        sp = [get('real', 'sae_l1', s, lo) for lo, _ in late]
        per.append(dict(seed=s, d_over=all(v > 0.2 * d4 and v > 3 * v0 for v, v0 in zip(dl, d0)),
                        d_gone=all(v < 0.05 * d4 or v <= 3 * f_ for v, f_ in zip(dl, fl)),
                        sae_hi=passed['sae_l1'] and all(v >= 0.65 for v in sp),
                        nonlin_lo=all(get('real', ins, s, lo) <= 0.55 for ins in GATED if passed[ins] for lo, _ in late)))
    n_over = sum(p['d_over'] for p in per); n_gone = sum(p['d_gone'] for p in per)
    n_sae = sum(p['sae_hi'] for p in per); n_lo = sum(p['nonlin_lo'] for p in per)
    any_gated = any(passed[i] for i in GATED)
    if n_over >= 6 and n_sae >= 6:
        verdict = 'OVERLAID'
    elif n_gone >= 6 and any_gated and n_lo >= 6:
        verdict = 'ERASED'
    else:
        verdict = 'UNDECIDED'
    summ = dict(verdict=verdict, n_d_over=n_over, n_d_gone=n_gone, n_sae_hi=n_sae, n_nonlin_lo=n_lo, gated_passed=passed,
                gate=gate, per_network=per, real_floor_late=realfloor, n_rows=len(rows))
    for r in rows:
        r['gate_passed'] = passed.get(r['instrument'], '')
    keys = list(dict.fromkeys(k_ for r in rows for k_ in r))
    with open(out, 'x', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    (OUT / 'summary.json').write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps(summ, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='stage', required=True)
    p = sp.add_parser('collect'); p.add_argument('--seed', type=int, required=True); p.add_argument('--step', type=int, required=True)
    sp.add_parser('ksel')
    p = sp.add_parser('score'); p.add_argument('--seed', type=int, required=True); p.add_argument('--cond', choices=CONDS, required=True)
    sp.add_parser('aggregate')
    a = ap.parse_args()
    dict(collect=stage_collect, ksel=stage_ksel, score=stage_score, aggregate=stage_aggregate)[a.stage](a)


if __name__ == '__main__':
    main()
