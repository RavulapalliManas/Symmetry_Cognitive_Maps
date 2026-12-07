#!/usr/bin/env python3
"""P1: decoder and twin-swap causal curve on the same held-out states of the eight Fig. 5 networks (ledger section 41).
Choices: frozen.json. Reused: causal_geometry (held-out inputs, oracle predictions, rollout, subspaces), side_retention
(tables), stage2_retention (decoder, floor, balancing). No training.

Stages: oracle -> nulls -> planted -> network (one checkpoint) -> aggregate (p1_aggregate.py). No file is overwritten.

Peak memory. oracle (chunk 40): as causal_geometry.stage_oracle, 0.85 GB; kept dq and mid-forecast of at most 45,000 value
anchors x 735 x 4 B x 2 = 265 MB. network: anchors (<= 90,000) x 500 x 4 B = 180 MB, oracle arrays 265 MB, decoder folds two
float64 copies of <= 30,000 x 500 x 8 B = 240 MB, torch 350 MB. Bound 1.5 GB. nulls: 30,000 x 5 x 168 x 4 B + fold copies,
0.8 GB.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project7_retention.analysis.symmetry_followup import common as C  # noqa: E402

import argparse  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

OUT = C.P / 'p1'
GROUPS = ('interior', 'door', 'arm')
NAT = np.array([3000, 1500, 1500])
VQ = 1500
VMIN = 1e-12
N_PATHS, N_DONOR = 20000, 2000
DONOR_CAP, FRESH_MAX = 4, 10
DECODERS = ('logit', 'logit_c', 'bin_logit', 'bin_logit_c', 'knn', 'bin_knn')


def s2():
    from project5_symmetry.analysis import stage2_retention
    return stage2_retention


def bin_of(lag):
    lows = np.array([lo for lo, _ in s2().BINS])
    return np.searchsorted(lows, np.asarray(lag), side='right') - 1


# ---------------------------------------------------------------- decoders
def center(X, key, tr):
    """X minus the mean of the training rows of the same key (twin-shared (cell, heading)); unseen keys: global mean."""
    nk = key.max() + 1
    s = np.zeros((nk, X.shape[1])); n = np.zeros(nk)
    np.add.at(s, key[tr], X[tr]); np.add.at(n, key[tr], 1)
    m = np.where(n[:, None] > 0, s / np.maximum(n, 1)[:, None], X[tr].mean(0))
    return (X - m[key]).astype(np.float32)


def decode_all(X, room, cells, key, tid, lagbin, natural, seed=0, which=DECODERS, k=15):
    """Path-held-out predictions of every row by every decoder; training rows are the natural rows of the training folds,
    balanced between rooms per cell (stage2_retention.balanced). Per-bin decoders train and test inside a lag bin."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)
    pred = {w: np.full(len(room), -1, np.int8) for w in which}

    def fit_predict(make, Z, tr, te, w):
        if len(np.unique(room[tr])) < 2 or len(te) == 0:
            return
        sc = StandardScaler().fit(Z[tr])
        pred[w][te] = make().fit(sc.transform(Z[tr]), room[tr]).predict(sc.transform(Z[te]))

    small = lambda: LogisticRegression(max_iter=1000, C=0.01)  # noqa: E731
    knn = lambda: KNeighborsClassifier(n_neighbors=k, weights='distance')  # noqa: E731
    for tr_, te in GroupKFold(n_splits=5).split(X, groups=tid):
        tr_ = tr_[natural[tr_]]
        tr = tr_[s2().balanced(room[tr_], cells[tr_], rng)]
        Xc = center(X, key, tr) if any(w.endswith('_c') for w in which) else None
        if 'logit' in which:
            fit_predict(s2().logit, X, tr, te, 'logit')
        if 'logit_c' in which:
            fit_predict(s2().logit, Xc, tr, te, 'logit_c')
        if 'knn' in which:
            fit_predict(knn, X, tr, te, 'knn')
        for b in np.unique(lagbin):
            t_ = tr_[lagbin[tr_] == b]
            if len(t_) < 100:
                continue
            t_ = t_[s2().balanced(room[t_], cells[t_], rng)]
            e_ = te[lagbin[te] == b]
            if len(t_) < 60:
                continue
            if 'bin_logit' in which:
                fit_predict(small, X, t_, e_, 'bin_logit')
            if 'bin_logit_c' in which:
                fit_predict(small, Xc, t_, e_, 'bin_logit_c')
            if 'bin_knn' in which:
                fit_predict(knn, X, t_, e_, 'bin_knn')
    return pred


def score_bins(pred, null, room, cells, bound, lagbin, subset, seed, bins, lag):
    """Per-bin accuracy of every decoder on one cell-balanced subset, with the floor from the null predictions scored on the
    same rows, and rho = (R - F) / (B - F)."""
    rng = np.random.default_rng(seed)
    rows = []
    for bi, (lo, hi) in enumerate(bins):
        ix = np.flatnonzero(subset & (lagbin == bi))
        n_all = len(ix)
        if n_all:
            ix = ix[s2().balanced(room[ix], cells[ix], rng)]
        row = dict(lo=lo, hi=hi, n=n_all, n_scored=len(ix), lag_mean=float(lag[ix].mean()) if len(ix) else np.nan)
        if len(ix):
            F = 0.5 * (np.mean(null['mem_logit'][ix] == room[ix])
                       + np.mean([np.mean(null[f'path{j}_logit'][ix] == room[ix]) for j in range(s2().N_PATH_DRAWS)]))
            B = float(bound[ix].mean())
            row |= dict(F=float(F), B=B)
            for w, p in pred.items():
                ok = p[ix] >= 0
                R = float(np.mean(p[ix][ok] == room[ix][ok])) if ok.mean() > 0.95 else np.nan
                row[f'R_{w}'] = R
                row[f'rho_{w}'] = (R - F) / (B - F)
        rows.append(row)
    return rows


# ---------------------------------------------------------------- oracle
def stage_oracle(a):
    from project7_retention.analysis import causal_geometry as cg
    from project7_retention.analysis import retention_l4 as r4
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import oracle
    from project7_retention.training import bridge
    OUT.mkdir(parents=True, exist_ok=True)
    fz, fj = OUT / 'oracle.npz', OUT / 'oracle.json'
    if fz.exists():
        raise FileExistsError(fz)
    world, _ = r4.heldout_world('rooms_translation')
    perm, tab = cg.twin_perm(world)
    lay = bridge.layout(world)
    probs = RandomWalk().p[:world.A]
    nb = len(s2().BINS)
    fn, fv = np.zeros((3, nb), int), np.zeros((3, nb), int)
    avail, avail_v = np.zeros((3, nb), int), np.zeros((3, nb), int)
    avail_sens = np.zeros((3, nb), int)
    keep = {k: [] for k in ('path', 't', 'state', 'group', 'lag_d', 'lag_m', 'bound', 'dqq', 'natural', 'value', 'dqi')}
    dqs, mids = [], []
    don = {k: [] for k in ('path', 't', 'state', 'lag_d')}
    dn, n_dq = {}, 0
    t0 = time.time()
    for lo in range(0, a.paths, a.chunk):
        m = min(a.chunk, a.paths - lo)
        st, obs, _, _ = cg.heldout_inputs(world, lay, lo, m)
        S = st[:, :cg.T1].astype(np.int64)
        res = oracle.run(world, probs, S, obs, latents=['side'], ks=(1,))['side']
        ld = res['lag_discriminating'][:, :cg.T_READ].astype(int)
        lm = res['lag_moved'][:, :cg.T_READ].astype(int)
        bound = res['bound'][:, :cg.T_READ]
        Sa = S[:, :cg.T_READ]
        elig = (tab['label'][Sa] >= 0) & tab['silent'][Sa] & (bound >= cg.BOUND_MIN) & (ld >= 1)
        if lo < a.donor_paths:
            for i, t in zip(*np.nonzero(elig)):
                key = (int(Sa[i, t]), int(bin_of(ld[i, t])))
                if dn.get(key, 0) < DONOR_CAP:
                    dn[key] = dn.get(key, 0) + 1
                    for f, v in (('path', lo + i), ('t', t), ('state', key[0]), ('lag_d', ld[i, t])):
                        don[f].append(int(v))
            continue
        if not elig.any():
            continue
        q, _, q_twin, _, _ = cg.oracle_predictions(world, probs, S, obs, perm)
        dq = q_twin - q
        dqq = (dq ** 2).mean((2, 3))
        grp = tab['ctype'][Sa]
        for i in range(m):
            for t in np.flatnonzero(elig[i]):
                g, b = int(grp[i, t]), int(bin_of(ld[i, t]))
                if g > 2:
                    continue
                val = dqq[i, t] > VMIN
                avail[g, b] += 1; avail_v[g, b] += val; avail_sens[g, b] += dqq[i, t] > 1e-4
                nat = fn[g, b] < NAT[g]
                kv = val and fv[g, b] < VQ
                if not (nat or kv):
                    continue
                fn[g, b] += nat; fv[g, b] += kv
                use_val = bool(kv)
                for f, v in (('path', lo + i), ('t', t), ('state', Sa[i, t]), ('group', g), ('lag_d', ld[i, t]),
                             ('lag_m', lm[i, t]), ('bound', bound[i, t]), ('dqq', dqq[i, t]), ('natural', nat),
                             ('value', use_val), ('dqi', n_dq if use_val else -1)):
                    keep[f].append(v)
                if use_val:
                    dqs.append(dq[i, t].astype(np.float32)); mids.append((0.5 * (q[i, t] + q_twin[i, t])).astype(np.float32))
                    n_dq += 1
        del q, q_twin, dq
        if (lo // a.chunk) % 25 == 0:
            print(f'{time.strftime("%H:%M:%S")} {lo + m}/{a.paths} n={len(keep["t"])} value={n_dq} {time.time() - t0:.0f}s', flush=True)
    arr = {k: np.asarray(v) for k, v in keep.items()}
    arr |= {f'donor_{k}': np.asarray(v) for k, v in don.items()}
    arr |= dict(dq=np.stack(dqs), mid=np.stack(mids), label=tab['label'][arr['state'].astype(int)])
    loc = tab['loc'][arr['state'].astype(int)]
    from project7_retention.analysis import side_retention as sr
    arr['cell'] = loc[:, 0] * sr.WIDTH + loc[:, 1]
    arr['key'] = arr['cell'] * 4 + world.pose[arr['state'].astype(int), 2].astype(int)
    with open(fz, 'xb') as f:
        np.savez_compressed(f, **arr)
    doc = dict(paths=a.paths, donor_paths=a.donor_paths, bins=s2().BINS, groups=GROUPS, available=avail.tolist(),
               available_value=avail_v.tolist(), available_value_gt1e4=avail_sens.tolist(), kept_natural=fn.tolist(),
               kept_value=fv.tolist(), n_anchors=len(arr['t']), n_donors=len(don['t']), sha256=cg._sha(fz),
               script=cg._sha(__file__), seconds=time.time() - t0,
               peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    fj.write_text(json.dumps(doc, indent=1, default=str))
    print(json.dumps(doc, default=str), flush=True)


def load_oracle(light=False):
    z = np.load(OUT / 'oracle.npz')
    return {k: z[k] for k in z.files if not (light and k in ('dq', 'mid'))}


def decode_sets(o):
    """Row indices of the two decoding groups: interior and outside (door + arm)."""
    return {'interior': np.flatnonzero(o['group'] == 0), 'outside': np.flatnonzero(o['group'] > 0)}


# ---------------------------------------------------------------- nulls (network-free, once)
def stage_nulls(a):
    import torch
    from project7_retention.analysis import causal_geometry as cg
    from project7_retention.analysis import retention_l4 as r4
    from project7_retention.training import bridge
    f = OUT / 'nulls.npz'
    if f.exists():
        raise FileExistsError(f)
    torch.set_num_threads(4)
    o = load_oracle(light=True)
    world, _ = r4.heldout_world('rooms_translation')
    lay = bridge.layout(world)
    n = len(o['t'])
    x = np.zeros((n, 147 + lay.act_dim), np.float32)
    by = {}
    for i, p in enumerate(o['path']):
        by.setdefault(int(p) // 100 * 100, []).append(i)
    for lo, idx in by.items():
        _, _, views, act = cg.heldout_inputs(world, lay, lo, 100)
        p, t = o['path'][idx].astype(int) - lo, o['t'][idx].astype(int)
        x[idx] = np.concatenate([views[p, t], act[p, t]], 1)
    np.save(OUT / 'inputs_x.npy', x)
    res = {f'{w}': np.full(n, -1, np.int8) for w in ['mem_logit'] + [f'path{j}_logit' for j in range(s2().N_PATH_DRAWS)]}
    for g, ix in decode_sets(o).items():
        codes = s2().null_codes(dict(x=x[ix], tid=o['path'][ix].astype(int)), 0)
        for nm, (X, _) in codes.items():
            res[nm][ix] = decode_all(X.astype(np.float32), o['label'][ix], o['cell'][ix], o['key'][ix], o['path'][ix],
                                     bin_of(o['lag_d'][ix]), o['natural'][ix].astype(bool), 0, ('logit',))['logit']
            print(g, nm, float(np.mean(res[nm][ix] == o['label'][ix])), flush=True)
    with open(f, 'xb') as fh:
        np.savez_compressed(fh, **res)


# ---------------------------------------------------------------- causal scoring
def score_rollout(pred, base, dq, mid):
    """Per-anchor proj = dp.dq, dpp = dp.dp (sums over 5 x 147) and G numerator (p - mid).(q - q_twin), dq = q_twin - q."""
    d = pred - base
    return (d * dq).sum((1, 2)), (d * d).sum((1, 2)), (-(base - mid) * dq).sum((1, 2))


def stage_network(a):
    import sklearn
    import torch
    from project7_retention.analysis import causal_geometry as cg
    from project7_retention.analysis import retention_l4 as r4
    from project7_retention.analysis import side_retention as sr
    from project7_retention.training import bridge
    torch.set_num_threads(4)
    sklearn.set_config(working_memory=256)
    ck_path = C.tr_ckpt(a.seed, a.step)
    tag = f's{a.seed}_{a.step}'
    parts = OUT / 'parts'
    parts.mkdir(parents=True, exist_ok=True)
    files = [parts / f'{tag}.npz', parts / f'{tag}.json']
    for f in files:
        if f.exists():
            raise FileExistsError(f)
    t0 = time.time()
    o = load_oracle()
    n = len(o['t'])
    world, _ = r4.heldout_world('rooms_translation')
    core, seed, kind, ck, init_sigma, ident = cg.load_network(str(ck_path), world)
    assert seed == a.seed and int(ck['step']) == a.step, (seed, ck['step'])
    perm, tab = cg.twin_perm(world)
    lay = bridge.layout(world)
    H = core.rnn.cell.hidden_size
    # subspaces from the training store (causal_geometry's fit)
    n_cells = int(tab['loc'][tab['label'] >= 0, 0].max() + 1) * sr.WIDTH
    sums, counts, cov, n_all = cg.fit_pass(core, str(C.STORE_TR), str(C.R2), seed, a.fit_paths, tab, n_cells)
    sub = cg.fit_subspaces(sums, counts, cov, n_all)
    del sums, cov
    w_, V_ = np.linalg.eigh(sub['Sigma'])
    Lc = V_ * np.sqrt(np.clip(w_, 0, None))
    rng = np.random.default_rng([seed, a.step, 0x51])
    # hidden states
    hs = np.zeros((n, H), np.float32); acts = np.zeros((n, cg.K + 1, lay.act_dim), np.float32)
    nd = len(o['donor_t']); hd = np.zeros((nd, H), np.float32)
    by, byd = {}, {}
    for i, p in enumerate(o['path']):
        by.setdefault(int(p) // 100, []).append(i)
    for i, p in enumerate(o['donor_path']):
        byd.setdefault(int(p) // 100, []).append(i)
    gen = torch.Generator().manual_seed(seed + 7)
    step, readout = cg.prnn_functions(core)
    chk = 0.0
    for c in range(N_PATHS // 100):
        h0 = torch.rand(100, H, generator=gen) * init_sigma
        if c not in by and c not in byd:
            continue
        _, _, views, act = cg.heldout_inputs(world, lay, c * 100, 100)
        with torch.no_grad():
            Hc = core._forward_main_trajectory(torch.from_numpy(views[:, :cg.T1]), torch.from_numpy(act), state=h0)
            if c == 0:
                ref = core._rollout_from_anchors(Hc[:2], torch.from_numpy(act[:2]), torch.arange(cg.T_READ))[:, 1:]
                for i in range(2):
                    seq = torch.from_numpy(np.stack([act[i, t:t + cg.K + 1] for t in range(cg.T_READ)]))
                    chk = max(chk, float((cg.rollout(step, readout, Hc[i, :cg.T_READ], seq, 147) - ref[i].permute(1, 0, 2)).abs().max()))
        Hc = Hc.numpy()
        if c in by:
            ix = np.array(by[c]); p, t = o['path'][ix].astype(int) - c * 100, o['t'][ix].astype(int)
            hs[ix] = Hc[p, t]
            acts[ix] = np.stack([act[pp, tt:tt + cg.K + 1] for pp, tt in zip(p, t)])
        if c in byd:
            ix = np.array(byd[c]); p, t = o['donor_path'][ix].astype(int) - c * 100, o['donor_t'][ix].astype(int)
            hd[ix] = Hc[p, t]
    if chk > 1e-5:
        raise SystemExit(f'rollout differs {chk}')
    # donors
    db = bin_of(o['donor_lag_d'])
    dk, dfresh = {}, {}
    for i in range(nd):
        dk.setdefault((int(o['donor_state'][i]), int(db[i])), []).append(i)
        if o['donor_lag_d'][i] <= FRESH_MAX:
            dfresh.setdefault(int(o['donor_state'][i]), []).append(i)
    vix = np.flatnonzero(o['value'])
    zix = np.flatnonzero(o['natural'].astype(bool) & (o['dqq'] <= VMIN))
    zb = bin_of(o['lag_d'][zix]); sel = []
    for g in range(3):
        for b in np.unique(zb):
            c_ = zix[(zb == b) & (o['group'][zix] == g)]
            sel.append(rng.permutation(c_)[:300])
    zix = np.sort(np.concatenate(sel))
    aix = np.concatenate([vix, zix]); is_v = np.arange(len(aix)) < len(vix)
    ab = bin_of(o['lag_d'][aix])

    def pick(table, keyf):
        out = np.full(len(aix), -1)
        for j, i in enumerate(aix):
            c_ = table.get(keyf(int(o['state'][i]), int(ab[j])), [])
            if c_:
                out[j] = c_[rng.integers(len(c_))]
        return out
    D = dict(twin=pick(dk, lambda s, b: (int(perm[s]), b)), same=pick(dk, lambda s, b: (s, b)),
             twin_fresh=pick(dfresh, lambda s, b: int(perm[s])), same_fresh=pick(dfresh, lambda s, b: s))
    dq_all, mid_all, dqi = o.pop('dq'), o.pop('mid'), o['dqi'][aix]
    nA = len(aix)
    conds = ['twin', 'same', 'twin_fresh', 'same_fresh'] + [f'rand_{m}{r}' for r in range(3) for m in ('iso', 'cov')] \
        + ['twin_sidek', 'twin_side1', 'twin_posk', 'twin_randk']
    res = {f'{q}_{c}': np.full(nA, np.nan, np.float32) for c in conds for q in ('proj', 'dpp')}
    res |= {q: np.full(nA, np.nan, np.float32) for q in ('gnum', 'norm_twin', 'norm_same')}
    Qs = dict(sidek=sub['sidek'], side1=sub['side1'], posk=sub['posk'], randk=cg.random_subspaces(rng, H, sub['k'], 1)[0])

    def run(hx, A):
        with torch.no_grad():
            return cg.rollout(step, readout, torch.from_numpy(hx.astype(np.float32)), torch.from_numpy(A), 147).numpy()
    for lo in range(0, nA, 2000):              # chunks keep the peak low
        j = np.arange(lo, min(lo + 2000, nA))
        h, A = hs[aix[j]].astype(np.float64), acts[aix[j]]
        dq = np.where((dqi[j] >= 0)[:, None, None], dq_all[np.maximum(dqi[j], 0)], 0.0).astype(np.float32)
        mid = np.where((dqi[j] >= 0)[:, None, None], mid_all[np.maximum(dqi[j], 0)], 0.0).astype(np.float32)
        base = run(h, A)

        def record(name, hx, need):
            pr, dpp, gn = score_rollout(run(hx, A), base, dq, mid)
            ok = np.ones(len(j), bool)
            for c_ in need:
                ok &= D[c_][j] >= 0
            res[f'proj_{name}'][j[ok]], res[f'dpp_{name}'][j[ok]] = pr[ok], dpp[ok]
            return gn
        don = {c_: np.where((D[c_][j] >= 0)[:, None], hd[np.maximum(D[c_][j], 0)], h) for c_ in D}
        res['gnum'][j] = record('twin', don['twin'], ['twin'])
        for c_ in ('same', 'twin_fresh', 'same_fresh'):
            record(c_, don[c_], [c_])
        nrm = np.linalg.norm(don['twin'] - h, axis=1, keepdims=True)
        res['norm_twin'][j] = nrm[:, 0]; res['norm_same'][j] = np.linalg.norm(don['same'] - h, axis=1)
        for r in range(3):
            g_ = rng.standard_normal(h.shape); g_ /= np.linalg.norm(g_, axis=1, keepdims=True)
            record(f'rand_iso{r}', h + g_ * nrm, ['twin'])
            g_ = rng.standard_normal(h.shape) @ Lc.T; g_ /= np.linalg.norm(g_, axis=1, keepdims=True)
            record(f'rand_cov{r}', h + g_ * nrm, ['twin'])
        for nm, Q in Qs.items():
            record(f'twin_{nm}', cg.patch(h, don['twin'], Q), ['twin'])
    del dq_all, mid_all, acts, hd, h, dq, mid, base, don
    # decoders on the same states
    preds = {w: np.full(n, -1, np.int8) for w in DECODERS}
    x_lab, lb = o['label'].astype(int), bin_of(o['lag_d'])
    t1 = time.time()
    for g, ix in decode_sets(o).items():
        p_ = decode_all(hs[ix], x_lab[ix], o['cell'][ix], o['key'][ix], o['path'][ix], lb[ix], o['natural'][ix].astype(bool), 0)
        for w in DECODERS:
            preds[w][ix] = p_[w]
    with open(files[0], 'xb') as f:
        np.savez_compressed(f, aix=aix, is_v=is_v, **res, **{f'pred_{k}': v for k, v in preds.items()},
                            **{f'donor_{k}': v for k, v in D.items()})
    files[1].write_text(json.dumps(dict(seed=seed, step=a.step, checkpoint=str(ck_path), ckpt_sha256=cg._sha(ck_path), k=sub['k'],
                                        rollout_check=chk, n_anchor=len(aix), n_value=len(vix), n_zero=len(zix), n_rows=n,
                                        seconds=time.time() - t0, decode_seconds=time.time() - t1, script=cg._sha(__file__),
                                        peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024), indent=1))
    print(files[1].read_text(), flush=True)


# ---------------------------------------------------------------- planted
def planted_rows(o, null, seed=0, tau_half=14.0):
    """Planted codes on the real anchors (interior), through decode_all, score_bins and the causal formulas. Returns
    {name: {rows, F per bin, G per bin}} with the known retention p(lag)."""
    rng = np.random.default_rng(seed)
    ix = np.flatnonzero(o['group'] == 0)
    lag, room = o['lag_d'][ix].astype(float), o['label'][ix].astype(int)
    sgn = 2.0 * room - 1
    x = np.load(OUT / 'inputs_x.npy')[ix]
    val = o['value'][ix].astype(bool)
    tau = tau_half / np.log(2)
    out = {}
    key_sign = rng.choice([-1.0, 1.0], o['key'].max() + 1)
    for name in ('hold14', 'unused', 'xor', 'none'):
        p = np.exp(-lag / tau) if name == 'hold14' else np.zeros_like(lag) if name == 'none' else np.ones_like(lag)
        held = rng.random(len(ix)) < p
        col = (sgn * held * (key_sign[o['key'][ix]] if name == 'xor' else 1.0))[:, None] + rng.normal(0, 0.05, (len(ix), 1))
        X = np.concatenate([x, np.repeat(col, 20, 1) + rng.normal(0, 0.05, (len(ix), 20))], 1).astype(np.float32)
        pred = decode_all(X, room, o['cell'][ix], o['key'][ix], o['path'][ix], bin_of(lag), o['natural'][ix].astype(bool), 0)
        rows = score_bins(pred, {k: v[ix] for k, v in null.items()}, room, o['cell'][ix], o['bound'][ix], bin_of(lag),
                          o['natural'][ix].astype(bool), 1, s2().BINS, lag)
        # predictions: the held code predicts q (own room), the empty code predicts the mid forecast
        use = held & (name in ('hold14', 'xor'))
        dq, mid = o['dq'][o['dqi'][ix][val]].astype(np.float64), o['mid'][o['dqi'][ix][val]].astype(np.float64)
        s = use[val][:, None, None]
        base = mid - 0.5 * dq * s
        don = (rng.random(len(ix)) < p) & (name in ('hold14', 'xor'))
        sw = mid + 0.5 * dq * don[val][:, None, None]
        pr, dpp, gn = score_rollout(sw, base, dq, mid)
        dqq = (dq * dq).sum((1, 2)); b = bin_of(lag[val])
        F = [C.ratio_f(pr[b == k], dqq[b == k]) for k in range(len(s2().BINS))]
        G = [2 * C.ratio_f(gn[b == k], dqq[b == k]) for k in range(len(s2().BINS))]
        pb = [float(p[bin_of(lag) == k].mean()) if (bin_of(lag) == k).any() else np.nan for k in range(len(s2().BINS))]
        for r, f, g, q in zip(rows, F, G, pb):
            r |= dict(F_causal=f, G=g, p_planted=q)
        out[name] = rows
    return out


def stage_planted(a):
    f = OUT / 'planted.json'
    if f.exists():
        raise FileExistsError(f)
    o, null = load_oracle(), dict(np.load(OUT / 'nulls.npz'))
    out = planted_rows(o, null)
    chk = {}
    good = [r for r in out['hold14'] if r['n_scored'] >= 200]
    L = [r['lag_mean'] for r in good]
    chk['hold14_half_logit'] = s2().half_lag(L, [r['rho_logit'] for r in good])
    chk['hold14_half_F'] = s2().half_lag(L, [r['F_causal'] for r in good])
    chk['hold14_half_G'] = s2().half_lag(L, [r['G'] for r in good])
    chk['hold14_max_abs_rho_minus_F'] = float(np.nanmax([abs(r['rho_logit'] - r['F_causal']) for r in good]))
    u = [r for r in out['unused'] if r['n_scored'] >= 200]
    chk['unused_min_rho'] = min(r['rho_logit'] for r in u); chk['unused_max_absF'] = float(np.nanmax([abs(r['F_causal']) for r in u]))
    x = [r for r in out['xor'] if r['n_scored'] >= 200]
    chk['xor_max_rho_logit'] = max(r['rho_logit'] for r in x); chk['xor_min_rho_knn'] = min(r['rho_knn'] for r in x)
    z = [r for r in out['none'] if r['n_scored'] >= 200]
    chk['none_max_abs_rho'] = max(abs(r[f'rho_{w}']) for r in z for w in DECODERS)
    chk['none_max_absF'] = float(np.nanmax([abs(r['F_causal']) for r in z]))
    chk['pass_hold'] = bool(all(12 <= chk[k] <= 16 for k in ('hold14_half_logit', 'hold14_half_F', 'hold14_half_G'))
                            and chk['hold14_max_abs_rho_minus_F'] <= 0.05)
    chk['pass_unused'] = bool(chk['unused_min_rho'] >= 0.95 and chk['unused_max_absF'] <= 0.02)
    chk['pass_none'] = bool(chk['none_max_abs_rho'] <= 0.1 and chk['none_max_absF'] <= 0.05)
    f.write_text(json.dumps(dict(checks=chk, rows=out), indent=1, default=float))
    print(json.dumps(chk, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='stage', required=True)
    p = sp.add_parser('oracle'); p.add_argument('--paths', type=int, default=N_PATHS)
    p.add_argument('--donor-paths', type=int, default=N_DONOR); p.add_argument('--chunk', type=int, default=40)
    sp.add_parser('nulls'); sp.add_parser('planted')
    p = sp.add_parser('network'); p.add_argument('--seed', type=int, required=True); p.add_argument('--step', type=int, required=True)
    p.add_argument('--fit-paths', type=int, default=2000)
    a = ap.parse_args()
    dict(oracle=stage_oracle, nulls=stage_nulls, planted=stage_planted, network=stage_network)[a.stage](a)


if __name__ == '__main__':
    main()
