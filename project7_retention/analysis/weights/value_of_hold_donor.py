#!/usr/bin/env python3
"""Value of the hold, real-donor transplant (registered: value_of_hold_20261122/donor/registration.json, sha256 a1a3c235...,
2026-11-22T18:27:27Z, before this code was written). CPU analysis, no training. Outputs only under --out.

At the first experiment's anchors (certain, lag > the network's L_half), replace the hidden state with a real network state
of the same world state from another path at a lag inside B = [ceil(L_half / 2), floor(L_half)] (true), of the twin state at
the same lag (wrong), and of the same state in the anchor's own causal lag bin (null); measure the training loss.

Stages:
  planted    toy with a set answer -> <out>/planted.json
  pool       per world, network-free: certain multi-class steps (bound >= 0.99, lag >= 1) on the pool paths -> pool_<tag>.npz/.json
  network    one checkpoint -> parts/<tag>_s<seed>.npz/.json (refuses unless planted.json passed)
  aggregate  the registered readings -> summary.json, per_network.csv

Peak memory. pool (chunk 40): oracle.run on 40 paths (latch's oracle stage peaked at 1.44 GB with rollouts on top; here
no rollouts), kept rows int arrays (< 400,000 x 4 x 8 B = 13 MB); bound 1.2 GB. network: donor states at most
N x (|B| + 1 + 17) x 4 x H x 4 B (N 1,570, |B| <= 13, H 500: 1,570 x 31 x 4 x 2 kB = 390 MB; Y3 |B| <= 5: 290 MB),
one chunk of hidden states (16 MB), torch 350 MB; bound 1.0 GB.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from project7_retention.analysis.weights import jacobian_retention as jr  # noqa: E402
from project7_retention.analysis.weights import value_of_hold as vh  # noqa: E402

POOL_PATHS = {'rooms_translation': ((0, 1400),)}
POOL_PATHS_DEFAULT = ((0, 1400), (3400, 5400))
CAP, CHUNK, BOUND_MIN = 4, 40, 0.99
CONDS = ('true', 'wrong', 'null', 'true1', 'wrong1')
PROP = ('true', 'wrong', 'null')


# ================================================================ pure pieces (tests/project7_retention/test_value_of_hold_donor.py)
def band(L_half):
    """Lags [ceil(L_half / 2), floor(L_half)], at least lag 1."""
    lo = max(1, math.ceil(L_half / 2))
    return list(range(lo, max(lo, math.floor(L_half)) + 1))


def pick_pair(pool, s, s_tw, lags, rng):
    """(lag, true donor, wrong donor) at a lag drawn uniformly from those in `lags` where both pool[(s, lag)] and
    pool[(s_tw, lag)] exist; None when no such lag."""
    ok = [l for l in lags if (s, l) in pool and (s_tw, l) in pool]
    if not ok:
        return None
    l = ok[int(rng.integers(len(ok)))]
    a, b = pool[(s, l)], pool[(s_tw, l)]
    return l, a[int(rng.integers(len(a)))], b[int(rng.integers(len(b)))]


def toy_donor(n=20000, sigma=0.3, rho=0.1, a=0.9, b=0.8, blind=False, seed=1):
    """vh.toy with transplanted donors: true donor [mu_k, w'], wrong donor [mu_(1-k), w''], w', w'' the other-path parts
    of independent toy paths. Returns per condition and loss the measured mean gain, its standard error and the exact
    expected gain, and the same for T = G_true - G_wrong."""
    import torch
    rng = np.random.default_rng(seed)
    H, D, K = 6, 3, vh.K_H
    A = np.diag([a, a, b, b, b, b])
    W = rng.standard_normal((D, H))
    if blind:
        W[:, :2] = 0.0
    mu = np.array([[1.0, 0.5], [-1.0, 0.5]])
    ubar = mu.mean(0)
    k = rng.integers(2, size=n)
    w_ = rng.standard_normal((n, 4))
    h_true = np.concatenate([mu[k], w_], 1)
    h = np.concatenate([ubar + rho * (mu[k] - ubar), w_], 1)
    donors = dict(true=np.concatenate([mu[k], rng.standard_normal((n, 4))], 1),
                  wrong=np.concatenate([mu[1 - k], rng.standard_normal((n, 4))], 1))
    Aj = [np.linalg.matrix_power(A, j) for j in range(1, K + 1)]
    target = np.stack([h_true @ M.T @ W.T for M in Aj], 1)
    target = target + sigma * rng.standard_normal(target.shape)
    At, Wt = torch.from_numpy(A), torch.from_numpy(W)

    def step(x, hh):
        return hh @ At.T

    def readout(hh):
        return hh @ Wt.T
    act = torch.zeros(n, K + 1, 1, dtype=torch.float64)
    base = vh.rollout_losses(step, readout, torch.from_numpy(h), act, target, D)
    g, ex = {}, {}
    for c, hd in donors.items():
        lc = vh.rollout_losses(step, readout, torch.from_numpy(hd), act, target, D)
        for i, (nm, hz) in enumerate((('L1', 1), ('L5', K))):
            g[(c, nm)] = base[i] - lc[i]
            ex[(c, nm)] = np.mean([((h_true - h) @ M.T @ W.T) ** 2 - ((h_true - hd) @ M.T @ W.T) ** 2 for M in Aj[:hz]],
                                  0).mean(-1)
    res = {}
    for nm in ('L1', 'L5'):
        for c in ('true', 'wrong', 'T'):
            v = g[('true', nm)] - g[('wrong', nm)] if c == 'T' else g[(c, nm)]
            e = ex[('true', nm)] - ex[('wrong', nm)] if c == 'T' else ex[(c, nm)]
            res[f'{c}_{nm}'] = dict(measured=float(v.mean()), se=float((v - e).std(ddof=1) / np.sqrt(n)),
                                    se_raw=float(v.std(ddof=1) / np.sqrt(n)), expected=float(e.mean()))
    return res


def world_reading(nets, rooms_pays=None):
    """Registered reading over the networks of one world: nets = list of dicts with G, G_lo, T, T_lo, r (G/V5), rT (T/V5)."""
    r_med = float(np.median([n['r'] for n in nets]))
    rT_med = float(np.median([n['rT'] for n in nets]))
    sign_ok = sum(bool(n['G'] > 0 and n['G_lo'] > 0 and n['T'] > 0 and n['T_lo'] > 0) for n in nets)
    t_pos = sum(bool(n['T'] > 0 and n['T_lo'] > 0) for n in nets)
    g_nonpos = sum(bool(n['G'] <= 0) for n in nets)
    if len(nets) != 3:
        v = 'not testable'
    elif sign_ok == 3 and r_med >= 0.5:
        v = 'holding would pay; the network fails to learn it'
    elif sign_ok == 3 and r_med >= 0.1:
        v = 'partial'
    elif abs(r_med) < 0.1 and abs(rT_med) < 0.1:
        v = 'not worth it to this network'
    elif g_nonpos == 3 and t_pos == 3:
        v = 'inconclusive: the class is used but the transplant costs more than it gains'
    else:
        v = 'inconclusive'
    if rooms_pays is False and v == 'not worth it to this network':
        v = 'not interpretable (positive reference failed)'
    return dict(r_median=r_med, rT_median=rT_med, n_sign_ok=sign_ok, verdict=v)


# ================================================================ stage planted
def stage_planted(a):
    out = Path(a.out)
    f = out / 'planted.json'
    if f.exists():
        raise FileExistsError(f)
    use, blind = toy_donor(), toy_donor(blind=True)
    checks = []
    for k_, v in use.items():
        z = abs(v['measured'] - v['expected']) / max(v['se'], 1e-15)
        checks.append(dict(case='readout uses code', cond=k_, **v, z=z, ok=bool(z <= 3)))
    for k_ in ('T_L1', 'T_L5'):
        v = blind[k_]
        z = abs(v['measured']) / max(v['se_raw'], 1e-15)
        checks.append(dict(case='blind readout, T against 0', cond=k_, **v, z=z, ok=bool(z <= 3)))
    passed = all(c['ok'] for c in checks)
    doc = dict(passed=passed, checks=checks, peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
               script_sha256=jr._sha(__file__))
    with open(f, 'x') as fh:
        json.dump(jr._jsonable(doc), fh, indent=1)
    for c in checks:
        print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in c.items()}, flush=True)
    print('passed', passed, flush=True)
    raise SystemExit(0 if passed else 1)


# ================================================================ stage pool
def pool_paths(tag):
    return POOL_PATHS.get(tag, POOL_PATHS_DEFAULT)


def stage_pool(a):
    from project7_retention import provenance
    from project7_retention.analysis.weights import latch as lt
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import oracle
    out = Path(a.out)
    fz, fj = out / f'pool_{a.tag}.npz', out / f'pool_{a.tag}.json'
    for f in (fz, fj):
        if f.exists():
            raise FileExistsError(f)
    t0 = time.time()
    tw, w, latent, lay, exp = lt.world_of(a.tag)
    oz = np.load(Path(a.latch) / f'oracle_{a.tag}.npz')
    multi = oz['multi']
    probs = RandomWalk().p[:w.A]
    keep = {k: [] for k in ('path', 't', 'state', 'lag')}
    for lo0, hi0 in pool_paths(a.tag):
        for lo in range(lo0, hi0, CHUNK):
            st, obs, _, _ = lt.inputs(w, lay, lo, CHUNK)
            S = st[:, :lt.T1].astype(np.int64)
            res = oracle.run(w, probs, S, obs, latents=[latent], ks=(1,))[latent]
            lag, bound = res['lag_discriminating'][:, :lt.T_READ].astype(int), res['bound'][:, :lt.T_READ]
            Sa = S[:, :lt.T_READ]
            i, t = np.nonzero(multi[Sa] & (bound >= BOUND_MIN) & (lag >= 1))
            for k_, v in (('path', lo + i), ('t', t), ('state', Sa[i, t]), ('lag', lag[i, t])):
                keep[k_].append(v)
            del res
    arr = {k: np.concatenate(v) for k, v in keep.items()}
    with open(fz, 'xb') as f:
        np.savez_compressed(f, **arr)
    doc = dict(tag=a.tag, pool_paths=pool_paths(a.tag), chunk=CHUNK, n=int(len(arr['t'])),
               lag_quantiles=np.percentile(arr['lag'], [10, 50, 90]).tolist(), seconds=round(time.time() - t0, 1),
               peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, script_sha256=jr._sha(__file__),
               manifest=provenance.manifest(vars(a)))
    with open(fj, 'x') as f:
        json.dump(jr._jsonable(doc), f, indent=1, default=str)
    print(json.dumps(jr._jsonable({k: doc[k] for k in ('tag', 'n', 'lag_quantiles', 'seconds', 'peak_rss_mb')})), flush=True)


# ================================================================ stage network
def stage_network(a):
    import torch
    from project7_retention import provenance
    from project7_retention.analysis import causal_geometry as cg
    from project7_retention.analysis.weights import donor_patch as dp
    from project7_retention.analysis.weights import latch as lt
    torch.set_num_threads(min(4, a.threads))
    out, exp1 = Path(a.out), Path(a.exp1)
    if not json.loads((out / 'planted.json').read_text())['passed']:
        raise SystemExit('planted check did not pass')
    if not json.loads((exp1 / f'oracle_{a.tag}.json').read_text())['V_gate']['passed']:
        raise SystemExit('oracle V gate did not pass')
    tw, w, latent, lay, exp = lt.world_of(a.tag)
    core, seed, init_sigma = lt.load(a.tag, a.checkpoint)
    (out / 'parts').mkdir(parents=True, exist_ok=True)
    fz, fj = out / 'parts' / f'{a.tag}_s{seed}.npz', out / 'parts' / f'{a.tag}_s{seed}.json'
    for f in (fz, fj):
        if f.exists():
            raise FileExistsError(f)
    t0 = time.time()
    Lh = vh.l_half(a.ideal_table, a.tag, seed)
    B = band(Lh)
    oz = dict(np.load(Path(a.latch) / f'oracle_{a.tag}.npz'))
    orc = dict(np.load(exp1 / f'oracle_{a.tag}.npz'))
    pz = dict(np.load(out / f'pool_{a.tag}.npz'))
    perm = oz['perm']
    H = core.rnn.cell.hidden_size
    step, readout = cg.prnn_functions(core)

    def forward(lo, m, gen):                                  # latch.stage_network's forward
        st, _, xo, xa = lt.inputs(w, lay, lo, m)
        h0 = torch.rand(m, H, generator=gen) * init_sigma
        X = torch.cat([torch.from_numpy(xo), torch.from_numpy(xa)], 2)
        with torch.no_grad():
            Hc = core._forward_main_trajectory(torch.from_numpy(xo), torch.from_numpy(xa), state=h0)
        return X, Hc, xo, xa

    # donor pool: network states at certain multi-class steps of the pool paths
    lag_pool, bin_pool = {}, {}
    want = set(B) | {1}
    gen = torch.Generator().manual_seed(seed + 7)            # the first 1,400 paths in the first experiment's order
    gen2 = torch.Generator().manual_seed(seed + 8)           # extra pool paths, after them in path order
    for lo0, hi0 in pool_paths(a.tag):
        for lo in range(lo0, hi0, a.chunk):
            X, Hc, xo, xa = forward(lo, a.chunk, gen if lo < 1400 else gen2)
            s_ = (pz['path'] >= lo) & (pz['path'] < lo + a.chunk)
            for p_, t_, s, l in zip(pz['path'][s_] - lo, pz['t'][s_], pz['state'][s_], pz['lag'][s_]):
                if l in want:
                    v = lag_pool.setdefault((int(s), int(l)), [])
                    if len(v) < CAP:
                        v.append(Hc[p_, t_].clone())
                v = bin_pool.setdefault((int(s), int(cg.bin_of(l))), [])
                if len(v) < CAP:
                    v.append(Hc[p_, t_].clone())
            del Hc
    # anchors: the first experiment's (certain, lag > L_half, recipient paths below p_rec)
    sel = orc['sel']
    vp, vt, vl, vs = oz['value_path'][sel], oz['value_t'][sel], oz['value_lag'][sel], oz['value_state'][sel]
    keep = np.flatnonzero((vl > Lh) & (perm[vs] != vs))
    kp, kt, kl, ks = vp[keep], vt[keep], vl[keep], vs[keep]
    rng = np.random.default_rng([seed, 0xD0E])
    m = len(keep)
    rows = {k: np.full(m, np.nan) for k in
            ['L1_none', 'L5_none', 'L5_none_shift', 'donor_lag', 'n_h', 'n_true', 'n_wrong', 'n_null', 'd_true', 'd_wrong',
             'd_null'] + [f'G{h}_{c}' for h in (1, 5) for c in CONDS] + [f'P{d}_{c}' for d in range(1, vh.DPROP + 1) for c in PROP]}
    prop_err = 0.0
    for lo in range(lt.RECIP[0], vh.p_rec(a.tag), a.chunk):
        X, Hc, xo, xa = forward(lo, a.chunk, gen)
        ii = np.flatnonzero((kp >= lo) & (kp < lo + a.chunk))
        if not len(ii):
            del Hc
            continue
        p_, t_ = kp[ii] - lo, kt[ii]
        h = Hc[p_, t_]
        donors = {c: [None] * len(ii) for c in CONDS}
        for j, (s, l) in enumerate(zip(ks[ii], kl[ii])):
            s, tw_ = int(s), int(perm[s])
            pr = pick_pair(lag_pool, s, tw_, B, rng)
            if pr is not None:
                rows['donor_lag'][ii[j]] = pr[0]
                donors['true'][j], donors['wrong'][j] = pr[1], pr[2]
            pr1 = pick_pair(lag_pool, s, tw_, [1], rng)
            if pr1 is not None:
                donors['true1'][j], donors['wrong1'][j] = pr1[1], pr1[2]
            nb = bin_pool.get((s, int(cg.bin_of(l))))
            if nb:
                donors['null'][j] = nb[int(rng.integers(len(nb)))]
        seq = torch.from_numpy(np.stack([xa[pp, tt:tt + vh.K_H + 1] for pp, tt in zip(p_, t_)]))
        tg = np.stack([xo[p_, t_ + jj] for jj in range(1, vh.K_H + 1)], 1).astype(np.float64)
        b1, b5 = vh.rollout_losses(step, readout, h, seq, tg, lay.obs_dim)
        rows['L1_none'][ii], rows['L5_none'][ii] = b1, b5
        rows['n_h'][ii] = h.norm(dim=1).double().numpy()
        sh = t_ + vh.K_H + 1 <= vh.T_LAST
        if sh.any():
            tg_s = np.stack([xo[p_[sh], t_[sh] + jj + 1] for jj in range(1, vh.K_H + 1)], 1).astype(np.float64)
            rows['L5_none_shift'][ii[sh]] = vh.rollout_losses(step, readout, h[sh], seq[sh], tg_s, lay.obs_dim)[1]
        # propagation gate: the unpatched state carried forward
        dmax = np.minimum(vh.DPROP, vh.T_LAST - 1 - t_)
        for c in ('zero',) + CONDS:
            if c == 'zero':
                have, hd = np.flatnonzero(dmax >= 1), h
            else:
                have = np.flatnonzero([d is not None for d in donors[c]])
                if not len(have):
                    continue
                hd = torch.stack([donors[c][j] for j in have])
                l1, l5 = vh.rollout_losses(step, readout, hd, seq[have], tg[have], lay.obs_dim)
                rows[f'G1_{c}'][ii[have]], rows[f'G5_{c}'][ii[have]] = b1[have] - l1, b5[have] - l5
                if c in ('true', 'wrong', 'null'):
                    rows[f'n_{c}'][ii[have]] = hd.norm(dim=1).double().numpy()
                    rows[f'd_{c}'][ii[have]] = (hd - h[have]).norm(dim=1).double().numpy()
                if c not in PROP:
                    continue
                have_p = have[dmax[have] >= 1]
                hd = torch.stack([donors[c][j] for j in have_p])
                have = have_p
            if not len(have):
                continue
            starts = np.stack([p_[have], t_[have]], 1)
            anchors_of = [[(r * vh.DPROP + d - 1, int(tt) + d) for d in range(1, int(dm) + 1)]
                          for r, (tt, dm) in enumerate(zip(t_[have], dmax[have]))]
            got = dp.propagate_states(step, Hc, X, starts, hd if c != 'zero' else h[have], anchors_of)
            keys = np.array(sorted(got))
            rr, dd = keys // vh.DPROP, keys % vh.DPROP + 1
            pp, tt = starts[rr, 0], starts[rr, 1] + dd
            hp = torch.stack([got[int(q)][1] for q in keys])
            if c == 'zero':
                prop_err = max(prop_err, float((hp - Hc[pp, tt]).abs().max()))
                continue
            one = torch.from_numpy(np.stack([xa[p1, t1:t1 + 2] for p1, t1 in zip(pp, tt)]))
            tg1 = xo[pp, tt + 1][:, None].astype(np.float64)
            gl = (vh.rollout_losses(step, readout, Hc[pp, tt], one, tg1, lay.obs_dim)[0]
                  - vh.rollout_losses(step, readout, hp, one, tg1, lay.obs_dim)[0])
            for d in range(1, vh.DPROP + 1):
                md = dd == d
                rows[f'P{d}_{c}'][ii[have[rr[md]]]] = gl[md]
        del Hc
    V5, V1 = orc['V5'][keep], orc['V1'][keep]
    sh = np.isfinite(rows['L5_none_shift'])
    pair = np.isfinite(rows['G5_true']) & np.isfinite(rows['G5_wrong'])
    ratio = rows['n_wrong'][pair] / rows['n_true'][pair]
    gates = dict(propagation=dict(max_abs_err=prop_err, passed=bool(prop_err <= 1e-5)),
                 alignment=dict(L5=float(rows['L5_none'][sh].mean()), L5_shift=float(rows['L5_none_shift'][sh].mean()),
                                passed=bool(rows['L5_none'][sh].mean() < rows['L5_none_shift'][sh].mean())),
                 matched_norms=dict(median_ratio=float(np.median(ratio)) if pair.any() else np.nan,
                                    passed=bool(pair.any() and 0.95 <= np.median(ratio) <= 1.05)),
                 coverage=dict(n_pairs=int(pair.sum()), passed=bool(pair.sum() >= 500)))
    with open(fz, 'xb') as f:
        np.savez_compressed(f, sel_index=keep, path=kp, t=kt, lag=kl, state=ks, V1=V1, V5=V5, **rows)
    summ = summarize(rows, kp, V1, V5)
    doc = dict(tag=a.tag, seed=seed, checkpoint=str(a.checkpoint), L_half=Lh, band=B, n_anchors=int(m),
               n_pairs=int(pair.sum()), n_pairs_lag1=int((np.isfinite(rows['G5_true1']) & np.isfinite(rows['G5_wrong1'])).sum()),
               n_null=int(np.isfinite(rows['G5_null']).sum()), n_pool_lag_keys=len(lag_pool), n_pool_bin_keys=len(bin_pool),
               norms=dict(h=float(np.nanmedian(rows['n_h'])), true=float(np.nanmedian(rows['n_true'])),
                          wrong=float(np.nanmedian(rows['n_wrong'])), null=float(np.nanmedian(rows['n_null'])),
                          dist_true=float(np.nanmedian(rows['d_true'])), dist_wrong=float(np.nanmedian(rows['d_wrong'])),
                          dist_null=float(np.nanmedian(rows['d_null']))),
               gates=gates, summary=summ, seconds=round(time.time() - t0, 1),
               peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, script_sha256=jr._sha(__file__),
               manifest=provenance.manifest(vars(a)))
    with open(fj, 'x') as f:
        json.dump(jr._jsonable(doc), f, indent=1, default=str)
    print(json.dumps(jr._jsonable({k: doc[k] for k in ('tag', 'seed', 'L_half', 'band', 'n_anchors', 'n_pairs', 'n_null', 'norms',
                                                       'gates', 'seconds', 'peak_rss_mb')})), flush=True)
    print(json.dumps(jr._jsonable(summ), indent=0), flush=True)
    raise SystemExit(0 if all(v['passed'] for v in gates.values()) else 1)


def summarize(rows, paths, V1, V5):
    """Per network: G per condition, T = G_true - G_wrong and Hnull = G_true - G_null on the anchors where both exist, their
    ratios to V on the same anchors, with path-bootstrap intervals."""
    s = {}
    for hz, V in ((5, V5), (1, V1)):
        for nm, (a_, b_) in (('band', ('true', 'wrong')), ('lag1', ('true1', 'wrong1')), ('null', ('true', 'null'))):
            ok = np.isfinite(rows[f'G{hz}_{a_}']) & np.isfinite(rows[f'G{hz}_{b_}'])
            if ok.sum() < 2:
                continue
            cols = {'a': rows[f'G{hz}_{a_}'][ok], 'b': rows[f'G{hz}_{b_}'][ok], 'V': V[ok]}
            mm = {k: float(v.mean()) for k, v in cols.items()}
            ci = {nm_: vh.boot_ci(paths[ok], cols, fn) for nm_, fn in
                  (('a', lambda q: q['a']), ('diff', lambda q: q['a'] - q['b']), ('ra', lambda q: q['a'] / q['V']),
                   ('rdiff', lambda q: (q['a'] - q['b']) / q['V']))}
            s[f'{nm}_L{hz}'] = {f'G_{a_}': mm['a'], f'G_{a_}_ci': ci['a'], f'G_{b_}': mm['b'], 'diff': mm['a'] - mm['b'],
                                'diff_ci': ci['diff'], 'V': mm['V'], f'r_{a_}': mm['a'] / mm['V'], f'r_{a_}_ci': ci['ra'],
                                'r_diff': (mm['a'] - mm['b']) / mm['V'], 'r_diff_ci': ci['rdiff'], 'n': int(ok.sum())}
    for c in PROP:
        if np.isfinite(rows[f'P1_{c}']).any():
            s[f'prop_{c}'] = [float(np.nanmean(rows[f'P{d}_{c}'])) for d in range(1, vh.DPROP + 1)]
    return s


# ================================================================ stage aggregate
def stage_aggregate(a):
    from project7_retention.analysis.retention_l4 import _t_interval
    out = Path(a.out)
    fs, fc = out / 'summary.json', out / 'per_network.csv'
    for f in (fs, fc):
        if f.exists():
            raise FileExistsError(f)
    per, worlds = [], {}
    for tag in vh.WORLDS:
        nets = []
        for fj in sorted((out / 'parts').glob(f'{tag}_s*.json')):
            d = json.loads(fj.read_text())
            b = d['summary']['band_L5']
            ok = d['gates']['matched_norms']['passed'] and d['gates']['coverage']['passed']
            nets.append(dict(seed=d['seed'], G=b['G_true'], G_lo=b['G_true_ci'][0], T=b['diff'], T_lo=b['diff_ci'][0],
                             r=b['r_true'], rT=b['r_diff'], gates_ok=ok))
            row = dict(world=tag, seed=d['seed'], n_anchors=d['n_anchors'], n_pairs=d['n_pairs'], n_null=d['n_null'],
                       L_half=d['L_half'], band=str(d['band']), norm_ratio=d['gates']['matched_norms']['median_ratio'],
                       gates_ok=ok, source=str(fj))
            for key in ('band_L5', 'band_L1', 'lag1_L5', 'null_L5'):
                if key in d['summary']:
                    q = d['summary'][key]
                    for f_ in [k for k in q if not k.endswith('_ci') and k != 'n']:
                        row[f'{key}_{f_}'] = q[f_]
            per.append(row)
        worlds[tag] = nets
    rooms = world_reading(worlds['rooms_translation'])
    rooms_pays = rooms['verdict'].startswith('holding would pay')
    readings = {}
    for tag, nets in worlds.items():
        rd = world_reading(nets, None if tag == 'rooms_translation' else rooms_pays)
        rd['gates_ok_all'] = all(n['gates_ok'] for n in nets)
        rows_t = [r for r in per if r['world'] == tag]
        for f_ in ('band_L5_G_true', 'band_L5_diff', 'band_L5_r_true', 'band_L5_r_diff', 'null_L5_diff', 'null_L5_r_diff',
                   'lag1_L5_G_true1', 'lag1_L5_r_true1', 'lag1_L5_r_diff', 'band_L5_V'):
            v = [r.get(f_) for r in rows_t]
            if v and all(x is not None for x in v):
                mm, lo, hi = _t_interval(np.array(v, float))
                rd[f_] = dict(mean=mm, ci=[lo, hi])
        readings[tag] = rd
    doc = dict(registration=str(out / 'registration.json'), readings=readings, rooms_positive_reference_passed=rooms_pays,
               per_network=per, script_sha256=jr._sha(__file__))
    jr._write(fc, per)
    with open(fs, 'x') as f:
        json.dump(jr._jsonable(doc), f, indent=1)
    print(json.dumps(jr._jsonable(readings), indent=1), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=('planted', 'pool', 'network', 'aggregate'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--exp1', default=str(Path.home() / 'symm/results/project7/value_of_hold_20261122'))
    ap.add_argument('--tag')
    ap.add_argument('--checkpoint')
    ap.add_argument('--latch', default=str(vh.LATCH))
    ap.add_argument('--ideal-table', default=str(vh.LATCH / 'ideal' / 'ideal_table.json'))
    ap.add_argument('--chunk', type=int, default=CHUNK)
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args(argv)
    if a.chunk != CHUNK:
        raise SystemExit('chunk must be 40 (latch grid; the wall channel noise depends on the chunk start)')
    dict(planted=stage_planted, pool=stage_pool, network=stage_network, aggregate=stage_aggregate)[a.stage](a)


if __name__ == '__main__':
    main()
