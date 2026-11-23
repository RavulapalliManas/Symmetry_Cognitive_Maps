#!/usr/bin/env python3
"""Value of the hold, class-component transplant (registered: value_of_hold_20261122/component/registration.json, sha256
41bdbaec..., 2026-11-22T18:52:27Z, before this code was written). CPU analysis, no training. Outputs only under --out.

At the anchors of the first experiment, h' = h_t + Q Q^T (h_donor - h_t): the anchor keeps its own state outside latch's
class subspace Q and takes a real donor's component inside it. Donors, lags, outcome, summaries and readings are those of
value_of_hold_donor.py (the aggregate stage is that module's, so summary.json records its script hash).

Stages: planted -> <out>/planted.json; network (one checkpoint; reads <pool-dir>/pool_<tag>.npz) -> parts/<tag>_s<seed>.*;
aggregate -> summary.json, per_network.csv.
Peak memory: as value_of_hold_donor.network (bound 1.0 GB) plus the fit sums G x K x H x 8 B (Y3: 400 x 4 x 500 x 8 B = 6 MB).
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from project7_retention.analysis.weights import jacobian_retention as jr  # noqa: E402
from project7_retention.analysis.weights import value_of_hold as vh  # noqa: E402
from project7_retention.analysis.weights import value_of_hold_donor as vd  # noqa: E402

CONDS, PROP = vd.CONDS, vd.PROP


def component_patch(h, h_donor, Q):
    """h + Q Q^T (h_donor - h), row-wise; numpy or torch (Q of the same type)."""
    return h + ((h_donor - h) @ Q) @ Q.T


# ================================================================ stage planted
def toy_component(n=20000, sigma=0.3, rho=0.1, a=0.9, b=0.8, blind=False, seed=1):
    """vd.toy_donor's toy with the component patch (Q = the two code dimensions): the true patch gives [mu_k, w], the
    anchor's own other part; the wrong patch [mu_(1-k), w]. Returns measured and exact expected gains for true, wrong, T."""
    import torch
    rng = np.random.default_rng(seed)
    H, D, K = 6, 3, vh.K_H
    A = np.diag([a, a, b, b, b, b])
    W = rng.standard_normal((D, H))
    if blind:
        W[:, :2] = 0.0
    Q = np.eye(H)[:, :2]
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
        hp = component_patch(h, hd, Q)
        lc = vh.rollout_losses(step, readout, torch.from_numpy(hp), act, target, D)
        for i, (nm, hz) in enumerate((('L1', 1), ('L5', K))):
            g[(c, nm)] = base[i] - lc[i]
            ex[(c, nm)] = np.mean([((h_true - h) @ M.T @ W.T) ** 2 - ((h_true - hp) @ M.T @ W.T) ** 2 for M in Aj[:hz]],
                                  0).mean(-1)
    res = {}
    for nm in ('L1', 'L5'):
        for c in ('true', 'wrong', 'T'):
            v = g[('true', nm)] - g[('wrong', nm)] if c == 'T' else g[(c, nm)]
            e = ex[('true', nm)] - ex[('wrong', nm)] if c == 'T' else ex[(c, nm)]
            res[f'{c}_{nm}'] = dict(measured=float(v.mean()), se=float((v - e).std(ddof=1) / np.sqrt(n)), expected=float(e.mean()))
    return res


def stage_planted(a):
    out = Path(a.out)
    f = out / 'planted.json'
    if f.exists():
        raise FileExistsError(f)
    use, blind = toy_component(), toy_component(blind=True)
    checks = []
    for k_, v in use.items():
        z = abs(v['measured'] - v['expected']) / max(v['se'], 1e-15)
        checks.append(dict(case='readout uses code', cond=k_, **v, z=z, ok=bool(z <= 3)))
    for k_, v in blind.items():
        checks.append(dict(case='blind readout', cond=k_, **v, ok=bool(abs(v['measured']) <= 1e-9)))
    passed = all(c['ok'] for c in checks)
    doc = dict(passed=passed, checks=checks, peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
               script_sha256=jr._sha(__file__))
    with open(f, 'x') as fh:
        json.dump(jr._jsonable(doc), fh, indent=1)
    for c in checks:
        print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in c.items()}, flush=True)
    print('passed', passed, flush=True)
    raise SystemExit(0 if passed else 1)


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
    B = vd.band(Lh)
    oz = dict(np.load(Path(a.latch) / f'oracle_{a.tag}.npz'))
    orc = dict(np.load(exp1 / f'oracle_{a.tag}.npz'))
    pool_file = Path(a.pool_dir) / f'pool_{a.tag}.npz'
    pz = dict(np.load(pool_file))
    label, base, perm = oz['label'], oz['base'], oz['perm']
    H = core.rnn.cell.hidden_size
    step, readout = cg.prnn_functions(core)

    def forward(lo, m, gen):                                  # latch.stage_network's forward
        st, _, xo, xa = lt.inputs(w, lay, lo, m)
        h0 = torch.rand(m, H, generator=gen) * init_sigma
        X = torch.cat([torch.from_numpy(xo), torch.from_numpy(xa)], 2)
        with torch.no_grad():
            Hc = core._forward_main_trajectory(torch.from_numpy(xo), torch.from_numpy(xa), state=h0)
        return X, Hc, xo, xa

    # one pass over the pool paths: latch's fit sums (paths 0-399) and the donor pool
    G, Kc = int(base.max()) + 1, int(label.max()) + 1
    sums, counts = np.zeros((G, Kc, H)), np.zeros((G, Kc))
    lag_pool, bin_pool = {}, {}
    want = set(B) | {1}
    gen = torch.Generator().manual_seed(seed + 7)
    gen2 = torch.Generator().manual_seed(seed + 8)
    for lo0, hi0 in vd.pool_paths(a.tag):
        for lo in range(lo0, hi0, a.chunk):
            X, Hc, xo, xa = forward(lo, a.chunk, gen if lo < 1400 else gen2)
            if lo < lt.FIT[1]:
                s_ = (oz['fit_path'] >= lo) & (oz['fit_path'] < lo + a.chunk)
                p_, t_, s = oz['fit_path'][s_] - lo, oz['fit_t'][s_], oz['fit_state'][s_]
                np.add.at(sums, (base[s], label[s]), Hc[p_, t_].double().numpy())
                np.add.at(counts, (base[s], label[s]), 1)
            s_ = (pz['path'] >= lo) & (pz['path'] < lo + a.chunk)
            for p_, t_, s, l in zip(pz['path'][s_] - lo, pz['t'][s_], pz['state'][s_], pz['lag'][s_]):
                if l in want:
                    v = lag_pool.setdefault((int(s), int(l)), [])
                    if len(v) < vd.CAP:
                        v.append(Hc[p_, t_].clone())
                v = bin_pool.setdefault((int(s), int(cg.bin_of(l))), [])
                if len(v) < vd.CAP:
                    v.append(Hc[p_, t_].clone())
            del Hc
    Q, n_groups = lt.subspace_K(sums, counts)
    Qt = torch.from_numpy(Q.astype(np.float32))
    sel = orc['sel']
    vp, vt, vl, vs = oz['value_path'][sel], oz['value_t'][sel], oz['value_lag'][sel], oz['value_state'][sel]
    keep = np.flatnonzero((vl > Lh) & (perm[vs] != vs))
    kp, kt, kl, ks = vp[keep], vt[keep], vl[keep], vs[keep]
    rng = np.random.default_rng([seed, 0xC0C])
    m = len(keep)
    rows = {k: np.full(m, np.nan) for k in
            ['L1_none', 'L5_none', 'L5_none_shift', 'donor_lag', 'c_h', 'c_true', 'c_wrong', 'c_null', 'd_true', 'd_wrong',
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
            pr = vd.pick_pair(lag_pool, s, tw_, B, rng)
            if pr is not None:
                rows['donor_lag'][ii[j]] = pr[0]
                donors['true'][j], donors['wrong'][j] = pr[1], pr[2]
            pr1 = vd.pick_pair(lag_pool, s, tw_, [1], rng)
            if pr1 is not None:
                donors['true1'][j], donors['wrong1'][j] = pr1[1], pr1[2]
            nb = bin_pool.get((s, int(cg.bin_of(l))))
            if nb:
                donors['null'][j] = nb[int(rng.integers(len(nb)))]
        seq = torch.from_numpy(np.stack([xa[pp, tt:tt + vh.K_H + 1] for pp, tt in zip(p_, t_)]))
        tg = np.stack([xo[p_, t_ + jj] for jj in range(1, vh.K_H + 1)], 1).astype(np.float64)
        b1, b5 = vh.rollout_losses(step, readout, h, seq, tg, lay.obs_dim)
        rows['L1_none'][ii], rows['L5_none'][ii] = b1, b5
        rows['c_h'][ii] = (h @ Qt).norm(dim=1).double().numpy()
        sh = t_ + vh.K_H + 1 <= vh.T_LAST
        if sh.any():
            tg_s = np.stack([xo[p_[sh], t_[sh] + jj + 1] for jj in range(1, vh.K_H + 1)], 1).astype(np.float64)
            rows['L5_none_shift'][ii[sh]] = vh.rollout_losses(step, readout, h[sh], seq[sh], tg_s, lay.obs_dim)[1]
        dmax = np.minimum(vh.DPROP, vh.T_LAST - 1 - t_)
        for c in ('zero',) + CONDS:
            if c == 'zero':
                have = np.flatnonzero(dmax >= 1)
                hstart = h[have]
            else:
                have = np.flatnonzero([d is not None for d in donors[c]])
                if not len(have):
                    continue
                hd = torch.stack([donors[c][j] for j in have])
                hp = component_patch(h[have], hd, Qt)
                l1, l5 = vh.rollout_losses(step, readout, hp, seq[have], tg[have], lay.obs_dim)
                rows[f'G1_{c}'][ii[have]], rows[f'G5_{c}'][ii[have]] = b1[have] - l1, b5[have] - l5
                if c in ('true', 'wrong', 'null'):
                    rows[f'c_{c}'][ii[have]] = (hd @ Qt).norm(dim=1).double().numpy()
                    rows[f'd_{c}'][ii[have]] = (hp - h[have]).norm(dim=1).double().numpy()
                if c not in PROP:
                    continue
                okp = dmax[have] >= 1
                have, hstart = have[okp], hp[torch.from_numpy(okp)]
            if not len(have):
                continue
            starts = np.stack([p_[have], t_[have]], 1)
            anchors_of = [[(r * vh.DPROP + d - 1, int(tt) + d) for d in range(1, int(dm) + 1)]
                          for r, (tt, dm) in enumerate(zip(t_[have], dmax[have]))]
            got = dp.propagate_states(step, Hc, X, starts, hstart, anchors_of)
            keys = np.array(sorted(got))
            rr, dd = keys // vh.DPROP, keys % vh.DPROP + 1
            pp, tt = starts[rr, 0], starts[rr, 1] + dd
            hq = torch.stack([got[int(q)][1] for q in keys])
            if c == 'zero':
                prop_err = max(prop_err, float((hq - Hc[pp, tt]).abs().max()))
                continue
            one = torch.from_numpy(np.stack([xa[p1, t1:t1 + 2] for p1, t1 in zip(pp, tt)]))
            tg1 = xo[pp, tt + 1][:, None].astype(np.float64)
            gl = (vh.rollout_losses(step, readout, Hc[pp, tt], one, tg1, lay.obs_dim)[0]
                  - vh.rollout_losses(step, readout, hq, one, tg1, lay.obs_dim)[0])
            for d in range(1, vh.DPROP + 1):
                md = dd == d
                rows[f'P{d}_{c}'][ii[have[rr[md]]]] = gl[md]
        del Hc
    V5, V1 = orc['V5'][keep], orc['V1'][keep]
    sh = np.isfinite(rows['L5_none_shift'])
    pair = np.isfinite(rows['G5_true']) & np.isfinite(rows['G5_wrong'])
    ratio = rows['c_wrong'][pair] / rows['c_true'][pair]
    gates = dict(propagation=dict(max_abs_err=prop_err, passed=bool(prop_err <= 1e-5)),
                 alignment=dict(L5=float(rows['L5_none'][sh].mean()), L5_shift=float(rows['L5_none_shift'][sh].mean()),
                                passed=bool(rows['L5_none'][sh].mean() < rows['L5_none_shift'][sh].mean())),
                 matched_norms=dict(median_ratio=float(np.median(ratio)) if pair.any() else np.nan,
                                    passed=bool(pair.any() and 0.95 <= np.median(ratio) <= 1.05)),
                 coverage=dict(n_pairs=int(pair.sum()), passed=bool(pair.sum() >= 500)))
    with open(fz, 'xb') as f:
        np.savez_compressed(f, sel_index=keep, path=kp, t=kt, lag=kl, state=ks, V1=V1, V5=V5, **rows)
    summ = vd.summarize(rows, kp, V1, V5)
    doc = dict(tag=a.tag, seed=seed, checkpoint=str(a.checkpoint), L_half=Lh, band=B, k=int(Q.shape[1]), n_groups_fit=n_groups,
               n_anchors=int(m), n_pairs=int(pair.sum()),
               n_pairs_lag1=int((np.isfinite(rows['G5_true1']) & np.isfinite(rows['G5_wrong1'])).sum()),
               n_null=int(np.isfinite(rows['G5_null']).sum()), pool_file=str(pool_file), pool_sha256=jr._sha(pool_file),
               component_norms=dict(h=float(np.nanmedian(rows['c_h'])), true=float(np.nanmedian(rows['c_true'])),
                                    wrong=float(np.nanmedian(rows['c_wrong'])), null=float(np.nanmedian(rows['c_null']))),
               move_sizes=dict(true=float(np.nanmedian(rows['d_true'])), wrong=float(np.nanmedian(rows['d_wrong'])),
                               null=float(np.nanmedian(rows['d_null']))),
               gates=gates, summary=summ, seconds=round(time.time() - t0, 1),
               peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, script_sha256=jr._sha(__file__),
               manifest=provenance.manifest(vars(a)))
    with open(fj, 'x') as f:
        json.dump(jr._jsonable(doc), f, indent=1, default=str)
    print(json.dumps(jr._jsonable({k: doc[k] for k in ('tag', 'seed', 'L_half', 'band', 'k', 'n_anchors', 'n_pairs', 'n_null',
                                                       'component_norms', 'move_sizes', 'gates', 'seconds', 'peak_rss_mb')})), flush=True)
    print(json.dumps(jr._jsonable(summ), indent=0), flush=True)
    raise SystemExit(0 if all(v['passed'] for v in gates.values()) else 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=('planted', 'network', 'aggregate'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--exp1', default=str(Path.home() / 'symm/results/project7/value_of_hold_20261122'))
    ap.add_argument('--pool-dir', default=str(Path.home() / 'symm/results/project7/value_of_hold_20261122/donor'))
    ap.add_argument('--tag')
    ap.add_argument('--checkpoint')
    ap.add_argument('--latch', default=str(vh.LATCH))
    ap.add_argument('--ideal-table', default=str(vh.LATCH / 'ideal' / 'ideal_table.json'))
    ap.add_argument('--chunk', type=int, default=vd.CHUNK)
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args(argv)
    if a.chunk != vd.CHUNK:
        raise SystemExit('chunk must be 40 (latch grid; the wall channel noise depends on the chunk start)')
    if a.stage == 'aggregate':
        vd.stage_aggregate(a)
    else:
        dict(planted=stage_planted, network=stage_network)[a.stage](a)


if __name__ == '__main__':
    main()
