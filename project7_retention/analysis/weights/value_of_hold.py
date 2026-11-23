#!/usr/bin/env python3
"""Value of the hold, intervention 8 (registered: value_of_hold_20261122/registration.json, sha256 c2522e9d...,
2026-11-22T17:28:18Z, before this code was written). CPU analysis, no training. Outputs only under --out.

At the certain anchors past a network's L_half, move its class code (latch's subspace Q) to the true class and measure
the change in its own training loss (rollout MSE over all observation columns), against same-size moves toward a wrong
class and along a random direction, and against the ideal filter's expected gain V at the same anchors.

Stages:
  planted    toy recurrent network with a set answer (registration "gates") -> <out>/planted.json
  oracle     per world, network-free: q and q_reset of latch.oracle_predictions_O on the anchors' paths -> oracle_<tag>.npz/.json
  network    one checkpoint -> parts/<tag>_s<seed>.npz/.json (refuses unless planted.json passed)
  aggregate  the registered readings -> summary.json, per_network.csv

Reused: latch.world_of, inputs, load, subspace_K, oracle_predictions_O, class_shift (via the oracle file's perm);
causal_geometry.prnn_functions, rollout; donor_patch.propagate_states.

Peak memory. oracle (chunk 20, N <= 1,570): beliefs, likelihoods and heading likelihoods 3 x 20 x 200 x N x 8 B = 151 MB,
rollout beliefs 20 x 195 x N x 8 B = 49 MB (a few live), q arrays 3 x 20 x 195 x 5 x 150 x 8 B = 70 MB; bound 0.8 GB.
network (chunk 40): hidden states 40 x 200 x 500 x 4 B = 16 MB, per-anchor rows (<= 9,000 x 30 x 8 B = 2 MB), torch 350 MB;
bound 0.7 GB. planted: 20,000 x 6 x 8 B arrays; under 0.4 GB.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from project7_retention.analysis.weights import jacobian_retention as jr  # noqa: E402

LATCH = Path.home() / 'symm/results/project7/weights_20261121/latch'
P_REC = {'rooms_translation': 9400}          # recipient paths used (registration "anchors"); others 3,400
P_REC_DEFAULT = 3400
N_MIN, K_H, DPROP, T_LAST = 5, 5, 5, 199
CONDS = ('true', 'wrong', 'random', 'true_full', 'wrong_full', 'random_full')
PROP_CONDS = ('zero', 'true', 'wrong', 'random')
N_BOOT = 1000


# ================================================================ pure pieces (tests/project7_retention/test_value_of_hold.py)
def class_means(sums, counts, n_min=N_MIN):
    """sums (G, K, k) of Q^T h and counts (G, K) -> c (G, K, k) with NaN where counts < n_min, and u_bar (G, k), the mean
    of the kept class means of each group (NaN when fewer than 2 are kept)."""
    c = np.full(sums.shape, np.nan)
    ok = counts >= n_min
    c[ok] = sums[ok] / counts[ok][:, None]
    n_ok = ok.sum(1)
    ubar = np.full((sums.shape[0], sums.shape[2]), np.nan)
    for g in np.flatnonzero(n_ok >= 2):
        ubar[g] = c[g, ok[g]].mean(0)
    return c, ubar


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 0, v / np.where(n > 0, n, 1), 0.0)


def moves(uQ, Q, target_true, target_wrong, rng):
    """Moves (m, H) for anchors with class coordinates uQ = Q^T h (m, k): true = Q (target_true - uQ); wrong = Q (target_wrong
    - uQ) rescaled to |true|; random = an N(0, I_H) direction rescaled to |true|."""
    d_true = (target_true - uQ) @ Q.T
    d_wrong = (target_wrong - uQ) @ Q.T
    n_t = np.linalg.norm(d_true, axis=1, keepdims=True)
    d_wrong = unit(d_wrong) * n_t
    d_rand = unit(rng.standard_normal(d_true.shape)) * n_t
    return dict(true=d_true, wrong=d_wrong, random=d_rand)


def rollout_losses(step, readout, h0, act_seq, target, obs_dim):
    """(L1, L5) per anchor: squared error of the rollout from h0 (causal_geometry.rollout) against target (m, K, D), mean over
    columns at horizon 1, and over columns and horizons 1..K."""
    from project7_retention.analysis import causal_geometry as cg
    import torch
    with torch.no_grad():
        pred = cg.rollout(step, readout, h0, act_seq, obs_dim).double().numpy()
    se = ((pred - target) ** 2).mean(2)
    return se[:, 0], se.mean(1)


def boot_ci(paths, cols, stat, n_boot=N_BOOT, seed=0):
    """Path-cluster bootstrap. cols: dict name -> per-anchor values (m,); stat(dict of means) -> scalar. Returns (lo, hi)
    95% interval of stat over resampled paths."""
    up, inv = np.unique(paths, return_inverse=True)
    cnt = np.bincount(inv, minlength=len(up)).astype(float)
    sums = {k: np.bincount(inv, weights=v, minlength=len(up)) for k, v in cols.items()}
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(len(up), size=len(up)), minlength=len(up)).astype(float)
        n = (w * cnt).sum()
        out[b] = stat({k: (w * s).sum() / n for k, s in sums.items()})
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def specificity(m):
    return m['true'] - max(m['wrong'], m['random'])


def world_reading(nets, rooms_pays=None):
    """Registered reading over the networks of one world: nets = list of dicts with S, S_lo, r."""
    r_med = float(np.median([n['r'] for n in nets]))
    s_pos = sum(bool(n['S'] > 0 and n['S_lo'] > 0) for n in nets)
    if r_med < 0.1:
        v = 'not worth it to this network'
    elif s_pos == len(nets) == 3 and r_med >= 0.5:
        v = 'holding would pay; the network fails to learn it'
    elif s_pos == len(nets) == 3 and r_med >= 0.1:
        v = 'partial'
    else:
        v = 'inconclusive'
    if rooms_pays is False and v == 'not worth it to this network':
        v = 'not interpretable (positive reference failed)'
    return dict(r_median=r_med, n_S_positive=s_pos, verdict=v)


# ================================================================ stage planted
def toy(n=20000, sigma=0.3, rho=0.1, a=0.9, b=0.8, blind=False, seed=1):
    """A toy network with a set answer. h = [class code (2), other (4)], step h -> A h (A = diag(a, a, b, b, b, b)),
    readout y = W h. Two classes with codes mu_k (|mu_k - u_bar| = 1); the anchor state carries rho times the code; the
    observation at t + j is W A^j h_true + sigma noise, h_true the state with the full code. Returns the measured gains,
    their standard errors and the analytic expected gains, at L1 and L5."""
    import torch
    rng = np.random.default_rng(seed)
    H, D = 6, 3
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
    Aj = [np.linalg.matrix_power(A, j) for j in range(1, K_H + 1)]
    mean_o = np.stack([h_true @ M.T @ W.T for M in Aj], 1)                  # (n, K, D)
    target = mean_o + sigma * rng.standard_normal(mean_o.shape)
    m1 = 1.0
    t_true = ubar + m1 * unit(mu[k] - ubar)
    t_wrong = ubar + m1 * unit(mu[1 - k] - ubar)
    mv = moves(h @ Q, Q, t_true, t_wrong, np.random.default_rng(seed + 1))
    At, Wt = torch.from_numpy(A), torch.from_numpy(W)

    def step(x, hh):
        return hh @ At.T

    def readout(hh):
        return hh @ Wt.T
    act = torch.zeros(n, K_H + 1, 1, dtype=torch.float64)
    base1, base5 = rollout_losses(step, readout, torch.from_numpy(h), act, target, D)
    res = {}
    for c, d in mv.items():
        l1, l5 = rollout_losses(step, readout, torch.from_numpy(h + d), act, target, D)
        e = {}
        for nm, base, lc, hz in (('L1', base1, l1, 1), ('L5', base5, l5, K_H)):
            g = base - lc
            if c == 'random':                    # expectation over the direction: -|d|^2 tr(M^T M) / (H D), M = W A^j
                ex = np.mean([-(np.linalg.norm(d, axis=1) ** 2) * np.trace((W @ M).T @ (W @ M)) / (H * D)
                              for M in Aj[:hz]], 0)
            else:
                ex = np.mean([((h_true - h) @ M.T @ W.T) ** 2 - ((h_true - h - d) @ M.T @ W.T) ** 2 for M in Aj[:hz]],
                             0).mean(-1)
            e[nm] = dict(measured=float(g.mean()), se=float(g.std(ddof=1) / np.sqrt(n)), expected=float(ex.mean()))
        res[c] = e
    return res


def stage_planted(a):
    out = Path(a.out)
    f = out / 'planted.json'
    if f.exists():
        raise FileExistsError(f)
    t0 = time.time()
    use = toy()
    blind = toy(blind=True)
    checks = []
    for c, e in use.items():
        for nm, v in e.items():
            z = abs(v['measured'] - v['expected']) / max(v['se'], 1e-15)
            checks.append(dict(case='readout uses code', cond=c, loss=nm, **v, z=z, ok=bool(z <= 3)))
    for c in ('true', 'wrong'):
        for nm, v in blind[c].items():
            checks.append(dict(case='blind readout', cond=c, loss=nm, **v, ok=bool(abs(v['measured']) <= 1e-9)))
    for nm, v in blind['random'].items():
        checks.append(dict(case='blind readout', cond='random', loss=nm, **v, note='not gated'))
    passed = all(c['ok'] for c in checks if 'ok' in c)
    doc = dict(passed=passed, checks=checks, seconds=round(time.time() - t0, 1),
               peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, script_sha256=jr._sha(__file__))
    with open(f, 'x') as fh:
        json.dump(jr._jsonable(doc), fh, indent=1)
    for c in checks:
        print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in c.items()}, flush=True)
    print('passed', passed, flush=True)
    raise SystemExit(0 if passed else 1)


# ================================================================ stage oracle
def p_rec(tag):
    return P_REC.get(tag, P_REC_DEFAULT)


def stage_oracle(a):
    from project7_retention import provenance
    from project7_retention.analysis.weights import latch as lt
    from project7_retention.policies import RandomWalk
    out = Path(a.out)
    fz, fj = out / f'oracle_{a.tag}.npz', out / f'oracle_{a.tag}.json'
    for f in (fz, fj):
        if f.exists():
            raise FileExistsError(f)
    t0 = time.time()
    tw, w, latent, lay, exp = lt.world_of(a.tag)
    oz = np.load(Path(a.latch) / f'oracle_{a.tag}.npz')
    vp, vt, vV = oz['value_path'], oz['value_t'], oz['value_V']
    sel = np.flatnonzero((vp >= lt.RECIP[0]) & (vp < p_rec(a.tag)))
    probs = RandomWalk().p[:w.A]
    O = lt.predicted_O(w, lay)
    ident = np.arange(w.N)
    cols = {k: np.full(len(sel), np.nan) for k in ('V1', 'V5', 'V_all', 'Lq1', 'Lq5', 'Lr1', 'Lr5')}
    for lo in range(lt.RECIP[0], p_rec(a.tag), a.chunk):
        m = a.chunk
        ii = np.flatnonzero((vp[sel] >= lo) & (vp[sel] < lo + m))
        if not len(ii):
            continue
        st, obs, xo, _ = lt.inputs(w, lay, lo, m)
        q, q_reset, _ = lt.oracle_predictions_O(w, probs, st[:, :lt.T1].astype(np.int64), obs, ident, O, latent)
        j, t = vp[sel[ii]] - lo, vt[sel[ii]]
        qa, ra = q[j, t], q_reset[j, t]                                     # (n, K, D)
        tg = np.stack([xo[j, t + h] for h in range(1, K_H + 1)], 1).astype(np.float64)
        dd = (qa - ra) ** 2
        cols['V1'][ii], cols['V5'][ii], cols['V_all'][ii] = dd[:, 0].mean(1), dd.mean((1, 2)), dd.mean((1, 2))
        for nm, pr in (('q', qa), ('r', ra)):
            se = ((pr - tg) ** 2).mean(2)
            cols[f'L{nm}1'][ii], cols[f'L{nm}5'][ii] = se[:, 0], se.mean(1)
        del q, q_reset
    err = np.abs(cols['V_all'] - vV[sel])
    gate = dict(max_abs_err=float(err.max()), max_V=float(vV[sel].max()),
                passed=bool(np.all(np.isfinite(cols['V_all'])) and err.max() <= 1e-6 * vV[sel].max()))
    with open(fz, 'xb') as f:
        np.savez_compressed(f, sel=sel, **{k: v for k, v in cols.items() if k != 'V_all'})
    doc = dict(tag=a.tag, n_anchors=int(len(sel)), p_rec=p_rec(a.tag), chunk=a.chunk, V_gate=gate,
               mean={k: float(np.mean(v)) for k, v in cols.items()},
               oracle_file=str(Path(a.latch) / f'oracle_{a.tag}.npz'), seconds=round(time.time() - t0, 1),
               peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, script_sha256=jr._sha(__file__),
               manifest=provenance.manifest(vars(a)))
    with open(fj, 'x') as f:
        json.dump(jr._jsonable(doc), f, indent=1, default=str)
    print(json.dumps(jr._jsonable({k: doc[k] for k in ('tag', 'n_anchors', 'V_gate', 'seconds', 'peak_rss_mb')})), flush=True)
    raise SystemExit(0 if gate['passed'] else 1)


# ================================================================ stage network
def l_half(ideal_table, tag, seed):
    d = json.loads(Path(ideal_table).read_text())
    r = [x for x in d['per_network'] if x['world'] == tag and int(x['seed']) == seed and str(x['step']) == '80000']
    if len(r) != 1:
        raise SystemExit(f'no unique L_half for {tag} s{seed}')
    return float(r[0]['L_half'])


def stage_network(a):
    import torch
    from project7_retention import provenance
    from project7_retention.analysis import causal_geometry as cg
    from project7_retention.analysis.weights import donor_patch as dp
    from project7_retention.analysis.weights import latch as lt
    torch.set_num_threads(min(4, a.threads))
    out = Path(a.out)
    pl = json.loads((out / 'planted.json').read_text())
    if not pl['passed']:
        raise SystemExit('planted check did not pass')
    oj = json.loads((out / f'oracle_{a.tag}.json').read_text())
    if not oj['V_gate']['passed']:
        raise SystemExit('oracle V gate did not pass')
    tw, w, latent, lay, exp = lt.world_of(a.tag)
    core, seed, init_sigma = lt.load(a.tag, a.checkpoint)
    (out / 'parts').mkdir(parents=True, exist_ok=True)
    fz, fj = out / 'parts' / f'{a.tag}_s{seed}.npz', out / 'parts' / f'{a.tag}_s{seed}.json'
    for f in (fz, fj):
        if f.exists():
            raise FileExistsError(f)
    t0 = time.time()
    Lh = l_half(a.ideal_table, a.tag, seed)
    oz = dict(np.load(Path(a.latch) / f'oracle_{a.tag}.npz'))
    orc = dict(np.load(out / f'oracle_{a.tag}.npz'))
    label, base, perm = oz['label'], oz['base'], oz['perm']
    H = core.rnn.cell.hidden_size
    step, readout = cg.prnn_functions(core)
    gen = torch.Generator().manual_seed(seed + 7)

    def forward(lo, m):                                       # latch.stage_network's forward (same generator order)
        st, _, xo, xa = lt.inputs(w, lay, lo, m)
        h0 = torch.rand(m, H, generator=gen) * init_sigma
        X = torch.cat([torch.from_numpy(xo), torch.from_numpy(xa)], 2)
        with torch.no_grad():
            Hc = core._forward_main_trajectory(torch.from_numpy(xo), torch.from_numpy(xa), state=h0)
        return st, X, Hc, xo, xa

    # fit pass: Q (as latch) and class means in Q coordinates
    G, Kc = int(base.max()) + 1, int(label.max()) + 1
    sums, counts = np.zeros((G, Kc, H)), np.zeros((G, Kc))
    for lo in range(lt.FIT[0], lt.FIT[1], a.chunk):
        st, X, Hc, xo, xa = forward(lo, a.chunk)
        s_ = (oz['fit_path'] >= lo) & (oz['fit_path'] < lo + a.chunk)
        p_, t_, s = oz['fit_path'][s_] - lo, oz['fit_t'][s_], oz['fit_state'][s_]
        np.add.at(sums, (base[s], label[s]), Hc[p_, t_].double().numpy())
        np.add.at(counts, (base[s], label[s]), 1)
        del Hc
    Q, n_groups = lt.subspace_K(sums, counts)
    c, ubar = class_means(sums @ Q, counts)
    # donor pass: the code magnitude at lag 1
    proj1 = []
    for lo in range(lt.DONOR[0], lt.DONOR[1], a.chunk):
        st, X, Hc, xo, xa = forward(lo, a.chunk)
        s_ = (oz['donor_path'] >= lo) & (oz['donor_path'] < lo + a.chunk) & (oz['donor_lag'] == 1)
        p_, t_, s = oz['donor_path'][s_] - lo, oz['donor_t'][s_], oz['donor_state'][s_]
        g, k = base[s], label[s]
        ok = np.isfinite(c[g, k, 0]) & np.isfinite(ubar[g, 0])
        u = Hc[p_[ok], t_[ok]].double().numpy() @ Q - ubar[g[ok]]
        proj1.append((u * unit(c[g[ok], k[ok]] - ubar[g[ok]])).sum(1))
        del Hc
    proj1 = np.concatenate(proj1)
    m1 = float(np.median(proj1)) if len(proj1) else np.nan
    degenerate = not (np.isfinite(m1) and m1 > 0)
    # recipients
    sel = orc['sel']
    vp, vt, vl, vs = oz['value_path'][sel], oz['value_t'][sel], oz['value_lag'][sel], oz['value_state'][sel]
    g_all, k_all, kw_all = base[vs], label[vs], label[perm[vs]]
    have = (np.isfinite(c[g_all, k_all, 0]) & np.isfinite(c[g_all, kw_all, 0]) & np.isfinite(ubar[g_all, 0])
            & (perm[vs] != vs))
    keep = np.flatnonzero((vl > Lh) & have)
    n_skipped = int(((vl > Lh) & ~have).sum())
    rng = np.random.default_rng([seed, 0xA1E])
    rows = {k: np.full(len(keep), np.nan) for k in
            ['L1_none', 'L5_none', 'L5_none_shift', 'dnorm', 'dnorm_full', 'code_now']
            + [f'G{h}_{c_}' for h in (1, 5) for c_ in CONDS] + [f'P{d}_{c_}' for d in range(1, DPROP + 1) for c_ in PROP_CONDS[1:]]}
    prop_err = 0.0
    kp, kt = vp[keep], vt[keep]
    for lo in range(lt.RECIP[0], p_rec(a.tag), a.chunk):
        st, X, Hc, xo, xa = forward(lo, a.chunk)
        ii = np.flatnonzero((kp >= lo) & (kp < lo + a.chunk))
        if not len(ii):
            del Hc
            continue
        p_, t_ = kp[ii] - lo, kt[ii]
        g, k, kw = g_all[keep[ii]], k_all[keep[ii]], kw_all[keep[ii]]
        h = Hc[p_, t_]
        uQ = h.double().numpy() @ Q
        rows['code_now'][ii] = ((uQ - ubar[g]) * unit(c[g, k] - ubar[g])).sum(1)
        seq = torch.from_numpy(np.stack([xa[pp, tt:tt + K_H + 1] for pp, tt in zip(p_, t_)]))
        tg = np.stack([xo[p_, t_ + j] for j in range(1, K_H + 1)], 1).astype(np.float64)
        b1, b5 = rollout_losses(step, readout, h, seq, tg, lay.obs_dim)
        rows['L1_none'][ii], rows['L5_none'][ii] = b1, b5
        sh = t_ + K_H + 1 <= T_LAST
        if sh.any():
            tg_s = np.stack([xo[p_[sh], t_[sh] + j + 1] for j in range(1, K_H + 1)], 1).astype(np.float64)
            rows['L5_none_shift'][ii[sh]] = rollout_losses(step, readout, h[sh], seq[sh], tg_s, lay.obs_dim)[1]
        mv = {}
        if not degenerate:
            mv |= moves(uQ, Q, ubar[g] + m1 * unit(c[g, k] - ubar[g]), ubar[g] + m1 * unit(c[g, kw] - ubar[g]), rng)
        mv |= {f'{n_}_full': v for n_, v in moves(uQ, Q, c[g, k], c[g, kw], rng).items()}
        rows['dnorm'][ii] = np.linalg.norm(mv['true'], axis=1) if 'true' in mv else np.nan
        rows['dnorm_full'][ii] = np.linalg.norm(mv['true_full'], axis=1)
        for c_, d in mv.items():
            l1, l5 = rollout_losses(step, readout, h + torch.from_numpy(d.astype(np.float32)), seq, tg, lay.obs_dim)
            rows[f'G1_{c_}'][ii], rows[f'G5_{c_}'][ii] = b1 - l1, b5 - l5
        # propagated: h' carried d steps with the real inputs, then the horizon-1 loss at t + d
        dmax = np.minimum(DPROP, T_LAST - 1 - t_)
        okp = dmax >= 1
        if okp.any():
            starts = np.stack([p_[okp], t_[okp]], 1)
            anchors_of = [[(r * DPROP + d - 1, int(tt) + d) for d in range(1, int(dm) + 1)]
                          for r, (tt, dm) in enumerate(zip(t_[okp], dmax[okp]))]
            idx_r = np.flatnonzero(okp)
            pconds = ['zero'] + [x for x in PROP_CONDS[1:] if x in mv]
            for c_ in pconds:
                d0 = torch.zeros_like(h[okp]) if c_ == 'zero' else torch.from_numpy(mv[c_][okp].astype(np.float32))
                got = dp.propagate_states(step, Hc, X, starts, h[okp] + d0, anchors_of)
                keys = np.array(sorted(got))
                rr, dd = keys // DPROP, keys % DPROP + 1
                pp, tt = starts[rr, 0], starts[rr, 1] + dd
                hp = torch.stack([got[int(q)][1] for q in keys])
                if c_ == 'zero':
                    prop_err = max(prop_err, float((hp - Hc[pp, tt]).abs().max()))
                    continue
                one = torch.from_numpy(np.stack([xa[p1, t1:t1 + 2] for p1, t1 in zip(pp, tt)]))
                tg1 = xo[pp, tt + 1][:, None].astype(np.float64)
                base_l = rollout_losses(step, readout, Hc[pp, tt], one, tg1, lay.obs_dim)[0]
                pat_l = rollout_losses(step, readout, hp, one, tg1, lay.obs_dim)[0]
                for d in range(1, DPROP + 1):
                    md = dd == d
                    rows[f'P{d}_{c_}'][ii[idx_r[rr[md]]]] = base_l[md] - pat_l[md]
        del Hc
    V5, V1 = orc['V5'][keep], orc['V1'][keep]
    sh = np.isfinite(rows['L5_none_shift'])
    gates = dict(propagation=dict(max_abs_err=prop_err, passed=bool(prop_err <= 1e-5)),
                 alignment=dict(L5=float(rows['L5_none'][sh].mean()), L5_shift=float(rows['L5_none_shift'][sh].mean()),
                                passed=bool(rows['L5_none'][sh].mean() < rows['L5_none_shift'][sh].mean())))
    with open(fz, 'xb') as f:
        np.savez_compressed(f, sel_index=keep, path=kp, t=kt, lag=vl[keep], state=vs[keep], V1=V1, V5=V5,
                            Lq5=orc['Lq5'][keep], Lr5=orc['Lr5'][keep], Lq1=orc['Lq1'][keep], Lr1=orc['Lr1'][keep], **rows)
    summ = summarize(rows, kp, V1, V5, orc, keep, degenerate)
    doc = dict(tag=a.tag, seed=seed, checkpoint=str(a.checkpoint), L_half=Lh, n_anchors=int(len(keep)), n_skipped=n_skipped,
               n_paths=int(len(np.unique(kp))), lag_quantiles=np.percentile(vl[keep], [10, 50, 90]).tolist(), k=int(Q.shape[1]),
               n_groups_fit=n_groups, m1=m1, n_lag1=int(len(proj1)), degenerate_primary=degenerate,
               code_full_median=float(np.nanmedian(np.linalg.norm(c - ubar[:, None], axis=2))),
               code_now_median=float(np.nanmedian(rows['code_now'])), gates=gates, summary=summ,
               seconds=round(time.time() - t0, 1), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
               script_sha256=jr._sha(__file__), manifest=provenance.manifest(vars(a)))
    with open(fj, 'x') as f:
        json.dump(jr._jsonable(doc), f, indent=1, default=str)
    print(json.dumps(jr._jsonable({k: doc[k] for k in ('tag', 'seed', 'L_half', 'n_anchors', 'n_skipped', 'm1', 'code_now_median',
                                                       'code_full_median', 'gates', 'seconds', 'peak_rss_mb')})), flush=True)
    print(json.dumps(jr._jsonable(summ), indent=0), flush=True)
    raise SystemExit(0 if all(v['passed'] for v in gates.values()) else 1)


def summarize(rows, paths, V1, V5, orc, keep, degenerate):
    """Per network: mean gains per condition and loss, V, r, S with path-bootstrap intervals."""
    s = dict(V1=float(V1.mean()), V5=float(V5.mean()), L5_none=float(np.nanmean(rows['L5_none'])),
             oracle_L5_q=float(orc['Lq5'][keep].mean()), oracle_L5_reset=float(orc['Lr5'][keep].mean()),
             oracle_realised_gain5=float((orc['Lr5'][keep] - orc['Lq5'][keep]).mean()),
             oracle_realised_gain1=float((orc['Lr1'][keep] - orc['Lq1'][keep]).mean()))
    for patch, sfx in (('primary', ''), ('full', '_full')):
        if patch == 'primary' and degenerate:
            continue
        for hz, V in ((5, V5), (1, V1)):
            cols = {c: rows[f'G{hz}_{c}{sfx}'] for c in ('true', 'wrong', 'random')} | {'V': V}
            m = {k_: float(v.mean()) for k_, v in cols.items()}
            lo_s, hi_s = boot_ci(paths, cols, specificity)
            lo_g, hi_g = boot_ci(paths, cols, lambda mm: mm['true'])
            lo_r, hi_r = boot_ci(paths, cols, lambda mm: mm['true'] / mm['V'])
            s[f'{patch}_L{hz}'] = dict(G_true=m['true'], G_true_ci=[lo_g, hi_g], G_wrong=m['wrong'], G_random=m['random'],
                                       S=specificity(m), S_ci=[lo_s, hi_s], r=m['true'] / m['V'], r_ci=[lo_r, hi_r])
    for c_ in PROP_CONDS[1:]:
        if f'P1_{c_}' in rows and np.isfinite(rows[f'P1_{c_}']).any():
            s[f'prop_{c_}'] = [float(np.nanmean(rows[f'P{d}_{c_}'])) for d in range(1, DPROP + 1)]
    return s


# ================================================================ stage aggregate
WORLDS = ('rooms_translation', 'y3_wall_n1_r1', 'y3_odour_n1_r1')


def stage_aggregate(a):
    from project7_retention.analysis.retention_l4 import _t_interval
    out = Path(a.out)
    fs, fc = out / 'summary.json', out / 'per_network.csv'
    for f in (fs, fc):
        if f.exists():
            raise FileExistsError(f)
    per, worlds = [], {}
    for tag in WORLDS:
        nets = []
        for fj in sorted((out / 'parts').glob(f'{tag}_s*.json')):
            d = json.loads(fj.read_text())
            s = d['summary']
            key = 'full_L5' if d['degenerate_primary'] else 'primary_L5'
            p = s[key]
            nets.append(dict(seed=d['seed'], S=p['S'], S_lo=p['S_ci'][0], r=p['r']))
            row = dict(world=tag, seed=d['seed'], n_anchors=d['n_anchors'], L_half=d['L_half'], m1=d['m1'],
                       degenerate_primary=d['degenerate_primary'], V5=s['V5'], V1=s['V1'], L5_none=s['L5_none'],
                       oracle_realised_gain5=s['oracle_realised_gain5'], source=str(fj))
            for pk in ('primary_L5', 'primary_L1', 'full_L5', 'full_L1'):
                if pk in s:
                    for f_ in ('G_true', 'G_wrong', 'G_random', 'S', 'r'):
                        row[f'{pk}_{f_}'] = s[pk][f_]
                    row[f'{pk}_S_lo'], row[f'{pk}_r_lo'], row[f'{pk}_r_hi'] = s[pk]['S_ci'][0], s[pk]['r_ci'][0], s[pk]['r_ci'][1]
            per.append(row)
        worlds[tag] = nets
    readings = {}
    rooms = world_reading(worlds['rooms_translation']) if len(worlds['rooms_translation']) == 3 else None
    rooms_pays = None if rooms is None else rooms['verdict'].startswith('holding would pay')
    for tag, nets in worlds.items():
        if len(nets) != 3:
            readings[tag] = dict(verdict='not testable', n=len(nets))
            continue
        rd = world_reading(nets, None if tag == 'rooms_translation' else rooms_pays)
        rows_t = [r for r in per if r['world'] == tag]
        for pk in ('primary_L5', 'primary_L1', 'full_L5', 'full_L1'):
            for f_ in ('G_true', 'S', 'r'):
                v = [r.get(f'{pk}_{f_}') for r in rows_t]
                if all(x is not None for x in v):
                    m, lo, hi = _t_interval(np.array(v, float))
                    rd[f'{pk}_{f_}'] = dict(mean=m, ci=[lo, hi])
        rd['V5_mean'] = float(np.mean([r['V5'] for r in rows_t]))
        readings[tag] = rd
    doc = dict(registration=str(out / 'registration.json'), readings=readings, rooms_positive_reference_passed=rooms_pays,
               per_network=per, script_sha256=jr._sha(__file__))
    jr._write(fc, per)
    with open(fs, 'x') as f:
        json.dump(jr._jsonable(doc), f, indent=1)
    print(json.dumps(jr._jsonable(readings), indent=1), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=('planted', 'oracle', 'network', 'aggregate'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag')
    ap.add_argument('--checkpoint')
    ap.add_argument('--latch', default=str(LATCH))
    ap.add_argument('--ideal-table', default=str(LATCH / 'ideal' / 'ideal_table.json'))
    ap.add_argument('--chunk', type=int, default=40, help='paths per chunk; must divide 400 (oracle: 20)')
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args(argv)
    dict(planted=stage_planted, oracle=stage_oracle, network=stage_network, aggregate=stage_aggregate)[a.stage](a)


if __name__ == '__main__':
    main()
