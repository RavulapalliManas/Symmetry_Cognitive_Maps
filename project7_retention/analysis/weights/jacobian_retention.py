#!/usr/bin/env python3
"""Dynamical half-life of the side code: decay of a side perturbation under the linearised hidden update along
held-out trajectories, per network, compared with the causal and decoding half-lives (Q1 of the weights brief,
21 November 2026). No training. Outputs only under --out (never overwritten).

Definitions.
  step         h_s = F(x_s, h_{s-1}), the network's own cell with zero noise (causal_geometry.prnn_functions);
               x_s = [view_s, act_s], exactly the input of pRNN_th._forward_main_trajectory at step s.
  J_s          dF/dh at (x_s, h_{s-1}) (forward-mode autodiff of the cell, torch.func.jvp).
  anchor       a value-set or zero-set anchor of causal_geometry's oracle stage: held-out path p, step t,
               oracle side lag l (steps since the last observation that tells twin states apart). Its cue step
               is c = t - l; G = J_t ... J_{c+1} (l factors) maps a perturbation of h_c to h_t.
  subspace S   orthonormal (H, k): side1, sidek, posk, randk_0..randk_{N_RAND-1}, fitted and drawn exactly as
               causal_geometry.stage_network does (same fit pass, same generator order).
  gain         amplitude a_S = ||S^T G S||_F / sqrt(k) (1 at l = 0 by definition); energy e_S = a_S^2;
               total t_S = ||G S||_F / sqrt(k) (the perturbation wherever it goes).
  curve        per causal lag bin (stage2_retention.BINS, lag >= 1, at least MIN_SPLIT anchors): mean gain.
  T_rel        causal_geometry.half_life_rel on the curve: the lag where the curve falls to half of its first
               reported bin (the definition of the causal and decoding half-lives). inf: censored.
  T_abs        stage2_retention.half_lag on the curve with the point (lag 0, gain 1) prepended: the lag where the
               gain falls to half of the injected perturbation.
  reported     a half-life is reported only if T_abs >= 1 (the perturbation keeps half its amplitude for one step);
               otherwise 'none' (no slow mode along S).

Stages (usage: jacobian_retention.py STAGE --out DIR ...):
  groundtruth  known-answer cases: (a) linear networks with the L5 trained cue-mode gain b, (b) tanh RNNs with a
               planted slow mode, (c) nulls without a slow mode along the probe. DIR/groundtruth.json; exit 1 if
               any case misses its known half-life by more than 10% or a null reports a half-life.
  network      one checkpoint -> DIR/parts/s<seed>_<tag>_{curves.csv,anchors.npz,spectrum.json,provenance.json}
  aggregate    DIR/q1_per_network.csv, DIR/q1_summary.json (comparison with the verdict files)

Peak memory, stated before the run (one network per process, 4 threads):
  groundtruth: at most 40 paths x 200 steps x 500 units x 8 B = 32 MB of states, propagation rows 40 x 500 x 8 B;
    L5 mode records read one ensemble file at a time (240 x 20,001 x 3 x 4 B = 58 MB). Bound 0.4 GB.
  network: the causal fit pass (one batch of 100 store paths, 40 MB; running sums 500 x 500 x 8 B); one chunk of
    100 held-out paths: states 100 x 200 x 500 x 4 B = 40 MB, views 12 MB; propagation rows at most
    (anchors of one chunk, about 400) x d (at most 1 + 3 x 16 + 5 x 16 = 129) x 500 x 4 B = 103 MB, two copies;
    the d x d projections of one chunk's anchors (at most about 400 x 113^2 x 8 B = 41 MB at k = 16), reduced per
    chunk to 3 gains per subspace: kept 37,000 x 25 x 4 B = 4 MB; the stage refuses k > 16; spectrum: W and its eigenvectors 500 x 500 x 16 B = 4 MB,
    mean Jacobian from about 2% of value anchors in batches of 10 (jacfwd intermediates about 250 MB); torch 350 MB. Bound 1.0 GB.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

N_RAND = 5                  # random k-dimensional control subspaces (causal_geometry's randk_0 .. randk_4)
K_LIMIT = 16                # refuse larger sidek (memory bound above)
TOL = 0.10                  # ground truth: relative error allowed
SLOW_MIN = 1.0              # T_abs below this: no half-life reported
N_SLOW = 10                 # slow eigenvectors of W (by modulus) for the overlap
T1 = 200


def _rss():
    msg = f'peak rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB'
    print(time.strftime('%H:%M:%S'), msg, flush=True)
    return msg


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ================================================================ propagation
def jvp_rows(step, x, h, v):
    """Row-wise J(x_i, h_i) v_i for a row-independent step(x (m, in), h (m, H)) -> (m, H)."""
    import torch
    with torch.no_grad():
        return torch.func.jvp(lambda hh: step(x, hh), (h,), (v,))[1]


def propagate(step, Hs, Xs, h_init, path, t, lag, Q):
    """Jacobian products from each anchor's cue step to the anchor, applied to the columns of Q.

    Hs (n, T, H) states h_0..h_{T-1}; Xs (n, T, in) inputs, h_s = step(x_s, h_{s-1}); h_init (n, H) = h_{-1}.
    Anchors (path, t, lag) index into Hs; cue c = t - lag >= 0. Q (H, d) torch tensor.
    Returns M (m, d, d) = Q^T G Q and N2 (m, d) = column squared norms of G Q, numpy float64, in anchor order.
    Anchors sharing (path, cue) share one propagation; all groups advance in lockstep."""
    import torch
    path, t, lag = (np.asarray(v, int) for v in (path, t, lag))
    m, d = len(path), Q.shape[1]
    M, N2 = np.full((m, d, d), np.nan), np.full((m, d), np.nan)
    cue = t - lag
    if (cue < 0).any() or (lag < 1).any():
        raise ValueError('every anchor needs lag >= 1 and a cue step >= 0')
    keys, inv = np.unique(np.stack([path, cue], 1), axis=0, return_inverse=True)
    inv = inv.ravel()
    gmax = np.zeros(len(keys), int)
    np.maximum.at(gmax, inv, lag)
    P = Q.T.unsqueeze(0).repeat(len(keys), 1, 1)                      # (G, d, H): rows are propagated columns
    by_off = {}
    for i, (g, l_) in enumerate(zip(inv, lag)):
        by_off.setdefault(int(l_), []).append((i, g))
    Qt = Q.to(P.dtype)
    for tau in range(1, int(gmax.max()) + 1):
        act = np.flatnonzero(gmax >= tau)
        p_, s_ = torch.from_numpy(keys[act, 0]), torch.from_numpy(keys[act, 1] + tau)
        hprev = torch.where((s_ >= 1)[:, None], Hs[p_, (s_ - 1).clamp_min(0)], h_init[p_])
        x = Xs[p_, s_]
        act = torch.from_numpy(act)
        rows = P[act].reshape(-1, P.shape[2])
        P[act] = jvp_rows(step, x.repeat_interleave(d, 0), hprev.repeat_interleave(d, 0), rows).reshape(len(act), d, -1)
        for i, g in by_off.get(tau, ()):
            Pg = P[g]                                                 # (d, H)
            M[i] = (Pg @ Qt).T.double().numpy()                       # M[a, b] = Q_a^T G Q_b
            N2[i] = (Pg.double() ** 2).sum(1).numpy()
    return M, N2


def block_gains(M, N2, cols):
    """Amplitude, energy and total gains of the subspace made of columns `cols` (list of int)."""
    cols = np.asarray(cols)
    k = len(cols)
    sub = M[:, cols][:, :, cols]
    e = (sub ** 2).sum((1, 2)) / k
    return dict(a=np.sqrt(e), e=e, t=np.sqrt(N2[:, cols].sum(1) / k))


def half_lives(lag_mean, curve):
    """(T_rel, T_abs) of a gain curve over lag-bin means (see the module docstring)."""
    from project5_symmetry.analysis import stage2_retention as s2
    from project7_retention.analysis import causal_geometry as cg
    x, y = np.asarray(lag_mean, float), np.asarray(curve, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if not len(x):
        return np.nan, np.nan
    t_abs = float(s2.half_lag(np.r_[0.0, x], np.r_[1.0, y]))
    return float(cg.half_life_rel(x, y)), t_abs


def reported(t_rel, t_abs, slow_min=SLOW_MIN):
    """The half-life to report: T_rel if T_abs >= slow_min, else NaN ('none': no slow mode)."""
    return t_rel if (np.isposinf(t_abs) or (np.isfinite(t_abs) and t_abs >= slow_min)) else np.nan


def binned_curve(lag, g, min_split, bins=None):
    """Per causal lag bin (lag >= 1, >= min_split anchors): lag mean, mean gain, n."""
    from project7_retention.analysis import causal_geometry as cg
    bins = bins if bins is not None else cg.bins()
    lag = np.asarray(lag)
    out = []
    for lo, hi in bins:
        if lo < 1:
            continue
        mk = (lag >= lo) & (lag <= hi)
        if mk.sum() >= min_split:
            out.append((float(lag[mk].mean()), float(np.mean(g[mk])), int(mk.sum()), lo, hi))
    return out


# ================================================================ spectra
def real_basis(vecs, tol=1e-8):
    """Orthonormal real basis of the span of complex eigenvectors (columns): real and imaginary parts."""
    R = np.concatenate([vecs.real, vecs.imag], 1)
    U, s, _ = np.linalg.svd(R, full_matrices=False)
    return U[:, s > tol * s.max()]


def slow_overlap(A, subspaces, n_slow=N_SLOW):
    """Eigenvalue moduli of A (descending) and, per named subspace (H, k), the share of its squared norm inside
    the real span of A's n_slow eigenvectors of largest modulus; chance = dim(span) / H."""
    w, V = np.linalg.eig(A)
    o = np.argsort(-np.abs(w))
    E = real_basis(V[:, o[:n_slow]])
    ov = {nm: float(np.linalg.norm(E.T @ Q) ** 2 / Q.shape[1]) for nm, Q in subspaces.items()}
    return dict(moduli=np.abs(w[o]).tolist(), top=[[float(w[i].real), float(w[i].imag)] for i in o[:n_slow]],
                span_dim=int(E.shape[1]), chance=float(E.shape[1] / A.shape[0]), overlap=ov)


def mean_jacobian(step, X, Hprev, batch=10):
    """Mean of the full Jacobians dF/dh over rows (X, Hprev), and the per-state leading modulus."""
    import torch
    Js, lead = None, []
    for b in range(0, len(X), batch):
        x, h = X[b:b + batch], Hprev[b:b + batch]
        with torch.no_grad():
            J = torch.func.vmap(torch.func.jacfwd(lambda hh, xx: step(xx[None], hh[None])[0]))(h, x).double()
        Js = J.sum(0) if Js is None else Js + J.sum(0)
        lead += [float(np.abs(np.linalg.eigvals(j)).max()) for j in J.numpy()]
    return (Js / len(X)).numpy(), np.asarray(lead)


# ================================================================ ground truth
def tanh_net(H, lam_slow, r_fast, n_in, u_scale, rng, n_slow=1, probe_fast=False):
    """W = sum_i lam v_i v_i^T + P R P (P projects out the slow directions; R Gaussian, spectral radius r_fast of
    P R P); returns (step, W, U, probe Q (H, n_slow)). probe_fast: probe a fast direction inside P instead."""
    import torch
    Vs, _ = np.linalg.qr(rng.standard_normal((H, n_slow + 1)))
    v, f = Vs[:, :n_slow], Vs[:, n_slow:]
    P = np.eye(H) - v @ v.T
    R = P @ rng.standard_normal((H, H)) @ P
    rho = np.abs(np.linalg.eigvals(R)).max()
    W = lam_slow * v @ v.T + R * (r_fast / rho)
    U = rng.standard_normal((H, n_in)) * u_scale
    Wt, Ut = torch.from_numpy(W), torch.from_numpy(U)

    def step(x, h):
        return torch.tanh(x @ Ut.T + h @ Wt.T)
    return step, W, U, torch.from_numpy(f if probe_fast else v)


def simulate(step, n, T, n_in, H, rng, x_scale=1.0):
    import torch
    X = torch.from_numpy(rng.standard_normal((n, T, n_in)) * x_scale)
    h = torch.zeros(n, H, dtype=torch.float64)
    hs = []
    for s in range(T):
        h = step(X[:, s], h)
        hs.append(h)
    return torch.stack(hs, 1), X, torch.zeros(n, H, dtype=torch.float64)


def cue_anchors(n, T, cues, max_lag):
    """Anchors (path, t, lag) for every path, every cue step in `cues` and lags 1..max_lag (t < T)."""
    p, t, l_ = [], [], []
    for i in range(n):
        for c in cues:
            for l in range(1, max_lag + 1):
                if c + l < T:
                    p.append(i); t.append(c + l); l_.append(l)
    return np.array(p), np.array(t), np.array(l_)


def estimate(step, Hs, X, h0, anc, Q, min_split=1):
    M, N2 = propagate(step, Hs, X, h0, *anc, Q)
    g = block_gains(M, N2, list(range(Q.shape[1])))['a']
    cur = binned_curve(anc[2], g, min_split)
    x, y = [c[0] for c in cur], [c[1] for c in cur]
    t_rel, t_abs = half_lives(x, y)
    return dict(T_rel=t_rel, T_abs=t_abs, T_reported=reported(t_rel, t_abs), curve=[[a, b] for a, b in zip(x, y)])


def known_exponential(lam, ref_lag=1.0):
    """Known (T_rel, T_abs) of an amplitude curve lam^l normalised at the first bin (lag mean ref_lag)."""
    th = np.log(2) / np.log(1 / lam)
    return ref_lag + th, th


def gt_case(name, step, H, n_in, lam, Q, rng, n=20, T=200, cues=(5,), max_lag=120, x_scale=1.0, slow=True):
    Hs, X, h0 = simulate(step, n, T, n_in, H, rng, x_scale)
    est = estimate(step, Hs, X, h0, cue_anchors(n, T, cues, max_lag), Q)
    row = dict(case=name, lam=lam, H=H) | est
    if slow:
        k_rel, k_abs = known_exponential(lam)
        row |= dict(known_T_rel=k_rel, known_T_abs=k_abs, err_rel=abs(est['T_rel'] / k_rel - 1),
                    err_abs=abs(est['T_abs'] / k_abs - 1))
        row['passed'] = bool(row['err_rel'] <= TOL and row['err_abs'] <= TOL)
    else:
        row['passed'] = bool(not np.isfinite(est['T_reported']))
    return row


def l5_linear(b, n_hidden=16, scale=0.1, rng=None):
    """Linear network of L5 ('aligned' init layout): unit 0 holds the cue mode with recurrent gain b and is
    decoupled from the other units, whose recurrent weights are N(0, scale^2 / n_hidden) (theory.minimal.rnn
    init_weights; their trained values were not saved). step(x, h) = h W^T + x Wx^T."""
    import torch
    Wh = rng.standard_normal((n_hidden, n_hidden)) * scale / np.sqrt(n_hidden)
    Wh[0, :], Wh[:, 0] = 0, 0
    Wh[0, 0] = b
    Wx = rng.standard_normal((n_hidden, 4)) * scale / np.sqrt(n_hidden)
    Wt, Wxt = torch.from_numpy(Wh), torch.from_numpy(Wx)

    def step(x, h):
        return h @ Wt.T + x @ Wxt.T
    Q = torch.zeros(n_hidden, 1, dtype=torch.float64)
    Q[0, 0] = 1
    return step, Q


def stage_groundtruth(a):
    import glob
    from project7_retention import provenance
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / 'groundtruth.json'
    if f.exists():
        raise FileExistsError(f'{f} exists; a result is never overwritten')
    t0 = time.time()
    rng = np.random.default_rng(20261121)
    rows = []
    # (a) L5: every aligned-init network whose final cue-mode gain b gives a half-life of 2..10 steps (T = 16)
    bs = []
    for fn in sorted(glob.glob(str(Path(a.l5) / 'ens_*.npz'))):
        d = np.load(fn)
        b = d['mode'][:, -1, 1].astype(float)
        bs += [(Path(fn).name, int(i), float(b[i])) for i in np.flatnonzero((b >= 0.71) & (b <= 0.93))]
        del d
    for fn, i, b in bs:
        step, Q = l5_linear(b, rng=rng)
        r = gt_case(f'L5 {fn}[{i}]', step, 16, 4, b, Q, rng, n=4, T=16, cues=(0,), max_lag=15)
        rows.append(r)
    # (b) tanh, planted slow mode, small input drive (tanh' within 1% of 1) and moderate drive
    for lam in (0.9, 0.95, 0.97):
        step, W, U, Q = tanh_net(500, lam, 0.3, 5, 0.005, rng)
        rows.append(gt_case(f'tanh planted lam={lam}', step, 500, 5, lam, Q, rng))
    step, W, U, Q = tanh_net(500, 0.95, 0.3, 5, 0.005, rng, n_slow=2)
    rows.append(gt_case('tanh planted lam=0.95, k=2', step, 500, 5, 0.95, Q, rng))
    # (c) nulls: no slow mode at all; a slow mode exists but the probe is a fast direction
    step, W, U, Q = tanh_net(500, 0.4, 0.4, 5, 0.005, rng)
    rows.append(gt_case('null: spectral radius 0.4', step, 500, 5, None, Q, rng, slow=False))
    step, W, U, Q = tanh_net(500, 0.97, 0.3, 5, 0.005, rng, probe_fast=True)
    rows.append(gt_case('null: slow mode 0.97, probe fast direction', step, 500, 5, None, Q, rng, slow=False))
    passed = all(r['passed'] for r in rows)
    doc = dict(passed=passed, n_cases=len(rows), n_l5=len(bs), tol=TOL, slow_min=SLOW_MIN, cases=rows,
               seconds=round(time.time() - t0, 1), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
               script_sha256=_sha(__file__), manifest=provenance.manifest(vars(a)))
    with open(f, 'x') as fh:
        json.dump(_jsonable(doc), fh, indent=1)
    for r in rows:
        print(r['case'], 'T_rel', r['T_rel'], 'known', r.get('known_T_rel'), 'T_abs', r['T_abs'], 'known', r.get('known_T_abs'),
              'reported', r['T_reported'], 'passed', r['passed'], flush=True)
    print('ALL PASSED' if passed else 'FAILED', flush=True)
    raise SystemExit(0 if passed else 1)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return 'inf' if np.isposinf(x) else (None if not np.isfinite(x) else float(x))
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# ================================================================ one network
def subspaces_like_causal(core, seed, a, tab, n_cells, hb):
    """causal_geometry.stage_network's subspaces: same fit pass, same generator, same draw order."""
    from project7_retention.analysis import causal_geometry as cg
    sums, counts, cov, n_all = cg.fit_pass(core, a.store, a.r2, seed, a.fit_paths, tab, n_cells, hb)   # noqa: F841
    sub = cg.fit_subspaces(sums, counts, cov, n_all)
    H = core.rnn.cell.hidden_size
    rng = np.random.default_rng([seed, 0xCA05A1])
    cg.random_subspaces(rng, H, 1, cg.N_RANDOM)                           # rand1 draws (kept for the order)
    randk = cg.random_subspaces(rng, H, sub['k'], cg.N_RANDOM)
    named = {'side1': sub['side1'], 'sidek': sub['sidek'], 'posk': sub['posk']}
    named |= {f'randk_{i}': randk[i] for i in range(N_RAND)}
    ok = (counts >= cg.MIN_CELL).all(1)
    m = sums[ok] / counts[ok][..., None]
    sub['sep'] = float(np.mean((m[:, 1] - m[:, 0]) @ sub['side1'][:, 0]))   # mean A-to-B distance along side1
    return sub, named, n_all


ALPHAS = (0.01, 0.25, 0.5, 1.0, 2.0)


def finite_response(step, Hs, Xs, path, t, lag, sign, delta, Qk, side1):
    """Nonlinear propagation of a finite displacement: h_c + sign * delta (delta (H,) torch) at each anchor's cue
    step c = t - lag, then the network's own steps with the real inputs. Returns per anchor r1 = side1^T (h'_t - h_t)
    / (side1^T sign delta) and rk = ||Qk^T (h'_t - h_t)|| / ||Qk^T delta||, numpy float64."""
    import torch
    path, t, lag, sign = (np.asarray(v) for v in (path, t, lag, sign))
    cue = t - lag
    keys, inv = np.unique(np.stack([path, cue], 1), axis=0, return_inverse=True)
    inv = inv.ravel()
    gsign = np.zeros(len(keys)); gsign[inv] = sign
    gmax = np.zeros(len(keys), int)
    np.maximum.at(gmax, inv, lag)
    kp, kc = torch.from_numpy(keys[:, 0]), torch.from_numpy(keys[:, 1])
    hp = Hs[kp, kc] + torch.from_numpy(gsign).to(Hs.dtype)[:, None] * delta[None]
    d1, dk = float(side1 @ delta), float(torch.linalg.norm(Qk.T @ delta))
    r1, rk = np.full(len(path), np.nan), np.full(len(path), np.nan)
    by_off = {}
    for i, (g, l_) in enumerate(zip(inv, lag)):
        by_off.setdefault(int(l_), []).append((i, g))
    with torch.no_grad():
        for tau in range(1, int(gmax.max()) + 1):
            act = torch.from_numpy(np.flatnonzero(gmax >= tau))
            hp[act] = step(Xs[kp[act], kc[act] + tau], hp[act])
            for i, g in by_off.get(tau, ()):
                diff = hp[g] - Hs[kp[g], kc[g] + tau]
                r1[i] = float(side1 @ diff) / (gsign[g] * d1)
                rk[i] = float(torch.linalg.norm(Qk.T @ diff)) / dk
    return r1, rk


def stage_finite(a):
    """Exploratory (not registered): finite displacement toward the other room along side1, of size alpha x the
    mean A-to-B distance along side1 (ALPHAS), on the value anchors; nonlinear forward with the real inputs.
    alpha 0.01 checks the linear result of stage network. Writes parts/s<seed>_<tag>_finite.csv and
    _finite.json. Peak memory: stage network's fit pass and one chunk (about 0.8 GB); bound 1.2 GB."""
    import torch
    from project7_retention import provenance
    from project7_retention.analysis import causal_geometry as cg
    from project7_retention.analysis import retention_l4 as r4
    from project7_retention.analysis import side_retention as sr
    from project7_retention.training import bridge
    torch.set_num_threads(min(4, a.threads))
    out = Path(a.out)
    world, _ = r4.heldout_world('rooms_translation')
    core, seed, kind, ck, init_sigma, ident = cg.load_network(a.checkpoint, world)
    files = {k: out / 'parts' / f's{seed}_{a.tag}_finite.{k}' for k in ('csv', 'json')}
    for f in files.values():
        if f.exists():
            raise FileExistsError(f'{f} exists; a result is never overwritten')
    hb = r4.Heartbeat(out / f'heartbeat_finite_s{seed}_{a.tag}.txt')
    t0 = time.time()
    odir = Path(a.oracle_dir)
    orc = dict(np.load(odir / 'oracle_anchors.npz'))
    ometa = json.loads((odir / 'oracle_anchors.json').read_text())
    perm, tab = cg.twin_perm(world)
    lay = bridge.layout(world)
    H = core.rnn.cell.hidden_size
    n_cells = int(tab['loc'][tab['label'] >= 0, 0].max() + 1) * sr.WIDTH
    sub, named, n_all = subspaces_like_causal(core, seed, a, tab, n_cells, hb)
    side1 = torch.from_numpy(sub['side1'][:, 0].astype(np.float32))
    Qk = torch.from_numpy(sub['sidek'].astype(np.float32))
    step, _ = cg.prnn_functions(core)
    vp, vt, vl = orc['value_path'], orc['value_t'], orc['value_lag']
    need_all = set(int(p) for p in np.concatenate([orc[f'{s}_path'] for s in ('value', 'zero', 'donor')]))
    R1 = {al: np.full(len(vp), np.nan) for al in ALPHAS}
    RK = {al: np.full(len(vp), np.nan) for al in ALPHAS}
    side_mismatch = 0
    gen = torch.Generator().manual_seed(seed + 7)
    n_paths = int(ometa['paths'])
    for lo in range(0, n_paths, a.chunk):
        m = min(a.chunk, n_paths - lo)
        if not any(j in need_all for j in range(lo, lo + m)):
            continue
        h0 = torch.rand(m, H, generator=gen) * init_sigma
        idx = np.flatnonzero((vp >= lo) & (vp < lo + m))
        if not len(idx):
            continue
        st, _, views, act = heldout_inputs(world, lay, lo, m)
        X = torch.cat([torch.from_numpy(views[:, :act.shape[1]]), torch.from_numpy(act)], 2)
        with torch.no_grad():
            Hc = core._forward_main_trajectory(torch.from_numpy(views[:, :T1]), torch.from_numpy(act), state=h0)
        pp, tt, ll = vp[idx] - lo, vt[idx], vl[idx]
        lab = tab['label'][st[pp, tt]]
        labc = tab['label'][st[pp, tt - ll]]
        side_mismatch += int(((labc >= 0) & (labc != lab)).sum())
        sign = np.where(lab == 0, 1.0, -1.0)                                  # side1 points from A (0) to B (1)
        for al in ALPHAS:
            r1, rk = finite_response(step, Hc, X, pp, tt, ll, sign, side1 * float(al * sub['sep']), Qk, side1)
            R1[al][idx], RK[al][idx] = r1, rk
        del Hc, views, act, X
        hb.beat(f'finite {lo + m}/{n_paths} held-out paths')
    rows, summ = [], dict(seed=seed, tag=a.tag, k=sub['k'], sep=sub['sep'], side_mismatch=side_mismatch)
    for al in ALPHAS:
        for nm, g in (('r1', R1[al]), ('rk', RK[al])):
            cur = binned_curve(vl, g, cg.MIN_SPLIT)
            x, y = [c[0] for c in cur], [c[1] for c in cur]
            t_rel, t_abs = half_lives(x, y)
            summ[f'{nm}_a{al}_T_rel'], summ[f'{nm}_a{al}_T_abs'] = t_rel, t_abs
            rows += [dict(seed=seed, tag=a.tag, alpha=al, measure=nm, lo=c[3], hi=c[4], lag_mean=c[0], mean=c[1], n=c[2])
                     for c in cur]
    _write(files['csv'], rows)
    doc = summ | dict(checkpoint=str(a.checkpoint), checkpoint_sha256=_sha(a.checkpoint), script_sha256=_sha(__file__),
                      seconds=round(time.time() - t0, 1), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                      manifest=provenance.manifest(vars(a)))
    with open(files['json'], 'x') as f:
        json.dump(_jsonable(doc), f, indent=1, default=str)
    hb.beat('done', force=True)
    print(json.dumps(_jsonable({kk: v for kk, v in summ.items() if 'T_' in kk and 'r1' in kk} | dict(sep=sub['sep'],
                                mismatch=side_mismatch, peak_rss_mb=doc['peak_rss_mb']))), flush=True)


def stage_network(a):
    import torch
    from project7_retention import provenance
    from project7_retention.analysis import causal_geometry as cg
    from project7_retention.analysis import retention_l4 as r4
    from project7_retention.analysis import side_retention as sr
    from project7_retention.training import bridge
    torch.set_num_threads(min(4, a.threads))
    out = Path(a.out)
    world, _ = r4.heldout_world('rooms_translation')
    core, seed, kind, ck, init_sigma, ident = cg.load_network(a.checkpoint, world)
    (out / 'parts').mkdir(parents=True, exist_ok=True)
    files = {k: out / 'parts' / f's{seed}_{a.tag}_{k}' for k in ('curves.csv', 'anchors.npz', 'spectrum.json', 'provenance.json')}
    for f in files.values():
        if f.exists():
            raise FileExistsError(f'{f} exists; a result is never overwritten')
    hb = r4.Heartbeat(out / f'heartbeat_s{seed}_{a.tag}.txt')
    t0 = time.time()
    odir = Path(a.oracle_dir)
    orc = dict(np.load(odir / 'oracle_anchors.npz'))
    ometa = json.loads((odir / 'oracle_anchors.json').read_text())
    if ometa['spec_hash'] != world.spec_hash():
        raise SystemExit('the oracle anchors are not of this world')
    perm, tab = cg.twin_perm(world)
    lay = bridge.layout(world)
    H = core.rnn.cell.hidden_size
    n_cells = int(tab['loc'][tab['label'] >= 0, 0].max() + 1) * sr.WIDTH
    sub, named, n_all = subspaces_like_causal(core, seed, a, tab, n_cells, hb)
    k = sub['k']
    if k > K_LIMIT:
        raise SystemExit(f'sidek has k = {k} > {K_LIMIT}: memory bound exceeded')
    names = list(named)
    cols, Qcols, c0 = {}, [], 0
    for nm in names:
        cols[nm] = list(range(c0, c0 + named[nm].shape[1]))
        c0 += named[nm].shape[1]
        Qcols.append(named[nm])
    Qall = np.concatenate(Qcols, 1)
    Qt = torch.from_numpy(Qall.astype(np.float32))
    d = Qall.shape[1]
    hb.beat(f'subspaces fitted, k = {k}, d = {d}, {_rss()}', force=True)
    step, _ = cg.prnn_functions(core)
    # ---- anchors (value and zero sets), the same held-out forward as stage network (chunks, generator, skips)
    sets = {s: dict(path=orc[f'{s}_path'], t=orc[f'{s}_t'], lag=orc[f'{s}_lag']) for s in ('value', 'zero')}
    need = {}
    for s, dd in sets.items():
        for i, (p, t) in enumerate(zip(dd['path'], dd['t'])):
            need.setdefault(int(p), []).append((s, i))
    need_all = set(int(p) for p in np.concatenate([orc[f'{s}_path'] for s in ('value', 'zero', 'donor')]))
    keys = [(nm, q) for nm in names for q in ('a', 'e', 't')] + [('side1_signed', 'a')]
    Gs = {s: {kq: np.full(len(sets[s]['path']), np.nan, np.float32) for kq in keys} for s in sets}
    gen = torch.Generator().manual_seed(seed + 7)
    n_paths = int(ometa['paths'])
    step_check, jac_X, jac_H, n_skip = 0.0, [], [], 0
    jrng = np.random.default_rng([seed, 0x1AC0])
    for lo in range(0, n_paths, a.chunk):
        m = min(a.chunk, n_paths - lo)
        if not any(j in need_all for j in range(lo, lo + m)):        # stage network skips these chunks before its draw
            continue
        h0 = torch.rand(m, H, generator=gen) * init_sigma
        here = [(j, s, i) for j in range(lo, lo + m) for s, i in need.get(j, ())]
        if not here:
            continue
        st, _, views, act = heldout_inputs(world, lay, lo, m)
        X = torch.cat([torch.from_numpy(views[:, :act.shape[1]]), torch.from_numpy(act)], 2)
        with torch.no_grad():
            Hc = core._forward_main_trajectory(torch.from_numpy(views[:, :T1]), torch.from_numpy(act), state=h0)
            if lo == min(need_all) // a.chunk * a.chunk:                # the step function reproduces the forward
                hh = h0
                for s_ in range(X.shape[1]):
                    hh = step(X[:, s_], hh)
                    step_check = max(step_check, float((hh - Hc[:, s_]).abs().max()))
        for s in sets:
            idx = [i for j, s_, i in here if s_ == s]
            if not idx:
                continue
            idx = np.asarray(idx)
            pp = sets[s]['path'][idx] - lo
            Mi, Ni = propagate(step, Hc, X, h0, pp, sets[s]['t'][idx], sets[s]['lag'][idx], Qt)
            for nm in names:                                          # reduce per chunk: d x d is not kept
                for q, g in block_gains(Mi, Ni, cols[nm]).items():
                    Gs[s][(nm, q)][idx] = g
            Gs[s][('side1_signed', 'a')][idx] = Mi[:, cols['side1'][0], cols['side1'][0]]
            del Mi, Ni
        # states for the mean Jacobian: value anchors of this chunk, a fixed random share
        vi = [i for j, s_, i in here if s_ == 'value']
        for i in vi:
            if jrng.random() < a.jac_share:
                p_, t_ = int(sets['value']['path'][i] - lo), int(sets['value']['t'][i])
                jac_X.append(X[p_, t_].clone()); jac_H.append((Hc[p_, t_ - 1] if t_ > 0 else h0[p_]).clone())   # clones: a view would keep the chunk alive
        del Hc, views, act, X
        hb.beat(f'propagation {lo + m}/{n_paths} held-out paths, {_rss()}', force=lo == 0)
    if step_check > 1e-5:
        raise SystemExit(f'the step function differs from the network forward by {step_check}')
    for s in sets:
        n_skip += int(np.isnan(Gs[s][('sidek', 'a')]).sum())
    if n_skip:
        raise SystemExit(f'{n_skip} anchors were not propagated')
    # ---- gains and curves
    rows, summ = [], dict(seed=seed, tag=a.tag, k=k)
    for s in ('value', 'all'):
        lag = sets['value']['lag'] if s == 'value' else np.concatenate([sets['value']['lag'], sets['zero']['lag']])
        pick = lambda kq: (Gs['value'][kq] if s == 'value' else np.concatenate([Gs['value'][kq], Gs['zero'][kq]])).astype(np.float64)  # noqa: E731
        gains = {nm: {q: pick((nm, q)) for q in ('a', 'e', 't')} for nm in names}
        gains['side1_signed'] = dict(a=pick(('side1_signed', 'a')))
        for q in ('a', 'e', 't'):
            gains[f'randk_mean'] = gains.get('randk_mean', {})
            gains['randk_mean'][q] = np.mean([gains[f'randk_{i}'][q] for i in range(N_RAND)], 0)
        gains['sidek_minus_randk'] = dict(a=gains['sidek']['a'] - gains['randk_mean']['a'])
        for nm, gq in gains.items():
            for q, g in gq.items():
                cur = binned_curve(lag, g, cg.MIN_SPLIT)
                x, y = [c[0] for c in cur], [c[1] for c in cur]
                t_rel, t_abs = half_lives(x, y)
                summ[f'{s}_{nm}_{q}_T_rel'], summ[f'{s}_{nm}_{q}_T_abs'] = t_rel, t_abs
                summ[f'{s}_{nm}_{q}_T_reported'] = reported(t_rel, t_abs)
                for c in cur:
                    rows.append(dict(seed=seed, tag=a.tag, set=s, subspace=nm, gain=q, lo=c[3], hi=c[4], lag_mean=c[0],
                                     mean=c[1], n=c[2]))
    # ---- spectra: W and the mean Jacobian along the value anchors' trajectories
    hb.beat(f'propagation done, {_rss()}', force=True)
    W = core.rnn.cell.weight_hh.detach().double().numpy()
    spec = dict(W=slow_overlap(W, named))
    if jac_X:
        Jm, lead = mean_jacobian(step, torch.stack(jac_X), torch.stack(jac_H))
        spec['J_mean'] = slow_overlap(Jm, named)
        spec['J_mean']['n_states'] = len(jac_X)
        spec['J_state_leading_modulus'] = dict(median=float(np.median(lead)), p10=float(np.percentile(lead, 10)),
                                               p90=float(np.percentile(lead, 90)))
        hb.beat(f'mean Jacobian done, {_rss()}', force=True)
        spec['J_mean_quadratic'] = {nm: float(np.trace(Q.T @ Jm @ Q) / Q.shape[1]) for nm, Q in named.items()}
    spec['W_quadratic'] = {nm: float(np.trace(Q.T @ W @ Q) / Q.shape[1]) for nm, Q in named.items()}
    spec['W_in_norm'] = {nm: float(np.linalg.norm(Q.T @ core.rnn.cell.weight_ih.detach().double().numpy()) / np.sqrt(Q.shape[1]))
                         for nm, Q in named.items()}
    with open(files['anchors.npz'], 'xb') as f:
        np.savez_compressed(f, **{f'{s}_{nm}_{q}': v for s in Gs for (nm, q), v in Gs[s].items()},
                            columns=json.dumps(cols))
    _write(files['curves.csv'], rows)
    with open(files['spectrum.json'], 'x') as f:
        json.dump(_jsonable(spec), f)
    prov = dict(summ, checkpoint=str(a.checkpoint), checkpoint_sha256=_sha(a.checkpoint), kind=kind, **ident,
                fit_states=n_all, cells_used=sub['cells_used'], step_check_maxdiff=step_check,
                n_value=len(sets['value']['path']), n_zero=len(sets['zero']['path']),
                oracle_sha256=_sha(odir / 'oracle_anchors.npz'), script_sha256=_sha(__file__),
                seconds=round(time.time() - t0, 1), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                manifest=provenance.manifest(vars(a)))
    with open(files['provenance.json'], 'x') as f:
        json.dump(_jsonable(prov), f, indent=1, default=str)
    hb.beat('done', force=True)
    print(json.dumps(_jsonable({kk: v for kk, v in summ.items() if kk.startswith('value_side') or kk in ('seed', 'k')}
                               | dict(step_check=step_check, peak_rss_mb=prov['peak_rss_mb'], seconds=prov['seconds']))), flush=True)


def heldout_inputs(world, lay, lo, m):
    from project7_retention.analysis import causal_geometry as cg
    return cg.heldout_inputs(world, lay, lo, m)


def _write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


VERDICTS = {'M5': ('causal_rooms_20261120/confirm_rules_exploratory.json', range(20, 28)),
            'store': ('causal_cohortA_store_20261121/cohortA_fig2_store_verdicts.json', range(28, 33))}
Q1_KEYS = {'T_dyn': 'value_sidek_a', 'T_dyn_energy': 'value_sidek_e', 'T_dyn_minus_rand': 'value_sidek_minus_randk_a',
           'T_dyn_side1': 'value_side1_a', 'T_dyn_total': 'value_sidek_t', 'T_dyn_all': 'all_sidek_a',
           'T_randk': 'value_randk_mean_a', 'T_posk': 'value_posk_a'}


def delta_interval(t_dyn, t_c, t_d):
    """delta_i = |log(T_dyn/T_causal)| - |log(T_dyn/T_dec)| over networks with finite values: mean, 95% t-interval
    and the registered reading (below 0: closer to causal; above 0: closer to decoding)."""
    from project7_retention.analysis import causal_geometry as cg
    t, c, d = (np.asarray(v, float) for v in (t_dyn, t_c, t_d))
    ok = np.isfinite(t) & np.isfinite(c) & np.isfinite(d) & (t > 0)
    dl = np.abs(np.log(t[ok] / c[ok])) - np.abs(np.log(t[ok] / d[ok]))
    m, lo, hi = cg.t_interval(dl) if ok.sum() >= 2 else (np.nan,) * 3
    read = 'closer to causal' if hi < 0 else 'closer to decoding' if lo > 0 else 'not discriminated'
    return dict(mean=m, lo=lo, hi=hi, n=int(ok.sum()), reading=read if np.isfinite(lo) else 'not computable', values=dl.tolist())


def stage_aggregate(a):
    from project7_retention.analysis import causal_geometry as cg
    out = Path(a.out)
    res_root = Path(a.results_root)
    fcsv, fjs = out / 'q1_per_network.csv', out / 'q1_summary.json'
    for f in (fcsv, fjs):
        if f.exists():
            raise FileExistsError(f'{f} exists; a result is never overwritten')
    ref = {}
    for arm, (rel, seeds) in VERDICTS.items():
        doc = json.loads((res_root / rel).read_text())
        for n in doc['networks']:
            ref[int(n['seed'])] = dict(arm=arm, T_causal=float(n['half_causal_sidek']), T_dec=float(n['half_decode']),
                                       source=str(res_root / rel))
    rows = []
    for tag in ('trained', 'step0'):
        for f in sorted((out / 'parts').glob(f's*_{tag}_provenance.json')):
            p = json.loads(f.read_text())
            s = int(p['seed'])
            cur = list(csv.DictReader(open(out / 'parts' / f's{s}_{tag}_curves.csv')))
            lagmax = max(float(r['lag_mean']) for r in cur if r['set'] == 'value' and r['subspace'] == 'sidek' and r['gain'] == 'a')
            fl = lambda v: np.inf if v == 'inf' else (np.nan if v is None else float(v))  # noqa: E731
            row = dict(seed=s, tag=tag, arm=ref.get(s, {}).get('arm'), k=p['k'], censor_lag=lagmax,
                       T_causal=ref.get(s, {}).get('T_causal', np.nan), T_dec=ref.get(s, {}).get('T_dec', np.nan))
            for nm, key in Q1_KEYS.items():
                row[nm] = fl(p.get(f'{key}_T_reported'))
                row[nm + '_rel'] = fl(p.get(f'{key}_T_rel'))
                row[nm + '_abs'] = fl(p.get(f'{key}_T_abs'))
            sp = json.loads((out / 'parts' / f's{s}_{tag}_spectrum.json').read_text())
            for A in ('W', 'J_mean'):
                if A in sp:
                    row[f'{A}_mod1'] = sp[A]['moduli'][0]
                    row[f'{A}_mod10'] = sp[A]['moduli'][9]
                    row[f'{A}_chance'] = sp[A]['chance']
                    for nm in ('sidek', 'side1', 'posk'):
                        row[f'{A}_ov_{nm}'] = sp[A]['overlap'][nm]
                    row[f'{A}_ov_randk'] = float(np.mean([sp[A]['overlap'][f'randk_{i}'] for i in range(N_RAND)]))
            row['J_state_lead_median'] = sp.get('J_state_leading_modulus', {}).get('median', np.nan)
            row['source'] = str(f)
            rows.append(row)
    tr = [r for r in rows if r['tag'] == 'trained']
    summ = dict(registration=str(out / 'q1_registration.json'), n_trained=len(tr), comparisons={})
    for nm in Q1_KEYS:
        if nm in ('T_randk', 'T_posk'):
            continue
        for arm, sel, mn in (('pooled', tr, cg.MIN_NETS), ('M5', [r for r in tr if r['arm'] == 'M5'], cg.MIN_NETS),
                             ('store', [r for r in tr if r['arm'] == 'store'], 5)):
            t = [r[nm] for r in sel]
            z = [r['censor_lag'] for r in sel]
            e = {}
            for rk in ('T_causal', 'T_dec'):
                v = cg.clock_verdict(t, z, [r[rk] for r in sel], min_nets=mn)
                e[rk] = v
            e['delta'] = delta_interval(t, [r['T_causal'] for r in sel], [r['T_dec'] for r in sel])
            e['n_none'] = int(np.sum(~np.isfinite(t) & ~np.isinf(np.asarray(t, float))))
            e['median'] = float(np.nanmedian(np.where(np.isinf(t), np.nan, t))) if np.isfinite(t).any() else np.nan
            summ['comparisons'][f'{nm}|{arm}'] = e
    _write(fcsv, rows)
    with open(fjs, 'x') as f:
        json.dump(_jsonable(summ), f, indent=1)
    for k_, e in summ['comparisons'].items():
        print(k_, 'median', e['median'], 'none', e['n_none'], '| vs causal:', e['T_causal']['verdict'],
              e['T_causal'].get('log_ratio_mean'), '| vs decoding:', e['T_dec']['verdict'], e['T_dec'].get('log_ratio_mean'),
              '| delta:', e['delta']['reading'], e['delta']['mean'], flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=('groundtruth', 'network', 'aggregate', 'finite'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--l5', default=str(Path.home() / 'symm/results/project7/L5_20261119/full_aligned'))
    ap.add_argument('--checkpoint')
    ap.add_argument('--tag', default='trained')
    ap.add_argument('--oracle-dir', default=str(Path.home() / 'symm/results/project7/causal_rooms_20261120'))
    ap.add_argument('--store', default=str(Path.home() / 'symm/scratch/p7_side_inputs/data/compartment/translation'))
    ap.add_argument('--r2', default=str(Path.home() / 'symm/results/project7/side_retention_20261118_r2'))
    ap.add_argument('--fit-paths', type=int, default=2_000)
    ap.add_argument('--chunk', type=int, default=100)
    ap.add_argument('--jac-share', type=float, default=0.02)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--results-root', default=str(Path.home() / 'symm/results/project7'))
    a = ap.parse_args(argv)
    dict(groundtruth=stage_groundtruth, network=stage_network, aggregate=stage_aggregate, finite=stage_finite)[a.stage](a)


if __name__ == '__main__':
    main()
