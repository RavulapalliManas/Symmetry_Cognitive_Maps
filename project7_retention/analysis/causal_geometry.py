#!/usr/bin/env python3
"""Causal use of the retained `side` code in the 8 translated-room networks: ablation and patching of the
hidden state along fitted subspaces, then the network's own 5-step rollout. No training. Pre-registration:
predictions/L_causal_rooms.json (written before any network was intervened on).

Question. When the hidden state is changed along the side subspace only, does the rollout prediction
change as the ideal observer says it should, while position-related predictions stay put?

Definitions (per anchor = one held-out path p and one step t, 0 <= t < 195):
  rollout      the network's prediction of views t+1..t+5 from h_t (pRNN_th._rollout_from_anchors:
               zero view input, the action inputs act[t+1..t+5]); `rollout` reimplements it for a batch
               of anchors with their own actions; the network stage checks it against the original.
  E            squared error of a rollout, mean over the 5 horizons and 147 pixels (as net_errors).
  oracle q     the ideal observer's prediction of the same views under the rollout conditioning of
               retention_l4.rollout_errors (views up to t, speed bits of actions t..t+j-1, headings of
               states t+1..t+j). q from the filter belief b_t; q_reset from b_t reset on `side`
               (oracle._reset, w = p_t L_t, the reset of retention_l4.rollout_errors); q_twin from b_t
               with every side state's mass moved to its twin (same cell and heading, other side).
  V            mean over horizons and pixels of (q - q_reset)^2: the expected excess loss of an observer
               that forgets side at t, under the network's conditioning. Units of every ablation result.
  dq           q_twin - q: the change in the ideal prediction if the agent were in the other room.
  lag          oracle side `lag_discriminating` (secondary clock: steps since the last observation that
               tells twin states apart), the clock of the 16-step decoding half-life (L3).
  eligible     side cell (label A or B), oracle bound on side >= 0.99, lag >= 1.
  value set    eligible and V > VALUE_EPS. zero set: eligible and V <= VALUE_EPS.

Subspaces, fitted on training paths only (the store, first --fit-paths paths in collect_side's order,
L3's eligible rule with the r2 oracle record: side cell, silent, bound >= 0.99, lag >= 0):
  cell         the twin-shared local cell (side_retention.side_tables loc, the paper's cell).
  mu           mean over cells of the per-cell midpoints (mean_A,c + mean_B,c) / 2 (balanced).
  side1        the pooled difference of means: mean over cells of (mean_B,c - mean_A,c), unit length.
  sidek        top-k left singular vectors of the per-cell differences (cells x units), k the smallest
               number reaching 90% of their summed squared norm, capped at K_MAX.
  pos1, posk   top 1 or k principal directions of the per-cell midpoints (position code shared by twins).
  rand         isotropic random orthonormal subspaces (QR of a Gaussian), N_RANDOM draws per dimension.
  ract1        random directions drawn from N(0, Sigma), Sigma the activity covariance of the fit states
               (variance-matched random, secondary).
Interventions on h_t (Q orthonormal, d columns):
  ablate       h - (h - mu) Q Q^T  (mean ablation: the subspace coordinates set to the balanced mean).
  patch        h + (h_donor - h) Q Q^T  (the subspace coordinates taken from the donor).
  donor        twin: a held-out state of the twin state (same cell and heading, other side), same lag
               bin, from the donor paths (the first --donor-paths held-out paths, disjoint from the
               recipient paths). same: a state of the recipient's own state, same lag bin, donor paths.
  full         the whole state replaced by the twin donor's (ceiling of a patch).
Outcomes (ratio of sums over anchors; the aggregate stage forms the registered contrasts):
  R(c)         sum(E_c - E_none) / sum(V) on value anchors: 1 = all of side's predictive value lost.
  Z(c)         mean(E_c - E_none) on zero anchors / mean(V) on value anchors (same units).
  F(c)         sum((p_c - p_none) . dq) / sum(dq . dq) on value anchors with a twin donor: fraction of the
               oracle's A-to-B difference that the patched rollout reproduces (1 = full switch).
  OFF(c)       mean squared prediction change on the components with |dq| <= DQ_TOL (no oracle change).

Stages (usage: causal_geometry.py STAGE --out DIR ...; no stage overwrites a file):
  oracle     held-out paths -> DIR/oracle_anchors.npz (+ .json): the value, zero and donor anchor sets
             with V, lag, bound and (value set) dq. Oracle only, no network.
  network    one checkpoint -> DIR/parts/s<seed>_{bins.csv,anchors.npz,provenance.json}
  aggregate  DIR/causal_per_network.csv, causal_by_lag.csv, causal_summary.json (registered verdicts)
  alive      heartbeat check (retention_l4.stage_alive)

Peak memory, stated before the run (one world and one network per process, 4 threads):
  oracle: per chunk of 40 paths, beliefs 3 x 40 x 200 x 400 x 8 B = 77 MB, rollout rows 7,800 x 400 x 8 B
    = 25 MB (about 6 live), q, q_reset, q_twin 3 x 7,800 x 5 x 147 x 8 B = 138 MB, oracle.run on side
    about 100 MB; kept: value set dq at most 17 bins x quota 1,500 x 735 x 4 B = 75 MB. Bound 0.8 GB.
  network: kept hidden states (value + zero + donor sets) at most (2 x 25,500 + 24,000) x 500 x 4 B
    = 150 MB, targets and dq of the value set 2 x 25,500 x 735 x 4 B = 150 MB, targets of the zero set
    75 MB; one rollout batch of 2,000 anchors x 6 x 500 x 4 B, negligible; per-anchor outcomes
    51,000 x 110 conditions x 4 B = 22 MB; the fit pass holds one batch of 100 store paths
    (40 MB) and running sums (500 x 500 x 8 B); torch 350 MB. Bound 1.0 GB.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

K = 5                       # rollout horizons (pRNN_th k)
T_READ = 195                # anchors per path (200 actions - k)
T1 = 200                    # states per path the oracle reads (targets up to t + 5 = 199)
BOUND_MIN = 0.99
VALUE_EPS = 1e-12
DQ_TOL = 1e-9
K_MAX = 16
SIDEK_ENERGY = 0.90
N_RANDOM = 20
MIN_CELL = 20               # fit states per (cell, side) before a cell enters the fit
MIN_SPLIT = 200             # anchors a lag bin needs per network before it is reported (L3 count rule)
DONOR_CAP = 4               # donor states kept per (state, lag bin)
PRIMARY_LAGS = (1, 30)      # pooled lag range of the registered primary outcome (stage2 bins 1..10, 11-15, 16-20, 21-30)
SEI = 0.1                   # smallest effect of interest (same as L4's drho4 threshold)


def bins():
    from project5_symmetry.analysis import stage2_retention as s2
    return s2.BINS


def bin_of(lag):
    lows = np.array([lo for lo, _ in bins()])
    return np.searchsorted(lows, np.asarray(lag), side='right') - 1


# ================================================================ subspaces and interventions
def orthonormal(M):
    """Orthonormal basis (H, d) of the columns of M (H, d) by QR, sign-fixed (diag(R) >= 0)."""
    q, r = np.linalg.qr(np.asarray(M, float))
    return q * np.where(np.diag(r) < 0, -1.0, 1.0)


def fit_subspaces(sums, counts, cov_sum, cov_n, k_max=K_MAX, energy=SIDEK_ENERGY, min_cell=MIN_CELL):
    """Subspaces from per-(cell, side) running sums. sums (C, 2, H), counts (C, 2), cov_sum (H, H) = sum of
    h h^T and cov_n with the plain sum in sums. Returns dict: mu (H,), side1, pos1 (H, 1), sidek, posk
    (H, k), k, Sigma (H, H) activity covariance, cells_used, energy curve, and the cosine between side1 and
    the pos subspaces."""
    ok = (counts >= min_cell).all(1)
    if ok.sum() < 2:
        raise ValueError('fewer than 2 cells hold both sides')
    m = sums[ok] / counts[ok][..., None]                     # (C', 2, H)
    diff = m[:, 1] - m[:, 0]
    mid = 0.5 * (m[:, 0] + m[:, 1])
    mu = mid.mean(0)
    side1 = diff.mean(0)
    side1 = (side1 / np.linalg.norm(side1))[:, None]
    U, s, _ = np.linalg.svd(diff.T, full_matrices=False)
    cum = np.cumsum(s ** 2) / (s ** 2).sum()
    k = int(min(k_max, np.searchsorted(cum, energy) + 1, len(s)))
    sidek = U[:, :k]
    Up, sp, _ = np.linalg.svd((mid - mu).T, full_matrices=False)
    pos1, posk = Up[:, :1], Up[:, :k]
    tot = cov_sum.shape[0]
    mean_all = sums.sum((0, 1)) / cov_n
    Sigma = cov_sum / cov_n - np.outer(mean_all, mean_all)
    return dict(mu=mu, side1=side1, sidek=sidek, pos1=pos1, posk=posk, k=k, Sigma=Sigma, cells_used=int(ok.sum()),
                energy=cum[:min(len(cum), 32)].tolist(), H=tot,
                cos_side1_pos1=float(abs(side1[:, 0] @ pos1[:, 0])),
                cos_side1_posk=float(np.linalg.norm(posk.T @ side1[:, 0])),
                sidek_posk_overlap=float(np.linalg.norm(sidek.T @ posk) ** 2 / k))


def random_subspaces(rng, H, d, n, Sigma=None):
    """n orthonormal (H, d) bases: isotropic (Sigma None) or drawn from N(0, Sigma) then orthonormalised."""
    out = []
    L = None
    if Sigma is not None:
        w, V = np.linalg.eigh(Sigma)
        L = V * np.sqrt(np.clip(w, 0, None))
    for _ in range(n):
        g = rng.standard_normal((H, d))
        out.append(orthonormal(L @ g if L is not None else g))
    return out


def ablate(h, Q, mu):
    """Mean ablation: h - (h - mu) Q Q^T. h (m, H), Q (H, d), mu (H,)."""
    return h - ((h - mu) @ Q) @ Q.T


def patch(h, h_donor, Q):
    """h + (h_donor - h) Q Q^T: the subspace coordinates of h replaced by the donor's."""
    return h + ((h_donor - h) @ Q) @ Q.T


# ================================================================ the rollout and the outcomes
def prnn_functions(core):
    """(step, readout) of a pRNN_th: step(x, h) one cell update with zero noise, readout(h) the outlayer."""
    import torch
    H = core.rnn.cell.hidden_size

    def step(x, h):
        return core.rnn.cell(x, torch.zeros(len(h), H, dtype=h.dtype), (h, 0))[0]
    return step, core.outlayer


def rollout(step, readout, h0, act_seq, obs_dim):
    """Predictions (m, K, D) of horizons 1..K from anchor states h0 (m, H) with act_seq (m, K + 1, act_dim)
    = act[p, t .. t + K]: horizon j uses the action input act[t + j] and a zero view input, as
    pRNN_th._rollout_from_anchors. torch tensors in, torch tensor out."""
    import torch
    h, out = h0, []
    zeros = torch.zeros(len(h0), obs_dim, dtype=h0.dtype)
    for j in range(1, act_seq.shape[1]):
        h = step(torch.cat([zeros, act_seq[:, j]], 1), h)
        out.append(readout(h))
    return torch.stack(out, 1)


def excess_ratio(E_c, E_none, V):
    """R = sum(E_c - E_none) / sum(V) (NaN when sum(V) = 0)."""
    s = float(np.sum(V))
    return float(np.sum(np.asarray(E_c, float) - E_none)) / s if s > 0 else np.nan


def patch_fraction(dp, dq):
    """F = sum(dp . dq) / sum(dq . dq) over anchors; dp, dq (m, ...)."""
    den = float(np.sum(dq * dq))
    return float(np.sum(dp * dq)) / den if den > 0 else np.nan


def half_life_rel(lag_mean, d):
    """First lag (linear interpolation between bin means) where d / d[first finite bin] falls below 0.5
    (stage2_retention.half_lag on the normalised curve). NaN if the first value is not positive."""
    from project5_symmetry.analysis import stage2_retention as s2
    x, y = np.asarray(lag_mean, float), np.asarray(d, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(y) == 0 or y[0] <= 0:
        return np.nan
    return float(s2.half_lag(x, y / y[0]))


def t_interval(v, level=0.95):
    from project7_retention.analysis.retention_l4 import _t_interval
    return _t_interval(v, level)


def verdict_present(lo, hi, sei=SEI):
    """Registered rule: 'present' if the interval lies above 0; 'no useful effect' if it lies inside
    (-sei, sei); else 'inconclusive'."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return 'not computable'
    if lo > 0:
        return 'present'
    if lo > -sei and hi < sei:
        return 'no useful effect'
    return 'inconclusive'


CLOCK_BAND = 1.5            # same clock: causal / decoding half-life within a factor of 1.5
MIN_NETS = 6                # networks a verdict or a per-bin median needs


def clock_verdict(half_causal, censor_lag, half_decode, band=CLOCK_BAND, min_nets=MIN_NETS):
    """Registered comparison of the causal half-life with the decoding half-life, per network. A causal
    half-life of inf is censored: it exceeds the network's last reported lag (censor_lag). NaN: no curve.
      longer     causal (or its censoring lag) > band x decoding in >= min_nets networks
      shorter    causal < decoding / band in >= min_nets networks
      same       >= min_nets finite ratios, at most 1 censored, and the 95% t-interval of log(causal / decoding)
                 inside (-ln band, ln band)
    else inconclusive; fewer than min_nets networks with a finite or censored value: not computable."""
    c, z, d = (np.asarray(x, float) for x in (half_causal, censor_lag, half_decode))
    fin, cen = np.isfinite(c) & np.isfinite(d) & (d > 0), np.isinf(c) & np.isfinite(d) & (d > 0)
    out = dict(n_finite=int(fin.sum()), n_censored=int(cen.sum()))
    if fin.sum() + cen.sum() < min_nets:
        return out | dict(verdict='not computable')
    ratio = np.where(fin, c / np.where(d > 0, d, 1), np.nan)
    longer = (fin & (ratio > band)) | (cen & (z / np.where(d > 0, d, 1) > band))
    shorter = fin & (ratio < 1 / band)
    m, lo, hi = t_interval(np.log(ratio[fin])) if fin.sum() >= 2 else (np.nan,) * 3
    out |= dict(n_longer=int(longer.sum()), n_shorter=int(shorter.sum()), log_ratio_mean=m, log_ratio_lo=lo, log_ratio_hi=hi)
    if longer.sum() >= min_nets:
        return out | dict(verdict='different clock: causal longer')
    if shorter.sum() >= min_nets:
        return out | dict(verdict='different clock: causal shorter')
    if fin.sum() >= min_nets and cen.sum() <= 1 and lo > -np.log(band) and hi < np.log(band):
        return out | dict(verdict='same clock')
    return out | dict(verdict='inconclusive')


# ================================================================ the oracle
def twin_perm(world):
    """Permutation of the N states: twin (other side, same cell and heading) on side states, identity elsewhere."""
    from project7_retention.analysis import side_retention as sr
    tab = sr.side_tables(world)
    return np.where(tab['twin'] >= 0, tab['twin'], np.arange(world.N)), tab


def oracle_predictions(W, probs, S, obs, perm, horizon=K, n_anchor=T_READ, latent='side'):
    """Ideal-observer rollout predictions under the network's conditioning (retention_l4.rollout_errors):
    q, q_reset, q_twin, each (n, n_anchor, horizon, D), the targets y (n, n_anchor, horizon, D) and the
    filter posterior on `latent` (n, T1, K_latent)."""
    from project7_retention.pomdp import oracle
    n, T = S.shape
    N = W.N
    probs = np.ascontiguousarray(np.broadcast_to(np.asarray(probs, float), (N, W.A)))
    P = W.policy_matrix(probs)
    PT, TT = P.T.tocsr(), [Ta.T.tocsr() for Ta in W.transition]
    chans = [W.channels[c] for c in sorted(W.channels) if c in obs]
    sp_ch, hd_ch = W.action_channels['speed'], W.channels['hd']
    O = W.channels['vision'].mean()
    p = np.empty((T, N)); p[0] = W.start
    for t in range(T - 1):
        p[t + 1] = PT @ p[t]
    tab = oracle._tables(W.latents[latent])
    b = np.empty((n, T, N)); Lt = np.empty((n, T, N))
    pred = np.broadcast_to(W.start, (n, N))
    la = np.stack([sp_ch.likelihood(obs['speed'][:, t]) for t in range(T - 1)], 1)
    for t in range(T):
        L = np.prod([c.likelihood(obs[c.name][:, t]) for c in chans], axis=0)
        bt = pred * L
        bt /= bt.sum(1, keepdims=True)
        b[:, t], Lt[:, t] = bt, L
        if t < T - 1:
            pred = oracle._predict(TT, PT, probs, bt, la[:, t])
    post = (b.reshape(-1, N) @ np.eye(W.latents[latent].K)[W.latents[latent].label]).reshape(n, T, -1)
    A = n_anchor
    rows_t, rows_p = np.tile(np.arange(A), n), np.repeat(np.arange(n), A)
    hdl = np.stack([hd_ch.likelihood(obs['hd'][:, t]) for t in range(T)], 1)

    def roll(q0):
        q, out = q0, []
        for j in range(1, horizon + 1):
            q = oracle._predict(TT, PT, probs, q, la[rows_p, rows_t + j - 1])
            q = q * hdl[rows_p, rows_t + j]
            q /= q.sum(1, keepdims=True)
            out.append(q @ O)
        return np.stack(out, 1).reshape(n, A, horizon, -1)

    B0 = b[:, :A].reshape(-1, N)
    w = (p[:A][None] * Lt[:, :A]).reshape(-1, N)
    q = roll(B0)
    q_reset = roll(oracle._reset(B0, tab, w))
    q_twin = roll(B0[:, perm])
    y = np.stack([O[S[:, j:j + A]] for j in range(1, horizon + 1)], 2)
    return q, q_reset, q_twin, y, post


def take_quota(mask, lag, filled, quota):
    """Steps of one path that enter a set, in step order, until their lag bin holds `quota` (in place)."""
    keep = []
    for i in np.flatnonzero(mask):
        b = bin_of(lag[i])
        if filled[b] < quota:
            filled[b] += 1
            keep.append(i)
    return np.asarray(keep, int)


def heldout_inputs(world, lay, lo, m):
    """Held-out paths lo..lo+m-1 (bridge.paths, key (HELDOUT_STREAM,)): states (m, 201), oracle obs over
    T1 steps, network views (m, 201, 147) float32 and action inputs (m, 200, act_dim)."""
    from project7_retention.training import bridge
    st, ac = bridge.paths(world, m, T1, (bridge.HELDOUT_STREAM,), start=lo)
    o = world.observe(st, ac, bridge.HELDOUT_STREAM, batch=0)
    obs = {k: (v[:, :T1] if k in world.channels else v[:, :T1 - 1]) for k, v in o.items()}
    enc = bridge.encode(world, lay, st, ac, bridge.HELDOUT_STREAM, 0)
    if enc['extra'] is not None or enc['u8'] is None:
        raise SystemExit('the layout is not 147 views plus SpeedHD')
    views = enc['u8'].astype(np.float32) * np.float32(1 / 255)
    if np.abs(views - world.channels['vision'].mean()[st]).max() > 1e-6:
        raise SystemExit('encoded views differ from the view table')
    return st, obs, views, enc['act']


def stage_oracle(a):
    from project7_retention import provenance
    from project7_retention.analysis import retention_l4 as r4
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import oracle
    from project7_retention.training import bridge
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fz, fj = out / 'oracle_anchors.npz', out / 'oracle_anchors.json'
    for f in (fz, fj):
        if f.exists():
            raise FileExistsError(f'{f} exists; a result is never overwritten')
    hb = r4.Heartbeat(out / 'heartbeat_oracle.txt')
    world, _ = r4.heldout_world('rooms_translation')
    perm, tab = twin_perm(world)
    lay = bridge.layout(world)
    probs = RandomWalk().p[:world.A]
    nb = len(bins())
    filled = dict(value=np.zeros(nb, int), zero=np.zeros(nb, int))
    keep = {s: dict(path=[], t=[], state=[], lag=[], bound=[], V=[]) for s in ('value', 'zero', 'donor')}
    keep['value']['dq'] = []
    donor_n = {}
    counts = {s: np.zeros(nb, int) for s in ('value', 'zero', 'donor')}
    checks = dict(post_maxdiff=0.0, twin_involution=bool(np.array_equal(perm[perm], np.arange(world.N))))
    t0 = time.time()
    for lo in range(0, a.paths, a.chunk):
        m = min(a.chunk, a.paths - lo)
        st, obs, _, _ = heldout_inputs(world, lay, lo, m)
        S = st[:, :T1].astype(np.int64)
        res = oracle.run(world, probs, S, obs, latents=['side'], ks=(1,))['side']
        q, q_reset, q_twin, _, post = oracle_predictions(world, probs, S, obs, perm)
        checks['post_maxdiff'] = max(checks['post_maxdiff'], float(np.abs(post - res['post']).max()))
        V = ((q - q_reset) ** 2).mean((2, 3))
        lag = res['lag_discriminating'][:, :T_READ].astype(int)
        bound = res['bound'][:, :T_READ]
        Sa = S[:, :T_READ]
        elig = (tab['label'][Sa] >= 0) & (bound >= BOUND_MIN) & (lag >= 1)
        for i in range(m):
            j = lo + i
            if j < a.donor_paths:
                for t in np.flatnonzero(elig[i]):
                    key = (int(Sa[i, t]), int(bin_of(lag[i, t])))
                    counts['donor'][key[1]] += 1
                    if donor_n.get(key, 0) < DONOR_CAP:
                        donor_n[key] = donor_n.get(key, 0) + 1
                        for f, v in (('path', j), ('t', t), ('state', key[0]), ('lag', lag[i, t]), ('bound', bound[i, t]), ('V', V[i, t])):
                            keep['donor'][f].append(v)
                continue
            for s, mk in (('value', elig[i] & (V[i] > VALUE_EPS)), ('zero', elig[i] & (V[i] <= VALUE_EPS))):
                counts[s] += np.bincount(bin_of(lag[i][mk]), minlength=nb)
                ks = take_quota(mk, lag[i], filled[s], a.quota)
                for f, v in (('path', np.full(len(ks), j)), ('t', ks), ('state', Sa[i, ks]), ('lag', lag[i, ks]),
                             ('bound', bound[i, ks]), ('V', V[i, ks])):
                    keep[s][f].append(np.asarray(v))
                if s == 'value' and len(ks):
                    keep[s]['dq'].append((q_twin[i, ks] - q[i, ks]).astype(np.float32))
        del q, q_reset, q_twin, res, post
        hb.beat(f'{lo + m}/{a.paths} paths, value {filled["value"].sum()}, zero {filled["zero"].sum()}')
        if (lo // a.chunk) % 25 == 0:
            print(f'{time.strftime("%H:%M:%S")} {lo + m}/{a.paths} paths {time.time() - t0:.0f} s', flush=True)
    arr = {}
    for s, d in keep.items():
        for f, v in d.items():
            if s == 'donor':
                arr[f'{s}_{f}'] = np.asarray(v)
            else:
                arr[f'{s}_{f}'] = np.concatenate(v) if v else np.zeros((0,) + ((K, 147) if f == 'dq' else ()))
    with open(fz, 'xb') as f:
        np.savez_compressed(f, **arr)
    doc = dict(world='rooms_translation', spec_hash=world.spec_hash(), paths=a.paths, donor_paths=a.donor_paths,
               chunk=a.chunk, quota=a.quota, bins=[list(b) for b in bins()],
               counts_before_quota={s: c.tolist() for s, c in counts.items()},
               kept={s: np.bincount(bin_of(arr[f'{s}_lag']), minlength=nb).tolist() for s in keep},
               value_V_sum_by_bin=np.bincount(bin_of(arr['value_lag']), weights=arr['value_V'], minlength=nb).tolist(),
               checks=checks, seconds=round(time.time() - t0, 1), sha256=_sha(fz), script_sha256=_sha(__file__),
               peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
               manifest=provenance.manifest(vars(a)))
    with open(fj, 'x') as f:
        json.dump(r4._jsonable(doc), f, indent=1, default=str)
    hb.beat('done', force=True)
    print(json.dumps(r4._jsonable({k: doc[k] for k in ('counts_before_quota', 'kept', 'checks', 'seconds', 'peak_rss_mb')})), flush=True)


# ================================================================ one network
def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


MATCHED_ARM = dict(hidden=500, k=5, room_weight=0.0, n_steps=80000)     # trainer networks M5 accepts (cohort A)


def load_network(path, world):
    """(core, seed, kind, ck, init_sigma, ident) for a translated-room network: the paper's j3_comp networks
    (meta 'mode' translation) or a trainer network of the matched arm (config.json: the world's spec hash,
    500 units, k 5, report weight 0, 80,000 updates; MATCHED_ARM). init_sigma is the initial-state scale the
    network was trained with (meta or config 'hidden_init_sigma')."""
    from project7_retention.analysis import retention_l4 as r4
    core, seed, kind, ck = r4.model_and_inputs(path, world)
    if kind == 'paper':
        if ck['meta'].get('mode') != 'translation':
            raise SystemExit('not a translated-room paper network')
        return core, seed, kind, ck, float(ck['meta']['hidden_init_sigma']), dict(step=ck.get('step'))
    cfg = json.loads((Path(path).parent / 'config.json').read_text())
    bad = {k_: cfg.get(k_) for k_, v in MATCHED_ARM.items() if cfg.get(k_) is None or float(cfg[k_]) != float(v)}
    if bad or cfg.get('spec_hash') != world.spec_hash():
        raise SystemExit(f'{path}: not the matched arm {MATCHED_ARM}: {bad}')
    return core, seed, kind, ck, float(cfg['hidden_init_sigma']), dict(
        step=ck.get('step'), config_hash=cfg.get('config_hash'), source=cfg.get('source'), init=cfg.get('init'))


def fit_pass(core, store, r2, seed, n_paths, tab, n_cells, hb=None, sample_cap=0):
    """Running sums over the training store (first n_paths in collect_side's order and batches): per
    (local cell, side) sums and counts of h on L3's eligible steps, and sum of h h^T over those steps.
    sample_cap > 0 also keeps the first sample_cap eligible states per (cell, side) and returns them as a
    fifth element (states, cells) for the position decoder of stage extras."""
    import torch
    from project5_symmetry.analysis import stage2_retention as s2
    from project7_retention.analysis import side_retention as sr
    rec = np.load(Path(r2) / 'oracle_store_paths.npz')
    state, bound, lagd = rec['state'], rec['bound'], rec['lag_discriminating']
    ds = s2.LazyTrajectoryDataset(store)
    torch.manual_seed(seed)
    order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))[:n_paths]
    Ta = ds[0][1].shape[0]
    T = Ta - core.k
    H = core.rnn.cell.hidden_size
    sums, counts = np.zeros((n_cells, 2, H)), np.zeros((n_cells, 2))
    cov, n_all = np.zeros((H, H)), 0
    cell_of = np.where(tab['label'] >= 0, tab['loc'][:, 0] * sr.WIDTH + tab['loc'][:, 1], -1)
    kept, Xs, ys_ = np.zeros((n_cells, 2), int), [], []
    with torch.no_grad():
        for b in range(0, len(order), 100):
            ids = [int(j) for j in order[b:b + 100]]
            items = [ds[j] for j in ids]
            O = torch.stack([it[0][:Ta] for it in items]); A = torch.stack([it[1] for it in items])
            Hb = core._forward_main_trajectory(O, A)[:, :T].numpy().astype(np.float64)
            for (obs, act, pos, hd), h, j in zip(items, Hb, ids):
                p, hdn = pos.numpy().astype(int), hd.numpy().astype(int)
                S = tab['sid'][p[:T, 0], p[:T, 1], hdn[:T]]
                if not np.array_equal(S, state[j]):
                    raise SystemExit(f'store path {j}: states differ from the r2 oracle record')
                mk = sr.eligible(tab, S, bound[j], lagd[j].astype(int), 'all')
                c, s = cell_of[S[mk]], tab['label'][S[mk]]
                np.add.at(sums, (c, s), h[mk])
                np.add.at(counts, (c, s), 1)
                cov += h[mk].T @ h[mk]
                n_all += int(mk.sum())
                if sample_cap:
                    for i, ci, si in zip(np.flatnonzero(mk), c, s):
                        if kept[ci, si] < sample_cap:
                            kept[ci, si] += 1
                            Xs.append(h[i].astype(np.float32)); ys_.append(ci)
            if hb:
                hb.beat(f'fit pass {b + len(ids)}/{len(order)} store paths')
    if sample_cap:
        return sums, counts, cov, n_all, (np.array(Xs), np.array(ys_))
    return sums, counts, cov, n_all


def stage_network(a):
    import torch
    from project7_retention import provenance
    from project7_retention.analysis import retention_l4 as r4
    from project7_retention.analysis import side_retention as sr
    from project7_retention.training import bridge
    torch.set_num_threads(min(4, a.threads))
    out = Path(a.out)
    world, _ = r4.heldout_world('rooms_translation')
    core, seed, kind, ck, init_sigma, ident = load_network(a.checkpoint, world)
    (out / 'parts').mkdir(parents=True, exist_ok=True)
    files = {k: out / 'parts' / f's{seed}_{k}' for k in ('bins.csv', 'anchors.npz', 'provenance.json')}
    for f in files.values():
        if f.exists():
            raise FileExistsError(f'{f} exists; a result is never overwritten')
    hb = r4.Heartbeat(out / f'heartbeat_s{seed}.txt')
    odir = Path(a.oracle_dir or a.out)
    orc = dict(np.load(odir / 'oracle_anchors.npz'))
    ometa = json.loads((odir / 'oracle_anchors.json').read_text())
    if ometa['spec_hash'] != world.spec_hash():
        raise SystemExit('the oracle anchors are not of this world')
    perm, tab = twin_perm(world)
    lay = bridge.layout(world)
    H, D = core.rnn.cell.hidden_size, 147
    t0 = time.time()
    # ---- subspaces from the training store
    n_cells = int(tab['loc'][tab['label'] >= 0, 0].max() + 1) * sr.WIDTH
    sums, counts, cov, n_all = fit_pass(core, a.store, a.r2, seed, a.fit_paths, tab, n_cells, hb)
    sub = fit_subspaces(sums, counts, cov, n_all)
    rng = np.random.default_rng([seed, 0xCA05A1])
    k = sub['k']
    conds_ab = {'side1': sub['side1'], 'pos1': sub['pos1'], 'sidek': sub['sidek'], 'posk': sub['posk']}
    for i, Q in enumerate(random_subspaces(rng, H, 1, N_RANDOM)):
        conds_ab[f'rand1_{i}'] = Q
    for i, Q in enumerate(random_subspaces(rng, H, k, N_RANDOM)):
        conds_ab[f'randk_{i}'] = Q
    for i, Q in enumerate(random_subspaces(rng, H, 1, N_RANDOM, sub['Sigma'])):
        conds_ab[f'ract1_{i}'] = Q
    patch_q = {nm: conds_ab[nm] for nm in conds_ab if nm.startswith(('side', 'rand1_', 'randk_'))}
    mu = sub['mu']
    hb.beat(f'subspaces fitted, k = {k}', force=True)
    # ---- hidden states, actions and targets at the anchors
    sets = {s: dict(path=orc[f'{s}_path'], t=orc[f'{s}_t']) for s in ('value', 'zero', 'donor')}
    need = {}
    for s, d in sets.items():
        for i, (p, t) in enumerate(zip(d['path'], d['t'])):
            need.setdefault(int(p), []).append((s, i, int(t)))
    hs = {s: np.zeros((len(d['path']), H), np.float32) for s, d in sets.items()}
    acts = {s: np.zeros((len(sets[s]['path']), K + 1, lay.act_dim), np.float32) for s in ('value', 'zero')}
    ys = {s: np.zeros((len(sets[s]['path']), K, D), np.float32) for s in ('value', 'zero')}
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 7)
    rollout_check = 0.0
    step, readout = prnn_functions(core)
    n_paths = int(ometa['paths'])
    for lo in range(0, n_paths, a.chunk):
        m = min(a.chunk, n_paths - lo)
        if not any(j in need for j in range(lo, lo + m)):
            continue
        st, _, views, act = heldout_inputs(world, lay, lo, m)
        h0 = torch.rand(m, H, generator=gen) * init_sigma
        with torch.no_grad():
            Hc = core._forward_main_trajectory(torch.from_numpy(views[:, :T1]), torch.from_numpy(act), state=h0)
            if lo == 0:      # the batched rollout equals the network's own
                ref = core._rollout_from_anchors(Hc[:4], torch.from_numpy(act[:4]), torch.arange(T_READ))[:, 1:]
                tt = np.arange(T_READ)
                for i in range(4):
                    seq = torch.from_numpy(np.stack([act[i, t:t + K + 1] for t in tt]))
                    mine = rollout(step, readout, Hc[i, :T_READ], seq, D)
                    rollout_check = max(rollout_check, float((mine - ref[i].permute(1, 0, 2)).abs().max()))
        Hc = Hc.numpy()
        for j in range(lo, lo + m):
            for s, i, t in need.get(j, ()):
                hs[s][i] = Hc[j - lo, t]
                if s != 'donor':
                    acts[s][i] = act[j - lo, t:t + K + 1]
                    ys[s][i] = views[j - lo, t + 1:t + K + 1]
        del Hc, views, act
        hb.beat(f'anchor pass {lo + m}/{n_paths} held-out paths')
    if rollout_check > 1e-5:
        raise SystemExit(f'the batched rollout differs from pRNN_th._rollout_from_anchors by {rollout_check}')
    # ---- donors
    nb = len(bins())
    dkey = {}
    for i, (s_, l_) in enumerate(zip(orc['donor_state'], orc['donor_lag'])):
        dkey.setdefault((int(s_), int(bin_of(l_))), []).append(i)
    vb = bin_of(orc['value_lag'])
    twin_d, same_d = np.full(len(vb), -1), np.full(len(vb), -1)
    for i, (s_, b_) in enumerate(zip(orc['value_state'], vb)):
        for arr_, st_ in ((twin_d, perm[int(s_)]), (same_d, int(s_))):
            c = dkey.get((int(st_), int(b_)), [])
            if c:
                arr_[i] = c[rng.integers(len(c))]
    # ---- rollouts
    def run(h_np, s):
        res = []
        for b in range(0, len(h_np), a.batch):
            with torch.no_grad():
                res.append(rollout(step, readout, torch.from_numpy(h_np[b:b + a.batch].astype(np.float32)),
                                   torch.from_numpy(acts[s][b:b + a.batch]), D).numpy())
        return np.concatenate(res) if res else np.zeros((0, K, D), np.float32)

    def err(pred, s):
        return ((pred - ys[s]) ** 2).mean((1, 2))

    E = {}
    preds_none = {}
    for s in ('value', 'zero'):
        preds_none[s] = run(hs[s], s)
        E[(s, 'none')] = err(preds_none[s], s)
        for nm, Q in conds_ab.items():
            E[(s, nm)] = err(run(ablate(hs[s].astype(np.float64), Q, mu), s), s)
        hb.beat(f'ablation done on the {s} set ({len(hs[s])} anchors)', force=True)
    dq = orc['value_dq']
    on = np.abs(dq) > DQ_TOL
    has = (twin_d >= 0) & (same_d >= 0)
    P = {}
    hv = hs['value'].astype(np.float64)
    hdn_t = hs['donor'][np.maximum(twin_d, 0)].astype(np.float64)
    hdn_s = hs['donor'][np.maximum(same_d, 0)].astype(np.float64)
    pats = {f'p_{nm}': (hdn_t, Q) for nm, Q in patch_q.items()}
    pats |= {f'p_same_{nm}': (hdn_s, patch_q[nm]) for nm in ('side1', 'sidek')}
    pats['p_full'] = (hdn_t, None)
    for nm, (hd_, Q) in pats.items():
        pred2 = run(hd_.copy() if Q is None else patch(hv, hd_, Q), 'value')
        dp = pred2 - preds_none['value']
        P[(nm, 'proj')] = (dp * dq).sum((1, 2))
        P[(nm, 'off')] = np.where(~on, dp ** 2, 0).sum((1, 2))
        P[(nm, 'on')] = np.where(on, dp ** 2, 0).sum((1, 2))
        if nm in ('p_side1', 'p_full'):
            E[('value', nm)] = err(pred2, 'value')
        del pred2, dp
    dqq = (dq * dq).sum((1, 2))
    n_off, n_on = (~on).sum((1, 2)), on.sum((1, 2))
    hb.beat('patching done', force=True)
    # ---- per-bin table
    rows = []
    Vv, zb = orc['value_V'], bin_of(orc['zero_lag'])
    meanV_primary = float(Vv[(orc['value_lag'] >= PRIMARY_LAGS[0]) & (orc['value_lag'] <= PRIMARY_LAGS[1])].mean())
    lo_hi = list(bins()) + [PRIMARY_LAGS]
    for bi, (lo_, hi_) in enumerate(lo_hi):
        sv = (orc['value_lag'] >= lo_) & (orc['value_lag'] <= hi_)
        sz = (orc['zero_lag'] >= lo_) & (orc['zero_lag'] <= hi_)
        sp = sv & has
        row = dict(seed=seed, lo=lo_, hi=hi_, pooled=bi == len(lo_hi) - 1, n_value=int(sv.sum()), n_zero=int(sz.sum()),
                   n_patch=int(sp.sum()), lag_mean=float(orc['value_lag'][sv].mean()) if sv.any() else np.nan,
                   V_mean=float(Vv[sv].mean()) if sv.any() else np.nan, k=k,
                   E_none_value=float(E[('value', 'none')][sv].mean()) if sv.any() else np.nan)
        for nm in conds_ab:
            row[f'R_{nm}'] = excess_ratio(E[('value', nm)][sv], E[('value', 'none')][sv], Vv[sv]) if sv.any() else np.nan
            row[f'Z_{nm}'] = (float((E[('zero', nm)][sz] - E[('zero', 'none')][sz]).mean()) / meanV_primary) if sz.any() else np.nan
        for nm in pats:
            row[f'F_{nm}'] = (float(P[(nm, 'proj')][sp].sum() / dqq[sp].sum())) if sp.any() and dqq[sp].sum() > 0 else np.nan
            row[f'OFF_{nm}'] = float(P[(nm, 'off')][sp].sum() / max(n_off[sp].sum(), 1)) if sp.any() else np.nan
            row[f'ON_{nm}'] = float(P[(nm, 'on')][sp].sum() / max(n_on[sp].sum(), 1)) if sp.any() else np.nan
        for nm in ('p_side1', 'p_full'):
            row[f'R_{nm}'] = excess_ratio(E[('value', nm)][sp], E[('value', 'none')][sp], Vv[sp]) if sp.any() else np.nan
        rows.append(row)
    for r in rows:
        for pre in ('R', 'Z', 'F'):
            for d_ in ('1', 'k'):
                vals = [r[f'{pre}_{"p_" if pre == "F" else ""}rand{d_}_{i}'] for i in range(N_RANDOM)]
                r[f'{pre}_rand{d_}_mean'] = float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
        vals = [r[f'R_ract1_{i}'] for i in range(N_RANDOM)]
        r['R_ract1_mean'] = float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
        vals = [r[f'Z_ract1_{i}'] for i in range(N_RANDOM)]
        r['Z_ract1_mean'] = float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
    with open(files['anchors.npz'], 'xb') as f:
        np.savez_compressed(f, **{f'E_{s}_{nm}': v.astype(np.float32) for (s, nm), v in E.items()},
                            **{f'P_{nm}_{q}': v.astype(np.float32) for (nm, q), v in P.items()},
                            twin_donor=twin_d, same_donor=same_d, dqq=dqq.astype(np.float32))
    _write(files['bins.csv'], rows)
    prov = dict(seed=seed, checkpoint=str(a.checkpoint), checkpoint_sha256=_sha(a.checkpoint), kind=kind, **ident,
                k=k, cells_used=sub['cells_used'], fit_states=n_all, fit_counts_min=float(counts[counts > 0].min()),
                sidek_energy=sub['energy'], cos_side1_pos1=sub['cos_side1_pos1'], cos_side1_posk=sub['cos_side1_posk'],
                sidek_posk_overlap=sub['sidek_posk_overlap'], rollout_check_maxdiff=rollout_check,
                n_value=len(hs['value']), n_zero=len(hs['zero']), n_donor=len(hs['donor']),
                n_value_with_donors=int(has.sum()), meanV_primary=meanV_primary,
                oracle_sha256=_sha(odir / 'oracle_anchors.npz'), script_sha256=_sha(__file__),
                seconds=round(time.time() - t0, 1), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                manifest=provenance.manifest(vars(a)))
    with open(files['provenance.json'], 'x') as f:
        json.dump(r4._jsonable(prov), f, indent=1, default=str)
    hb.beat('done', force=True)
    pr = rows[-1]
    print(json.dumps(r4._jsonable({kk: pr[kk] for kk in ('n_value', 'n_zero', 'n_patch', 'R_side1', 'R_rand1_mean', 'R_pos1',
                                                          'Z_side1', 'F_p_side1', 'F_rand1_mean', 'F_p_same_side1', 'F_p_full')}
                                  | dict(peak_rss_mb=prov['peak_rss_mb'], rollout_check=rollout_check, k=k))), flush=True)


def _write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ================================================================ aggregate
def contrasts(row):
    """The registered per-network contrasts from one bins.csv row."""
    g = lambda k: float(row[k]) if row.get(k) not in (None, '') else np.nan  # noqa: E731
    return dict(D_side1=g('R_side1') - g('R_rand1_mean'), D_sidek=g('R_sidek') - g('R_randk_mean'),
                D_pos1=g('R_pos1') - g('R_rand1_mean'), D_posk=g('R_posk') - g('R_randk_mean'),
                D_side1_vs_ract=g('R_side1') - g('R_ract1_mean'),
                Zd_side1=g('Z_side1') - g('Z_rand1_mean'), Zd_sidek=g('Z_sidek') - g('Z_randk_mean'),
                Zd_pos1=g('Z_pos1') - g('Z_rand1_mean'),
                Fd_side1=g('F_p_side1') - g('F_rand1_mean'), Fd_sidek=g('F_p_sidek') - g('F_randk_mean'),
                Fd_side1_vs_same=g('F_p_side1') - g('F_p_same_side1'),
                R_side1=g('R_side1'), R_rand1=g('R_rand1_mean'), R_pos1=g('R_pos1'), R_sidek=g('R_sidek'),
                Z_side1=g('Z_side1'), Z_pos1=g('Z_pos1'), F_side1=g('F_p_side1'), F_rand1=g('F_rand1_mean'),
                F_same_side1=g('F_p_same_side1'), F_full=g('F_p_full'), F_sidek=g('F_p_sidek'),
                OFF_side1=g('OFF_p_side1'), OFF_same_side1=g('OFF_p_same_side1'), ON_side1=g('ON_p_side1'))


def stage_aggregate(a):
    from project7_retention.analysis import retention_l4 as r4
    out = Path(a.out)
    files = dict(net=out / 'causal_per_network.csv', lag=out / 'causal_by_lag.csv', summ=out / 'causal_summary.json')
    for f in files.values():
        if f.exists():
            raise FileExistsError(f'{f} exists; a result is never overwritten')
    parts = sorted((out / 'parts').glob('s*_bins.csv'))
    allrows = {p.name.split('_')[0]: list(csv.DictReader(open(p))) for p in parts}
    l3 = {f's{r["seed"]}': float(r['half_side_secondary']) for r in csv.DictReader(open(a.l3_per_network))}
    net_rows, lag_rows = [], []
    for s, rows in allrows.items():
        pooled = next(r for r in rows if r['pooled'] == 'True')
        c = contrasts(pooled)
        curve = [r for r in rows if r['pooled'] != 'True' and int(r['lo']) >= 1 and int(r['n_value']) >= MIN_SPLIT]
        x = [float(r['lag_mean']) for r in curve]
        for nm in ('D_side1', 'D_sidek', 'Fd_side1'):
            d = [contrasts(r)[nm] for r in curve]
            c[f'half_rel_{nm}'] = half_life_rel(x, d)
            c[f'censor_lag_{nm}'] = max(x) if x else np.nan
        c['half_decode_L3'] = l3.get(s, np.nan)
        net_rows.append(dict(seed=s, n_value=int(pooled['n_value']), n_zero=int(pooled['n_zero']),
                             n_patch=int(pooled['n_patch']), k=int(pooled['k'])) | c)
        for r in rows:
            if r['pooled'] == 'True':
                continue
            lag_rows.append(dict(seed=s, lo=int(r['lo']), hi=int(r['hi']), n_value=int(r['n_value']),
                                 n_zero=int(r['n_zero']), n_patch=int(r['n_patch']), lag_mean=r['lag_mean'])
                            | contrasts(r))
    summ = dict(n_networks=len(net_rows), rules='predictions/L_causal_rooms.json', outcomes={})
    for key, rule in (('D_side1', 'present'), ('D_sidek', 'present'), ('Fd_side1', 'present'), ('Fd_sidek', 'present'),
                      ('Fd_side1_vs_same', 'present'), ('Zd_side1', 'zero'), ('Zd_sidek', 'zero'), ('D_pos1', 'report'),
                      ('Zd_pos1', 'report'), ('D_side1_vs_ract', 'report'), ('R_side1', 'report'), ('F_full', 'report'),
                      ('F_side1', 'report')):
        v = [r[key] for r in net_rows]
        m, lo, hi = t_interval(v)
        e = dict(mean=m, lo=lo, hi=hi, n=int(np.isfinite(v).sum()), values=v)
        if rule in ('present', 'zero'):
            e['verdict'] = verdict_present(lo, hi)
        summ['outcomes'][key] = e
    for nm in ('D_side1', 'D_sidek', 'Fd_side1'):
        summ['outcomes'][f'clock_{nm}'] = clock_verdict([r[f'half_rel_{nm}'] for r in net_rows],
                                                        [r[f'censor_lag_{nm}'] for r in net_rows],
                                                        [r['half_decode_L3'] for r in net_rows]) | dict(
            values=[r[f'half_rel_{nm}'] for r in net_rows], decode=[r['half_decode_L3'] for r in net_rows])
    by = {}
    for r in lag_rows:
        by.setdefault((r['lo'], r['hi']), []).append(r)
    med_rows = []
    for (lo_, hi_), rs in sorted(by.items()):
        ok = [r for r in rs if r['n_value'] >= MIN_SPLIT]
        row = dict(lo=lo_, hi=hi_, n_networks_reported=len(ok), n_value_median=float(np.median([r['n_value'] for r in rs])))
        for key in ('D_side1', 'D_sidek', 'Fd_side1', 'Zd_side1', 'R_side1', 'R_rand1', 'F_side1', 'F_full'):
            v = [r[key] for r in ok]
            row[f'{key}_median'] = float(np.nanmedian(v)) if len(ok) >= MIN_NETS and np.isfinite(v).any() else np.nan
            row[f'{key}_min'] = float(np.nanmin(v)) if len(ok) >= MIN_NETS and np.isfinite(v).any() else np.nan
            row[f'{key}_max'] = float(np.nanmax(v)) if len(ok) >= MIN_NETS and np.isfinite(v).any() else np.nan
        med_rows.append(row)
    _write(files['net'], net_rows)
    _write(files['lag'], lag_rows + [dict(seed='median') | r for r in med_rows])
    with open(files['summ'], 'x') as f:
        json.dump(r4._jsonable(summ), f, indent=1, default=str)
    print(json.dumps(r4._jsonable({k: {kk: v[kk] for kk in v if kk != 'values'} for k, v in summ['outcomes'].items()}), indent=1))


# ================================================================ added measures (brief of 20 November 2026)
DQQ_MIN = 1e-6              # anchors with |dq|^2 at or below this have no A-to-B difference to switch


def switch_rate(proj, dqq, mask):
    """Share of anchors in mask (with dqq > DQQ_MIN) whose patched prediction moves more than half of dq:
    proj / dqq > 0.5, proj = (p_patched - p_none) . dq. Returns (rate, n)."""
    m = mask & (dqq > DQQ_MIN)
    n = int(m.sum())
    return (float((proj[m] / dqq[m] > 0.5).mean()) if n else np.nan), n


def fit_position_decoder(X, y, seed):
    """Multinomial logistic decoder of the twin-shared cell on standardised training states (fixed afterwards)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed).fit(sc.transform(X), y)
    return lambda H: clf.predict(sc.transform(H))


def stage_extras(a):
    """Added measures for one network (--checkpoint), after stage network: the patch switch rate (from the saved
    per-anchor projections) and the change in position decoding under each ablation (fixed decoder of the
    twin-shared cell, trained on unablated training states of the fit pass, tested on the value and zero anchors).
    Subspaces are rebuilt exactly as stage network builds them (same fit pass, same generator order).
    Writes DIR/parts/s<seed>_extras.csv and _extras.json. Peak memory: stage network's anchor states (value and
    zero sets, 100 MB), the decoder sample (at most 43 cells x 2 x cap 300 x 500 x 4 B = 52 MB) and one ablated
    copy in float64 (200 MB); torch and sklearn 400 MB. Bound 1.0 GB."""
    import torch
    from project7_retention import provenance
    from project7_retention.analysis import retention_l4 as r4
    from project7_retention.analysis import side_retention as sr
    from project7_retention.training import bridge
    torch.set_num_threads(min(4, a.threads))
    out = Path(a.out)
    world, _ = r4.heldout_world('rooms_translation')
    core, seed, kind, ck, init_sigma, ident = load_network(a.checkpoint, world)
    files = {k: out / 'parts' / f's{seed}_{k}' for k in ('extras.csv', 'extras.json')}
    for f in files.values():
        if f.exists():
            raise FileExistsError(f'{f} exists; a result is never overwritten')
    hb = r4.Heartbeat(out / f'heartbeat_extras_s{seed}.txt')
    t0 = time.time()
    odir = Path(a.oracle_dir or a.out)
    orc = dict(np.load(odir / 'oracle_anchors.npz'))
    ometa = json.loads((odir / 'oracle_anchors.json').read_text())
    anc = dict(np.load(out / 'parts' / f's{seed}_anchors.npz'))
    perm, tab = twin_perm(world)
    lay = bridge.layout(world)
    H = core.rnn.cell.hidden_size
    n_cells = int(tab['loc'][tab['label'] >= 0, 0].max() + 1) * sr.WIDTH
    sums, counts, cov, n_all, (Xtr, ytr) = fit_pass(core, a.store, a.r2, seed, a.fit_paths, tab, n_cells, hb, a.decoder_cap)
    sub = fit_subspaces(sums, counts, cov, n_all)
    rng = np.random.default_rng([seed, 0xCA05A1])
    k = sub['k']
    conds = {'side1': sub['side1'], 'pos1': sub['pos1'], 'sidek': sub['sidek'], 'posk': sub['posk']}
    for i, Q in enumerate(random_subspaces(rng, H, 1, N_RANDOM)):
        conds[f'rand1_{i}'] = Q
    for i, Q in enumerate(random_subspaces(rng, H, k, N_RANDOM)):
        conds[f'randk_{i}'] = Q
    for i, Q in enumerate(random_subspaces(rng, H, 1, N_RANDOM, sub['Sigma'])):
        conds[f'ract1_{i}'] = Q
    decode = fit_position_decoder(Xtr.astype(np.float64), ytr, seed)
    hb.beat(f'decoder fitted on {len(ytr)} states, k = {k}', force=True)
    # anchor states (value and zero sets), the same forward as stage network
    cell_of = np.where(tab['label'] >= 0, tab['loc'][:, 0] * sr.WIDTH + tab['loc'][:, 1], -1)
    sets = {s: dict(path=orc[f'{s}_path'], t=orc[f'{s}_t']) for s in ('value', 'zero')}
    need = {}
    for s, d in sets.items():
        for i, (p, t) in enumerate(zip(d['path'], d['t'])):
            need.setdefault(int(p), []).append((s, i, int(t)))
    hs = {s: np.zeros((len(d['path']), H), np.float32) for s, d in sets.items()}
    acts = np.zeros((len(sets['value']['path']), K + 1, lay.act_dim), np.float32)
    ys = np.zeros((len(sets['value']['path']), K, 147), np.float32)
    if a.chunk != int(json.loads((out / 'parts' / f's{seed}_provenance.json').read_text())['manifest']['args']['chunk']):
        raise SystemExit('--chunk differs from the network stage: the initial states would differ')
    need_all = set(int(p) for p in np.concatenate([orc[f'{s}_path'] for s in ('value', 'zero', 'donor')]))
    gen = torch.Generator().manual_seed(seed + 7)
    n_paths = int(ometa['paths'])
    for lo in range(0, n_paths, a.chunk):
        m = min(a.chunk, n_paths - lo)
        if not any(j in need_all for j in range(lo, lo + m)):     # stage network skips these chunks before its draw
            continue
        h0 = torch.rand(m, H, generator=gen) * init_sigma
        st, _, views, act = heldout_inputs(world, lay, lo, m)
        with torch.no_grad():
            Hc = core._forward_main_trajectory(torch.from_numpy(views[:, :T1]), torch.from_numpy(act), state=h0).numpy()
        for j in range(lo, lo + m):
            for s, i, t in need.get(j, ()):
                hs[s][i] = Hc[j - lo, t]
                if s == 'value':
                    acts[i] = act[j - lo, t:t + K + 1]
                    ys[i] = views[j - lo, t + 1:t + K + 1]
        del Hc, views, act
        hb.beat(f'anchor pass {lo + m}/{n_paths} held-out paths')
    step, readout = prnn_functions(core)
    with torch.no_grad():
        E0 = np.concatenate([((rollout(step, readout, torch.from_numpy(hs['value'][b:b + 2000]), torch.from_numpy(acts[b:b + 2000]),
                                       147).numpy() - ys[b:b + 2000]) ** 2).mean((1, 2)) for b in range(0, len(ys), 2000)])
    repro = float(np.abs(E0 - anc['E_value_none']).max())
    if repro > 1e-6:
        raise SystemExit(f'the anchor states differ from stage network: max error difference {repro}')
    del acts, ys
    # position decoding per condition, value and zero anchors pooled, lags 1..30
    lag = np.concatenate([orc['value_lag'], orc['zero_lag']])
    Hall = np.concatenate([hs['value'], hs['zero']]).astype(np.float64)
    ycell = cell_of[np.concatenate([orc['value_state'], orc['zero_state']])]
    sel = (lag >= PRIMARY_LAGS[0]) & (lag <= PRIMARY_LAGS[1])
    acc = {'none': float((decode(Hall[sel]) == ycell[sel]).mean())}
    for nm, Q in conds.items():
        acc[nm] = float((decode(ablate(Hall[sel], Q, sub['mu'])) == ycell[sel]).mean())
    hb.beat('position decoding done', force=True)
    # switch rate per lag bin and pooled
    vl = orc['value_lag']
    has = (anc['twin_donor'] >= 0) & (anc['same_donor'] >= 0)
    pats = [nm[2:-5] for nm in anc if nm.startswith('P_') and nm.endswith('_proj')]
    rows = []
    for lo_, hi_ in list(bins())[1:] + [PRIMARY_LAGS]:
        mk = has & (vl >= lo_) & (vl <= hi_)
        row = dict(seed=seed, lo=lo_, hi=hi_, pooled=(lo_, hi_) == PRIMARY_LAGS,
                   lag_mean=float(vl[mk].mean()) if mk.any() else np.nan)
        for nm in pats:
            row[f'S_{nm}'], row['n_switch'] = switch_rate(anc[f'P_{nm}_proj'].astype(np.float64), anc['dqq'].astype(np.float64), mk)
        for d_ in ('1', 'k'):
            row[f'S_p_rand{d_}_mean'] = float(np.nanmean([row[f'S_p_rand{d_}_{i}'] for i in range(N_RANDOM)]))
        rows.append(row)
    pos = dict(seed=seed, k=k, repro_maxdiff=repro, n_decoder_train=int(len(ytr)), n_test=int(sel.sum()), n_classes=int(len(np.unique(ytr))),
               acc_none=acc['none'])
    for nm in ('side1', 'sidek', 'pos1', 'posk'):
        pos[f'drop_{nm}'] = acc['none'] - acc[nm]
    for pre in ('rand1', 'randk', 'ract1'):
        pos[f'drop_{pre}_mean'] = float(np.mean([acc['none'] - acc[f'{pre}_{i}'] for i in range(N_RANDOM)]))
    for nm in rows:
        nm['acc_none'] = acc['none']
    rows[-1] |= {kk: v for kk, v in pos.items() if kk not in ('seed',)}
    _write(files['extras.csv'], rows)
    doc = dict(position_decoding=pos, accuracy=acc, switch_pooled={kk: v for kk, v in rows[-1].items() if kk.startswith('S_')},
               n_switch_pooled=rows[-1]['n_switch'], script_sha256=_sha(__file__), seconds=round(time.time() - t0, 1),
               peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, manifest=provenance.manifest(vars(a)))
    with open(files['extras.json'], 'x') as f:
        json.dump(r4._jsonable(doc), f, indent=1, default=str)
    hb.beat('done', force=True)
    print(json.dumps(r4._jsonable(dict(pos=pos, S_side1=rows[-1]['S_p_side1'], S_sidek=rows[-1]['S_p_sidek'],
                                       S_full=rows[-1]['S_p_full'], S_same=rows[-1]['S_p_same_side1'],
                                       S_rand1=rows[-1]['S_p_rand1_mean'], S_randk=rows[-1]['S_p_randk_mean'],
                                       n=rows[-1]['n_switch'], peak_rss_mb=doc['peak_rss_mb']))), flush=True)


def stage_aggregate2(a):
    """Summary of the added measures over networks: switch-rate contrasts (side minus mean random of the same size)
    and the position-decoding dose. Writes DIR/extras_summary.json (95% t-intervals over networks)."""
    from project7_retention.analysis import retention_l4 as r4
    out = Path(a.out)
    fout = out / 'extras_summary.json'
    if fout.exists():
        raise FileExistsError(f'{fout} exists; a result is never overwritten')
    ext = [[r for r in csv.DictReader(open(f)) if r['pooled'] == 'True'][0] for f in sorted((out / 'parts').glob('s*_extras.csv'))]
    g = lambda r, k: float(r[k])  # noqa: E731
    meas = dict(S_side1=[g(r, 'S_p_side1') for r in ext], S_sidek=[g(r, 'S_p_sidek') for r in ext],
                S_full=[g(r, 'S_p_full') for r in ext], S_same_side1=[g(r, 'S_p_same_side1') for r in ext],
                S_rand1=[g(r, 'S_p_rand1_mean') for r in ext], S_randk=[g(r, 'S_p_randk_mean') for r in ext],
                Sd_side1=[g(r, 'S_p_side1') - g(r, 'S_p_rand1_mean') for r in ext],
                Sd_sidek=[g(r, 'S_p_sidek') - g(r, 'S_p_randk_mean') for r in ext],
                acc_none=[g(r, 'acc_none') for r in ext],
                Pd_side1=[g(r, 'drop_side1') - g(r, 'drop_rand1_mean') for r in ext],
                Pd_sidek=[g(r, 'drop_sidek') - g(r, 'drop_randk_mean') for r in ext],
                Pd_posk=[g(r, 'drop_posk') - g(r, 'drop_randk_mean') for r in ext])
    summ = dict(n_networks=len(ext), n_switch=[int(r['n_switch']) for r in ext], measures={})
    for k_, v in meas.items():
        m, lo, hi = t_interval(v)
        summ['measures'][k_] = dict(mean=m, lo=lo, hi=hi, min=float(np.min(v)), max=float(np.max(v)), values=v)
    dose = [r for f in sorted((out / 'parts').glob('s*_posdose.csv')) for r in csv.DictReader(open(f))]
    summ['posdose'] = {}
    for cond in ('side1', 'sidek', 'pos', 'rand'):
        for d in sorted({int(r['d']) for r in dose if r['cond'] == cond}):
            v = [float(r['drop']) for r in dose if r['cond'] == cond and int(r['d']) == d]
            summ['posdose'][f'{cond}_d{d}'] = dict(median=float(np.median(v)), min=float(np.min(v)), max=float(np.max(v)), n=len(v))
    summ['posdose_networks'] = len({r['seed'] for r in dose})
    with open(fout, 'x') as f:
        json.dump(r4._jsonable(summ), f, indent=1)
    print(json.dumps(r4._jsonable({k_: {kk: v[kk] for kk in ('mean', 'lo', 'hi')} for k_, v in summ['measures'].items()}
                                  | dict(posdose=summ['posdose'])), indent=0))


# ================================================================ cohort A confirmation (predictions/cohortA_fig2.json)
LATE = (21, 30)             # the late-lag bin of the exploratory finding
CONFIRM_RULES = {           # outcome: (rule, role); rules: 'above0' (95% interval above 0), 'band' (inside (-SEI, SEI))
    'abl_side1_minus_rand1': ('above0', 'primary'),
    'nov_side1_minus_rand1': ('band', 'figure claim'),
    'value_specificity_side1': ('above0', 'figure claim'),
    'patch_side1_minus_rand1': ('above0', 'figure claim'),
    'patch_side1_minus_same': ('above0', 'figure claim'),
    'abl_sidek_minus_randk': ('above0', 'secondary'),
    'patch_sidek_minus_randk': ('above0', 'secondary'),
    'switch_sidek_minus_randk': ('above0', 'secondary'),
    'log_half_causal_over_decode': ('above0', 'secondary'),
    'nov_pos1_minus_side1': ('above0', 'control check'),
    'late_patch_minus_decode': ('above0', 'late-lag'),
    'late_patch_sidek_minus_randk': ('above0', 'late-lag'),
}


def confirm_outcomes(nets, min_nets):
    """Registered cohort-A outcomes from per-network values (list of dicts keyed by CONFIRM_RULES). Each outcome:
    mean and 95% t-interval over the networks with a finite value; pass by its rule; 'not computable' with fewer
    than min_nets finite values. Figure claim confirmed: primary and every 'figure claim' outcome pass. Late-lag
    finding confirmed: both 'late-lag' outcomes pass."""
    res = {}
    for key, (rule, role) in CONFIRM_RULES.items():
        v = np.array([n.get(key, np.nan) for n in nets], float)
        m, lo, hi = t_interval(v)
        nf = int(np.isfinite(v).sum())
        if nf < min_nets:
            ok = None
        elif rule == 'above0':
            ok = bool(lo > 0)
        else:
            ok = bool(lo > -SEI and hi < SEI)
        res[key] = dict(rule=rule, role=role, mean=m, lo=lo, hi=hi, n=nf, passed=ok, values=v.tolist())
    fig = [k_ for k_, (_, r) in CONFIRM_RULES.items() if r in ('primary', 'figure claim')]
    late = [k_ for k_, (_, r) in CONFIRM_RULES.items() if r == 'late-lag']
    verdict = lambda ks: (None if any(res[k_]['passed'] is None for k_ in ks)  # noqa: E731
                          else all(res[k_]['passed'] for k_ in ks))
    return dict(outcomes=res, figure_claim_confirmed=verdict(fig), late_lag_confirmed=verdict(late))


def per_network_confirm(out, seed, decode_dir):
    """The per-network values of CONFIRM_RULES for one network from parts/s<seed>_bins.csv and _extras.csv and the
    L3 held-out decoding files heldout3_rooms_translation_s<seed>{.csv,_summary.csv} (lag_def amendment3_secondary)."""
    rows = list(csv.DictReader(open(out / 'parts' / f's{seed}_bins.csv')))
    pr = next(r for r in rows if r['pooled'] == 'True')
    ex = next(r for r in csv.DictReader(open(out / 'parts' / f's{seed}_extras.csv')) if r['pooled'] == 'True')
    g = lambda r, k: float(r[k]) if r.get(k) not in (None, '') else np.nan  # noqa: E731
    dec = [r for r in csv.DictReader(open(Path(decode_dir) / f'heldout3_rooms_translation_s{seed}.csv'))
           if r.get('lag_def') == 'amendment3_secondary']
    dsum = next(r for r in csv.DictReader(open(Path(decode_dir) / f'heldout3_rooms_translation_s{seed}_summary.csv'))
                if r['lag_def'] == 'amendment3_secondary')
    curve = [r for r in rows if r['pooled'] != 'True' and int(r['lo']) >= 1 and int(r['n_value']) >= MIN_SPLIT]
    x = [g(r, 'lag_mean') for r in curve]
    half_c = half_life_rel(x, [g(r, 'R_sidek') - g(r, 'R_randk_mean') for r in curve])
    half_d = g(dsum, 'half_life')
    if np.isinf(half_c):                    # censored: the last reported lag is a lower bound
        half_c = max(x)
    late = next(r for r in rows if r['pooled'] != 'True' and (int(r['lo']), int(r['hi'])) == LATE)
    dl = next((r for r in dec if (int(r['lo']), int(r['hi'])) == LATE), None)
    late_ok = int(late['n_patch']) >= MIN_SPLIT and dl is not None and int(float(dl['n_scored'])) >= MIN_SPLIT
    return dict(
        seed=seed,
        abl_side1_minus_rand1=g(pr, 'R_side1') - g(pr, 'R_rand1_mean'),
        nov_side1_minus_rand1=g(pr, 'Z_side1') - g(pr, 'Z_rand1_mean'),
        value_specificity_side1=(g(pr, 'R_side1') - g(pr, 'R_rand1_mean')) - (g(pr, 'Z_side1') - g(pr, 'Z_rand1_mean')),
        patch_side1_minus_rand1=g(pr, 'F_p_side1') - g(pr, 'F_rand1_mean'),
        patch_side1_minus_same=g(pr, 'F_p_side1') - g(pr, 'F_p_same_side1'),
        abl_sidek_minus_randk=g(pr, 'R_sidek') - g(pr, 'R_randk_mean'),
        patch_sidek_minus_randk=g(pr, 'F_p_sidek') - g(pr, 'F_randk_mean'),
        switch_sidek_minus_randk=g(ex, 'S_p_sidek') - g(ex, 'S_p_randk_mean'),
        log_half_causal_over_decode=float(np.log(half_c / half_d)) if half_c > 0 and half_d > 0 else np.nan,
        nov_pos1_minus_side1=g(pr, 'Z_pos1') - g(pr, 'Z_side1'),
        late_patch_minus_decode=(g(late, 'F_p_sidek') - g(dl, 'rho_net_logit')) if late_ok else np.nan,
        late_patch_sidek_minus_randk=(g(late, 'F_p_sidek') - g(late, 'F_randk_mean')) if late_ok else np.nan,
        half_causal_sidek=half_c, half_decode=half_d, late_F_sidek=g(late, 'F_p_sidek'),
        late_rho=g(dl, 'rho_net_logit') if dl else np.nan, late_n_patch=int(late['n_patch']),
        late_n_scored=int(float(dl['n_scored'])) if dl else 0, k=int(float(pr['k'])))


CONFIG_IGNORE = ('seed',)


def config_mismatches(cfg, ref, ignore=CONFIG_IGNORE, allow=()):
    """Keys whose values differ between two trainer config.json dicts, ignoring `ignore` and any key matching a
    pattern of `allow` (fnmatch; cohortA_fig2_amendment1: the store arm against the online reference)."""
    from fnmatch import fnmatch
    keys = (set(cfg) | set(ref)) - set(ignore)
    return sorted(k_ for k_ in keys if cfg.get(k_) != ref.get(k_) and not any(fnmatch(k_, pat) for pat in allow))


def stage_cfgcheck(a):
    """Cohort pre-check: every --checkpoint's config.json equals --reference-config except the seed (exit 1 on any
    mismatch), and the network loads as the matched arm."""
    from project7_retention.analysis import retention_l4 as r4
    world, _ = r4.heldout_world('rooms_translation')
    ref = json.loads(Path(a.reference_config).read_text())
    bad = 0
    for ck in a.checkpoints:
        cfg = json.loads((Path(ck).parent / 'config.json').read_text())
        mm = config_mismatches(cfg, ref, allow=tuple(a.allow))
        ident = load_network(ck, world)[5]
        bad += bool(mm)
        print(ck, 'seed', cfg.get('seed'), 'mismatches', mm, ident, 'sha256', _sha(ck), flush=True)
    raise SystemExit(1 if bad else 0)


def stage_confirm(a):
    """Score the registered cohort-A outcomes (predictions/cohortA_fig2.json) for --seeds from the parts under --out
    and the decoding files under --decode-dir; writes --verdict-file once."""
    from project7_retention.analysis import retention_l4 as r4
    fv = Path(a.verdict_file)
    if fv.exists():
        raise FileExistsError(f'{fv} exists; a result is never overwritten')
    seeds = [int(x) for x in a.seeds.split(',')]
    nets = [per_network_confirm(Path(a.out), s_, a.decode_dir) for s_ in seeds]
    res = confirm_outcomes(nets, a.min_nets) | dict(seeds=seeds, min_nets=a.min_nets, networks=nets,
                                                    script_sha256=_sha(__file__))
    with open(fv, 'x') as f:
        json.dump(r4._jsonable(res), f, indent=1)
    print(json.dumps(r4._jsonable({k_: {kk: v[kk] for kk in ('mean', 'lo', 'hi', 'n', 'passed')}
                                   for k_, v in res['outcomes'].items()}), indent=0))
    print('figure claim confirmed:', res['figure_claim_confirmed'], ' late-lag confirmed:', res['late_lag_confirmed'])


BLUE, ORANGE, AQUA, GRAY, INK, INK2 = '#2a78d6', '#eb6834', '#1baf7a', '#8a8984', '#0b0b0b', '#52514e'


POS_DOSE = (1, 2, 3, 5, 10, 20, 40)
N_RANDOM_DOSE = 5


def stage_posdose(a):
    """Positive control for the position-decoding measure (added after stage extras found no drop under any ablation,
    the position subspace included). The fixed decoder of stage extras (same sample, same fit), tested on the value and
    zero anchors with lags 1..30, after mean ablation of the top d principal directions of the per-cell midpoints
    (d in POS_DOSE) and of N_RANDOM_DOSE isotropic random d-dimensional subspaces; side1 and sidek again for reference.
    The anchor states are recomputed as stage extras does and checked against stage network's unablated errors.
    Writes DIR/parts/s<seed>_posdose.csv. Peak memory: as stage extras (bound 1.0 GB; measured extras 1.44 GB)."""
    import torch
    from project7_retention.analysis import retention_l4 as r4
    from project7_retention.analysis import side_retention as sr
    from project7_retention.training import bridge
    torch.set_num_threads(min(4, a.threads))
    out = Path(a.out)
    world, _ = r4.heldout_world('rooms_translation')
    core, seed, kind, ck, init_sigma, ident = load_network(a.checkpoint, world)
    fout = out / 'parts' / f's{seed}_posdose.csv'
    if fout.exists():
        raise FileExistsError(f'{fout} exists; a result is never overwritten')
    hb = r4.Heartbeat(out / f'heartbeat_posdose_s{seed}.txt')
    odir = Path(a.oracle_dir or a.out)
    orc = dict(np.load(odir / 'oracle_anchors.npz'))
    ometa = json.loads((odir / 'oracle_anchors.json').read_text())
    anc = dict(np.load(out / 'parts' / f's{seed}_anchors.npz'))
    perm, tab = twin_perm(world)
    lay = bridge.layout(world)
    H = core.rnn.cell.hidden_size
    n_cells = int(tab['loc'][tab['label'] >= 0, 0].max() + 1) * sr.WIDTH
    sums, counts, cov, n_all, (Xtr, ytr) = fit_pass(core, a.store, a.r2, seed, a.fit_paths, tab, n_cells, hb, a.decoder_cap)
    sub = fit_subspaces(sums, counts, cov, n_all)
    ok = (counts >= MIN_CELL).all(1)
    m_ = sums[ok] / counts[ok][..., None]
    mid = 0.5 * (m_[:, 0] + m_[:, 1])
    Up = np.linalg.svd((mid - sub['mu']).T, full_matrices=False)[0]
    decode = fit_position_decoder(Xtr.astype(np.float64), ytr, seed)
    hs, repro = anchor_states(core, init_sigma, world, lay, orc, ometa, anc, seed, a.chunk, out, hb)
    cell_of = np.where(tab['label'] >= 0, tab['loc'][:, 0] * sr.WIDTH + tab['loc'][:, 1], -1)
    lag = np.concatenate([orc['value_lag'], orc['zero_lag']])
    sel = (lag >= PRIMARY_LAGS[0]) & (lag <= PRIMARY_LAGS[1])
    Hall = np.concatenate([hs['value'], hs['zero']]).astype(np.float64)[sel]
    ycell = cell_of[np.concatenate([orc['value_state'], orc['zero_state']])][sel]
    acc0 = float((decode(Hall) == ycell).mean())
    rng = np.random.default_rng([seed, 0xD05E])
    rows = [dict(seed=seed, cond='none', d=0, acc=acc0, drop=0.0)]
    for nm in ('side1', 'sidek'):
        acc = float((decode(ablate(Hall, sub[nm], sub['mu'])) == ycell).mean())
        rows.append(dict(seed=seed, cond=nm, d=sub[nm].shape[1], acc=acc, drop=acc0 - acc))
    for d in POS_DOSE:
        if d > Up.shape[1]:
            continue
        acc = float((decode(ablate(Hall, Up[:, :d], sub['mu'])) == ycell).mean())
        rows.append(dict(seed=seed, cond='pos', d=d, acc=acc, drop=acc0 - acc))
        accr = [float((decode(ablate(Hall, Q, sub['mu'])) == ycell).mean()) for Q in random_subspaces(rng, H, d, N_RANDOM_DOSE)]
        rows.append(dict(seed=seed, cond='rand', d=d, acc=float(np.mean(accr)), drop=acc0 - float(np.mean(accr))))
        hb.beat(f'dose d = {d}')
    for r in rows:
        r |= dict(n_test=int(sel.sum()), repro_maxdiff=repro, peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    _write(fout, rows)
    hb.beat('done', force=True)
    print(json.dumps(r4._jsonable(rows)), flush=True)


def anchor_states(core, init_sigma, world, lay, orc, ometa, anc, seed, chunk, out, hb):
    """Value and zero anchor states recomputed as stage network computes them, checked against its saved unablated
    rollout errors (returns the states and the largest error difference; exits above 1e-6)."""
    import torch
    H = core.rnn.cell.hidden_size
    if chunk != int(json.loads((out / 'parts' / f's{seed}_provenance.json').read_text())['manifest']['args']['chunk']):
        raise SystemExit('--chunk differs from the network stage: the initial states would differ')
    sets = {s: dict(path=orc[f'{s}_path'], t=orc[f'{s}_t']) for s in ('value', 'zero')}
    need = {}
    for s, d in sets.items():
        for i, (p, t) in enumerate(zip(d['path'], d['t'])):
            need.setdefault(int(p), []).append((s, i, int(t)))
    hs = {s: np.zeros((len(d['path']), H), np.float32) for s, d in sets.items()}
    acts = np.zeros((len(sets['value']['path']), K + 1, lay.act_dim), np.float32)
    ys = np.zeros((len(sets['value']['path']), K, 147), np.float32)
    need_all = set(int(p) for p in np.concatenate([orc[f'{s}_path'] for s in ('value', 'zero', 'donor')]))
    gen = torch.Generator().manual_seed(seed + 7)
    n_paths = int(ometa['paths'])
    for lo in range(0, n_paths, chunk):
        m = min(chunk, n_paths - lo)
        if not any(j in need_all for j in range(lo, lo + m)):
            continue
        h0 = torch.rand(m, H, generator=gen) * init_sigma
        st, _, views, act = heldout_inputs(world, lay, lo, m)
        with torch.no_grad():
            Hc = core._forward_main_trajectory(torch.from_numpy(views[:, :T1]), torch.from_numpy(act), state=h0).numpy()
        for j in range(lo, lo + m):
            for s, i, t in need.get(j, ()):
                hs[s][i] = Hc[j - lo, t]
                if s == 'value':
                    acts[i] = act[j - lo, t:t + K + 1]
                    ys[i] = views[j - lo, t + 1:t + K + 1]
        del Hc, views, act
        hb.beat(f'anchor pass {lo + m}/{n_paths} held-out paths')
    step, readout = prnn_functions(core)
    with torch.no_grad():
        E0 = np.concatenate([((rollout(step, readout, torch.from_numpy(hs['value'][b:b + 2000]), torch.from_numpy(acts[b:b + 2000]),
                                       147).numpy() - ys[b:b + 2000]) ** 2).mean((1, 2)) for b in range(0, len(ys), 2000)])
    repro = float(np.abs(E0 - anc['E_value_none']).max())
    if repro > 1e-6:
        raise SystemExit(f'the anchor states differ from stage network: max error difference {repro}')
    return hs, repro


def stage_figure(a):
    """M5 result figure from causal_by_lag.csv, causal_per_network.csv and, when present, parts/s*_extras.csv.
    A: ablation cost R against lag; B: patch fraction F against lag (median over networks, band = range, bins
    reported in >= 6 networks); C: per-network pooled contrasts against random subspaces of the same size.
    Writes --fig (PNG)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = Path(a.out)
    rows = [r for r in csv.DictReader(open(out / 'causal_by_lag.csv')) if r['seed'] != 'median']
    net = list(csv.DictReader(open(out / 'causal_per_network.csv')))
    ext = {}
    for f in sorted((out / 'parts').glob('s*_extras.csv')):
        ext[f.name.split('_')[0]] = [r for r in csv.DictReader(open(f)) if r['pooled'] == 'True'][0]
    half_dec = float(np.median([float(r['half_decode_L3']) for r in net]))
    keys = sorted({(int(r['lo']), int(r['hi'])) for r in rows if int(r['lo']) >= 1})

    def curve(key):
        x, med, lo, hi = [], [], [], []
        for b in keys:
            rs = [r for r in rows if (int(r['lo']), int(r['hi'])) == b and int(r['n_value']) >= MIN_SPLIT]
            v = np.array([float(r[key]) for r in rs])
            if len(rs) < MIN_NETS or not np.isfinite(v).any():
                continue
            x.append(np.median([float(r['lag_mean']) for r in rs]))
            med.append(np.nanmedian(v)); lo.append(np.nanmin(v)); hi.append(np.nanmax(v))
        return np.array(x), np.array(med), np.array(lo), np.array(hi)

    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                         'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.4))
    ax = axs.ravel()
    series_a = [('R_side1', 'pooled side direction (1-D)', BLUE, '-'), ('R_sidek', 'side subspace (k = 2-3)', ORANGE, '-'),
                ('R_rand1', 'random direction (1-D)', GRAY, '-'), ('Z_side1', '1-D side, steps where side has no value', AQUA, '--')]
    series_b = [('F_side1', 'patch pooled side direction', BLUE, '-'), ('F_sidek', 'patch side subspace', ORANGE, '-'),
                ('F_full', 'replace whole state', AQUA, '-'), ('F_rand1', 'patch random direction', GRAY, '-'),
                ('F_same_side1', 'side direction from same room', GRAY, '--')]
    for axi, series, ylab, title in ((ax[0], series_a, 'loss increase / oracle value V', 'A  Ablation at a silent step'),
                                     (ax[1], series_b, 'fraction of oracle A-to-B change', 'B  Patching the other room\'s code')):
        for key, lab, col, ls in series:
            x, m, lo, hi = curve(key)
            axi.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
            axi.plot(x, m, color=col, ls=ls, lw=2, marker='o', ms=4, label=lab)
        axi.axvline(half_dec, color=INK2, lw=1, ls=':')
        left = axi is ax[1]
        axi.text(half_dec * (0.94 if left else 1.06), 0.3 if left else 0.04, f'decoding half-life\n{half_dec:.1f} steps (L3)',
                 color=INK2, fontsize=7.5, va='bottom', ha='right' if left else 'left', transform=axi.get_xaxis_transform())
        axi.axhline(0, color=INK2, lw=0.6)
        axi.set_xscale('log'); axi.set_xlabel('steps since the last separating view')
        axi.set_ylabel(ylab); axi.set_title(title, loc='left', fontsize=10, color=INK)
        axi.legend(frameon=False, fontsize=7.5, loc='upper right')
    cols = [('D_side1', 'ablate 1-D'), ('D_sidek', 'ablate k-D'), ('Zd_side1', 'ablate 1-D,\nno-value steps'),
            ('Fd_side1', 'patch 1-D'), ('Fd_sidek', 'patch k-D')]
    vals = [[float(r[c]) for r in net] for c, _ in cols]
    if ext:
        cols += [('S1', 'switch rate\n1-D'), ('Sk', 'switch rate\nk-D')]
        e = list(ext.values())
        vals += [[float(r['S_p_side1']) - float(r['S_p_rand1_mean']) for r in e],
                 [float(r['S_p_sidek']) - float(r['S_p_randk_mean']) for r in e]]
    rng = np.random.default_rng(0)
    for i, v in enumerate(vals):
        ax[2].scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=22, color=BLUE, alpha=0.8, lw=0)
        ax[2].hlines(np.mean(v), i - 0.25, i + 0.25, color=INK, lw=2)
    ax[2].axhline(0, color=INK2, lw=0.6)
    ax[2].set_xticks(range(len(cols))); ax[2].set_xticklabels([c[1] for c in cols], fontsize=7.5)
    ax[2].set_ylabel('side minus random subspace of the same size')
    ax[2].set_title(f'C  Per network, lags 1-30 (n = {len(net)})', loc='left', fontsize=10, color=INK)
    dose = [r for f in sorted((out / 'parts').glob('s*_posdose.csv')) for r in csv.DictReader(open(f))]
    if dose:
        for cond, lab, col in (('pos', 'top position directions', AQUA), ('rand', 'random subspace', GRAY)):
            ds = sorted({int(r['d']) for r in dose if r['cond'] == cond})
            v = [[float(r['drop']) for r in dose if r['cond'] == cond and int(r['d']) == d] for d in ds]
            ax[3].fill_between(ds, [min(x) for x in v], [max(x) for x in v], color=col, alpha=0.15, lw=0)
            ax[3].plot(ds, [np.median(x) for x in v], color=col, lw=2, marker='o', ms=4, label=lab)
        for cond, lab, col in (('side1', 'pooled side direction', BLUE), ('sidek', 'side subspace', ORANGE)):
            v = [r for r in dose if r['cond'] == cond]
            ax[3].scatter([int(r['d']) for r in v], [float(r['drop']) for r in v], color=col, s=22, zorder=3, label=lab)
        ax[3].set_xscale('log'); ax[3].axhline(0, color=INK2, lw=0.6)
        ax[3].set_xlabel('dimensions ablated'); ax[3].set_ylabel('drop in position decoding accuracy (43 cells)')
        ax[3].legend(frameon=False, fontsize=7.5, loc='upper left')
        n_d = len({r['seed'] for r in dose})
        ax[3].set_title(f'D  Position decoding, fixed decoder (n = {n_d})', loc='left', fontsize=10, color=INK)
    else:
        ax[3].axis('off')
    fig.suptitle('M5: ablation and patching of the side subspace, 8 translated-room networks, held-out paths', fontsize=10.5, x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(a.fig, dpi=160, facecolor='#fcfcfb')
    print('wrote', a.fig, 'extras networks', len(ext))


def stage_paper(a):
    """Figure 2 (M5 half): the numbers file and the panels, from the per-network files only.
    Numbers: DIR/M5_paper_numbers.csv, one row per quantity: mean and 95% t-interval over networks, min, max, n
    (pooled lags 1-30 unless the name says otherwise). Figure: --fig (.pdf and .png).
      A  ablation cost against lag (median, range): side k-D, side 1-D, random 1-D, side 1-D on no-value steps.
      B  patch fraction against lag: side k-D, side 1-D, same-room, random 1-D; L3's side decoding rho (secondary
         clock, run2 L3_curves.csv) on the same lag axis.
      C  ablation cost per subspace, value steps against no-value steps (mean, 95% interval, networks as dots; log axis).
      D  patching per donor: fraction of the oracle change and switch rate (mean, 95% interval)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = Path(a.out)
    fnum = out / 'M5_paper_numbers.csv'
    pooled = {f.name.split('_')[0]: [r for r in csv.DictReader(open(f)) if r['pooled'] == 'True'][0]
              for f in sorted((out / 'parts').glob('s*_bins.csv'))}
    ext = {f.name.split('_')[0]: [r for r in csv.DictReader(open(f)) if r['pooled'] == 'True'][0]
           for f in sorted((out / 'parts').glob('s*_extras.csv'))}
    net = {r['seed']: r for r in csv.DictReader(open(out / 'causal_per_network.csv'))}
    dose = [r for f in sorted((out / 'parts').glob('s*_posdose.csv')) for r in csv.DictReader(open(f))]
    seeds = sorted(pooled)
    if sorted(ext) != seeds or sorted(net) != seeds or len(seeds) != 8:
        raise SystemExit(f'networks differ between files: {seeds}, {sorted(ext)}, {sorted(net)}')
    P = lambda k: np.array([float(pooled[s][k]) for s in seeds])  # noqa: E731
    X = lambda k: np.array([float(ext[s][k]) for s in seeds])  # noqa: E731
    N = lambda k: np.array([float(net[s][k]) for s in seeds])  # noqa: E731
    q = dict(
        abl_side1=(P('R_side1'), 'ablation cost on value steps, side 1-D (units of V)'),
        abl_sidek=(P('R_sidek'), 'ablation cost on value steps, side k-D'),
        abl_rand1=(P('R_rand1_mean'), 'ablation cost on value steps, random 1-D (mean of 20)'),
        abl_randk=(P('R_randk_mean'), 'ablation cost on value steps, random k-D (mean of 20)'),
        abl_pos1=(P('R_pos1'), 'ablation cost on value steps, position 1-D'),
        abl_posk=(P('R_posk'), 'ablation cost on value steps, position k-D'),
        abl_ract1=(P('R_ract1_mean'), 'ablation cost on value steps, variance-matched random 1-D (mean of 20)'),
        abl_side1_minus_rand1=(P('R_side1') - P('R_rand1_mean'), 'primary: side 1-D minus random 1-D, value steps'),
        abl_sidek_minus_randk=(P('R_sidek') - P('R_randk_mean'), 'side k-D minus random k-D, value steps'),
        nov_side1=(P('Z_side1'), 'ablation cost on no-value steps, side 1-D (units of mean V)'),
        nov_sidek=(P('Z_sidek'), 'ablation cost on no-value steps, side k-D'),
        nov_rand1=(P('Z_rand1_mean'), 'ablation cost on no-value steps, random 1-D'),
        nov_randk=(P('Z_randk_mean'), 'ablation cost on no-value steps, random k-D'),
        nov_pos1=(P('Z_pos1'), 'ablation cost on no-value steps, position 1-D'),
        nov_posk=(P('Z_posk'), 'ablation cost on no-value steps, position k-D'),
        nov_ract1=(P('Z_ract1_mean'), 'ablation cost on no-value steps, variance-matched random 1-D'),
        nov_side1_minus_rand1=(P('Z_side1') - P('Z_rand1_mean'), 'side 1-D minus random 1-D, no-value steps'),
        nov_sidek_minus_randk=(P('Z_sidek') - P('Z_randk_mean'), 'side k-D minus random k-D, no-value steps'),
        patch_side1=(P('F_p_side1'), 'patch: fraction of the oracle A-to-B change, side 1-D'),
        patch_sidek=(P('F_p_sidek'), 'patch fraction, side k-D'),
        patch_full=(P('F_p_full'), 'patch fraction, whole state'),
        patch_same_side1=(P('F_p_same_side1'), 'patch fraction, side 1-D from the same room'),
        patch_same_sidek=(P('F_p_same_sidek'), 'patch fraction, side k-D from the same room'),
        patch_rand1=(P('F_rand1_mean'), 'patch fraction, random 1-D (mean of 20)'),
        patch_randk=(P('F_randk_mean'), 'patch fraction, random k-D (mean of 20)'),
        patch_side1_minus_rand1=(P('F_p_side1') - P('F_rand1_mean'), 'patch side 1-D minus random 1-D'),
        patch_sidek_minus_randk=(P('F_p_sidek') - P('F_randk_mean'), 'patch side k-D minus random k-D'),
        patch_side1_minus_same=(P('F_p_side1') - P('F_p_same_side1'), 'patch side 1-D minus same-room'),
        switch_side1=(X('S_p_side1'), 'switch rate (moves > half of dq), side 1-D'),
        switch_sidek=(X('S_p_sidek'), 'switch rate, side k-D'),
        switch_full=(X('S_p_full'), 'switch rate, whole state'),
        switch_same_side1=(X('S_p_same_side1'), 'switch rate, same-room side 1-D'),
        switch_same_sidek=(X('S_p_same_sidek'), 'switch rate, same-room side k-D'),
        switch_rand1=(X('S_p_rand1_mean'), 'switch rate, random 1-D'),
        switch_randk=(X('S_p_randk_mean'), 'switch rate, random k-D'),
        posdec_acc_none=(X('acc_none'), 'position decoding accuracy, unablated (43 cells)'),
        posdec_drop_side1=(X('drop_side1'), 'position decoding drop, side 1-D'),
        posdec_drop_sidek=(X('drop_sidek'), 'position decoding drop, side k-D'),
        posdec_drop_posk=(X('drop_posk'), 'position decoding drop, position k-D'),
        k=(P('k'), 'dimension of the side k-D subspace'),
        n_value=(P('n_value'), 'value steps per network, lags 1-30'),
        n_zero=(P('n_zero'), 'no-value steps per network, lags 1-30'),
        n_patch=(P('n_patch'), 'patched value steps per network, lags 1-30'),
        half_decode=(N('half_decode_L3'), 'decoding half-life of side, secondary clock (L3 run2), steps'),
        half_causal_sidek=(N('half_rel_D_sidek'), 'causal half-life, side k-D ablation (relative), steps'),
        half_causal_patch1=(N('half_rel_Fd_side1'), 'causal half-life, side 1-D patch (relative), steps'),
        logratio_sidek=(np.log(N('half_rel_D_sidek') / N('half_decode_L3')), 'log(causal / decoding half-life), k-D ablation'),
        logratio_patch1=(np.log(N('half_rel_Fd_side1') / N('half_decode_L3')), 'log(causal / decoding half-life), 1-D patch'))
    for d in (3, 10, 20):
        for cond in ('pos', 'rand'):
            v = np.array([float(r['drop']) for r in dose if r['cond'] == cond and int(r['d']) == d])
            q[f'posdec_drop_{cond}_d{d}'] = (v, f'position decoding drop, {cond} subspace of {d} dimensions')
    lagrows = [r for r in csv.DictReader(open(out / 'causal_by_lag.csv')) if r['seed'] != 'median']
    for lo in (1, 2, 3):
        v = np.array([float(r['R_sidek']) for r in lagrows if int(r['lo']) == lo])
        q[f'abl_sidek_lag{lo}'] = (v, f'ablation cost, side k-D, lag {lo} (overshoot check)')
    rows = []
    for name, (v, desc) in q.items():
        m, lo, hi = t_interval(v)
        rows.append(dict(quantity=name, mean=m, lo=lo, hi=hi, median=float(np.median(v)), min=float(np.min(v)),
                         max=float(np.max(v)), n=int(np.isfinite(v).sum()), description=desc))
    if fnum.exists():       # write once; a rerun (figure only) must reproduce the stored numbers
        old = {r['quantity']: r for r in csv.DictReader(open(fnum))}
        diff = max(abs(float(old[r['quantity']][c]) - r[c]) for r in rows for c in ('mean', 'median', 'min', 'max')
                   if np.isfinite(r[c]))
        if set(old) != {r['quantity'] for r in rows} or diff > 1e-12:
            raise SystemExit(f'the stored numbers differ from a recomputation (max {diff}); not overwritten')
        print('numbers file exists and is reproduced exactly', flush=True)
    else:
        _write(fnum, rows)
    # ---------------- figure
    dec = [r for r in csv.DictReader(open(a.l3_curves)) if r['latent'] == 'side' and r['clock'] == 'lag_discriminating'
           and int(r['lo']) >= 1 and r['n_scored'] and int(r['n_scored']) >= MIN_SPLIT]
    keys = sorted({(int(r['lo']), int(r['hi'])) for r in lagrows if int(r['lo']) >= 1})

    def curve(key, src=lagrows, nkey='n_value'):
        x, med, lo_, hi_ = [], [], [], []
        for b in keys:
            rs = [r for r in src if (int(r['lo']), int(r['hi'])) == b and int(float(r[nkey])) >= MIN_SPLIT]
            v = np.array([float(r[key]) for r in rs if r[key] not in ('', None)])
            if len(rs) < MIN_NETS or not np.isfinite(v).any():
                continue
            x.append(np.median([float(r['lag_mean']) for r in rs]))
            med.append(np.nanmedian(v)); lo_.append(np.nanmin(v)); hi_.append(np.nanmax(v))
        return np.array(x), np.array(med), np.array(lo_), np.array(hi_)

    plt.rcParams.update({'font.size': 7.5, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                         'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.0))
    ax = axs.ravel()
    half_dec = float(np.median(q['half_decode'][0]))
    for axi, series, ylab, title in (
            (ax[0], [('R_sidek', 'side subspace (k = 2-3)', ORANGE, '-'), ('R_side1', 'side direction (1-D)', BLUE, '-'),
                     ('R_rand1', 'random direction', GRAY, '-'), ('Z_side1', 'side direction, no-value steps', AQUA, '--')],
             'prediction loss increase / V', 'a  Removing the side code'),
            (ax[1], [('F_sidek', 'side subspace', ORANGE, '-'), ('F_side1', 'side direction', BLUE, '-'),
                     ('F_same_side1', 'side direction, same room', GRAY, '--'), ('F_rand1', 'random direction', GRAY, '-')],
             'fraction of the ideal A-to-B change', 'b  Patching in the other room\'s code')):
        for key, lab, col, ls in series:
            x, m, lo_, hi_ = curve(key)
            axi.fill_between(x, lo_, hi_, color=col, alpha=0.15, lw=0)
            axi.plot(x, m, color=col, ls=ls, lw=1.5, marker='o', ms=2.5, label=lab)
        axi.axhline(0, color=INK2, lw=0.5)
        axi.axvline(half_dec, color=INK2, lw=0.8, ls=':')
        axi.set_xscale('log'); axi.set_xlabel('steps since the last view that tells the rooms apart')
        axi.set_ylabel(ylab); axi.set_title(title, loc='left', fontsize=8.5, color=INK, fontweight='bold')
    xd, md, lod, hid = [], [], [], []
    for b in sorted({(int(r['lo']), int(r['hi'])) for r in dec}):
        rs = [r for r in dec if (int(r['lo']), int(r['hi'])) == b]
        if len(rs) >= MIN_NETS:
            v = [float(r['rho_net_logit']) for r in rs]
            xd.append(np.median([float(r['lag_mean']) for r in rs])); md.append(np.median(v)); lod.append(min(v)); hid.append(max(v))
    ax[1].fill_between(xd, lod, hid, color=INK, alpha=0.08, lw=0)
    ax[1].plot(xd, md, color=INK, lw=1.5, ls='-.', label='decoding of side, rho (L3)')
    ax[0].text(half_dec * 1.06, 0.56, f'decoding half-life\n{half_dec:.1f} steps (L3)', color=INK2, fontsize=6.5,
               va='bottom', transform=ax[0].get_xaxis_transform())
    ax[0].set_ylim(-0.2, 1.75)
    ax[0].legend(frameon=False, fontsize=6.5, loc='upper right')
    ax[1].legend(frameon=False, fontsize=6.5, loc='center left', bbox_to_anchor=(0.0, 0.33))
    # C: value against no-value steps per subspace (log axis)
    groups = [('side\n1-D', 'abl_side1', 'nov_side1', BLUE), ('side\nk-D', 'abl_sidek', 'nov_sidek', ORANGE),
              ('random\n1-D', 'abl_rand1', 'nov_rand1', GRAY), ('random\nk-D', 'abl_randk', 'nov_randk', GRAY),
              ('position\n1-D', 'abl_pos1', 'nov_pos1', AQUA), ('variance-\nmatched 1-D', 'abl_ract1', 'nov_ract1', GRAY)]
    rng = np.random.default_rng(0)
    for i, (lab, kv, kz, col) in enumerate(groups):
        for off, key, filled in ((-0.17, kv, True), (0.17, kz, False)):
            v = q[key][0]
            m, lo_, hi_ = t_interval(v)
            ax[2].scatter(i + off + rng.uniform(-0.05, 0.05, len(v)), v, s=7, color=col, alpha=0.5, lw=0)
            ax[2].errorbar(i + off, m, yerr=[[m - max(lo_, 1e-4)], [hi_ - m]], fmt='o' if filled else 'o', ms=4.5,
                           color=col, mfc=col if filled else 'white', mew=1.2, capsize=2, lw=1.2)
    ax[2].set_yscale('log'); ax[2].set_ylim(5e-4, 10)
    ax[2].set_xticks(range(len(groups))); ax[2].set_xticklabels([g[0] for g in groups], fontsize=6.5)
    ax[2].set_ylabel('loss increase / V (log)')
    ax[2].scatter([], [], color=INK2, s=18, label='steps where side has value')
    ax[2].scatter([], [], facecolor='white', edgecolor=INK2, s=18, label='steps where side has no value')
    ax[2].legend(frameon=False, fontsize=6.5, loc='upper left')
    ax[2].set_title('c  Which subspace, which steps (lags 1-30)', loc='left', fontsize=8.5, color=INK, fontweight='bold')
    # D: patching per donor
    groups = [('side\n1-D', 'patch_side1', 'switch_side1', BLUE), ('side\nk-D', 'patch_sidek', 'switch_sidek', ORANGE),
              ('whole\nstate', 'patch_full', 'switch_full', AQUA), ('same room\n1-D', 'patch_same_side1', 'switch_same_side1', GRAY),
              ('random\n1-D', 'patch_rand1', 'switch_rand1', GRAY)]
    for i, (lab, kf, ks, col) in enumerate(groups):
        for off, key, filled in ((-0.17, kf, True), (0.17, ks, False)):
            v = q[key][0]
            m, lo_, hi_ = t_interval(v)
            ax[3].scatter(i + off + rng.uniform(-0.05, 0.05, len(v)), v, s=7, color=col, alpha=0.5, lw=0)
            ax[3].errorbar(i + off, m, yerr=[[m - lo_], [hi_ - m]], fmt='s', ms=4.5, color=col,
                           mfc=col if filled else 'white', mew=1.2, capsize=2, lw=1.2)
    ax[3].axhline(0, color=INK2, lw=0.5); ax[3].set_ylim(-0.05, 1.0)
    ax[3].set_xticks(range(len(groups))); ax[3].set_xticklabels([g[0] for g in groups], fontsize=6.5)
    ax[3].scatter([], [], marker='s', color=INK2, s=18, label='fraction of the ideal change')
    ax[3].scatter([], [], marker='s', facecolor='white', edgecolor=INK2, s=18, label='share of steps switched')
    ax[3].legend(frameon=False, fontsize=6.5, loc='center right')
    ax[3].set_ylabel('patch effect')
    ax[3].set_title('d  Which donor (lags 1-30)', loc='left', fontsize=8.5, color=INK, fontweight='bold')
    fig.tight_layout()
    for ext_ in ('.pdf', '.png'):
        fig.savefig(str(Path(a.fig).with_suffix(ext_)), dpi=300, facecolor='white')
    print('wrote', fnum, a.fig, len(rows), 'quantities', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=('oracle', 'network', 'aggregate', 'aggregate2', 'extras', 'posdose', 'figure', 'paper',
                                      'confirm', 'cfgcheck', 'alive'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--paths', type=int, default=10_000)
    ap.add_argument('--donor-paths', type=int, default=2_000)
    ap.add_argument('--quota', type=int, default=1_500)
    ap.add_argument('--chunk', type=int, default=40)
    ap.add_argument('--batch', type=int, default=2_000)
    ap.add_argument('--checkpoint')
    ap.add_argument('--store', default=str(Path.home() / 'symm/scratch/p7_side_inputs/data/compartment/translation'))
    ap.add_argument('--r2', default=str(Path.home() / 'symm/results/project7/side_retention_20261118_r2'))
    ap.add_argument('--l3-per-network', default=str(Path.home() / 'symm/results/project7/L3_20261119/run2/L3_per_network.csv'))
    ap.add_argument('--fit-paths', type=int, default=2_000)
    ap.add_argument('--oracle-dir', help='folder of oracle_anchors.npz/json (default --out)')
    ap.add_argument('--decode-dir', help='stage confirm: folder of retention_l4 heldout3 outputs')
    ap.add_argument('--seeds', help='stage confirm: comma-separated network seeds')
    ap.add_argument('--min-nets', type=int, default=MIN_NETS)
    ap.add_argument('--verdict-file')
    ap.add_argument('--reference-config', help='stage cfgcheck: config.json the cohort must equal except the seed')
    ap.add_argument('--checkpoints', nargs='*', default=[], help='stage cfgcheck')
    ap.add_argument('--allow', nargs='*', default=[], help='stage cfgcheck: key patterns allowed to differ (fnmatch)')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--decoder-cap', type=int, default=300)
    ap.add_argument('--fig')
    ap.add_argument('--l3-curves', default=str(Path.home() / 'symm/results/project7/L3_20261119/run2/L3_curves.csv'))
    a = ap.parse_args(argv)
    if a.stage == 'alive':
        from project7_retention.analysis import retention_l4 as r4
        return r4.stage_alive(a)
    dict(oracle=stage_oracle, network=stage_network, aggregate=stage_aggregate, extras=stage_extras,
         posdose=stage_posdose, figure=stage_figure, aggregate2=stage_aggregate2, paper=stage_paper,
         confirm=stage_confirm, cfgcheck=stage_cfgcheck)[a.stage](a)


if __name__ == '__main__':
    main()
