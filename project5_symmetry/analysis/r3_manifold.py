#!/usr/bin/env python3
"""Round 3: attractor and manifold analyses of saved recurrent networks. No training.
Declared predictions S1-S2, F1-F2, G1-G2, L1: program/PREDICTIONS_manifold_20261005.md (binding, not edited).

Reused without change: dynamics_jacobian (ln_jacobian analytic Jacobian of the exact replica, checked against
autograd; slow_modes; overlap; random_active; replica), stage2_subspace (World, Net, load_paths, h0_for,
translation_maps), r3_memory_ablation (episodes, paired_runs, window_subspace: the window memory subspace W),
r3_teleport_robust (make_probes, informative: the teleport trials of Report/data/r3tele_trials.csv, regenerated
with the same RNG calls and checked trial by trial), teleport_jezek (Filter, Fast, decoder, latency, pad).

Definitions (fixed before any network was run)
  tangent space   at a trajectory state h: local PCA of the k nearest position-mean states (Euclidean, hidden
                  space); dim = fewest PCs with explained variance >= 0.9. Primary k = 20; k = 10, 40 reported.
                  Position-mean state: mean hidden state per arena cell (t >= 10, >= 5 visits).
  slow modes      top-5 |lambda| eigenvectors of J = dF/dh at (h_t, x_{t+1}) (dynamics_jacobian.slow_modes).
  S1 overlap      mean cos^2 of the top-5 slow modes with T; null = random subspace of the same dimension
                  supported on the active units (primary; every eigenvector with lambda != 0 lies in that span),
                  and the isotropic value dim/500. Ratio = mean overlap(T) / mean overlap(null) over states.
  S1 speed        |lambda| of a subspace S = spectral radius of S^T J S. Tangent T against a normal subspace N
                  of the same dimension (random active-supported directions orthogonalised against T).
  FTLE            10 steps (5 for F2) along the actual trajectory: J_k = dF/dh at (h_{t+k}, x_{t+k+1}) with the
                  actual inputs. QR (Benettin) propagation of an orthonormal basis Q0: exponents
                  (1/L) sum log|diag R|; the leading exponent of the subspace = (1/L) log sigma_1(Phi Q0).
                  S2 primary: mean |QR exponent| over the d exponents of T against N (equal dimension).
                  F1 primary: leading exponent of W; time constant tau = -1 / exponent.
  W               r3_memory_ablation window subspace, 95 % directions, reproduced with the same paths and RNG
                  calls (dimension checked against r3causal_memory_networks.csv).
  F1 start states core paths, room interior, t >= 20, Definition-5 lag 1-20, the next 10 steps silent and in the
                  room interior (the retention regime).
  F2              per rotation teleport of r3tele_trials.csv: d0 = m_dest(twin(s_{t*-1})) - h_{t*-1}, with m_dest
                  the mean resolved dataset state of the destination room at that state; contraction rate
                  c = -(1/5) log(|Phi_5 d0| / |d0|), Phi_5 = product of the Jacobians at steps t*..t*+4 under the
                  actual post-teleport inputs. Predicted direction: faster contraction, shorter lag
                  (Spearman(lag, c) <= -0.4). Lag = dec_lat_first (censored at 30); df_lat_first secondary.
                  Secondary: the nonlinear contraction -(1/5) log(|h_{t*+4} - m_dest(s_{t*+4})| / |d0|).
  G1              per matched pair (room-A state s, its twin in room B) and lag bin: Delta^2 = |m_A - m_B|^2,
                  bias-corrected Delta_c^2 = Delta^2 - tr C_A / n_A - tr C_B / n_B; spread^2 = (tr C_A + tr C_B)/2.
                  Pooled ratio per bin = sqrt(max(sum Delta_c^2, 0) / sum spread^2), pairs with n >= 5 per room.
                  Null: the same statistic between two random halves of room A's visits. Lag: translation =
                  Definition-5 lag (silent states only); rotation = steps since entering the room interior
                  (paths that start inside a room are excluded until they leave and re-enter).
                  Translation holds if the ratio is <= 1 in the bins 21-30 and 31-50 (median over networks);
                  rotation holds if the ratio is >= 3 in every bin.
  G2              TwoNN (Facco et al. 2017; mu = r2/r1, 10 % largest mu discarded, line through the origin) on
                  2,000 room-interior states per room and absolute heading (t >= 20; translation: Definition-5
                  lag > 30 for the primary set). Union: 1,000 states from each room (same n). Added dimension =
                  ID(union) - mean ID(single rooms). Rotation holds if added <= 1; translation if added <= 0.5.
                  States enter the pool with probability 0.2 ('all'; the rotation run used 0.35) or 1.0
                  ('lag_gt30', raised from 0.35 after the first translation run had < 2,000 per group).
  L1              SVD of W_hh = U S V^T; rank-20 fit W20. Captured coupling = 1 - |Q^T (W_hh - W20) M|_F^2 /
                  |Q^T W_hh M|_F^2 with M = Q (W-to-W) and M = W_ih (input-to-W). Participation ratio of W on the
                  right singular basis: p_i = sum_j s_j^2 (v_i . q_j)^2 / sum_j s_j^2 (s_j: W's window singular
                  values), PR = 1 / sum p_i^2. Null: 20 random components from 21-500; random subspace of W's dim.

Peak memory (stated before the run): open arena: codes 150 x 200 x 500 x 4 B = 60 MB, observations 150 x 200 x 147
x 4 B = 18 MB, ten 500 x 500 float64 Jacobians = 20 MB. Translation: core codes 600 x 200 x 500 x 4 B = 240 MB, core
observations 600 x 201 x 147 x 4 B = 71 MB, paired runs 800 x 30 x 500 x 4 B = 48 MB, D <= 25,000 x 500 x 4 B = 50 MB,
stream chunks 200 paths (40 MB), G1 accumulators 1,152 states x 9 bins x 2 halves x 500 x 8 B = 83 MB, TwoNN samples
<= 100 MB. Rotation: teleport-preamble codes 450 x 200 x 500 x 4 B = 180 MB, filter 450 x 200 x 3 x 8 B, probe runs
400 x ~360 steps (only p and 6 states kept). Estimate < 1.5 GB per process; the measured value is written as
peak_rss_mb.

usage: r3_manifold.py --parts validate | open | tworoom | aggregate  --out DIR
"""
from __future__ import annotations

import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '4')
import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis import r3_teleport_robust as rtr  # noqa: E402
from project5_symmetry.analysis.dynamics_jacobian import (jacobian, ln_jacobian, overlap,  # noqa: E402
                                                           random_active, replica, slow_modes)
from project5_symmetry.analysis.r3_memory_ablation import WIN, episodes, paired_runs, window_subspace  # noqa: E402
from project5_symmetry.analysis.run_spectrum import model_from_checkpoint  # noqa: E402
from project5_symmetry.analysis.stage2_retention import lags  # noqa: E402
from project5_symmetry.analysis.stage2_subspace import FRACS, Net, World, h0_for, load_paths, translation_maps  # noqa: E402
from project5_symmetry.analysis.teleport_jezek import Fast, Filter, decoder, latency, link_visible, pad  # noqa: E402
from project5_symmetry.environments.hd_encodings import apply_hd  # noqa: E402

torch.set_grad_enabled(False)
KS = (10, 20, 40)
K_MAIN = 20
EV_FRAC = .9
L_FTLE = 10
L_F2 = 5
HALF_LAG = 14.6                       # ANALYSIS_20261005.md section 2 (stage2_retention_omega.csv)
TAU_TARGET = HALF_LAG / np.log(2)
G1_BINS = ((1, 2), (3, 5), (6, 10), (11, 15), (16, 20), (21, 30), (31, 50), (51, 100), (101, 10 ** 6))
N_ID = 2000


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


# --------------------------------------------------------------------------- generic pieces
def orth(M):
    return np.linalg.qr(M)[0]


def tangent(Hm, h, k, frac=EV_FRAC):
    nn = np.argsort(np.linalg.norm(Hm - h, axis=1))[:k]
    X = Hm[nn] - Hm[nn].mean(0)
    _, s, Vt = np.linalg.svd(X, full_matrices=False)
    cum = np.cumsum(s ** 2) / np.sum(s ** 2)
    return Vt[:int(np.searchsorted(cum, frac) + 1)].T


def rand_sub(active, d, rng, avoid=None):
    R = random_active(active, rng, d)
    if avoid is not None:
        R = R - avoid @ (avoid.T @ R)
    return orth(R)


def block_rho(J, S):
    return float(np.max(np.abs(np.linalg.eigvals(S.T @ J @ S))))


def ftle(Js, Q0):
    """QR exponents (d,) and the leading exponent (1/L) log sigma_1(Phi Q0)."""
    Y, Rt, logs = Q0.copy(), np.eye(Q0.shape[1]), np.zeros(Q0.shape[1])
    for J in Js:
        Y, R = np.linalg.qr(J @ Y)
        logs += np.log(np.abs(np.diag(R)) + 1e-300)
        Rt = R @ Rt
    L = len(Js)
    return logs / L, float(np.log(np.linalg.svd(Rt, compute_uv=False)[0] + 1e-300) / L)


def tau_of(x):
    return float(-1. / x) if x < 0 else np.inf


def twonn(X, discard=.1):
    """TwoNN intrinsic dimension (Facco, d'Errico, Rodriguez & Laio 2017, Sci Rep 7:12140)."""
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float64))
    r = []
    for i in range(0, len(Xt), 1000):
        d = torch.cdist(Xt[i:i + 1000], Xt)
        d[torch.arange(d.shape[0]), torch.arange(i, i + d.shape[0])] = np.inf
        r.append(torch.topk(d, 2, largest=False).values.numpy())
    r = np.concatenate(r)
    ok = r[:, 0] > 1e-9
    mu = np.sort(r[ok, 1] / r[ok, 0])
    n = len(mu)
    F = np.arange(1, n + 1) / n
    m = int(np.floor(n * (1 - discard)))
    x, y = np.log(mu[:m]), -np.log(1 - F[:m])
    return float(np.sum(x * y) / np.sum(x * x)), int(n), int((~ok).sum())


def sep_stats(acc, pairs):
    """acc[(s, half)] = (n, sum (H,), sumsq). Returns pooled corrected ratio, raw ratio, null ratio, n pairs."""
    def get(s, halves=(0, 1)):
        n = sum(acc[(s, h)][0] for h in halves if (s, h) in acc)
        if n == 0:
            return 0, None, None
        sm = sum(acc[(s, h)][1] for h in halves if (s, h) in acc)
        sq = sum(acc[(s, h)][2] for h in halves if (s, h) in acc)
        m = sm / n
        return n, m, max(sq / n - m @ m, 0.)
    num = numc = den = nnum = nden = 0.
    npair = nnull = 0
    for a, b in pairs:
        na, ma, ta = get(a); nb, mb, tb = get(b)
        if na >= 5 and nb >= 5:
            d2 = float(np.sum((ma - mb) ** 2))
            num += d2; numc += d2 - ta / na - tb / nb; den += (ta + tb) / 2; npair += 1
        n0, m0, t0 = get(a, (0,)); n1, m1, t1 = get(a, (1,))
        if n0 >= 5 and n1 >= 5:
            nnum += float(np.sum((m0 - m1) ** 2)) - t0 / n0 - t1 / n1; nden += (t0 + t1) / 2; nnull += 1
    if npair == 0:
        return dict(n_pairs=0)
    return dict(n_pairs=npair, ratio_corr=float(np.sqrt(max(numc, 0) / den)), ratio_raw=float(np.sqrt(num / den)),
                ratio_corr_signed=float(np.sign(numc) * np.sqrt(abs(numc) / den)),
                n_null_states=nnull, null_ratio_corr_signed=float(np.sign(nnum) * np.sqrt(abs(nnum) / nden)) if nnull else np.nan)


def accumulate(acc, keys, H, half):
    """keys (N,) int state ids, H (N, D) float, half (N,) 0/1."""
    for s, hf in set(zip(keys.tolist(), half.tolist())):
        m = (keys == s) & (half == hf)
        x = H[m].astype(np.float64)
        n0, s0, q0 = acc.get((s, hf), (0, 0., 0.))
        acc[(s, hf)] = (n0 + len(x), s0 + x.sum(0), q0 + float(np.sum(x * x)))


# --------------------------------------------------------------------------- validation (ground truth)
def validate(args):
    rng = np.random.default_rng(0)
    n = 500
    out = []
    # (1) ring attractor: tangent eigenvalue 1, radial 0, others 0.3. Null: F(h) = 0.6 h on the same states.
    U = orth(rng.standard_normal((n, 2)))
    Rad = 10.
    th = np.linspace(0, 2 * np.pi, 128, endpoint=False)
    means = Rad * np.c_[np.cos(th), np.sin(th)] @ U.T + .01 * rng.standard_normal((128, n))
    Ut = torch.from_numpy(U)

    def ring(h):
        z = h @ Ut
        return Rad * (z / z.norm()) @ Ut.T + .3 * (h - z @ Ut.T)
    cases = {'ring_attractor': ring, 'null_contracting_0.6': lambda h: .6 * h}
    for name, F in cases.items():
        rows = []
        for i in range(20):
            th0 = rng.uniform(0, 2 * np.pi)
            traj = [Rad * np.array([np.cos(th0 + .05 * k), np.sin(th0 + .05 * k)]) @ U.T + .01 * rng.standard_normal(n)
                    for k in range(L_FTLE)]
            Js = [jacobian(F, torch.from_numpy(h)) for h in traj]
            act = np.ones(n)
            _, ev, bases = slow_modes(Js[0])
            T = tangent(means, traj[0], K_MAIN)
            ovT = np.mean([overlap(B, T) for B in bases])
            ovR = np.mean([np.mean([overlap(B, rand_sub(act, T.shape[1], rng)) for B in bases]) for _ in range(10)])
            N = rand_sub(act, T.shape[1], rng, avoid=T)
            eT, _ = ftle(Js, T); eN, _ = ftle(Js, N)
            rows.append(dict(dim=T.shape[1], ovT=ovT, ovR=ovR, rhoT=block_rho(Js[0], T), rhoN=block_rho(Js[0], N),
                             fT=np.mean(np.abs(eT)), fN=np.mean(np.abs(eN))))
        r = {k: float(np.median([x[k] for x in rows])) for k in rows[0]}
        r['ov_ratio'] = float(np.mean([x['ovT'] for x in rows]) / np.mean([x['ovR'] for x in rows]))
        exp = 'dim 1, ratio >= 3, rhoT > rhoN, |FTLE_T| < |FTLE_N|' if name == 'ring_attractor' else \
            'ratio 0.5-2, rhoT = rhoN, |FTLE_T| = |FTLE_N|'
        ok = (r['dim'] == 1 and r['ov_ratio'] >= 3 and r['rhoT'] > r['rhoN'] and r['fT'] < r['fN']) if name == 'ring_attractor' \
            else (.5 <= r['ov_ratio'] <= 2 and abs(r['rhoT'] - r['rhoN']) < .01 and abs(r['fT'] - r['fN']) < .01)
        out.append(dict(test=name, n_states=len(rows), expected=exp, passed=bool(ok), **r))
    # (2) planted decaying memory direction u (lambda 0.95, tau 19.5) in a leaky linear network; null without it
    u = rng.standard_normal(n); u /= np.linalg.norm(u)
    A = rng.standard_normal((n, n)) / np.sqrt(n) * .6
    P = np.eye(n) - np.outer(u, u)
    W3 = orth(np.c_[u, rng.standard_normal((n, 2))])
    for name, J in (('planted_memory_0.95', A @ P + .95 * np.outer(u, u)), ('null_no_memory', A)):
        e1, lead1 = ftle([J] * L_FTLE, u[:, None])
        e3, lead3 = ftle([J] * L_FTLE, W3)
        r = dict(test=name, ftle_u=float(e1[0]), tau_u=tau_of(float(e1[0])), lead_W3=lead3, tau_lead_W3=tau_of(lead3),
                 expected_tau=tau_of(np.log(.95)) if name.startswith('planted') else np.nan)
        r['passed'] = bool(abs(r['tau_u'] / r['expected_tau'] - 1) < .1 and abs(r['tau_lead_W3'] / r['expected_tau'] - 1) < .1) \
            if name.startswith('planted') else bool(r['tau_u'] < 5 and r['tau_lead_W3'] < 5)
        out.append(r)
    # (3) TwoNN on clouds of known intrinsic dimension; 'map + memory' adds one dimension; offset copy adds none
    m = N_ID
    E = orth(rng.standard_normal((n, 70)))
    p2 = rng.uniform(0, 1, (m, 2))
    Rf = rng.standard_normal((2, 64)) * 3; ph = rng.uniform(0, 2 * np.pi, 64)
    curved = np.cos(p2 @ Rf + ph) @ E[:, :64].T
    clouds = {'plane_2d': (np.c_[p2, np.zeros((m, 1))] @ E[:, :3].T, 2),
              'gauss_5d': (rng.standard_normal((m, 5)) @ E[:, :5].T, 5),
              'curved_2d': (curved, 2),
              'ring_1d': (np.c_[np.cos(6 * p2[:, 0]), np.sin(6 * p2[:, 0])] @ E[:, :2].T, 1),
              'curved_2d_plus_memory': (curved + 3 * rng.uniform(0, 1, (m, 1)) * E[:, 65], 3),
              'curved_2d_union_offset_copy': (curved + 5 * (np.arange(m) % 2)[:, None] * E[:, 66], 2),
              'null_isotropic_500d': (rng.standard_normal((m, n)), np.nan)}
    for name, (X, d_true) in clouds.items():
        X = X + 1e-5 * rng.standard_normal(X.shape) if name != 'null_isotropic_500d' else X
        d, nn_, ndup = twonn(X)
        ok = abs(d - d_true) <= .5 if np.isfinite(d_true) else d > 20
        out.append(dict(test='twonn_' + name, id_true=d_true, id_est=d, n=nn_, passed=bool(ok)))
    # (4) room-manifold separation: true Delta / spread = 3 and 0, n = 10 visits per state, 100 pairs
    for name, delta in (('separation_3', 3.), ('separation_0', 0.)):
        acc = {}
        pairs = []
        for k in range(100):
            mu = rng.standard_normal(n) * 5
            dirn = rng.standard_normal(n); dirn /= np.linalg.norm(dirn)
            for s, shift in ((2 * k, 0.), (2 * k + 1, delta)):
                H = mu + shift * dirn + rng.standard_normal((10, n)) / np.sqrt(n)    # spread (RMS distance) = 1
                accumulate(acc, np.full(10, s), H, rng.integers(2, size=10))
            pairs.append((2 * k, 2 * k + 1))
        r = sep_stats(acc, pairs)
        ok = abs(r['ratio_corr'] - delta) < .2 * max(delta, 1)
        out.append(dict(test=name, expected=delta, passed=bool(ok), **r))
    # (5) low-rank: planted rank-5 recurrence, W inside 3 of its right singular directions; null random
    Vl = orth(rng.standard_normal((n, 5)))        # symmetric planted part: W maps the memory directions onto themselves
    Wih = rng.standard_normal((n, 152)) / np.sqrt(152)
    for name, Whh, Q in (('lowrank_planted', 3 * Vl @ np.diag([5, 4, 3, 2, 1.]) @ Vl.T + .02 * rng.standard_normal((n, n)),
                          Vl[:, :3]),
                         ('null_random', rng.standard_normal((n, n)) / np.sqrt(n), orth(rng.standard_normal((n, 21))))):
        r = lowrank(Whh, Wih, Q, np.ones(Q.shape[1]), rng)
        ok = (r['cap_WW'] > .9 and r['cap_in'] > .9 and r['PR_V'] < 4) if name == 'lowrank_planted' else \
            (r['cap_WW'] < .2 and r['cap_in'] < .2 and r['PR_V'] > 50)
        out.append(dict(test=name, passed=bool(ok), **r))
    for o in out:
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()}), flush=True)
    return out


def lowrank(Whh, Wih, Q, w, rng, r=20, n_null=20):
    U, S, Vt = np.linalg.svd(Whh)
    V = Vt.T

    def cap(idx):
        Wr = (U[:, idx] * S[idx]) @ Vt[idx]
        res = Whh - Wr
        return (1 - np.sum((Q.T @ res @ Q) ** 2) / np.sum((Q.T @ Whh @ Q) ** 2),
                1 - np.sum((Q.T @ res @ Wih) ** 2) / np.sum((Q.T @ Whh @ Wih) ** 2))
    cWW, cin = cap(np.arange(r))
    nulls = np.array([cap(rng.choice(np.arange(r, len(S)), r, replace=False)) for _ in range(n_null)])
    w = np.asarray(w, float) / np.sum(w)
    pV = (V.T @ Q) ** 2 @ w
    pU = (U.T @ Q) ** 2 @ w
    pin = np.sum((U.T @ Wih) ** 2, 1); pin /= pin.sum()
    Qr = orth(rng.standard_normal(Q.shape))
    pR = (V.T @ Qr) ** 2 @ w
    pr = lambda p: float(1. / np.sum(p ** 2))  # noqa: E731
    return dict(cap_WW=float(cWW), cap_in=float(cin), cap_WW_null=float(nulls[:, 0].mean()),
                cap_in_null=float(nulls[:, 1].mean()), PR_V=pr(pV), PR_U=pr(pU), PR_V_random_subspace=pr(pR),
                W_share_top20_V=float(pV[:r].sum()), W_share_top20_U=float(pU[:r].sum()),
                PR_input_U=pr(pin), input_share_top20_U=float(pin[:r].sum()),
                sv_share_top20=float(np.sum(S[:r] ** 2) / np.sum(S ** 2)), dimW=Q.shape[1])


# --------------------------------------------------------------------------- open arenas (S1, S2)
def load_net(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    model = model_from_checkpoint(ck, torch.device('cpu'))
    for p in model.parameters():
        p.requires_grad_(False)
    return ck, model, Net(model)


def open_network(path, args, rs):
    ck, model, net = load_net(path)
    seed, hd, cond = ck['meta']['seed'], ck['meta']['hd_mode'], ck['meta']['condition']
    rng = np.random.default_rng(rs)
    idx = rng.permutation(args.n_files)[:args.n_open_paths]
    obs, act, pos = [], [], []
    for i in idx:
        with np.load(args.open_data / cond / f'traj_{i:05d}.npz') as d:
            T = d['act_enc'].shape[0]
            obs.append(d['obs'][:T]); act.append(d['act_enc']); pos.append(d['pos'][:T])
    obs_t = torch.from_numpy(np.stack(obs)); act_t = apply_hd(torch.from_numpy(np.stack(act)), hd)
    pos = np.stack(pos)
    h0 = h0_for(len(idx), seed)
    err = replica(model, net, obs_t, act_t, h0)
    Hall = net.run(obs_t, act_t, h0)
    T = act_t.shape[1]
    key = (pos[:, 10:, 0] * 1000 + pos[:, 10:, 1]).reshape(-1)
    Hs = Hall[:, 10:].numpy().reshape(-1, Hall.shape[-1]).astype(np.float64)
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    Ms = np.zeros((len(uk), Hs.shape[1])); np.add.at(Ms, inv, Hs)
    Mm = (Ms / cnt[:, None])[cnt >= 5]
    del Hs, Ms
    Xin = (torch.cat([obs_t, act_t], -1) @ net.Wih.T).double()
    Whh, b = net.Whh, net.b
    p_ = rng.integers(len(idx), size=args.n_open_states); t_ = rng.integers(20, T - L_FTLE, size=args.n_open_states)
    rows = []
    for i, (p, t) in enumerate(zip(p_, t_)):
        H = Hall[p, t:t + L_FTLE].double()
        Js = [ln_jacobian(Whh, b, Xin[p, t + k + 1], H[k]) for k in range(L_FTLE)]
        if i == 0:
            e = float(np.abs(Js[0] - jacobian(lambda z: net.cell(Xin[p, t + 1].float(), z.float()).double(), H[0])).max())
            assert e < 1e-3, e
        h = H[0].numpy()
        active = (Hall[p, t + 1] > 0).double().numpy()
        _, _, bases = slow_modes(Js[0])
        r = dict(n_active=int(active.sum()))
        for k in KS:
            Tk = tangent(Mm, h, k)
            d = Tk.shape[1]
            r[f'dim_k{k}'] = d
            r[f'ovT_k{k}'] = float(np.mean([overlap(B, Tk) for B in bases]))
            r[f'ovR_k{k}'] = float(np.mean([np.mean([overlap(B, rand_sub(active, d, rng)) for B in bases])
                                            for _ in range(10)]))
            r[f'ovIso_k{k}'] = d / len(h)
            if k == K_MAIN:
                T_ = Tk
        d = T_.shape[1]
        N_ = rand_sub(active, d, rng, avoid=T_)
        R_ = rand_sub(active, d, rng)
        r.update(rhoT=block_rho(Js[0], T_), rhoN=block_rho(Js[0], N_), rhoR=block_rho(Js[0], R_),
                 gainT=float(np.mean(np.linalg.norm(Js[0] @ T_, axis=0))),
                 gainN=float(np.mean(np.linalg.norm(Js[0] @ N_, axis=0))))
        for nm, S in (('T', T_), ('N', N_), ('R', R_)):
            e, lead = ftle(Js, S)
            r.update({f'ftle_abs_{nm}': float(np.mean(np.abs(e))), f'ftle_mean_{nm}': float(np.mean(e)),
                      f'ftle_lead_{nm}': lead})
        rows.append(r)
    med = lambda k: float(np.median([x[k] for x in rows]))  # noqa: E731
    out = dict(group=f'{cond}_{hd}', condition=cond, hd=hd, seed=seed, replica_err=err, n_paths=len(idx),
               n_states=len(rows), n_pos_means=len(Mm))
    for k in KS:
        out[f'k{k}_dim_median'] = med(f'dim_k{k}')
        out[f'k{k}_ovT'] = float(np.mean([x[f'ovT_k{k}'] for x in rows]))
        out[f'k{k}_ovR'] = float(np.mean([x[f'ovR_k{k}'] for x in rows]))
        out[f'k{k}_ov_ratio'] = out[f'k{k}_ovT'] / out[f'k{k}_ovR']
        out[f'k{k}_ov_ratio_iso'] = out[f'k{k}_ovT'] / float(np.mean([x[f'ovIso_k{k}'] for x in rows]))
    for k in ('n_active', 'rhoT', 'rhoN', 'rhoR', 'gainT', 'gainN') + tuple(
            f'ftle_{a}_{s}' for a in ('abs', 'mean', 'lead') for s in 'TNR'):
        out[f'{k}_median'] = med(k)
    out['frac_states_rhoT_gt_rhoN'] = float(np.mean([x['rhoT'] > x['rhoN'] for x in rows]))
    out['frac_states_ftleT_lt_ftleN'] = float(np.mean([x['ftle_abs_T'] < x['ftle_abs_N'] for x in rows]))
    out['S1'] = bool(out[f'k{K_MAIN}_ov_ratio'] >= 3 and out['rhoT_median'] > out['rhoN_median'])
    out['S2'] = bool(out['ftle_abs_T_median'] < out['ftle_abs_N_median'])
    out['peak_rss_mb'] = rss()
    return out


# --------------------------------------------------------------------------- two-room networks
def translation_network(path, world, args, s, expect_dim):
    ck, model, net = load_net(path)
    assert ck['meta']['mode'] == 'translation'
    seed = ck['meta']['seed']
    tw, silent = translation_maps(world)
    order = np.random.default_rng(4000 + s).permutation(args.n_files)[:args.mem_fit + args.mem_test]
    nc = args.mem_fit + args.mem_swap
    obs, act, st = load_paths(world, args.data / 'translation', order[:nc])
    obs_t, act_t = torch.from_numpy(obs), torch.from_numpy(act)
    h0 = h0_for(len(order), seed)
    err = replica(model, net, obs_t, act_t, h0[:nc])
    Hall = torch.cat([net.run(obs_t[i:i + 200], act_t[i:i + 200], h0[i:i + 200]) for i in range(0, nc, 200)])
    P, T = st.shape
    inf = ~silent[st]
    room = world.room[st]
    lag = np.stack([lags(x) for x in inf])
    rng = np.random.default_rng(5000 + s)
    # ---- W, exactly as r3_memory_ablation.analyse
    eps_all = episodes(st, inf, room)
    ep_fit = [e for e in eps_all if e[0] < args.mem_fit]
    ep_fit = [ep_fit[i] for i in rng.permutation(len(ep_fit))[:args.n_ep]]
    lookup = {}
    for p in range(nc):
        for t in range(20, T):
            lookup.setdefault(int(st[p, t]), []).append((p, t))
    keep, hp0, Hp = paired_runs(net, ep_fit, st, act, obs_t, act_t, Hall, tw, lookup, WIN, rng)
    Vt, dims, nD = window_subspace(ep_fit, keep, hp0, Hp, Hall)
    # window singular values (same D as window_subspace, for the variance weights of W's directions)
    D = []
    for j, i in enumerate(keep):
        p, tj, r, _ = ep_fit[i]
        D.append((Hall[p, tj] - hp0[j]).numpy()[None])
        D.append((Hall[p, tj + 1:tj + 1 + min(r, WIN)] - Hp[j, :min(r, WIN)]).numpy())
    D = np.concatenate(D)
    sW = np.linalg.svd(D, compute_uv=False)
    del D, Hp
    dW = dims[.95]
    Q = Vt[:dW].T.astype(np.float64)
    row = dict(mode='translation', seed=seed, replica_err=err, dimW_95=dW, dimW_95_csv=expect_dim,
               dimW_matches_csv=bool(dW == expect_dim), n_episodes_fit=len(keep), n_D=nD)
    # ---- F1: FTLE along W in the retention regime
    Xin = (torch.cat([obs_t, act_t], -1) @ net.Wih.T).double()
    okm = np.zeros((P, T), bool)
    for t in range(20, T - L_FTLE):
        okm[:, t] = ((room[:, t:t + L_FTLE + 1] >= 0).all(1) & (~inf[:, t + 1:t + L_FTLE + 1]).all(1)
                     & (lag[:, t] >= 1) & (lag[:, t] <= 20))
    cand = np.argwhere(okm)
    pick = cand[rng.permutation(len(cand))[:args.n_f1]]
    f1 = []
    for i, (p, t) in enumerate(pick):
        H = Hall[p, t:t + L_FTLE].double()
        Js = [ln_jacobian(net.Whh, net.b, Xin[p, t + k + 1], H[k]) for k in range(L_FTLE)]
        active = (Hall[p, t + 1] > 0).double().numpy()
        eW, leadW = ftle(Js, Q)
        e1, _ = ftle(Js, Q[:, :1])
        eR, leadR = ftle(Js, rand_sub(active, dW, rng))
        f1.append(dict(leadW=leadW, meanW=float(np.mean(eW)), w1=float(e1[0]), leadR=leadR, meanR=float(np.mean(eR)),
                       lag=int(lag[p, t])))
    med = lambda k: float(np.median([x[k] for x in f1]))  # noqa: E731
    row.update(n_f1_states=len(f1), n_f1_candidates=len(cand), **{f'f1_{k}_median': med(k)
                                                                   for k in ('leadW', 'meanW', 'w1', 'leadR', 'meanR')})
    row.update(tau_leadW=tau_of(row['f1_leadW_median']), tau_meanW=tau_of(row['f1_meanW_median']),
               tau_w1=tau_of(row['f1_w1_median']), tau_leadR=tau_of(row['f1_leadR_median']), tau_target=TAU_TARGET)
    row['F1'] = bool(row['f1_leadW_median'] < 0 and TAU_TARGET / 2 <= row['tau_leadW'] <= 2 * TAU_TARGET)
    # ---- L1
    row.update(lowrank(net.Whh.double().numpy(), net.Wih.double().numpy(), Q, sW[:dW] ** 2, rng))
    row['L1'] = bool(row['cap_WW'] >= .5 and row['cap_in'] >= .5 and row['PR_V'] <= 10)
    del Hall, obs, obs_t
    # ---- G1, G2: stream all 1,800 paths
    sep, ids = stream_two_room(net, world, args.data / 'translation', order, h0, seed, 'translation', tw, silent)
    return row, sep, ids


def stream_two_room(net, world, ddir, order, h0, seed, mode, tw=None, silent=None):
    """G1 accumulators by lag bin and G2 TwoNN samples, over all paths in chunks of 200."""
    rng = np.random.default_rng(9000 + seed)
    acc = {b: {} for b in G1_BINS}
    samples = {}
    lo = np.array([b[0] for b in G1_BINS]); hi = np.array([b[1] for b in G1_BINS])
    for i in range(0, len(order), 200):
        obs, act, st = load_paths(world, ddir, order[i:i + 200])
        H = net.run(torch.from_numpy(obs), torch.from_numpy(act), h0[i:i + 200]).numpy()
        P, T = st.shape
        room = world.room[st]
        tg = np.broadcast_to(np.arange(T), st.shape)
        if mode == 'translation':
            inf = ~silent[st]
            lag = np.stack([lags(x) for x in inf])
            g1 = (room >= 0) & ~inf & (tg >= 20) & (lag >= 1)
        else:
            entry = np.stack([rtr.run_starts(x) for x in room >= 0])
            lag = np.where(entry > 0, tg - entry, -1)          # entry 0: path started inside, time unknown
            g1 = (room >= 0) & (tg >= 20) & (lag >= 1)
        bi = np.searchsorted(lo, lag, side='right') - 1
        g1 &= (bi >= 0) & (lag <= hi[np.clip(bi, 0, None)])
        half = rng.integers(2, size=st.shape)
        for k, b in enumerate(G1_BINS):
            m = g1 & (bi == k)
            if m.any():
                accumulate(acc[b], st[m], H[m], half[m])
        # TwoNN samples: room interior, t >= 20; sets 'all' and (translation) 'lag>30'
        head = world.states[st, 2]
        sets = {'all': (room >= 0) & (tg >= 20)}
        if mode == 'translation':
            sets['lag_gt30'] = sets['all'] & (lag > 30)
        for nm, m0 in sets.items():
            for r in (0, 1):
                for h in range(4):
                    m = m0 & (room == r) & (head == h) & (rng.random(st.shape) < (.2 if nm == "all" else 1.))
                    if m.any():
                        samples.setdefault((nm, r, h), []).append(H[m].astype(np.float32))
        del H, obs
    if mode == 'translation':
        pairs = [(a, int(tw[a])) for a in np.flatnonzero((world.room == 0) & silent) if world.room[tw[a]] == 1]
    else:
        pairs = [(a, int(world.twin[a])) for a in np.flatnonzero(world.room == 0)]
    sep = []
    for b in G1_BINS:
        sep.append(dict(mode=mode, seed=seed, lo=b[0], hi=b[1], **sep_stats(acc[b], pairs)))
    del acc
    ids = []
    for nm in sorted({k[0] for k in samples}):
        for h in range(4):
            X = {r: np.concatenate(samples.get((nm, r, h), [np.zeros((0, 500), np.float32)])) for r in (0, 1)}
            if min(len(X[0]), len(X[1])) < N_ID:
                ids.append(dict(mode=mode, seed=seed, set=nm, heading=h, n_A=len(X[0]), n_B=len(X[1]), id_A=np.nan,
                                id_B=np.nan, id_union=np.nan, added=np.nan))
                continue
            sub = {r: X[r][rng.choice(len(X[r]), N_ID, replace=False)] for r in (0, 1)}
            idA, _, dupA = twonn(sub[0]); idB, _, dupB = twonn(sub[1])
            U = np.concatenate([sub[0][:N_ID // 2], sub[1][:N_ID // 2]])
            idU, _, dupU = twonn(U)
            ids.append(dict(mode=mode, seed=seed, set=nm, heading=h, n_A=len(X[0]), n_B=len(X[1]), id_A=idA, id_B=idB,
                            id_union=idU, added=idU - (idA + idB) / 2, n_dup_removed=dupA + dupB + dupU))
    return sep, ids


def rotation_network(path, world, args, s, trials_csv, vis, inf, filt):
    ck, model, net = load_net(path)
    assert ck['meta']['mode'] == 'rotation'
    seed = ck['meta']['seed']
    # ---- F2: regenerate the r3_teleport_robust trials (same RNG calls as rtr.network)
    rng = np.random.default_rng(5000 + s)
    order = rng.permutation(args.n_files)[:args.tele_fit + args.tele_test]
    obs, act, st = load_paths(world, args.data / 'rotation', order)
    obs_t, act_t = torch.from_numpy(obs), torch.from_numpy(act)
    h0 = h0_for(len(order), seed)
    err = replica(model, net, obs_t, act_t, h0)
    H = net.run(obs_t, act_t, h0).numpy()
    post = filt.run(st, act[..., 0] > .5, 0.)
    Bmax = post[..., :2].max(-1)
    tg = np.broadcast_to(np.arange(st.shape[1]), st.shape)
    elig = (world.room[st] >= 0) & (tg >= 10) & (Bmax >= .99)
    fit = np.zeros(st.shape, bool); fit[:args.tele_fit] = True
    sel = elig & fit
    dec, w, b, n_dec = decoder(H[sel], world.room[st][sel], world.cell[st][sel], rng)
    fast = Fast(net, world, w, b)
    # mean resolved state per world state (all 450 paths)
    ss = st[elig]
    Msum = np.zeros((len(world.states), H.shape[-1])); np.add.at(Msum, ss, H[elig].astype(np.float64))
    Mcnt = np.bincount(ss, minlength=len(world.states))
    Mst = np.where(Mcnt[:, None] > 0, Msum / np.maximum(Mcnt, 1)[:, None], np.nan)
    del H, obs, obs_t, act_t, post, Msum
    probes, tries = rtr.make_probes(world, vis, inf, filt, args.n_rot, rng)
    n = len(probes)
    ts = np.array([q['ts'] for q in probes]); origin = np.array([q['origin'] for q in probes])
    other = 1 - origin
    ref = trials_csv[(trials_csv['mode'] == 'rotation') & (trials_csv.seed == seed) & (trials_csv.cond == 'teleport')]
    ref = ref.sort_values('trial')
    assert len(ref) == n and (ref.t_star.values == ts).all() and (ref.origin.values == origin).all(), 'trials differ'
    X = pad([q['teleport']['X'] for q in probes]); A = pad([q['teleport']['A'] for q in probes])
    keep = ts[:, None] - 1 + np.arange(L_F2 + 1)[None]
    p, Hk = fast.run(X, A, h0_for(n, seed + 7), keep=keep)
    cols = ts[:, None] + np.arange(rtr.POST)[None]
    Pk = np.take_along_axis(np.where(other[:, None] == 1, p, 1 - p), cols, 1)
    lat = latency(Pk)[0]
    same = np.where(np.isnan(lat), np.isnan(ref.dec_lat_first.values), lat == ref.dec_lat_first.values)
    assert same.all(), f'latency differs on {int((~same).sum())} trials'
    Hk = Hk.double()
    Xt, At = torch.from_numpy(X), torch.from_numpy(A)
    rows = []
    for i in range(n):
        h_pre = Hk[i, 0].numpy()
        tgt = Mst[world.twin[X[i, ts[i] - 1]]]
        tgt_end = Mst[X[i, ts[i] + L_F2 - 1]]
        d0 = tgt - h_pre
        Phi_d = d0.copy()
        for k in range(L_F2):
            x = int(X[i, ts[i] + k])
            xin = (fast.Vp[x] + fast.Hp[fast.head[x]] + float(At[i, ts[i] + k] == 2) * fast.sp).double()
            J = ln_jacobian(net.Whh, net.b, xin, Hk[i, k])
            if i == 0 and k == 0:
                e = float(np.abs(J - jacobian(lambda z: net.cell(xin.float()[None], z.float()[None])[0].double(),
                                              Hk[i, k])).max())
                assert e < 1e-3, e
            Phi_d = J @ Phi_d
        n0 = np.linalg.norm(d0)
        rows.append(dict(mode='rotation', seed=seed, trial=i, t_star=int(ts[i]), origin=int(origin[i]),
                         dec_lat_first=ref.dec_lat_first.values[i], df_lat_first=ref.df_lat_first.values[i],
                         tse=int(ref.tse.values[i]), dist0=float(n0),
                         contraction_ftle=float(-np.log(np.linalg.norm(Phi_d) / n0) / L_F2) if np.isfinite(n0) else np.nan,
                         contraction_nonlinear=float(-np.log(np.linalg.norm(Hk[i, L_F2].numpy() - tgt_end) / n0) / L_F2)
                         if np.isfinite(n0) and np.isfinite(tgt_end).all() else np.nan))
    net_row = dict(mode='rotation', seed=seed, replica_err=err, dec_fit_states=n_dec, n_teleports=n, probe_tries=tries,
                   trials_match_csv=True)
    # ---- G1, G2 on 1,500 fresh dataset paths
    order2 = np.random.default_rng(7000 + s).permutation(args.n_files)[:args.n_rot_paths]
    sep, ids = stream_two_room(net, world, args.data / 'rotation', order2, h0_for(len(order2), seed), seed, 'rotation')
    net_row['peak_rss_mb'] = rss()
    return net_row, rows, sep, ids


# --------------------------------------------------------------------------- aggregate and verdicts
def aggregate(out):
    import pandas as pd
    lines, summ = [], []

    def say(x):
        lines.append(x); print(x, flush=True)
    O = pd.read_csv(out / 'r3man_open_networks.csv')
    for g, x in O.groupby('group'):
        summ.append(dict(prediction='S1', group=g, n_networks=len(x),
                         dim_k20_median=x.k20_dim_median.median(), dim_k10=x.k10_dim_median.median(),
                         dim_k40=x.k40_dim_median.median(), ov_ratio_k20_median=x.k20_ov_ratio.median(),
                         ov_ratio_k20_min=x.k20_ov_ratio.min(), ov_ratio_iso_k20=x.k20_ov_ratio_iso.median(),
                         ov_ratio_k10=x.k10_ov_ratio.median(), ov_ratio_k40=x.k40_ov_ratio.median(),
                         rhoT=x.rhoT_median.median(), rhoN=x.rhoN_median.median(),
                         n_ratio_ge3=int((x.k20_ov_ratio >= 3).sum()), n_rhoT_gt_rhoN=int((x.rhoT_median > x.rhoN_median).sum()),
                         n_S1=int(x.S1.sum())))
        summ.append(dict(prediction='S2', group=g, n_networks=len(x), ftle_abs_T=x.ftle_abs_T_median.median(),
                         ftle_abs_N=x.ftle_abs_N_median.median(), ftle_abs_R=x.ftle_abs_R_median.median(),
                         ftle_lead_T=x.ftle_lead_T_median.median(), ftle_lead_N=x.ftle_lead_N_median.median(),
                         n_S2=int(x.S2.sum())))
    Tn = pd.read_csv(out / 'r3man_trans_networks.csv')
    summ.append(dict(prediction='F1', group='translation', n_networks=len(Tn), dimW_match=int(Tn.dimW_matches_csv.sum()),
                     leadW=Tn.f1_leadW_median.median(), tau_leadW=Tn.tau_leadW.median(), tau_min=Tn.tau_leadW.min(),
                     tau_max=Tn.tau_leadW.max(), tau_meanW=Tn.tau_meanW.median(), tau_w1=Tn.tau_w1.median(),
                     tau_leadR=Tn.tau_leadR.median(), tau_target=TAU_TARGET, n_F1=int(Tn.F1.sum())))
    summ.append(dict(prediction='L1', group='translation', n_networks=len(Tn), cap_WW=Tn.cap_WW.median(),
                     cap_in=Tn.cap_in.median(), cap_WW_null=Tn.cap_WW_null.median(), cap_in_null=Tn.cap_in_null.median(),
                     PR_V=Tn.PR_V.median(), PR_U=Tn.PR_U.median(), PR_V_random=Tn.PR_V_random_subspace.median(),
                     W_share_top20_V=Tn.W_share_top20_V.median(), sv_share_top20=Tn.sv_share_top20.median(),
                     n_L1=int(Tn.L1.sum())))
    F = pd.read_csv(out / 'r3man_f2_trials.csv')
    F['lag'] = F.dec_lat_first.fillna(30); F['lag_df'] = F.df_lat_first.fillna(30)
    ok = F.contraction_ftle.notna()
    rho = spearmanr(F.lag[ok], F.contraction_ftle[ok])[0]
    per = F[ok].groupby('seed').apply(lambda d: spearmanr(d.lag, d.contraction_ftle)[0])
    summ.append(dict(prediction='F2', group='rotation', n_networks=F.seed.nunique(), n_trials=int(ok.sum()),
                     spearman_lag_ftle=rho, n_networks_negative=int((per < 0).sum()), per_net_min=per.min(), per_net_max=per.max(),
                     spearman_dflag_ftle=spearmanr(F.lag_df[ok], F.contraction_ftle[ok])[0],
                     spearman_lag_nonlinear=spearmanr(F.lag[F.contraction_nonlinear.notna()],
                                                      F.contraction_nonlinear.dropna())[0],
                     contraction_median=F.contraction_ftle.median(), basin_depth_reference=.298,
                     F2=bool(rho <= -.4 and abs(rho) > .298)))
    S = pd.read_csv(out / 'r3man_separation.csv')
    for mode, x in S.groupby('mode'):
        for (lo, hi), y in x.groupby(['lo', 'hi']):
            summ.append(dict(prediction='G1', group=mode, lo=lo, hi=hi, n_networks=int(y.ratio_corr.notna().sum()),
                             n_pairs_median=y.n_pairs.median(), ratio_corr=y.ratio_corr.median(),
                             ratio_corr_min=y.ratio_corr.min(), ratio_corr_max=y.ratio_corr.max(),
                             ratio_raw=y.ratio_raw.median(), null_ratio=y.null_ratio_corr_signed.median()))
    I = pd.read_csv(out / 'r3man_twonn.csv')
    for (mode, st_), x in I.groupby(['mode', 'set']):
        summ.append(dict(prediction='G2', group=f'{mode}_{st_}', n_networks=x.seed.nunique(), n_rows=int(x.id_A.notna().sum()),
                         id_A=x.id_A.median(), id_B=x.id_B.median(), id_min=np.nanmin(x[['id_A', 'id_B']].values),
                         id_max=np.nanmax(x[['id_A', 'id_B']].values), id_union=x.id_union.median(), added=x.added.median(),
                         added_max=x.added.max()))
    pd.DataFrame(summ).to_csv(out / 'r3man_summary.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 40):
        say(pd.DataFrame(summ).round(4).to_string())
    (out / 'r3man_summary.txt').write_text('\n'.join(lines))


def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print('wrote', path, len(rows), 'rows', flush=True)


def main():
    ap = argparse.ArgumentParser()
    home = Path.home() / 'symm'
    ap.add_argument('--runs', type=Path, default=home / 'runs_l40s/j3_comp/compartment')
    ap.add_argument('--open-runs', type=Path, default=home / 'runs_l40s/j1_main')
    ap.add_argument('--data', type=Path, default=home / 'data/compartment')
    ap.add_argument('--open-data', type=Path, default=home / 'data/symmetry')
    ap.add_argument('--mem-csv', type=Path, default=home / 'results/round3_causal/r3causal_memory_networks.csv')
    ap.add_argument('--tele-csv', type=Path, default=home / 'results/round3_teleport/r3tele_trials.csv')
    ap.add_argument('--out', type=Path, default=home / 'results/round3_manifold')
    ap.add_argument('--parts', nargs='+', default=['validate'])
    ap.add_argument('--seeds', type=int, nargs='+', default=list(range(20, 28)))
    ap.add_argument('--open-seeds', type=int, nargs='+', default=list(range(20, 30)))
    ap.add_argument('--open-groups', nargs='+', default=['s1/full', 's1/axis', 's2/full', 's2/axis'])
    ap.add_argument('--n-files', type=int, default=10000)
    ap.add_argument('--n-open-paths', type=int, default=150)
    ap.add_argument('--n-open-states', type=int, default=150)
    ap.add_argument('--mem-fit', type=int, default=300)      # r3_memory_ablation defaults (W reproduction)
    ap.add_argument('--mem-test', type=int, default=1500)
    ap.add_argument('--mem-swap', type=int, default=300)
    ap.add_argument('--n-ep', type=int, default=800)
    ap.add_argument('--n-f1', type=int, default=200)
    ap.add_argument('--tele-fit', type=int, default=300)     # r3_teleport_robust defaults (trial reproduction)
    ap.add_argument('--tele-test', type=int, default=150)
    ap.add_argument('--n-rot', type=int, default=400)
    ap.add_argument('--n-rot-paths', type=int, default=1500)
    ap.add_argument('--modes', nargs='+', default=['translation', 'rotation'])
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)
    if 'validate' in a.parts:
        rows = validate(a)
        write(a.out / 'r3man_validation.csv', rows)
        assert all(r['passed'] for r in rows), 'validation failed'
    if 'open' in a.parts:
        rows = []
        for g in a.open_groups:
            for s in a.open_seeds:
                t = time.time()
                rows.append(open_network(a.open_runs / g / f'seed_{s}' / 'ckpt_final.pt', a, 3000 + s))
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}),
                      f'[{time.time() - t:.0f}s]', flush=True)
                write(a.out / 'r3man_open_networks.csv', rows)
    if 'tworoom' in a.parts:
        import pandas as pd
        tn, rn, f2, sep, ids = [], [], [], [], []
        if 'translation' in a.modes:
            mem = pd.read_csv(a.mem_csv).set_index('seed')
            world = World('translation')
            for s in a.seeds:
                t = time.time()
                row, sp, idr = translation_network(a.runs / 'translation' / f'seed_{s}' / 'ckpt_final.pt', world, a, s,
                                                   int(mem.loc[s, 'dimW_95']))
                row['peak_rss_mb'] = rss()
                tn.append(row); sep += sp; ids += idr
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}),
                      f'[{time.time() - t:.0f}s]', flush=True)
                write(a.out / 'r3man_trans_networks.csv', tn)
                write(a.out / 'r3man_separation_translation.csv', sep); write(a.out / 'r3man_twonn_translation.csv', ids)
        if 'rotation' in a.modes:
            trials = pd.read_csv(a.tele_csv)
            world = World('rotation')
            vis, inf, filt = link_visible(world, 'rotation'), rtr.informative(world), Filter(world)
            sep, ids = [], []
            for s in a.seeds:
                t = time.time()
                row, fr, sp, idr = rotation_network(a.runs / 'rotation' / f'seed_{s}' / 'ckpt_final.pt', world, a, s,
                                                    trials, vis, inf, filt)
                rn.append(row); f2 += fr; sep += sp; ids += idr
                print(json.dumps(row), f'[{time.time() - t:.0f}s]', flush=True)
                write(a.out / 'r3man_rot_networks.csv', rn); write(a.out / 'r3man_f2_trials.csv', f2)
                write(a.out / 'r3man_separation_rotation.csv', sep); write(a.out / 'r3man_twonn_rotation.csv', ids)
    if 'aggregate' in a.parts:
        import pandas as pd
        for nm in ('separation', 'twonn'):
            pd.concat([pd.read_csv(a.out / f'r3man_{nm}_{m}.csv') for m in ('translation', 'rotation')]).to_csv(
                a.out / f'r3man_{nm}.csv', index=False)
        aggregate(a.out)


if __name__ == '__main__':
    main()
