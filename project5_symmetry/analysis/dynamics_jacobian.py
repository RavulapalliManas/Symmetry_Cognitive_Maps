#!/usr/bin/env python3
"""Dynamical-systems probe of saved networks: Jacobian spectra, slow modes, fixed points. No training.

Tests predictions Y1-Y3 (program/PREDICTIONS_interpretability_20261004.md).

State update (noise-free, dropout off; exact replica of pRNN_th._forward_main_trajectory, checked per
network):   h_{t+1} = F(h_t; x_{t+1}) = ReLU(LN(W_ih x_{t+1} + W_hh h_t) + b),  LN divides by (std + 1e-4).

(1) Jacobian J = dF/dh (autograd) at 300 sampled states with the input held at its actual next value.
    Two-room maze: silent room-interior steps (translation: the next view equals the view at the
    translated state; rotation: room-interior, t >= 20). Open arenas (j1_main s2 full, axis): 300 random
    states. Reported: top-10 |lambda|, timescale -1/log|lambda_max|, and the overlap (mean cos^2) of each
    of the top-5 eigenvectors (real plane spanned by Re v, Im v) with U and with the within-room
    position subspace. Null: random directions supported on the units active at that state (every
    eigenvector with lambda != 0 lies in that span, because J = D M with D the ReLU mask), and the
    isotropic expectation dim/500.
    U is taken from stage2_subspace without change: translation = evoked U (95%), rotation = standing U
    on 'cell' keys (95%); the same RNG seeds and calls reproduce the U of the stage-2 CSVs.
    Linearised follow of u1 (top U direction): v <- J_t v along 20 silent steps, y = |Q^T v| / |Q^T v0|,
    fitted with stage2_subspace.fit_decay: the linear counterpart of tau_U (nudge-and-follow, 1.25 steps).
(2) Fixed points at 20 matched positions (room-A state s with a twin in room B with an identical view).
    Held input (view, movement) = the most common actual (view, act) at s; room B's held input is its
    image under the group action (translation: identical; rotation: heading rotated). 100 initial states
    = actual hidden states at visits to s and to twin(s), 50 each. Two finders, float64:
      iterate    h <- F(h) for --n-iter steps (finds stable points)
      speed      minimise q = 0.5 |F(h) - h|^2 with Adam, then L-BFGS polish (finds stable and unstable points)
      union      both sets pooled
    A point counts as fixed if |F(h) - h| < --fp-tol; speed minima above it are slow points, not counted. Distinct points: single-linkage clusters at
    tolerance c x median|h|, c in TOLS (primary 1e-2).
    Rotation conditions: 'actual' (A inits under x_A, B inits under x_B) and 'identical' (both under x_A).

Peak memory: translation codes 400 x 200 x 500 x 4 B = 160 MB (x2 transiently inside Net.run), observations
400 x 201 x 147 x 4 B = 47 MB, paired runs small; rotation 300 x 200 x 500 x 4 B = 120 MB; Jacobian 500 x 500 x 8 B = 2 MB; fixed-point
batch 100 x 500 x 8 B. Measured peak RSS 0.99 GB (smoke run, both two-room parts); < 1 GB per process.
One network is held at a time.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '4')     # numpy eig must not take every core of the shared box
import numpy as np
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.run_spectrum import model_from_checkpoint  # noqa: E402
from project5_symmetry.analysis.stage2_subspace import (FRACS, Net, World, differing_subspace,  # noqa: E402
                                                         fit_decay, h0_for, load_paths, map_subspace,
                                                         translation_maps)
from project5_symmetry.environments.hd_encodings import apply_hd  # noqa: E402

TOLS = (1e-3, 1e-2, 5e-2, 1e-1)
N_TOP = 10
N_SLOW = 5


# --------------------------------------------------------------------------- linear algebra
def jacobian(f, h):
    with torch.enable_grad():
        return torch.autograd.functional.jacobian(f, h.clone(), vectorize=True).double().numpy()


def ln_jacobian(W, b, xin, h):
    """Analytic dF/dh of F(h) = ReLU((z - m)/(s + 1e-4) + b), z = xin + W h (checked against autograd)."""
    W, b, xin, h = (t.detach().double() for t in (W, b, xin, h))
    z = xin + W @ h
    n = len(z); m = z.mean(); c = z - m; s = c.pow(2).mean().sqrt(); e = s + 1e-4
    D = ((c / e + b) > 0).double()
    dy = (torch.eye(n, dtype=z.dtype) - 1. / n) / e - torch.outer(c, c) / (n * s * e ** 2)
    return (D[:, None] * (dy @ W)).numpy()


def slow_modes(J, k=N_SLOW):
    """Moduli of the top-N_TOP eigenvalues and orthonormal real bases of the top-k eigenvectors."""
    ev, V = np.linalg.eig(J)
    o = np.argsort(-np.abs(ev))
    ev, V = ev[o], V[:, o]
    bases = []
    for i in range(k):
        v = V[:, i]
        if abs(ev[i].imag) > 1e-9:
            B, _ = np.linalg.qr(np.column_stack([v.real, v.imag]))
        else:
            B = (v.real / np.linalg.norm(v.real))[:, None]
        bases.append(B)
    return np.abs(ev[:N_TOP]), ev[:k], bases


def overlap(B, Q):
    """Mean cos^2 between the directions of B (orthonormal columns) and subspace Q (orthonormal)."""
    return float(np.sum((Q.T @ B) ** 2) / B.shape[1])


def timescale(m):
    return float(-1 / np.log(m)) if m < 1 else np.inf


def random_active(active, rng, n):
    R = rng.standard_normal((len(active), n)) * active[:, None]
    return R / np.linalg.norm(R, axis=0)


def jac_states(cellf, H_t, X_next, Q, M, u1, rng, n_null=20, jacf=None):
    """Per-state spectrum and overlaps. H_t (N,500) states, X_next (N,500) projected next inputs.
    jacf(x, h): analytic Jacobian, checked against autograd at the first state."""
    rows = []
    for i, (h, x) in enumerate(zip(H_t, X_next)):
        f = lambda z: cellf(x, z)
        if jacf is None:
            J = jacobian(f, h)
        else:
            J = jacf(x, h)
            if i == 0:
                err = float(np.abs(J - jacobian(f, h)).max())
                assert err < 1e-4, f'analytic Jacobian differs from autograd by {err}'
        active = (f(h) > 0).double().numpy()
        mods, ev, bases = slow_modes(J)
        Rn = random_active(active, rng, n_null)
        r = dict(**{f'abs_l{i+1}': float(mods[i]) for i in range(N_TOP)},
                 n_active=int(active.sum()), n_complex_top5=int(np.sum(np.abs(ev.imag) > 1e-9)))
        for name, S in (('U', Q), ('pos', M)):
            if S is None:
                continue
            ov = [overlap(B, S) for B in bases]
            r.update({f'ov{name}_m{i+1}': ov[i] for i in range(N_SLOW)})
            r[f'ov{name}_top5_mean'] = float(np.mean(ov))
            r[f'ov{name}_top5_max'] = float(np.max(ov))
            rn = np.sum((S.T @ Rn) ** 2, 0)
            r[f'ov{name}_null_mean'] = float(rn.mean())
            # null for the max over 5 modes: max over 5 random draws, averaged over the draw sets
            r[f'ov{name}_null_max5'] = float(rn[:20].reshape(4, 5).max(1).mean())
            r[f'ov{name}_iso'] = S.shape[1] / len(h)
        if u1 is not None:
            Ju = J @ u1
            r['gain_u1_inU'] = float(np.linalg.norm(Q.T @ Ju))
            r['gain_u1_full'] = float(np.linalg.norm(Ju))
            Qs = Q.T @ J @ Q
            r['U_block_spec_radius'] = float(np.max(np.abs(np.linalg.eigvals(Qs))))
            r['U_block_norm2'] = float(np.linalg.norm(Qs, 2))
        rows.append(r)
    return rows


def linear_follow(cellf, Hseq, Xseq, Q, u1):
    """v_{k+1} = J(h_k; x_{k+1}) v_k along an actual trajectory; y_k = |Q^T v_k| / |Q^T v_0|."""
    v = u1.clone()
    y = [1.0]
    n0 = float((v @ Q).norm())
    with torch.enable_grad():
        for h, x in zip(Hseq[:-1], Xseq):
            _, v = torch.func.jvp(lambda z: cellf(x, z), (h,), (v,))
            y.append(float((v @ Q).norm()) / n0)
    return np.array(y)


# --------------------------------------------------------------------------- fixed points
def make_cell64(net):
    return make_cell(net.Whh.detach().double(), net.b.detach().double())


def make_cell(W, b):
    def F(xin, h):
        x = xin + h @ W.T
        x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True, unbiased=False) + 1e-4)
        return torch.relu(x + b)
    F.W, F.b = W, b
    return F


def find_points(F, xin, H0, n_iter, n_adam, lr, n_lbfgs=500):
    """Return iterate endpoints, Adam endpoints and their residuals |F(h)-h|."""
    h = H0.clone()
    for i in range(n_iter):
        h = F(xin, h)
        if i % 25 == 24 and float((F(xin, h) - h).norm(dim=-1).max()) < 1e-9:
            break                       # every row far below the fixed-point bar (--fp-tol 1e-4)
    it, it_res = h, (F(xin, h) - h).norm(dim=-1)
    # Adam in float32 for speed (network maps only), then L-BFGS polish in float64
    F32 = make_cell(F.W.float(), F.b.float()) if hasattr(F, 'W') else F
    dt = torch.float32 if hasattr(F, 'W') else H0.dtype
    z = H0.clone().to(dt).requires_grad_(True)
    x32 = xin.to(dt)
    opt = torch.optim.Adam([z], lr=lr)
    with torch.enable_grad():
        for i in range(n_adam):
            opt.zero_grad()
            q = 0.5 * ((F32(x32, z) - z) ** 2).sum(-1)
            q.sum().backward()
            opt.step()
            if i == int(0.7 * n_adam):
                for g in opt.param_groups:
                    g['lr'] = lr / 10
        z = z.detach().to(H0.dtype).requires_grad_(True)
        # polish: L-BFGS on the summed speed (rows are independent, so the sum is separable)
        lb = torch.optim.LBFGS([z], lr=1, max_iter=n_lbfgs, history_size=50, tolerance_grad=1e-14,
                               tolerance_change=1e-16, line_search_fn='strong_wolfe')

        def closure():
            lb.zero_grad()
            q = 0.5 * ((F(xin, z) - z) ** 2).sum()
            q.backward()
            return q
        lb.step(closure)
    z = z.detach()
    return it, it_res, z, (F(xin, z) - z).norm(dim=-1)


def n_clusters(P, tol):
    if len(P) == 0:
        return 0, np.zeros(0, int)
    if len(P) == 1:
        return 1, np.ones(1, int)
    lab = fcluster(linkage(P, 'single'), tol, criterion='distance')
    return int(lab.max()), lab


def summarise_points(P, res, room, fp_tol, hnorm, F64, xin_of_room):
    """Counts of distinct fixed points at each tolerance, room purity, and stability (primary tol)."""
    ok = res < fp_tol
    out = dict(n_converged=int(ok.sum()), n_converged_A=int((ok & (room == 0)).sum()),
               n_converged_B=int((ok & (room == 1)).sum()), median_residual=float(np.median(res)))
    Pk, rk = P[ok], room[ok]
    for c in TOLS:
        out[f'n_fp_tol{c:g}'] = n_clusters(Pk, c * hnorm)[0]
    n, lab = n_clusters(Pk, 1e-2 * hnorm)
    mixed, stab = 0, []
    for k in range(1, n + 1):
        m = lab == k
        if len(set(rk[m])) > 1:
            mixed += 1
        i = np.flatnonzero(m)[0]
        x = xin_of_room[int(rk[i])]
        z = torch.from_numpy(Pk[i])
        J = ln_jacobian(F64.W, F64.b, x, z) if hasattr(F64, 'W') else jacobian(lambda z_: F64(x, z_), z)
        stab.append(float(np.max(np.abs(np.linalg.eigvals(J)))))
    out['n_fp_shared_by_rooms'] = mixed
    out['n_fp_reached_from_A'] = len(set(lab[rk == 0]))
    out['n_fp_reached_from_B'] = len(set(lab[rk == 1]))
    out['fp_abs_lmax_min'] = float(min(stab)) if stab else np.nan
    out['fp_abs_lmax_max'] = float(max(stab)) if stab else np.nan
    if n:
        cent = np.array([Pk[lab == k].mean(0) for k in range(1, n + 1)])
        d = np.linalg.norm(cent[:, None] - cent[None], axis=-1)
        out['max_fp_separation_rel'] = float(d.max() / hnorm)
    return out


# --------------------------------------------------------------------------- networks
def load_net(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    model = model_from_checkpoint(ck, torch.device('cpu'))
    for p in model.parameters():
        p.requires_grad_(False)
    return ck, model, Net(model)


def replica(model, net, obs_t, act_t, h0):
    ref = model._forward_main_trajectory(obs_t[:4], act_t[:4], state=h0[:4])
    err = float((ref - net.run(obs_t[:4], act_t[:4], h0[:4])).abs().max())
    assert err < 1e-5, err
    return err


def translation_U(net, world, obs, act, st, obs_t, act_t, Hall, tw, silent, rng):
    """Evoked U: verbatim copy of stage2_subspace.translation_network, 'paired trajectories' block."""
    T = st.shape[1]
    lookup = {}
    for p in range(len(st)):
        for t in range(20, T):
            lookup.setdefault(int(st[p, t]), []).append((p, t))
    deltas, n_entries = [], 0
    for p in range(len(st)):
        for te in range(1, T - 5):
            s = st[p]
            if not (world.room[s[te]] >= 0 > world.room[s[te - 1]]):
                continue
            if not silent[s[te:te + 5]].all():
                continue
            tj = te - 1
            while tj >= 0 and silent[s[tj]]:
                tj -= 1
            if tj < 20 or tw[s[tj]] < 0:
                continue
            cands = [(q, u) for q, u in lookup.get(int(tw[s[tj]]), [])
                     if q != p and np.array_equal(act[q, u], act[p, tj])]
            if not cands:
                continue
            q, u = cands[rng.integers(len(cands))]
            seg = slice(tj + 1, te + 5)
            Hp = net.run(obs_t[p:p + 1, seg], act_t[p:p + 1, seg], Hall[q, u][None])[0]
            D = (Hall[p, seg] - Hp).numpy()
            sign = 1. if world.room[s[te]] == 0 else -1.
            deltas.append(sign * D[-5:])
            n_entries += 1
    deltas = np.concatenate(deltas)
    _, s_, Vt = np.linalg.svd(deltas, full_matrices=False)
    cum = np.cumsum(s_ ** 2) / np.sum(s_ ** 2)
    dims = {f: int(np.searchsorted(cum, f) + 1) for f in FRACS}
    return Vt[:dims[.95]].T, dims[.95], n_entries


def heading_map(world):
    """gh: heading -> twin heading, read off the enumerated states (asserted to be a function)."""
    gh = {}
    for s in np.flatnonzero(world.room == 0):
        gh.setdefault(int(world.states[s, 2]), set()).add(int(world.states[world.twin[s], 2]))
    assert all(len(v) == 1 for v in gh.values()), gh
    return {k: v.pop() for k, v in gh.items()}


def two_room_network(mode, path, world, args, rng_seed, tw=None, silent=None):
    ck, model, net = load_net(path)
    seed = ck['meta']['seed']
    rng = np.random.default_rng(rng_seed)
    if mode == 'translation':
        order = rng.permutation(args.n_files)[:args.n_trans]
    else:
        order = rng.permutation(args.n_files)[:args.n_fit + args.n_test][:args.n_fit]
    obs, act, st = load_paths(world, args.data / mode, order)
    obs_t, act_t = torch.from_numpy(obs), torch.from_numpy(act)
    h0 = h0_for(len(order) if mode == 'translation' else args.n_fit + args.n_test, seed)[:len(order)]
    err = replica(model, net, obs_t, act_t, h0)
    Hall = net.run(obs_t, act_t, h0)
    T = st.shape[1]
    tg = np.broadcast_to(np.arange(T), st.shape)
    if mode == 'translation':
        Q, dimU, n_entries = translation_U(net, world, obs, act, st, obs_t, act_t, Hall, tw, silent, rng)
        sel = (world.room[st] >= 0) & (tg >= 10)
        Hn = Hall.numpy()
    else:
        Hn = Hall.numpy()
        sel = (world.room[st] >= 0) & (tg >= 10)
        Vt, lam, dims, _ = differing_subspace(Hn[sel], world.room[st][sel], world.cell[st][sel], 36)
        Q, dimU, n_entries = Vt[:dims[.95]].T, dims[.95], -1
        silent = (world.room >= 0) & (world.twin >= 0)
        silent[silent] = np.all(world.views[silent] == world.views[world.twin[silent]], 1)
    M = map_subspace(Hn[sel], world.room[st][sel], world.cell[st][sel])
    hnorm = float(Hall.norm(dim=-1).median())
    xin_at = lambda p, t: torch.cat([obs_t[p, t], act_t[p, t]], -1) @ net.Wih.T   # projected input
    rng2 = np.random.default_rng(5000 + seed)

    # ---- (1) Jacobians at silent room-interior steps: state h_t, held input x_{t+1}
    cand = np.argwhere((tg[:, :-1] >= 20) & (world.room[st[:, :-1]] >= 0)
                       & (world.room[st[:, 1:]] >= 0) & silent[st[:, 1:]])
    pick = cand[rng2.permutation(len(cand))[:args.n_jac]]
    Qd = Q.astype(np.float64)
    u1 = Qd[:, 0]
    print(f'  {mode} seed {seed}: U dim {dimU}, Jacobians [{time.strftime("%H:%M:%S")}]', flush=True)
    rows = jac_states(net.cell, Hall[pick[:, 0], pick[:, 1]], xin_at(pick[:, 0], pick[:, 1] + 1),
                      Qd, M.astype(np.float64), u1, rng2, jacf=lambda x, h: ln_jacobian(net.Whh, net.b, x, h))
    # ---- linearised follow along u1 (silent for follow+1 steps, as in the nudge-and-follow)
    L = args.follow
    candf = [(p, t) for p in range(len(st)) for t in range(20, T - L)
             if (world.room[st[p, t:t + L + 1]] >= 0).all() and silent[st[p, t + 1:t + L + 1]].all()]
    pf = [candf[i] for i in rng2.permutation(len(candf))[:args.n_follow]]
    Qt, u1t = torch.from_numpy(Q).float(), torch.from_numpy(Q[:, 0]).float()
    curves = np.array([linear_follow(net.cell, Hall[p, t:t + L + 1], xin_at(p, slice(t + 1, t + L + 1)), Qt, u1t)
                       for p, t in pf])
    fits = np.array([fit_decay(y)[0] for y in curves]) if len(curves) else np.array([np.nan])

    summ = summary_row(rows, dict(group=mode, seed=seed, step=ck['step'], replica_max_abs_err=err,
                                  dimU=dimU, n_entries=n_entries, dim_pos=M.shape[1], median_h_norm=hnorm,
                                  n_jac_states=len(rows)))
    summ.update(n_follow=len(curves),
                tau_lin_u1_median=float(np.nanmedian(fits)),
                tau_lin_u1_of_median_curve=fit_decay(np.median(curves, 0))[0] if len(curves) else np.nan,
                follow_ratio_lag1_median=float(np.median(curves[:, 1])) if len(curves) else np.nan,
                gain_u1_inU_median=float(np.median([r['gain_u1_inU'] for r in rows])),
                tau_from_gain_u1=timescale(float(np.median([r['gain_u1_inU'] for r in rows]))),
                U_block_spec_radius_median=float(np.median([r['U_block_spec_radius'] for r in rows])),
                U_block_norm2_median=float(np.median([r['U_block_norm2'] for r in rows])))

    # ---- (2) fixed points at matched positions
    fp_rows = fixed_points(mode, net, world, obs, act, st, Hall, hnorm, silent, args, rng2, seed)
    return summ, fp_rows


def summary_row(rows, head):
    out = dict(head)
    for i in range(N_TOP):
        out[f'abs_l{i+1}_median'] = float(np.median([r[f'abs_l{i+1}'] for r in rows]))
    lmax = np.array([r['abs_l1'] for r in rows])
    out.update(abs_lmax_q25=float(np.quantile(lmax, .25)), abs_lmax_q75=float(np.quantile(lmax, .75)),
               frac_lmax_gt_0p7=float(np.mean(lmax > .7)), frac_lmax_ge_1=float(np.mean(lmax >= 1)),
               tau_lmax_median=timescale(float(np.median(lmax))),
               n_active_median=float(np.median([r['n_active'] for r in rows])),
               n_complex_top5_mean=float(np.mean([r['n_complex_top5'] for r in rows])))
    for name in ('U', 'pos'):
        if f'ov{name}_m1' not in rows[0]:
            continue
        for key in [f'm{i+1}' for i in range(N_SLOW)] + ['top5_mean', 'top5_max', 'null_mean', 'null_max5', 'iso']:
            out[f'ov{name}_{key}_median'] = float(np.median([r[f'ov{name}_{key}'] for r in rows]))
        a = np.array([r[f'ov{name}_top5_mean'] for r in rows]); b = np.array([r[f'ov{name}_null_mean'] for r in rows])
        out[f'ov{name}_top5_mean_over_null'] = float(np.mean(a) / np.mean(b))
        out[f'ov{name}_frac_states_top5_mean_gt_null'] = float(np.mean(a > b))
    return out


def fixed_points(mode, net, world, obs, act, st, Hall, hnorm, silent, args, rng, seed):
    F64 = make_cell64(net)
    Wih = net.Wih.detach().double()
    gh = heading_map(world)
    T = st.shape[1]
    visits = {}
    for p in range(len(st)):
        for t in range(20, T):
            visits.setdefault(int(st[p, t]), []).append((p, t))
    cand = [s for s in np.flatnonzero((world.room == 0) & silent)
            if len(visits.get(int(s), [])) >= 5 and len(visits.get(int(world.twin[s]), [])) >= 5]
    cand = [cand[i] for i in rng.permutation(len(cand))]
    pos, seen = [], set()
    for s in cand:                                    # distinct cells first
        if world.cell[s] not in seen:
            pos.append(s); seen.add(world.cell[s])
    pos += [s for s in cand if s not in pos]
    pos = pos[:args.n_pos]
    out = []
    for ip, s in enumerate(pos):
        print(f'  {mode} seed {seed} fixed points: position {ip + 1}/{len(pos)} [{time.strftime("%H:%M:%S")}]', flush=True)
        tw_s = int(world.twin[s])
        assert np.array_equal(world.views[s], world.views[tw_s])
        acts = [tuple(act[p, t]) for p, t in visits[int(s)]]
        vals, cnt = np.unique(np.array(acts), axis=0, return_counts=True)
        aA = vals[np.argmax(cnt)].astype(np.float32)
        hprev = int(np.argmax(aA[1:]))
        aB = aA.copy(); aB[1:] = 0; aB[1 + gh[hprev]] = 1
        x = {0: torch.from_numpy(np.concatenate([world.views[s], aA])).double() @ Wih.T,
             1: torch.from_numpy(np.concatenate([world.views[tw_s], aB])).double() @ Wih.T}
        same_input = bool(torch.equal(x[0], x[1]))
        iA = [visits[int(s)][i] for i in rng.integers(len(visits[int(s)]), size=args.n_init // 2)]
        iB = [visits[tw_s][i] for i in rng.integers(len(visits[tw_s]), size=args.n_init // 2)]
        HA = torch.stack([Hall[p, t] for p, t in iA]).double()
        HB = torch.stack([Hall[p, t] for p, t in iB]).double()
        room = np.r_[np.zeros(len(HA), int), np.ones(len(HB), int)]
        res = {}
        for key, H0, xi in (('A_xA', HA, x[0]), ('B_xB', HB, x[1]), ('B_xA', HB, x[0])):
            if key == 'B_xA' and same_input:
                res[key] = res['B_xB']
                continue
            res[key] = find_points(F64, xi, H0, args.n_iter, args.n_adam, args.lr, args.n_lbfgs)
        conds = [('actual', 'B_xB', {0: x[0], 1: x[1]})]
        if mode == 'rotation':
            conds.append(('identical', 'B_xA', {0: x[0], 1: x[0]}))
        for cname, bkey, xr in conds:
            for finder, js in (('iterate', (0,)), ('speed', (2,)), ('union', (0, 2))):
                P = torch.cat([res[k][j] for j in js for k in ('A_xA', bkey)]).numpy()
                R = torch.cat([res[k][j + 1] for j in js for k in ('A_xA', bkey)]).numpy()
                room_ = np.tile(room, len(js))
                row = dict(group=mode, seed=seed, state=int(s), twin=tw_s, cell=int(world.cell[s]),
                           heading=int(world.states[s, 2]), speed=float(aA[0]), same_held_input=same_input,
                           condition=cname, finder=finder, n_init=len(P), fp_tol=args.fp_tol,
                           median_h_norm=hnorm)
                row.update(summarise_points(P, R, room_, args.fp_tol, hnorm, F64, xr))
                # per input: distinct points reached from both rooms' inits under ONE held input
                if cname == 'identical' or same_input:
                    row['n_fp_single_input'] = row['n_fp_tol0.01']
                else:
                    row['n_fp_single_input'] = np.nan
                out.append(row)
    return out


def open_network(path, args, rng_seed):
    ck, model, net = load_net(path)
    seed, hd = ck['meta']['seed'], ck['meta']['hd_mode']
    rng = np.random.default_rng(rng_seed)
    idx = rng.permutation(args.n_files)[:args.n_open_paths]
    obs, act, pos = [], [], []
    for i in idx:
        with np.load(args.open_data / f'traj_{i:05d}.npz') as d:
            T = d['act_enc'].shape[0]
            obs.append(d['obs'][:T]); act.append(d['act_enc']); pos.append(d['pos'][:T])
    obs_t = torch.from_numpy(np.stack(obs))
    act_t = apply_hd(torch.from_numpy(np.stack(act)), hd)
    pos = np.stack(pos)
    h0 = h0_for(len(idx), seed)
    err = replica(model, net, obs_t, act_t, h0)
    Hall = net.run(obs_t, act_t, h0)
    T = act_t.shape[1]
    # position subspace: PCs (95%) of position means (>= 5 visits), t >= 10
    key = pos[:, 10:, 0] * 1000 + pos[:, 10:, 1]
    Hs = Hall[:, 10:].numpy().reshape(-1, 500); key = key.reshape(-1)
    Mm = np.array([Hs[key == k].mean(0) for k in np.unique(key) if (key == k).sum() >= 5])
    Mm -= Mm.mean(0)
    _, sv, Vt = np.linalg.svd(Mm, full_matrices=False)
    M = Vt[:int(np.searchsorted(np.cumsum(sv ** 2) / np.sum(sv ** 2), .95) + 1)].T
    xin_at = lambda p, t: torch.cat([obs_t[p, t], act_t[p, t]], -1) @ net.Wih.T
    rng2 = np.random.default_rng(5000 + seed)
    p_ = rng2.integers(len(idx), size=args.n_jac); t_ = rng2.integers(20, T - 1, size=args.n_jac)
    rows = jac_states(net.cell, Hall[p_, t_], xin_at(p_, t_ + 1), None, M.astype(np.float64), None, rng2,
                      jacf=lambda x, h: ln_jacobian(net.Whh, net.b, x, h))
    return summary_row(rows, dict(group=f'open_s2_{hd}', seed=seed, step=ck['step'], replica_max_abs_err=err,
                                  dimU=0, n_entries=-1, dim_pos=M.shape[1],
                                  median_h_norm=float(Hall.norm(dim=-1).median()), n_jac_states=len(rows)))


# --------------------------------------------------------------------------- validation
def validate(args):
    """Planted slow mode recovered; absent when not planted; fixed-point counts 1 and 2 recovered."""
    rng = np.random.default_rng(0)
    n = 500
    u = rng.standard_normal(n); u /= np.linalg.norm(u)
    A = rng.standard_normal((n, n)) / np.sqrt(n) * 0.6
    P = np.eye(n) - np.outer(u, u)
    out = []
    for name, W in (('planted_0.95', A @ P + 0.95 * np.outer(u, u)), ('not_planted', A)):
        Wt = torch.from_numpy(W)
        xin = torch.from_numpy(rng.standard_normal(n))
        cellf = lambda x, h: h @ Wt.T + x
        Q = u[:, None]
        Uother = np.linalg.qr(rng.standard_normal((n, 3)))[0]
        r = jac_states(cellf, torch.from_numpy(rng.standard_normal((5, n))), xin.expand(5, n), Q, Uother, u, rng)
        curve = linear_follow(lambda x, h: h @ Wt.T + x, torch.zeros(21, n, dtype=torch.float64), xin.expand(20, n),
                              torch.from_numpy(Q), torch.from_numpy(u))
        out.append(dict(test=name, abs_l1=r[0]['abs_l1'], abs_l2=r[0]['abs_l2'], tau_lmax=timescale(r[0]['abs_l1']),
                        ovU_m1=r[0]['ovU_m1'], ovU_top5_mean=r[0]['ovU_top5_mean'], ovU_null_mean=r[0]['ovU_null_mean'],
                        ovpos_m1=r[0]['ovpos_m1'], gain_u1_inU=r[0]['gain_u1_inU'],
                        tau_lin_follow=fit_decay(curve)[0], expected_tau=timescale(0.95) if 'planted' == name[:7] else np.nan))
    # fixed points: linear contraction (1 point) and a bistable map (2 stable, 1 unstable)
    Wl = torch.from_numpy(A)
    x = torch.from_numpy(rng.standard_normal(n))
    ut = torch.from_numpy(u)
    maps = {'linear_one_fp': (lambda xi, h: h @ Wl.T + xi, x, 1, 1),
            'bistable_two_fp': (lambda xi, h: torch.tanh(2.5 * (h @ ut))[..., None] * ut + 0.3 * (h - (h @ ut)[..., None] * ut),
                                torch.zeros(n, dtype=torch.float64), 2, 3)}
    for name, (F, xi, n_stable, n_all) in maps.items():
        H0 = torch.from_numpy(rng.standard_normal((100, n)))
        H0[:50] += 2 * ut; H0[50:] -= 2 * ut
        if name == 'bistable_two_fp':
            H0[:10] = 1e-3 * H0[:10]          # some inits near the unstable origin
        room = np.r_[np.zeros(50, int), np.ones(50, int)]
        it, itr, sp, spr = find_points(F, xi, H0, args.n_iter, args.n_adam, args.lr, args.n_lbfgs)
        hn = float(H0.norm(dim=-1).median())
        a = summarise_points(it.numpy(), itr.numpy(), room, args.fp_tol, hn, F, {0: xi, 1: xi})
        b = summarise_points(sp.numpy(), spr.numpy(), room, args.fp_tol, hn, F, {0: xi, 1: xi})
        out.append(dict(test=name, n_fp_iterate=a['n_fp_tol0.01'], n_fp_speed=b['n_fp_tol0.01'],
                        expected_iterate=n_stable, expected_speed=n_all,
                        n_converged_iterate=a['n_converged'], n_converged_speed=b['n_converged'],
                        **{f'speed_n_fp_tol{c:g}': b[f'n_fp_tol{c:g}'] for c in TOLS}))
    for o in out:
        print(o, flush=True)
    return out


def aggregate(out):
    """Per-group summary across networks (n = networks) and fixed-point tallies (n = positions)."""
    import pandas as pd
    rows = []
    for f in ('jacobian_translation.csv', 'jacobian_rotation.csv', 'jacobian_open.csv'):
        if not (out / f).exists():
            continue
        d = pd.read_csv(out / f)
        for g, x in d.groupby('group'):
            r = dict(table='jacobian', group=g, n_networks=len(x),
                     abs_lmax_median=x.abs_l1_median.median(), abs_lmax_min=x.abs_l1_median.min(),
                     abs_lmax_max=x.abs_l1_median.max(), n_networks_lmax_le_0p7=int((x.abs_l1_median <= .7).sum()),
                     tau_lmax_median=timescale(x.abs_l1_median.median()),
                     frac_states_lmax_ge_1_mean=x.frac_lmax_ge_1.mean(),
                     abs_l2_median=x.abs_l2_median.median(), abs_l5_median=x.abs_l5_median.median(),
                     abs_l10_median=x.abs_l10_median.median(), dim_pos_median=x.dim_pos.median())
            for name in ('U', 'pos'):
                c = f'ov{name}_top5_mean_median'
                if c not in x or x[c].isna().all():
                    continue
                a, b = x[c].values, x[f'ov{name}_null_mean_median'].values
                r.update({f'ov{name}_top5_mean': np.median(a), f'ov{name}_null': np.median(b),
                          f'ov{name}_iso': x[f'ov{name}_iso_median'].median(),
                          f'ov{name}_m1': x[f'ov{name}_m1_median'].median(),
                          f'ov{name}_ratio_median': np.median(a / b),
                          f'ov{name}_n_networks_above_null': int((a > b).sum()),
                          f'ov{name}_wilcoxon_p_greater': float(wilcoxon(a, b, alternative='greater').pvalue)})
            if 'tau_lin_u1_median' in x:
                r.update(dimU_median=x.dimU.median(), tau_lin_u1=x.tau_lin_u1_median.median(),
                         tau_lin_u1_min=x.tau_lin_u1_median.min(), tau_lin_u1_max=x.tau_lin_u1_median.max(),
                         tau_from_gain_u1=x.tau_from_gain_u1.median(),
                         U_block_spec_radius=x.U_block_spec_radius_median.median())
            rows.append(r)
    for f in ('fixed_points_translation.csv', 'fixed_points_rotation.csv'):
        if not (out / f).exists():
            continue
        d = pd.read_csv(out / f)
        for (g, cond, fnd), x in d.groupby(['group', 'condition', 'finder']):
            r = dict(table='fixed_points', group=g, condition=cond, finder=fnd, n_networks=x.seed.nunique(),
                     n_positions=len(x), frac_inits_converged=x.n_converged.sum() / x.n_init.sum(),
                     n_positions_all_converged=int((x.n_converged == x.n_init).sum()))
            for c in TOLS:
                v = x[f'n_fp_tol{c:g}']
                r.update({f'tol{c:g}_n1': int((v == 1).sum()), f'tol{c:g}_n2': int((v == 2).sum()),
                          f'tol{c:g}_n_ge3': int((v >= 3).sum()), f'tol{c:g}_n0': int((v == 0).sum())})
            ok2 = (x['n_fp_tol0.01'] == 2) & (x.n_fp_shared_by_rooms == 0) & (x.n_fp_reached_from_A == 1) \
                & (x.n_fp_reached_from_B == 1)
            r.update(n_positions_two_room_pure=int(ok2.sum()),
                     n_positions_one_shared=int(((x['n_fp_tol0.01'] == 1) & (x.n_fp_shared_by_rooms == 1)).sum()),
                     fp_abs_lmax_median=x.fp_abs_lmax_max.median(), fp_abs_lmax_max=x.fp_abs_lmax_max.max(),
                     max_sep_rel_median=x.max_fp_separation_rel.median())
            rows.append(r)
    write(out / 'summary.csv', rows)
    return rows


def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print('wrote', path, len(rows), 'rows', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=Path, default=Path.home() / 'symm/runs_l40s/j3_comp/compartment')
    ap.add_argument('--open-runs', type=Path, default=Path.home() / 'symm/runs_l40s/j1_main/s2')
    ap.add_argument('--data', type=Path, default=Path.home() / 'symm/data/compartment')
    ap.add_argument('--open-data', type=Path, default=Path.home() / 'symm/data/symmetry/s2')
    ap.add_argument('--out', type=Path, default=Path.home() / 'symm/results/dynamics')
    ap.add_argument('--seeds', type=int, nargs='+', default=list(range(20, 28)))
    ap.add_argument('--open-seeds', type=int, nargs='+', default=list(range(20, 30)))
    ap.add_argument('--open-hd', nargs='+', default=['full', 'axis'])
    ap.add_argument('--parts', nargs='+', default=['validate', 'translation', 'rotation', 'open', 'aggregate'])
    ap.add_argument('--n-files', type=int, default=10000)
    ap.add_argument('--n-fit', type=int, default=300)
    ap.add_argument('--n-test', type=int, default=150)
    ap.add_argument('--n-trans', type=int, default=400)
    ap.add_argument('--n-open-paths', type=int, default=100)
    ap.add_argument('--n-jac', type=int, default=300)
    ap.add_argument('--n-follow', type=int, default=100)
    ap.add_argument('--follow', type=int, default=20)
    ap.add_argument('--n-pos', type=int, default=20)
    ap.add_argument('--n-init', type=int, default=100)
    ap.add_argument('--n-iter', type=int, default=1000)
    ap.add_argument('--n-adam', type=int, default=800)
    ap.add_argument('--n-lbfgs', type=int, default=200)
    ap.add_argument('--lr', type=float, default=1e-2)
    ap.add_argument('--fp-tol', type=float, default=1e-4, help='|F(h)-h| below this counts as fixed')
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)
    if 'validate' in a.parts:
        write(a.out / 'validation.csv', validate(a))
    for mode in ('translation', 'rotation'):
        if mode not in a.parts:
            continue
        world = World(mode)
        tw, silent = translation_maps(world) if mode == 'translation' else (None, None)
        nets, fps = [], []
        for s in a.seeds:
            t0 = time.time()
            seedbase = 2000 if mode == 'translation' else 1000
            row, fp = two_room_network(mode, a.runs / mode / f'seed_{s}' / 'ckpt_final.pt', world, a,
                                       seedbase + s, tw, silent)
            nets.append(row); fps += fp
            print({k: row[k] for k in ('group', 'seed', 'dimU', 'abs_l1_median', 'ovU_top5_mean_median',
                                       'ovU_null_mean_median', 'tau_lin_u1_median')}, f'[{time.time()-t0:.0f}s]',
                  flush=True)
            write(a.out / f'jacobian_{mode}.csv', nets); write(a.out / f'fixed_points_{mode}.csv', fps)
    if 'open' in a.parts:
        rows = []
        for hd in a.open_hd:
            for s in a.open_seeds:
                t0 = time.time()
                rows.append(open_network(a.open_runs / hd / f'seed_{s}' / 'ckpt_final.pt', a, 3000 + s))
                print({k: rows[-1][k] for k in ('group', 'seed', 'abs_l1_median', 'ovpos_top5_mean_median')},
                      f'[{time.time()-t0:.0f}s]', flush=True)
                write(a.out / 'jacobian_open.csv', rows)
    if 'aggregate' in a.parts:
        aggregate(a.out)


if __name__ == '__main__':
    main()
