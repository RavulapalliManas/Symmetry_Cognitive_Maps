#!/usr/bin/env python3
"""Round 3, analysis A.1: find the room memory over the full retention window and switch it off
(translation two-room networks, j3_comp, final checkpoints). No training.
Declared predictions M1-M3: program/DESIGN_round3_20261005.md, section A.1 (binding, not edited).

Reused without change: stage2_subspace (World, Net exact replica, load_paths, h0_for, translation_maps,
random_equal_variance), stage2_retention (lags, balanced, path_predictions, score, map_quality, logit,
MEM_NOISE), teleport_jezek.Filter (exact room filter, B per step).

Definitions
  informative step  not silent (stage2_subspace.translation_maps: the translated state is missing or its
                    view differs); lag tau = steps since the last informative step (stage2_retention.lags).
  episode (p, tj)   tj informative, tj >= 20, followed by r >= 1 silent room-interior steps (run length r).
                    Paired state: the hidden state of another dataset path at the translated state of s[tj]
                    with the same action input (stage2_subspace.translation_network). The paired run starts
                    from it and receives path p's inputs from tj+1 on (identical views: it differs only in
                    the history, i.e. it 'entered the other room').
  window subspace W uncentred SVD of D_l = h_p(tj+l) - h_pair(l), pooled over l = 0..min(r, 30), episodes
                    from the FIT paths only; dims at 80/90/95/99 %; W = the 95 % directions.
  eligible state    TEST path, room interior, silent, tau >= 1, exact-filter B >= 0.99 (as Definition 5).
  ablation          h <- h - P_W (h - mu) at every step with tau >= 0 (every step from the last informative
                    step on; mu = mean intact fit state, room interior, t >= 10). Applied to the state that is
                    read out and fed back (stage2_subspace convention).
  random control    random_equal_variance(W): same dimension, variance within 10 %, orthogonal to W; n draws.
  room decoding     primary: path-held-out logistic decoder retrained on each condition's states
                    (stage2_retention.path_predictions, GroupKFold(5) by path, cell-balanced training and
                    scoring); also the fixed decoder fitted on intact FIT-path eligible states.
  floor             memoryless code (input x_t + N(0, 0.05)) through the same folds ('mem').
  map               path-held-out ridge R^2 of within-room position on test room-interior states, tau >= 0.
  swap (M3)         on test episodes, at lag L only: h <- h - P_W h + P_W h_pair(L); readout = fixed decoder
                    at lag L (primary) and 3 steps later (secondary). Control: the W component of another
                    test episode in the SAME room at the same lag.

Peak memory (stated before the run): fit codes 300 x 200 x 500 x 4 B = 120 MB; test codes 200 x 200 x 500 x 4 B
= 80 MB per condition, at most 2 alive (eligible subsets kept: <= 7 x 40 MB); observations 500 x 201 x 147 x 4 B
= 59 MB; filter 360 x 360 x 8 B x 4; D matrix <= 20,000 x 500 x 4 B = 40 MB. Estimate < 1.2 GB; measured value
is written as peak_rss_mb.

usage: r3_memory_ablation.py --selftest | [--seeds 20 21 ...] --out DIR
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
from scipy.linalg import subspace_angles  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.run_spectrum import model_from_checkpoint  # noqa: E402
from project5_symmetry.analysis.stage2_retention import (MEM_NOISE, balanced, lags, logit,  # noqa: E402
                                                          map_quality, path_predictions, score)
from project5_symmetry.analysis.stage2_subspace import (FRACS, Net, World, h0_for, load_paths,  # noqa: E402
                                                         random_equal_variance, translation_maps)
from project5_symmetry.analysis.teleport_jezek import Filter  # noqa: E402

torch.set_grad_enabled(False)
BINS = tuple((i, i) for i in range(1, 11)) + ((11, 15), (16, 20), (21, 30), (31, 50))
SWAP_LAGS = (0, 1, 2, 3, 5, 8, 10, 15, 20, 30, 40)
WIN = 30          # window of lags pooled for W
MIN_BIN = 100     # scored states for a lag bin to qualify
LFIX = 40         # paired-run length on test episodes (covers SWAP_LAGS and the +3 readout)


# --------------------------------------------------------------------------- synthetic ground truth
class SynthNet(Net):
    """Planted memory: h = B_pos tanh(R x) + m u, m <- clip(lam m + cue(x), -1, 1), set to 0 below |m| = dead
    (the memory ends after a finite lag: about 22 steps for lam = 0.9), plus sigma eps (default 0).
    cue(x) = +1 / -1 for (view, heading) keys seen only on the room-A / room-B side and not silent, else 0.
    u is orthogonal to the position code, so the planted memory subspace is exactly span(u).
    lam = 0 is the null network (the cue is forgotten at the next step)."""

    def __init__(self, world, lam, sigma=0., seed=0, width=500, k=64, dead=.1):
        g = np.random.default_rng(seed)
        self.k = 5
        self.Wih = torch.eye(152)
        V, vid = np.unique(world.views, axis=0, return_inverse=True)
        self.V = torch.from_numpy(V).float()
        key = vid.ravel() * 4 + world.states[:, 2]
        tw, silent = translation_maps(world)
        side = np.where(world.states[:, 0] < (2 + 15) // 2 + 1, 1., -1.)
        cue = np.zeros(len(V) * 4)
        for kk in np.unique(key):
            m = key == kk
            if not silent[m].any() and len(set(side[m])) == 1:
                cue[kk] = side[m][0]
        self.cue = torch.from_numpy(cue).float()
        Q = np.linalg.qr(g.standard_normal((width, k + 1)))[0]
        self.u = torch.from_numpy(Q[:, 0]).float()
        self.Bpos = torch.from_numpy(Q[:, 1:]).float()
        self.R = torch.from_numpy(g.standard_normal((k, 152)) * .3).float()
        self.lam, self.sigma, self.dead = lam, sigma, dead
        self.gen = torch.Generator().manual_seed(seed + 1)

    def cell(self, xin, h):
        vid = torch.cdist(xin[:, :147], self.V).argmin(1)
        c = self.cue[vid * 4 + xin[:, 148:152].argmax(1)]
        m = torch.clamp(self.lam * (h @ self.u) + c, -1, 1)
        m = torch.where(m.abs() < self.dead, torch.zeros_like(m), m) + self.sigma * torch.randn(len(h), generator=self.gen)
        return torch.tanh(xin @ self.R.T) @ self.Bpos.T + m[:, None] * self.u[None]


# --------------------------------------------------------------------------- pieces
def episodes(st, inf, room, t_min=20):
    """(p, tj, r, rm): tj informative, followed by a run of r >= 1 silent steps (door and corridor cells
    included) that reaches the room interior; rm = that room (one side of the maze for the whole run)."""
    out = []
    P, T = st.shape
    for p in range(P):
        for tj in range(t_min, T - 1):
            if not inf[p, tj]:
                continue
            r = 0
            while tj + r + 1 < T and not inf[p, tj + r + 1]:
                r += 1
            rooms = set(room[p, tj + 1:tj + 1 + r]) - {-1}
            if r >= 1 and rooms:
                assert len(rooms) == 1
                out.append((p, tj, r, rooms.pop()))
    return out


def paired_runs(net, eps, st, act, obs_t, act_t, Hall, tw, lookup, L, rng):
    """For each episode with tj + L < T: paired start state and the paired run over L steps."""
    T = act.shape[1]
    keep, starts, P_, J_ = [], [], [], []
    for i, (p, tj, r, _) in enumerate(eps):
        if tj + L >= T or tw[st[p, tj]] < 0:
            continue
        c = [(q, u) for q, u in lookup.get(int(tw[st[p, tj]]), []) if q != p and np.array_equal(act[q, u], act[p, tj])]
        if not c:
            continue
        q, u = c[rng.integers(len(c))]
        keep.append(i); starts.append(Hall[q, u]); P_.append(p); J_.append(tj)
    if not keep:
        return [], None, None
    P_, J_ = np.array(P_), np.array(J_)
    idx = J_[:, None] + 1 + np.arange(L)[None]
    o = obs_t[P_[:, None], idx]; a = act_t[P_[:, None], idx]
    h0 = torch.stack(starts)
    return keep, h0, net.run(o, a, h0)


def window_subspace(eps, keep, h0, Hp, Hall, maxlag=WIN):
    D = []
    for j, i in enumerate(keep):
        p, tj, r, _ = eps[i]
        D.append((Hall[p, tj] - h0[j]).numpy()[None])
        n = min(r, maxlag)
        D.append((Hall[p, tj + 1:tj + 1 + n] - Hp[j, :n]).numpy())
    D = np.concatenate(D)
    _, s, Vt = np.linalg.svd(D, full_matrices=False)
    cum = np.cumsum(s ** 2) / np.sum(s ** 2)
    dims = {f: int(np.searchsorted(cum, f) + 1) for f in FRACS}
    return Vt, dims, len(D)


def fit_fixed(H, room, cells, rng):
    keep = balanced(room, cells, rng)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(H[keep], room[keep])


# --------------------------------------------------------------------------- one network
def quota_select(elig, lag, quota):
    """Eligible states in path order, at most `quota` per lag bin (as stage2_retention.collect)."""
    lows = np.array([lo for lo, _ in BINS]); his = np.array([hi for _, hi in BINS])
    filled = np.zeros(len(BINS), int)
    out = np.zeros_like(elig)
    for p, t in zip(*np.nonzero(elig)):
        b = np.searchsorted(lows, lag[p, t], side='right') - 1
        if b >= 0 and lag[p, t] <= his[b] and filled[b] < quota:
            filled[b] += 1; out[p, t] = True
    return out


def analyse(net, world, obs, act, st, seed, args, rng, tag):
    obs_t, act_t = torch.from_numpy(obs), torch.from_numpy(act)
    P, T = st.shape
    h0 = h0_for(P, seed)
    tw, silent = translation_maps(world)
    inf = ~silent[st]
    lag = np.stack([lags(x) for x in inf])
    room = world.room[st]
    filt = Filter(world)
    B = np.zeros(st.shape)
    for i in range(0, P, 500):
        post = filt.run(st[i:i + 500], act[i:i + 500, :, 0] > .5, 0.)
        ab = post[..., 0] + post[..., 1]
        B[i:i + 500] = np.where(ab > 0, post[..., :2].max(-1) / np.where(ab > 0, ab, 1), 0.)
    del post
    nf, nc = args.n_fit, args.n_fit + args.n_swap          # fit paths, core paths (fit + swap)
    fit = np.arange(P) < nf
    Hall = torch.cat([net.run(obs_t[i:min(i + 200, nc)], act_t[i:min(i + 200, nc)], h0[i:min(i + 200, nc)])
                      for i in range(0, nc, 200)])
    tg = np.broadcast_to(np.arange(T), st.shape)
    elig = (room >= 0) & ~inf & (lag >= 1) & (B >= .99)
    lookup = {}
    for p in range(nc):
        for t in range(20, T):
            lookup.setdefault(int(st[p, t]), []).append((p, t))

    # ---- W from fit episodes, lags 0..30
    eps_all = episodes(st[:nc], inf[:nc], room[:nc])
    ep_fit = [e for e in eps_all if fit[e[0]]]
    ep_fit = [ep_fit[i] for i in rng.permutation(len(ep_fit))[:args.n_ep]]
    keep, hp0, Hp = paired_runs(net, ep_fit, st, act, obs_t, act_t, Hall, tw, lookup, WIN, rng)
    Vt, dims, nD = window_subspace(ep_fit, keep, hp0, Hp, Hall)
    n_ep_fit = len(keep)
    Q = Vt[:dims[.95]].T
    Qt = torch.from_numpy(Q).float()
    planted = {}
    if hasattr(net, 'u'):      # synthetic: share of the planted direction inside W, and in W's top direction
        u = net.u.numpy().astype(float)
        planted = dict(planted_u_in_W=float(np.sum((Q.T @ u) ** 2)), planted_u_cos2_top=float((Vt[0] @ u) ** 2))
    del Hp
    Hf = Hall[:nf].numpy()
    fsel = (room[:nf] >= 0) & (tg[:nf] >= 10)
    mu = Hf[fsel].mean(0); Sigma = np.cov(Hf[fsel], rowvar=False)
    fe = elig[:nf]
    cells_all = world.cell[st]
    fixed = fit_fixed(Hf[fe], room[:nf][fe], cells_all[:nf][fe], rng)
    del Hf

    # ---- conditions on test paths (all non-fit paths, run in chunks; quota-selected eligible states)
    te = np.arange(nf, P)
    E = quota_select(elig & ~fit[:, None], lag, args.quota)
    Mp = np.zeros_like(E)
    mp_paths = te[:args.n_map_paths]
    Mp[mp_paths] = ((room >= 0) & (lag >= 0))[mp_paths]
    pid = np.broadcast_to(np.arange(P)[:, None], st.shape)
    r_e, c_e, l_e, tid_e = room[E], cells_all[E], lag[E], pid[E]
    loc_m, tid_m = world.local[st[Mp]].astype(float), pid[Mp]
    X_e = np.concatenate([obs[:, :T], act], -1)[E]
    mask_all = torch.from_numpy(lag >= 0)
    mut = torch.from_numpy(mu).float()
    codes, r2, cond_info = {}, {}, {}

    def run_cond(name, hook):
        He, Hm = [], []
        for i in range(nf, P, args.chunk):
            j = min(i + args.chunk, P)
            Hc = net.run(obs_t[i:j], act_t[i:j], h0[i:j], mask=mask_all[i:j] if hook else None, hook=hook).numpy()
            He.append(Hc[E[i:j]]); Hm.append(Hc[Mp[i:j]])
            del Hc
        codes[name] = (np.concatenate(He), logit)
        r2[name] = map_quality(np.concatenate(Hm), loc_m, tid_m, np.ones(len(loc_m), bool))
    run_cond('intact', None)
    run_cond('ablW', lambda h, t, m: h - ((h - mut) @ Qt) @ Qt.T)
    for j in range(args.n_random):
        R, vr, pool = random_equal_variance(Q, Sigma, rng)
        cond_info[f'rand{j}'] = dict(var_ratio=vr, cos2_with_W=float(np.mean(np.cos(subspace_angles(Q, R)) ** 2)))
        Rt = torch.from_numpy(R).float()
        run_cond(f'rand{j}', lambda h, t, m, Rt=Rt: h - ((h - mut) @ Rt) @ Rt.T)
    g = np.random.default_rng(seed + 7)
    codes['mem'] = (X_e + g.normal(0, MEM_NOISE, X_e.shape).astype(np.float32), logit)
    pred = path_predictions(codes, r_e, c_e, tid_e, np.ones(len(r_e), bool), seed)
    for name in [k for k in codes if k != 'mem']:
        pred[f'fixed_{name}'] = fixed.predict(codes[name][0])
    bins = []
    srng = np.random.default_rng(seed + 11)
    for lo, hi in BINS:
        acc, n, ix = score(pred, r_e, c_e, (l_e >= lo) & (l_e <= hi), srng)
        row = dict(tag=tag, seed=seed, lo=lo, hi=hi, n_scored=n,
                   n_paths=int(len(np.unique(tid_e[ix]))) if n else 0)
        for k_, v in acc.items():
            row[k_] = v
        rnd = [acc[k] for k in acc if k.startswith('rand')]
        row['rand_mean'] = float(np.mean(rnd)) if n else np.nan
        row['fixed_rand_mean'] = float(np.mean([acc[k] for k in acc if k.startswith('fixed_rand')])) if n else np.nan
        bins.append(row)

    # ---- M1, M2 per network
    # qualifying lags: intact (retrained) accuracy >= 0.9 on a bin with >= MIN_BIN scored states. M1 is judged on
    # the state-weighted mean over those bins (primary; declared before the network run, after the synthetic
    # check showed +-0.06 floor noise on bins of ~130 states); the per-bin maximum is reported too.
    q = [b for b in bins if b['n_scored'] >= MIN_BIN and b['intact'] >= .9]
    r2_rand = float(np.mean([r2[k] for k in r2 if k.startswith('rand')]))
    net_row = dict(tag=tag, seed=seed, n_paths=P, n_fit_paths=nf, n_test_paths=len(te), n_swap_paths=args.n_swap,
                   n_map_states=len(loc_m), n_episodes_fit=n_ep_fit, n_D_vectors=nD, **planted,
                   **{f'dimW_{int(f * 100)}': dims[f] for f in FRACS},
                   n_eligible_test=int(E.sum()), n_qualifying_bins=len(q),
                   qualifying_lags=';'.join(f"{b['lo']}-{b['hi']}" for b in q),
                   r2_intact=r2['intact'], r2_ablW=r2['ablW'], r2_rand_mean=r2_rand,
                   rand_var_ratio_mean=float(np.mean([c['var_ratio'] for c in cond_info.values()])),
                   rand_cos2_with_W_mean=float(np.mean([c['cos2_with_W'] for c in cond_info.values()])))
    if q:
        w = np.array([b['n_scored'] for b in q], float)
        wm = lambda k: float(np.sum(w * np.array([b[k] for b in q])) / w.sum())  # noqa: E731
        dW, dR = wm('intact') - wm('ablW'), wm('intact') - wm('rand_mean')
        net_row.update(n_states_q=int(w.sum()), intact_acc_q=wm('intact'), ablW_acc_q=wm('ablW'), floor_q=wm('mem'),
                       ablW_minus_floor_q=wm('ablW') - wm('mem'),
                       max_bin_ablW_minus_floor=float(np.max([b['ablW'] - b['mem'] for b in q])),
                       fixed_intact_acc_q=wm('fixed_intact'), fixed_ablW_acc_q=wm('fixed_ablW'),
                       rand_acc_q=wm('rand_mean'), fixed_rand_acc_q=wm('fixed_rand_mean'),
                       drop_W=dW, drop_rand=dR, r2_ratio_ablW=r2['ablW'] / r2['intact'],
                       r2_cost_W=r2['intact'] - r2['ablW'], r2_cost_rand=r2['intact'] - r2_rand,
                       M1=bool(wm('ablW') - wm('mem') <= .03 and r2['ablW'] >= .9 * r2['intact']),
                       M2=bool(dR <= dW / 3 and (r2['intact'] - r2_rand) >= (r2['intact'] - r2['ablW'])))
    else:
        net_row.update(M1='no_lag_with_intact_ge_0.9', M2='no_lag_with_intact_ge_0.9')

    # ---- M3 swap on test episodes
    ep_te = [e for e in eps_all if not fit[e[0]]]          # swap paths (core, not fit)
    ep_te = [ep_te[i] for i in rng.permutation(len(ep_te))[:args.n_ep]]
    keep, hp0, Hp = paired_runs(net, ep_te, st, act, obs_t, act_t, Hall, tw, lookup, LFIX, rng)
    PQ = Qt @ Qt.T
    swap_rows = []
    for L in SWAP_LAGS:
        # swap step: lag L inside the silent run, in the room interior (L = 0: the informative step)
        ids = [j for j, i in enumerate(keep) if ep_te[i][2] >= L and ep_te[i][1] + L + 3 < T
               and (L == 0 or room[ep_te[i][0], ep_te[i][1] + L] >= 0)]
        if len(ids) < 10:
            continue
        p_ = np.array([ep_te[keep[j]][0] for j in ids]); t_ = np.array([ep_te[keep[j]][1] + L for j in ids])
        hs = Hall[p_, t_]
        hpair = hp0[ids] if L == 0 else Hp[ids, L - 1]
        rm = np.array([ep_te[keep[j]][3] for j in ids])
        ctrl_src = np.array([rng.choice(np.setdiff1d(np.flatnonzero(rm == rm[i]), [i])) for i in range(len(ids))])
        hsw = hs - hs @ PQ + hpair @ PQ
        hct = hs - hs @ PQ + hs[ctrl_src] @ PQ
        lab0, lab_sw, lab_ct = (fixed.predict(x.numpy()) for x in (hs, hsw, hct))
        lab_pair = fixed.predict(hpair.numpy())
        # +3 steps: continue path p's inputs from the swapped state
        idx = t_[:, None] + 1 + np.arange(3)[None]
        o3, a3 = obs_t[p_[:, None], idx], act_t[p_[:, None], idx]
        later = {nm: fixed.predict(net.run(o3, a3, x)[:, -1].numpy()) for nm, x in (('int', hs), ('sw', hsw), ('ct', hct))}
        ok3 = np.array([ep_te[keep[j]][2] >= L + 3 and room[ep_te[keep[j]][0], ep_te[keep[j]][1] + L + 3] >= 0 for j in ids])
        swap_rows.append(dict(
            tag=tag, seed=seed, lag=L, n=len(ids), n_plus3=int(ok3.sum()),
            intact_correct=float(np.mean(lab0 == rm)), pair_reads_other=float(np.mean(lab_pair != rm)),
            flip=float(np.mean(lab_sw != lab0)), flip_to_pair_room=float(np.mean((lab_sw != lab0) & (lab_sw != rm))),
            flip_control=float(np.mean(lab_ct != lab0)),
            flip_plus3=float(np.mean(later['sw'][ok3] != later['int'][ok3])) if ok3.any() else np.nan,
            flip_control_plus3=float(np.mean(later['ct'][ok3] != later['int'][ok3])) if ok3.any() else np.nan,
            W_norm_diff=float(((hs - hpair) @ Qt).norm(dim=-1).mean())))
    sw = {r['lag']: r for r in swap_rows}
    early = [sw[L]['flip'] for L in SWAP_LAGS if L <= 10 and L in sw]
    late = [sw[L]['flip'] for L in SWAP_LAGS if L >= 30 and L in sw]
    net_row.update(swap_control_flip_max_L_le10=float(max(sw[L]['flip_control'] for L in sw if L <= 10)) if early else np.nan,
                   swap_control_flip_max_L_ge30=float(max(sw[L]['flip_control'] for L in sw if L >= 30)) if late else np.nan,
                   swap_lags_tested=';'.join(str(L) for L in sw),
                   swap_flip_min_L_le10=float(min(early)) if early else np.nan,
                   swap_flip_max_L_ge30=float(max(late)) if late else np.nan,
                   M3=bool(early and late and min(early) >= .8 and max(late) <= .2) if early and late else 'missing_lags',
                   peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    return net_row, bins, swap_rows


def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print('wrote', path, len(rows), 'rows', flush=True)


def load(world, args, rng):
    order = rng.permutation(args.n_files)[:args.n_fit + args.n_test]
    return load_paths(world, args.data / 'translation', order)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=Path, default=Path.home() / 'symm/runs_l40s/j3_comp/compartment')
    ap.add_argument('--data', type=Path, default=Path.home() / 'symm/data/compartment')
    ap.add_argument('--out', type=Path, default=Path.home() / 'symm/results/round3_causal')
    ap.add_argument('--seeds', type=int, nargs='+', default=list(range(20, 28)))
    ap.add_argument('--n-files', type=int, default=10000)
    ap.add_argument('--n-fit', type=int, default=300)
    ap.add_argument('--n-test', type=int, default=1500, help='test paths (eligible states, chunked)')
    ap.add_argument('--n-swap', type=int, default=300, help='first test paths kept in memory for M3 episodes')
    ap.add_argument('--n-map-paths', type=int, default=800)
    ap.add_argument('--quota', type=int, default=2000, help='max eligible test states per lag bin')
    ap.add_argument('--chunk', type=int, default=250)
    ap.add_argument('--n-ep', type=int, default=800)
    ap.add_argument('--n-random', type=int, default=5)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)
    world = World('translation')
    nets, bins, swaps = [], [], []
    if a.selftest:
        obs, act, st = load(world, a, np.random.default_rng(1))
        for name, lam in (('synth_memory_lam0.9', .9), ('synth_null_lam0', 0.)):
            net = SynthNet(world, lam)
            row, b, s = analyse(net, world, obs, act, st, 0, a, np.random.default_rng(5), name)
            nets.append(row); bins += b; swaps += s
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        write(a.out / 'r3causal_memory_selftest_networks.csv', nets)
        write(a.out / 'r3causal_memory_selftest_bins.csv', bins)
        write(a.out / 'r3causal_memory_selftest_swap.csv', swaps)
        return
    for s in a.seeds:
        t = time.time()
        ck = torch.load(a.runs / 'translation' / f'seed_{s}' / 'ckpt_final.pt', map_location='cpu', weights_only=False)
        assert ck['meta']['mode'] == 'translation'
        model = model_from_checkpoint(ck, torch.device('cpu'))
        net = Net(model)
        obs, act, st = load(world, a, np.random.default_rng(4000 + s))
        o4, a4 = torch.from_numpy(obs[:4]), torch.from_numpy(act[:4])
        h4 = h0_for(4, s)
        err = float((model._forward_main_trajectory(o4, a4, state=h4) - net.run(o4, a4, h4)).abs().max())
        assert err < 1e-5, err
        row, b, sw = analyse(net, world, obs, act, st, s, a, np.random.default_rng(5000 + s), 'network')
        row['replica_max_abs_err'] = err
        nets.append(row); bins += b; swaps += sw
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}),
              f'[{time.time() - t:.0f}s]', flush=True)
        write(a.out / 'r3causal_memory_networks.csv', nets)
        write(a.out / 'r3causal_memory_bins.csv', bins)
        write(a.out / 'r3causal_memory_swap.csv', swaps)


if __name__ == '__main__':
    main()
