#!/usr/bin/env python3
"""Stage 2 on SAVED networks: retention (Definition 5), over-folding (D7) inputs, and the per-checkpoint
fold measures of D4 (A, Q, phi). No training. Predictions: program/PREDICTIONS_stage2_saved_networks_20261004.md.

Per network (one checkpoint per call):
  1. Silent steps, by rendering. Every passable (row, col, heading) of the arena is rendered with the
     same env factory and float pipeline as generate_trajectories.collect_trajectory (room-B tint
     included). Its paired state is the world symmetry applied to the whole arena:
        translation  (r, c, h) -> (r -/+ 13, c, h)          (rooms A0=(2,9), B0=(15,9))
        rotation     (r, c, h) -> (22 - r, 23 - c, h + 2)   (the compartment group, extended)
     A step is INFORMATIVE if the paired cell is not passable, or the rendered views differ, or the
     SpeedHD heading one-hot differs (speed is identical under paired actions). A room-interior step
     that is not informative is SILENT. Lag tau = steps since the last informative step (-1: none yet
     on this path). The stored view of every collected step is checked against the rendered view
     (noise-free stores must match exactly; the run aborts otherwise).
  2. R(tau): room accuracy of a path-held-out decoder (GroupKFold(5) by path; training states balanced
     between rooms per twin-paired local cell; scored on a cell-balanced subset of each lag bin).
     The decoder is trained and scored only on ELIGIBLE states: room-interior, silent, tau >= 0 (steps
     before any informative input have B = 0.5 by prediction P3 and are excluded, as D5 requires),
     collected from up to --max-paths paths, at most --bin-quota states per lag bin.
     Codes through the SAME folds and subsets:
        net_logit, net_knn   hidden state, logistic and 15-NN (D3 nonlinear check)
        mem_logit, mem_knn   memoryless code: the current input x_t = (o_t, m_t) + N(0, 0.05)
        path_logit           memoryless + a random 16-d vector per path (path-identity code)
     F(tau) = mean(mem_logit, path_logit): both estimate the same no-retention accuracy (0.5 on silent,
     cell-balanced states); max() was biased upward by path-clustered noise in the selftest.
     Eligible steps also need B >= 0.99, with B computed PER STEP on these same paths by the exact
     forward filter of ceiling_exact.py (run_filter, signal 'full'; untinted stores only).
     rho(tau) = (R - F) / (B - F) with B the mean per-step ceiling of the scored states
     (B_source = 'exact_filter_per_step'; tinted stores have no filter here: 'none_assumed_1').
  3. Per checkpoint: A (same decoder, all room-interior states; also split into B >= 0.99 and B < 0.99), Q (ridge R^2 of twin-paired local
     position, GroupKFold by path), phi = training_dynamics.spectral 'room_xhalf' (differing variance
     share of room-mean states, product of even/odd path halves), and the retention tail
     rho_tail = rho on eligible steps with tau >= 20.

Weak-cue stores (meta 'tint' > 0): iid pixel noise sigma = meta['sigma'] is added at evaluation, as in
training (run_multi.sample_batches); the rendered views for silence carry the tint, not the noise.

Peak memory (stated before the production run, then measured): a 30,000-state sample + eligible states
(at most 17 x 3,000; ~21,500 in practice), each x (500 hidden + 152 input + 5 x 168 path-null) x 4 bytes
(~300 MB for both sets while null codes exist); StandardScaler float64 copies of one fold (<= 24,000 x 500
x 8 = 96 MB, two alive); k-NN distance blocks capped by sklearn working_memory = 256 MB; ~340 MB torch /
sklearn baseline; exact-filter beliefs 500 x 1,600 x 8 = 6.4 MB per chunk; forward batches of 100 paths.
Measured (cpu-angad, /usr/bin/time -v): 858 MB with k-NN (translation, 5,000 paths read), 696 MB rotation.
History: calling model(obs, act) once per path grew RSS by ~0.35 MB per path (2.3 GB at 5,000 paths);
the batched main-trajectory forward fixed it. Bound: < 1 GB per process, one checkpoint per process.

usage: stage2_retention.py --checkpoint <ckpt> --out-prefix <dir/tag> [--knn]
       stage2_retention.py --selftest --checkpoint <ckpt> --out-prefix <dir/tag>
"""
from __future__ import annotations

import argparse
import csv
import resource
import sys
from pathlib import Path

import numpy as np
import sklearn
import torch
from scipy.optimize import curve_fit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.room_decoding_block4 import LazyTrajectoryDataset  # noqa: E402
from project5_symmetry.analysis.run_compartments import label_rooms  # noqa: E402
from project5_symmetry.analysis.run_spectrum import model_from_checkpoint  # noqa: E402
from project5_symmetry.environments.compartment_arenas import SIZE, make_compartment_env  # noqa: E402

DATA = Path.home() / 'symm/data'
BINS = tuple((i, i) for i in range(11)) + ((11, 15), (16, 20), (21, 30), (31, 50), (51, 100), (101, 10 ** 6))
TAIL = 20
MEM_NOISE = 0.05
N_PATH_DRAWS = 5


def pair(mode, r, c, h):
    if mode == 'translation':
        return (r + 13 if r <= 11 else r - 13, c, h)
    return (22 - r, 23 - c, (h + 2) % 4)


def render_table(mode, tint):
    """Rendered view of every passable state, and whether it is informative for the room label."""
    env = make_compartment_env(mode, F=7, seed=0, tint=tint)
    env.reset(seed=0)
    inner = env.unwrapped
    views = {}
    for c, r in inner.passable_positions:
        for h in range(4):
            inner.agent_pos = np.array([c, r]); inner.agent_dir = h
            v = env.observation(inner.gen_obs())['image'].reshape(-1).astype(np.float32) / 255.0
            if tint and (r, c) in inner.room_b:
                v = v + tint
            views[(int(r), int(c), h)] = v
    informative = {}
    for s, v in views.items():
        q = pair(mode, *s)
        informative[s] = q not in views or not np.array_equal(v, views[q]) or q[2] != s[2]
    env.close()
    return views, informative


def lags(inf):
    out = np.full(len(inf), -1)
    last = None
    for t, x in enumerate(inf):
        if x:
            last = t
        if last is not None:
            out[t] = t - last
    return out


def batch_ceiling(world, yroom, ds, order, T, chunk=500):
    """Exact B per step for every path in `order` (ceiling_exact.run_filter, signal 'full', noise-free,
    no tint): max(P(A), P(B)) / (P(A) + P(B)) given x_0..x_t. Paths in chunks of `chunk`
    (beliefs chunk x N x 8 bytes = 6.4 MB). Returns {path index: B (T,)}."""
    from project5_symmetry.analysis.ceiling_exact import run_filter
    out = {}
    for i in range(0, len(order), chunk):
        ids = [int(j) for j in order[i:i + chunk]]
        S, sp_ = [], []
        for j in ids:
            _, act, pos, hd = ds[j]
            p, h = pos.numpy().astype(int), hd.numpy().astype(int)
            S.append([world['index'][(int(c), int(r), int(x))] for (c, r), x in zip(p[:T], h[:T])])
            sp_.append(act.numpy()[:T, 0].astype(np.int8))
        res, _ = run_filter(world, np.array(S), np.array(sp_), 'full', {'room': (yroom, 3, None)})
        post = res['room_post']
        ab = post[..., 0] + post[..., 1]
        B = np.where(ab > 0, np.maximum(post[..., 0], post[..., 1]) / np.where(ab > 0, ab, 1), np.nan)
        out.update(zip(ids, B))
    return out


@torch.no_grad()
def collect(model, ds, n_states, quota, max_paths, seed, mode, views, informative, noise_sigma, world=None):
    """Two sets from one pass over paths (same path order for every checkpoint of a seed):
    'sample'  the first n_states states of all kinds (A, Q, phi, silent fraction, pre-informative audit)
    'elig'    room-interior silent states with tau >= 0, from up to max_paths paths, at most `quota` per lag
              bin of BINS (short lags are rare; the quota keeps long lags from dominating) (retention)."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    keys = ('H', 'x', 'pos', 'lag', 'inf', 'tid', 'B')
    sets = {s: {k: [] for k in keys} for s in ('sample', 'elig')}
    tot, mism, npaths = 0, 0, 0
    order = torch.randperm(len(ds), generator=g)[:max_paths]
    Tk = ds[0][1].shape[0] - 5
    Bmap, Pmap = {}, {}

    def load_chunk(ids):
        """Next paths, iid pixel noise drawn in path order, hidden states from ONE batched forward of the
        main trajectory (identical to model(obs, act)[1] in eval mode except the random initial state,
        which is drawn per batch; the k-step rollouts are skipped: their per-call allocations raised RSS
        by ~0.35 MB per path, 2.3 GB over 5,000 paths in the pilot)."""
        out = {}
        for j in ids:
            obs, act, pos, hd = ds[int(j)]
            raw = obs.clone()
            if noise_sigma:
                obs = obs + noise_sigma * torch.from_numpy(rng.normal(size=tuple(obs.shape)).astype(np.float32))
            out[int(j)] = [raw, obs, act, pos, hd, None]
        Ta = out[int(ids[0])][2].shape[0]
        if model is not None:
            O = torch.stack([v[1][:Ta] for v in out.values()]); A = torch.stack([v[2] for v in out.values()])
            Hb = model._forward_main_trajectory(O, A)[:, :Ta - model.k].numpy()
            for v, hb in zip(out.values(), Hb):
                v[5] = hb
        else:
            for v in out.values():
                v[5] = np.zeros((Ta - 5, 1), np.float32)
        return out
    lows = np.array([lo for lo, _ in BINS])
    filled = np.zeros(len(BINS), int)
    for pos_i, idx in enumerate(order):
        if tot >= n_states and (filled >= quota).all():
            break
        if world is not None and int(idx) not in Bmap:   # exact filter, next 500 paths, on demand
            Bmap = batch_ceiling(world[0], world[1], ds, order[pos_i:pos_i + 500], Tk)
        if int(idx) not in Pmap:
            Pmap = load_chunk(order[pos_i:pos_i + 100])
        npaths += 1
        raw, obs, act, pos, hd, h = Pmap[int(idx)]
        p, hdn = pos.numpy().astype(int), hd.numpy().astype(int)
        st = [(int(rc[1]), int(rc[0]), int(h)) for rc, h in zip(p, hdn)]
        rend = np.stack([views[s] for s in st])
        mism += int((np.abs(rend - raw.numpy()).max(1) > 0).sum())
        inf = np.array([informative[s] for s in st])
        lg = lags(inf)
        T = h.shape[0]
        room, _ = label_rooms(p[:T], mode)
        Bp = Bmap[int(idx)][:T] if world is not None else np.full(T, np.nan)
        fields = dict(H=h, x=np.concatenate([obs.numpy()[:T], act.numpy()[:T]], 1), pos=p[:T], lag=lg[:T],
                      inf=inf[:T], tid=np.full(T, int(idx)), B=Bp)
        Bok = (Bp >= 0.99) if world is not None else np.ones(T, bool)
        if tot < n_states:
            take = min(T, n_states - tot)
            for k in keys:
                sets['sample'][k].append(fields[k][:take])
            tot += take
        e = []
        for i in np.flatnonzero((room >= 0) & ~inf[:T] & (lg[:T] >= 0) & Bok):
            b = np.searchsorted(lows, lg[i], side='right') - 1
            if filled[b] < quota:
                filled[b] += 1; e.append(i)
        e = np.asarray(e, int)
        for k in keys:
            sets['elig'][k].append(fields[k][e])
    if mism:
        raise SystemExit(f'rendered views differ from stored views at {mism} steps: rendering is wrong')
    out = {s: {k: np.concatenate(v, 0) for k, v in d.items()} for s, d in sets.items()}
    out['n_paths_read'] = npaths
    return out


def balanced(room, cells, rng):
    keep = []
    for c in np.unique(cells):
        a, b = (np.flatnonzero((cells == c) & (room == r)) for r in (0, 1))
        n = min(len(a), len(b))
        if n:
            keep.extend(rng.choice(a, n, replace=False)); keep.extend(rng.choice(b, n, replace=False))
    return np.asarray(keep, dtype=int)


def logit():
    return LogisticRegression(max_iter=2000)


def knn():
    return KNeighborsClassifier(n_neighbors=15, weights='distance')


def path_predictions(codes, room, cells, tid, eligible, seed):
    """Held-out-path predictions for every eligible state, every code on the same folds."""
    rng = np.random.default_rng(seed)
    ix = np.flatnonzero(eligible)
    pred = {name: np.full(len(room), -1) for name in codes}
    for tr, te in GroupKFold(n_splits=5).split(ix, groups=tid[ix]):
        tr, te = ix[tr], ix[te]
        tr = tr[balanced(room[tr], cells[tr], rng)]
        for name, (X, make) in codes.items():
            sc = StandardScaler().fit(X[tr])
            pred[name][te] = make().fit(sc.transform(X[tr]), room[tr]).predict(sc.transform(X[te]))
        del sc
    return pred


def score(pred, room, cells, sel, rng):
    """Accuracy of every code on one cell-balanced subset of the selected states."""
    ix = np.flatnonzero(sel)
    if len(ix) == 0:
        return {name: np.nan for name in pred}, 0, ix
    ix = ix[balanced(room[ix], cells[ix], rng)]
    if len(ix) == 0:
        return {name: np.nan for name in pred}, 0, ix
    return {name: float(np.mean(p[ix] == room[ix])) for name, p in pred.items()}, len(ix), ix


def fit_exp(lag, rho):
    """rho(tau) = rho_inf + (rho_0 - rho_inf) exp(-tau / tau_m), unweighted least squares over lag bins
    (binomial weights let the R = 1 bins dominate; the pilot fit then failed). rmse reports misfit."""
    x, y = (np.asarray(v, float) for v in (lag, rho))
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4:
        return dict(rho_inf=np.nan, rho_0=np.nan, tau_m=np.nan, fit_status='insufficient')
    f = lambda t, a, b, lt: a + (b - a) * np.exp(-t / np.exp(lt))  # noqa: E731
    try:
        p, cov = curve_fit(f, x, y, p0=(min(max(y[-1], -0.9), 0.9), min(max(y[0], -0.9), 0.9), np.log(3.0)),
                           bounds=([-1, -1, np.log(0.05)], [1, 1, np.log(1e4)]), maxfev=20000)
    except (RuntimeError, ValueError):
        return dict(rho_inf=np.nan, rho_0=np.nan, tau_m=np.nan, fit_status='fit_failed')
    tau = float(np.exp(p[2]))
    st = 'ok' if np.isfinite(cov).all() and x.min() < tau < x.max() else 'unidentified_tau'
    rmse = float(np.sqrt(np.mean((f(x, *p) - y) ** 2)))
    return dict(rho_inf=float(p[0]), rho_0=float(p[1]), tau_m=tau, fit_rmse=rmse, fit_status=st)


def half_lag(lag, rho):
    """Model-free: first lag (linear interpolation between bin means) where rho falls below 0.5."""
    x, y = np.asarray(lag, float), np.asarray(rho, float)
    ok = np.isfinite(x) & np.isfinite(y); x, y = x[ok], y[ok]
    if not len(x) or y[0] < 0.5:
        return np.nan
    for i in range(1, len(x)):
        if y[i] < 0.5:
            return float(x[i - 1] + (y[i - 1] - 0.5) / (y[i - 1] - y[i]) * (x[i] - x[i - 1]))
    return np.inf


def phi_room(H, pos, tid, mode):
    """training_dynamics.metrics_j3's room_xhalf / room_full, unchanged (spectral on room partner pairs)."""
    from project5_symmetry.analysis.c2_td_discrimination import GOAL
    from project5_symmetry.analysis.training_dynamics import SIGMA_J3, cell_means, room_orbits, spectral
    cells, M, hv = cell_means(H, pos, tid)
    sub, O = room_orbits(cells, mode)
    room, loc = label_rooms(cells[sub], mode)
    f_inv = np.exp(-((loc - GOAL) ** 2).sum(1) / (2 * SIGMA_J3 ** 2))
    out = spectral(M[sub], O, {'inv': f_inv, 'spec': f_inv * (room == 0)}, [x[sub] for x in hv], 'room')
    return out['room_xhalf'], out['room_full']


def map_quality(H, loc, tid, sel):
    ix = np.flatnonzero(sel)
    pred = np.empty((len(ix), 2))
    for tr, te in GroupKFold(n_splits=5).split(ix, groups=tid[ix]):
        sc = StandardScaler().fit(H[ix[tr]])
        pred[te] = Ridge(alpha=1.0).fit(sc.transform(H[ix[tr]]), loc[ix[tr]]).predict(sc.transform(H[ix[te]]))
    return float(r2_score(loc[ix], pred))


def null_codes(d, seed):
    rng = np.random.default_rng(seed + 7)
    mem = d['x'] + rng.normal(0, MEM_NOISE, d['x'].shape).astype(np.float32)
    out = {'mem_logit': (mem, logit)}
    for k in range(N_PATH_DRAWS):   # path-identity code: accuracy averaged over independent draws
        pv = np.random.default_rng(seed + 8 + k).normal(0, 1, (100_000, 16)).astype(np.float32)
        out[f'path{k}_logit'] = (np.concatenate([mem, pv[d['tid']]], 1), logit)
    return out


def merge_path(acc):
    """Replace the per-draw path-null accuracies by their mean ('path_logit')."""
    draws = [acc.pop(f'path{k}_logit') for k in range(N_PATH_DRAWS)]
    acc['path_logit'] = float(np.mean(draws))
    return acc


def predict(null_fn, net, room, cells, tid, elig, seed, cache):
    """path_predictions for the network codes, plus the null codes' predictions. The nulls depend only
    on the paths (same paths for every checkpoint of a seed), so they are cached in `cache` (int8,
    < 1 MB) and reloaded when the path ids and eligibility mask match exactly. Folds and balanced
    training subsets are identical in both calls (same seed, one balanced() draw per fold)."""
    pred = path_predictions(net, room, cells, tid, elig, seed) if net else {}
    if cache is not None and Path(cache).exists():
        z = np.load(cache)
        if np.array_equal(z['tid'], tid) and np.array_equal(z['elig'], elig):
            return pred | {k: z[k].astype(int) for k in z.files if k not in ('tid', 'elig')}
    nulls = path_predictions(null_fn(), room, cells, tid, elig, seed)
    if cache is not None:
        tmp = f'{cache}.tmp.npz'
        np.savez(tmp, tid=tid, elig=elig, **{k: v.astype(np.int8) for k, v in nulls.items()})
        Path(tmp).rename(cache)
    return pred | nulls


def retention(e, mode, seed, extra, cache=None):
    """R(tau), F(tau), rho on the eligible set (silent, tau >= 0, B >= 0.99), path-held-out."""
    room, loc = label_rooms(e['pos'], mode)
    if len(np.unique(e['tid'])) < 5:   # no silent steps (rotation, tinted stores): retention undefined
        return [], dict(n_elig=int(len(room)), n_elig_paths=int(len(np.unique(e['tid']))))
    cells = loc[:, 0] * SIZE + loc[:, 1]
    pred = predict(lambda: null_codes(e, seed), extra, room, cells, e['tid'], room >= 0, seed,
                   f'{cache}_elig.npz' if cache else None)
    srng = np.random.default_rng(seed + 11)
    rows = []
    for lo, hi in BINS:
        sel = (e['lag'] >= lo) & (e['lag'] <= hi)
        acc, n, ix = score(pred, room, cells, sel, srng)
        acc = merge_path(acc)
        F = 0.5 * (acc['mem_logit'] + acc['path_logit']) if n else np.nan
        B = float(np.nanmean(e['B'][ix])) if n and np.isfinite(e['B'][ix]).any() else np.nan
        Bu = B if np.isfinite(B) else 1.0
        row = dict(lo=lo, hi=hi, n_scored=n, n_paths=int(len(np.unique(e['tid'][ix]))) if n else 0,
                   lag_mean=float(e['lag'][ix].mean()) if n else np.nan, F=F, B=B,
                   B_source='exact_filter_per_step' if np.isfinite(B) else 'none_assumed_1')
        for name in acc:
            row[name] = acc[name]
            row[f'rho_{name}'] = (acc[name] - F) / (Bu - F) if n and Bu > F else np.nan
        rows.append(row)
    summ = dict(n_elig=int(len(room)), n_elig_paths=int(len(np.unique(e['tid']))) if len(room) else 0)
    if len(room):
        summ['min_room_lag'] = int(e['lag'].min())
        tacc, ntail, tix = score(pred, room, cells, e['lag'] >= TAIL, srng)
        tacc = merge_path(tacc)
        Ft = 0.5 * (tacc['mem_logit'] + tacc['path_logit']) if ntail else np.nan
        Bt = float(np.nanmean(e['B'][tix])) if ntail and np.isfinite(e['B'][tix]).any() else 1.0
        summ.update(n_tail=ntail, F_tail=Ft, B_tail=Bt, **{f'tail_{k}': v for k, v in tacc.items()})
        for name in extra:
            summ[f'rho_tail_{name}'] = (tacc[name] - Ft) / (Bt - Ft) if ntail and Bt > Ft else np.nan
            Fm = tacc['mem_logit']   # sensitivity: memoryless floor alone
            summ[f'rho_tail_memF_{name}'] = (tacc[name] - Fm) / (Bt - Fm) if ntail and Bt > Fm else np.nan
            r = [x for x in rows if x['n_scored'] >= 50]
            fit = fit_exp([x['lag_mean'] for x in r], [x[f'rho_{name}'] for x in r])
            summ.update({f'{k}_{name}': v for k, v in fit.items()})
            summ[f'half_lag_{name}'] = half_lag([x['lag_mean'] for x in r], [x[f'rho_{name}'] for x in r])
        # tail-only decoder (trained and tested on tau >= TAIL states only): is the tail at floor because
        # a decoder pooled over lags misses a long-lag code?
        if 'net_logit' in extra:
            tsel = e['lag'] >= TAIL
            op = predict(lambda: {'mem_logit': null_codes(e, seed)['mem_logit']}, {'net_logit': extra['net_logit']},
                         room, cells, e['tid'], tsel & (room >= 0), seed, f'{cache}_tail.npz' if cache else None)
            oacc, _, _ = score(op, room, cells, tsel, np.random.default_rng(seed + 17))
            summ['tail_own_net_logit'], summ['tail_own_mem_logit'] = oacc['net_logit'], oacc['mem_logit']
    return rows, summ


def fold_measures(sm, mode, seed, use_knn, cache=None):
    """A (all room-interior states, path-held-out, cell-balanced), pre-informative audit, Q, phi."""
    room, loc = label_rooms(sm['pos'], mode)
    cells = loc[:, 0] * SIZE + loc[:, 1]
    inroom = room >= 0
    silent = inroom & ~sm['inf']
    net = {'net_logit': (sm['H'], logit)}
    if use_knn:
        net['net_knn'] = (sm['H'], knn)
    pred = predict(lambda: null_codes(sm, seed), net, room, cells, sm['tid'], inroom, seed,
                   f'{cache}_sample.npz' if cache else None)
    srng = np.random.default_rng(seed + 13)
    allr, nall, _ = score(pred, room, cells, inroom, srng)
    pre, npre, _ = score(pred, room, cells, inroom & (sm['lag'] < 0), srng)
    hi = sm['B'] >= 0.99
    ahi, nhi, _ = score(pred, room, cells, inroom & hi, srng)
    alo, nlo, _ = score(pred, room, cells, inroom & ~hi, srng)
    allr, pre, ahi, alo = (merge_path(x) for x in (allr, pre, ahi, alo))
    out = dict(n_states=int(len(room)), n_paths=int(len(np.unique(sm['tid']))), n_room=int(inroom.sum()),
               silent_frac=float(silent.sum() / max(inroom.sum(), 1)),
               frac_room_lag_ge0=float((inroom & (sm['lag'] >= 0)).sum() / max(inroom.sum(), 1)),
               n_all=nall, n_pre=npre, frac_room_B_ge099=float((inroom & hi).sum() / max(inroom.sum(), 1)),
               B_room_mean=float(np.nanmean(sm['B'][inroom])) if np.isfinite(sm['B'][inroom]).any() else np.nan,
               n_Bhi=nhi, n_Blo=nlo)
    out.update({f'Bhi_{k}': v for k, v in ahi.items()})
    out.update({f'Blo_{k}': v for k, v in alo.items()})
    out.update({f'A_{k}': v for k, v in allr.items()})
    out.update({f'pre_{k}': v for k, v in pre.items()})
    out['Q'] = map_quality(sm['H'], loc.astype(float), sm['tid'], inroom)
    out['phi'], out['phi_full'] = phi_room(sm['H'], sm['pos'], sm['tid'], mode)
    return out


def selftest(a, ck, mode, views, informative, noise, world):
    """Ground truth through the same retention pipeline, on the network's own eligible states."""
    d = collect(None, LazyTrajectoryDataset(str(DATA / ck['meta']['store'])), 1, a.bin_quota, a.max_paths,
                ck['meta']['seed'], mode, views, informative, noise, world)['elig']
    room, _ = label_rooms(d['pos'], mode)
    rng = np.random.default_rng(1)
    sgn = (2 * room - 1).astype(np.float32)
    lag = d['lag'].astype(float)
    def carry(p):  # room carried exactly with probability p(tau), else nothing: R = 0.5 + 0.5 p
        on = rng.random(len(room)) < p
        return (sgn * on + rng.normal(0, 0.05, len(room))).astype(np.float32)[:, None]
    synth = {'decay_tau5': carry(np.exp(-lag / 5.0)), 'plateau_0p2': carry(0.2 + 0.8 * np.exp(-lag / 5.0)),
             'none': carry(np.zeros(len(room)))}
    out = []
    for name, col in synth.items():
        rows, summ = retention(d, mode, ck['meta']['seed'], {name: (np.concatenate([d['x'], col], 1), logit)})
        out.extend(dict(code=name, **r) for r in rows)
        out.append(dict(code=name, lo='summary', **summ))
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in summ.items()}, flush=True)
    return out


def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--out-prefix', required=True)
    ap.add_argument('--n-states', type=int, default=30_000, help='all-kind sample for A, Q, phi')
    ap.add_argument('--cache-dir', default=str(Path.home() / 'symm/results/stage2/cache'))
    ap.add_argument('--bin-quota', type=int, default=3000, help='max silent tau >= 0 states per lag bin')
    ap.add_argument('--max-paths', type=int, default=5000)
    ap.add_argument('--knn', action='store_true', help='add the 15-NN decoders (D3 check)')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    sklearn.set_config(working_memory=256)
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    meta = ck['meta']
    mode, seed = meta['mode'], int(meta['seed'])
    tint, noise = float(meta.get('tint', 0.0)), float(meta.get('sigma', 0.0))
    views, informative = render_table(mode, tint)
    st = np.array(list(views))
    has_silent = bool(((label_rooms(st[:, [1, 0]], mode)[0] >= 0)
                       & ~np.array([informative[tuple(x)] for x in map(tuple, st)])).any())
    if not has_silent:   # rotation / tinted: no silent room step exists; read only the sample paths
        a.bin_quota = 0
    world = None
    if tint == 0:   # the exact filter models the untinted, noise-free world (ceiling_exact.py)
        from project5_symmetry.analysis.ceiling_exact import build_world, make_world_env, room_label
        w = build_world(make_world_env(mode))
        world = (w, room_label(w))
    Path(a.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    if a.selftest:
        write(f'{a.out_prefix}_selftest.csv', selftest(a, ck, mode, views, informative, noise, world))
        return
    model = model_from_checkpoint(ck, torch.device('cpu'))
    d = collect(model, LazyTrajectoryDataset(str(DATA / meta['store'])), a.n_states, a.bin_quota, a.max_paths, seed,
                mode, views, informative, noise, world)
    del model
    e = d['elig']
    extra = {'net_logit': (e['H'], logit)}
    if a.knn:
        extra.update(net_knn=(e['H'], knn), mem_knn=(null_codes(e, seed)['mem_logit'][0], knn))
    cache = f"{a.cache_dir}/{meta['store'].replace('/', '_')}_s{seed}_n{a.n_states}_q{a.bin_quota}"
    Path(a.cache_dir).mkdir(parents=True, exist_ok=True)
    rows, summ = retention(e, mode, seed, extra, cache)
    del d['elig'], e, extra
    summ |= fold_measures(d['sample'], mode, seed, a.knn, cache)
    ident = dict(checkpoint=a.checkpoint, store=meta['store'], mode=mode, seed=seed, step=ck['step'],
                 tint=tint, d_prime=float(meta.get('d_prime', 0.0)), eval_pixel_noise=noise,
                 n_paths_read=d['n_paths_read'])
    summ = ident | summ | dict(peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    write(f'{a.out_prefix}_bins.csv', [ident | r for r in rows])
    write(f'{a.out_prefix}_summary.csv', [summ])
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summ.items()}, flush=True)


if __name__ == '__main__':
    main()
