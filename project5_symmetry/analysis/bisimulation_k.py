#!/usr/bin/env python3
"""Does a next-k predictor keep exactly the k-step predictive equivalence (k-step bisimulation) of
histories? Two-room maze, translated rooms, signal `full`. Declared predictions: K1-K3 in
program/PREDICTIONS_theory_20261005.md. Exact enumeration plus analysis of saved networks; no training.

d_k (per step t; exact). b = exact belief P(s_t | x_0..x_t) (forward filter of ceiling_exact.py /
worth_exact.py). b_tw = the same belief with every room state's mass moved to its twin (same
within-room state, other room; translation twin map from the env's group_action); mass outside the
rooms is unchanged. Both are rolled forward under the ACTUAL future movement inputs m_{t+1..t+k}
(rollout reading, worth_exact.worth: q_j ∝ 1[hd(s) = hd_{t+j}] M_{speed_{t+j-1}}' q_{j-1}).
    tv_j  = total variation between the two predicted distributions of the view o_{t+j}
    sq_j  = squared difference of the two predicted mean views, averaged over 147 pixels
    d_k   = 1 if tv_j > EPS_TV for some j <= k  (distribution reading, primary)
    dm_k  = 1 if sq_j > EPS_SQ for some j <= k  (predictive-mean reading, as worth's V)
    mag_k = mean_{j<=k} sq_j
d_k uses per-view marginals; two joint distributions can differ with equal marginals (not tested).
Steps with t + k beyond the path have d_k = -1 (undefined) and are excluded from fractions at that k.

Validation (--part selftest, and on every real run):
  brute force: when b puts >= 0.999 on the true state, the future state path given the inputs is
  deterministic (speed fixes forward/not, the heading input fixes turns), so d_k must equal
  1[view of the true path != view of the twin path at some j <= k], with the twin path driven by the
  same actions. Any disagreement aborts.
  toy (worth_exact.toy_world): views differ only at the exits, so d_k = 1 requires exit distance <= k.
K1 comparison (--part worth): the same 2,000 x 250 trajectories (seed 0) as worth_summary.csv; Va_5
recomputed by worth_exact.worth; per-step agreement of d_5 with 1[Va_5 > 1e-12].

Networks (--part decode): j3_comp translation seeds 20-27, ckpt_final.pt, one network at a time.
Paths of compartment/translation in one fixed order (torch.randperm seed 0) for every network;
eligible states = room interior, B >= 0.99 (3-class room posterior, as worth_summary), t <= 194
(hidden state exists), until --max-elig states. Stored views are checked against the rendered table.
Decoder = stage2_retention.path_predictions (logistic, GroupKFold(5) by path, training balanced
between rooms per twin-paired local cell), scored by stage2_retention.score (cell-balanced subset per
bin). Codes on the same folds: network hidden state; memoryless input + N(0, 0.05) (floor F);
memoryless + random 16-d path vector (5 draws, path-identity null); and two ground-truth codes
(memoryless + room one-hot on all states / only where d_5 = 1).

Peak memory (stated before launch): exact part, beliefs 100 paths x N (~650 states) x 8 B = 0.5 MB.
Decode part, eligible set --max-elig 60,000: hidden 60,000 x 500 x 4 B = 120 MB; inputs 60,000 x 152 x 4
= 36 MB; null codes built once and freed: 5 x 60,000 x 168 x 4 = 200 MB; StandardScaler float64 of a
training fold 48,000 x 500 x 8 = 192 MB, two alive = 384 MB; torch/sklearn baseline ~ 350 MB.
Expected peak < 1.2 GB, bound 2 GB. Measured peak RSS is written to the summary CSV.

usage: bisimulation_k.py --part selftest|worth|decode --out <dir>
"""
from __future__ import annotations

import argparse
import csv
import resource
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.ceiling_exact import (build_world, hd_class, make_world_env,  # noqa: E402
                                                      room_features, room_label, run_filter)
from project5_symmetry.analysis.worth_exact import (door_distance, real_world, step_move,  # noqa: E402
                                                    toy_trajectories, toy_world, worth)

KS = (1, 3, 5, 10, 20)
KMAX = max(KS)
NPIX = 147
EPS_TV, EPS_SQ = 1e-9, 1e-12
FORWARD = 2


def actions_from(W, S, speed):
    """Exact action a_t from s_t -> s_{t+1} and the speed bit (turn direction from the heading)."""
    h = W['states'][:, 2]
    n, T = S.shape
    a = np.full((n, T - 1), 3)                                 # STOP
    dh = (h[S[:, 1:]] - h[S[:, :-1]]) % 4
    a[dh == 3] = 0                                             # LEFT
    a[dh == 1] = 1                                             # RIGHT
    a[speed[:, :-1] == 1] = FORWARD
    return a


def dk_pass(W, y, tw, S, speed, T_anchor, signal='full', B_min=0.99, brute=True):
    """Exact filter over anchors t < T_anchor; d_k, dm_k, mag_k on room-interior steps with B >= B_min.
    S may extend past T_anchor (future inputs). Returns per-step arrays (n, T_anchor)."""
    n, Tlen = S.shape
    N = W['N']
    hcls = hd_class(signal, W['states'][:, 2])
    key = W['obs_id'] * 4 + hcls
    Of = W['obs'].astype(np.float64) / 255.0
    nv = int(W['obs_id'].max()) + 1
    Ov = sp.csr_matrix((np.ones(N), (np.arange(N), W['obs_id'])), shape=(N, nv))
    tw_all = np.where(y < 2, tw, np.arange(N))
    assert np.all(tw_all[tw_all] == np.arange(N))              # involution
    room = y < 2
    rows = np.arange(n)
    out = {'B': np.empty((n, T_anchor)), 'pmax': np.empty((n, T_anchor))}
    for k in KS:
        out[f'd{k}'] = np.full((n, T_anchor), -1, np.int8)
        out[f'dm{k}'] = np.full((n, T_anchor), -1, np.int8)
        out[f'mag{k}'] = np.full((n, T_anchor), np.nan)
        out[f'tv{k}'] = np.full((n, T_anchor), np.nan)            # max_{j<=k} tv_j
    out['brute_checked'] = 0
    acts = actions_from(W, S, speed) if brute else None
    p0 = np.full(N, 1.0 / N)
    b = None
    for t in range(T_anchor):
        L = key[None, :] == key[S[:, t]][:, None]
        b = (p0[None, :] if t == 0 else b) * L
        b /= b.sum(1, keepdims=True)
        assert np.all(b[rows, S[:, t]] > 0)
        Ym = np.stack([b[:, y == c].sum(1) for c in range(3)], 1)
        out['B'][:, t] = Ym.max(1)
        out['pmax'][:, t] = b[rows, S[:, t]]
        act = np.where(room[S[:, t]] & (out['B'][:, t] >= B_min))[0]
        jmax = min(KMAX, Tlen - 1 - t)
        if act.size and jmax >= 1:
            qb, qt = b[act], b[act][:, tw_all]
            any_tv = np.zeros(act.size, bool)
            any_sq = np.zeros(act.size, bool)
            acc = np.zeros(act.size)
            mtv = np.zeros(act.size)
            if brute:
                cur, ctw = S[act, t].copy(), tw_all[S[act, t]].copy()
                bd = np.zeros(act.size, bool)
            for j in range(1, jmax + 1):
                lh = hcls[None, :] == hcls[S[act, t + j]][:, None]
                qb = step_move(W, qb, speed[act, t + j - 1]) * lh
                qt = step_move(W, qt, speed[act, t + j - 1]) * lh
                zb, zt = qb.sum(1, keepdims=True), qt.sum(1, keepdims=True)
                assert np.all(zb > 0)
                qb, qt = qb / zb, qt / np.where(zt > 0, zt, 1)
                dq = qb - qt
                tv = 0.5 * np.abs(np.asarray((Ov.T @ dq.T).T)).sum(1)
                sq = ((dq @ Of) ** 2).sum(1) / NPIX
                any_tv |= tv > EPS_TV
                any_sq |= sq > EPS_SQ
                mtv = np.maximum(mtv, tv)
                acc += sq
                if brute:
                    a = acts[act, t + j - 1]
                    cur, ctw = W['nxt'][a, cur], W['nxt'][a, ctw]
                    assert np.array_equal(cur, S[act, t + j])
                    bd |= W['obs_id'][cur] != W['obs_id'][ctw]
                if j in KS:
                    out[f'd{j}'][act, t] = any_tv
                    out[f'dm{j}'][act, t] = any_sq
                    out[f'mag{j}'][act, t] = acc / j
                    out[f'tv{j}'][act, t] = mtv
                    if brute:   # point-mass belief only: then the future state path is deterministic
                        pm = out['pmax'][act, t] >= 1 - 1e-12
                        bad = pm & (bd != any_tv)
                        if bad.any():
                            raise AssertionError(f'brute force disagrees with d_{j} at t={t}: {int(bad.sum())} steps')
                        out['brute_checked'] += int(pm.sum())
        if t < T_anchor - 1:
            b = step_move(W, b, speed[:, t])
    return out


def twin_map(W):
    inner = W['inner']
    y = room_label(W)
    tw = np.full(W['N'], -1, np.int64)
    for i, (c, r, h) in enumerate(W['states']):
        if y[i] < 2:
            (r2, c2), h2 = inner.group_action((int(r), int(c)), int(h))
            tw[i] = W['index'][(c2, r2, h2)]
    assert np.all(y[tw[y < 2]] == 1 - y[y < 2])
    return y, tw


def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print('wrote', path, len(rows), 'rows', flush=True)


def frac_rows(tag, out, mask, extra=None):
    r = dict(source=tag, n_steps=int(mask.sum()))
    for k in KS:
        dk, dm = out[f'd{k}'][mask], out[f'dm{k}'][mask]
        ok = dk >= 0
        r[f'n_def_k{k}'] = int(ok.sum())
        r[f'frac_d{k}'] = float((dk[ok] == 1).mean()) if ok.any() else np.nan
        r[f'frac_dm{k}'] = float((dm[ok] == 1).mean()) if ok.any() else np.nan
        r[f'mag{k}_mean'] = float(np.nanmean(out[f'mag{k}'][mask][ok])) if ok.any() else np.nan
        r[f'frac_tv{k}_gt_1e-3'] = float((out[f'tv{k}'][mask][ok] > 1e-3).mean()) if ok.any() else np.nan
    if 'pmax' in out:
        r['frac_point_mass'] = float((out['pmax'][mask] >= 1 - 1e-12).mean()) if mask.any() else np.nan
    return r | (extra or {})


# ---------------------------------------------------------------- parts
def part_selftest(out_dir):
    W, y, tw, dist = toy_world()
    S, speed = toy_trajectories(W, 2000, 200 + KMAX, 0)
    o = dk_pass(W, y, tw, S, speed, 200)
    m = (y[S[:, :200]] < 2) & (o['B'] >= 0.99)
    D = dist[S[:, :200]]
    rows = []
    for k in KS:
        dk = o[f'd{k}']
        viol = int(((dk == 1) & m & (D > k)).sum())
        hit = int(((dk == 1) & m & (D == min(k, D[m].max()))).sum())
        rows.append(dict(world='toy_two_3x3', k=k, n_steps=int(m.sum()), frac_d=float((dk[m] == 1).mean()),
                         violations_d1_with_dist_gt_k=viol, n_d1_at_dist_eq_k=hit,
                         brute_checked=o['brute_checked'],
                         agree_d_dm=float((dk[m] == o[f'dm{k}'][m]).mean())))
        print(rows[-1], flush=True)
        assert viol == 0
    assert rows[0]['n_d1_at_dist_eq_k'] > 0 and o['brute_checked'] > 0
    write(Path(out_dir) / 'bisim_selftest.csv', rows)


def part_worth(out_dir):
    """K1 on the same trajectories as worth_summary.csv (2,000 x 250, seed 0, translation, full)."""
    W, y, tw, dist, S, speed = real_world('translation', 2000, 250, 0)
    y2, tw2 = twin_map(W)
    assert np.array_equal(y, y2) and np.array_equal(tw, tw2)
    o = dk_pass(W, y, tw, S, speed, 200)
    v = worth(W, y, tw, S, speed, 'full', 200, ks=(5,))
    assert np.abs(v['B'] - o['B']).max() < 1e-10
    yS = y[S[:, :200]]
    post = (yS < 2) & (o['B'] >= 0.99)
    nzV = v['Va5'] > 1e-12
    key = W['obs_id'] * 4 + W['states'][:, 2]
    tw_all = np.where(y < 2, tw, np.arange(W['N']))
    silent = key[S[:, :200]] == key[tw_all[S[:, :200]]]
    rows = [frac_rows('worth_trajectories_post_junction', o, post,
                      dict(frac_Va5_nonzero=float(nzV[post].mean()), brute_checked=o['brute_checked'],
                           agree_d5_Va5nz=float((((o['d5'] == 1) == nzV)[post]).mean()),
                           n_d5_not_Va=int(((o['d5'] == 1) & ~nzV & post).sum()),
                           n_Va_not_d5=int(((o['d5'] != 1) & nzV & post).sum())))]
    for lab, m in (('post_silent', post & silent), ('post_informative', post & ~silent)):
        rows.append(frac_rows('worth_trajectories_' + lab, o, m,
                              dict(frac_Va5_nonzero=float(nzV[m].mean()),
                                   agree_d5_Va5nz=float((((o['d5'] == 1) == nzV)[m]).mean()))))
    D = dist[S[:, :200]]
    for dd in np.unique(D[post]):
        rows.append(frac_rows('worth_trajectories_post_junction', o, post & (D == dd), dict(door_distance=int(dd))))
    for r in rows:
        print(r, flush=True)
    write(Path(out_dir) / 'bisim_exact_worthtraj.csv', rows)


def collect_exact(W, y, tw, dist, vis_link, ds, max_elig, chunk=100):
    """Eligible states on store paths, fixed order; exact features. Returns dict of arrays."""
    import torch
    order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(0)).numpy()
    keys = ('tid', 't', 'pos', 'x', 'room', 'dist', 'since_last', 'since_first', 'silent', 'B') + \
        tuple(f'{p}{k}' for p in ('d', 'dm', 'mag', 'tv') for k in KS) + ('pmax',)
    E = {k: [] for k in keys}
    allpost = {f'd{k}': [] for k in KS}
    Of = W['obs'].astype(np.float32) / 255.0
    key_full = W['obs_id'] * 4 + W['states'][:, 2]
    tw_all = np.where(y < 2, tw, np.arange(W['N']))
    n_elig, npaths, brute = 0, 0, 0
    for i in range(0, len(order), chunk):
        ids = order[i:i + chunk]
        S, spd, X, P = [], [], [], []
        for j in ids:
            obs, act, pos, hd = ds[int(j)]
            T = act.shape[0]
            p, h = pos.numpy()[:T].astype(int), hd.numpy()[:T].astype(int)
            s = np.array([W['index'][(int(c), int(r), int(x))] for (c, r), x in zip(p, h)])
            if not np.array_equal(obs.numpy()[:T], Of[s]):
                raise SystemExit(f'stored view differs from rendered table on path {j}')
            S.append(s); spd.append(act.numpy()[:, 0].astype(np.int8))
            X.append(np.concatenate([obs.numpy()[:T], act.numpy()], 1)); P.append(p)
        S, spd = np.array(S), np.array(spd)
        Ta = S.shape[1] - 5                                    # hidden states per path (k = 5 network)
        o = dk_pass(W, y, tw, S, spd, Ta)
        brute += o['brute_checked']
        vl = vis_link[S[:, :Ta]]
        for r, j in enumerate(ids):
            sl = np.full(Ta, -1); sf = np.full(Ta, -1); last = first = None
            for t in range(Ta):
                if vl[r, t]:
                    last = t
                    first = t if first is None else first
                if last is not None:
                    sl[t], sf[t] = t - last, t - first
            st = S[r, :Ta]
            el = np.where((y[st] < 2) & (o['B'][r] >= 0.99))[0]
            for k in KS:
                allpost[f'd{k}'].append(o[f'd{k}'][r, el])
            if n_elig >= max_elig:
                continue
            el = el[:max_elig - n_elig]
            n_elig += len(el)
            if len(el):
                npaths += 1
            E['tid'].append(np.full(len(el), int(j))); E['t'].append(el); E['pos'].append(P[r][el])
            E['x'].append(X[r][el].astype(np.float32)); E['room'].append(y[st[el]])
            E['dist'].append(dist[st[el]]); E['since_last'].append(sl[el]); E['since_first'].append(sf[el])
            E['silent'].append(key_full[st[el]] == key_full[tw_all[st[el]]]); E['B'].append(o['B'][r, el])
            E['pmax'].append(o['pmax'][r, el])
            for p in ('d', 'dm', 'mag', 'tv'):
                for k in KS:
                    E[f'{p}{k}'].append(o[f'{p}{k}'][r, el])
        print(f'paths {i + len(ids)}: eligible {n_elig}', flush=True)
        if n_elig >= max_elig:
            break
    E = {k: np.concatenate(v) for k, v in E.items()}
    E['allpost'] = {k: np.concatenate(v) for k, v in allpost.items()}
    E['n_paths_read'], E['n_paths_elig'], E['brute_checked'] = i + len(ids), npaths, brute
    return E


DIST_BINS = ((1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (7, 7), (8, 99))
LAG_BINS = ((0, 5), (6, 10), (11, 20), (21, 50), (51, 999))


def bin_rows(pred, E, cells, seed, tag):
    from project5_symmetry.analysis.stage2_retention import merge_path, score
    rng = np.random.default_rng(seed + 11)
    room = E['room']
    groups = [('all', None, np.ones(len(room), bool))]
    groups += [('d5', v, E['d5'] == v) for v in (0, 1)]
    groups += [('door_distance', f'{lo}-{hi}', (E['dist'] >= lo) & (E['dist'] <= hi)) for lo, hi in DIST_BINS]
    groups += [('since_junction_last', f'{lo}-{hi}', (E['since_last'] >= lo) & (E['since_last'] <= hi))
               for lo, hi in LAG_BINS]
    groups += [('d5=0 & since_junction_last', f'{lo}-{hi}',
                (E['d5'] == 0) & (E['since_last'] >= lo) & (E['since_last'] <= hi)) for lo, hi in LAG_BINS]
    groups += [('d5=0 & since_junction_last', '>5', (E['d5'] == 0) & (E['since_last'] > 5))]
    groups += [('d5=1 & since_junction_last', f'{lo}-{hi}',
                (E['d5'] == 1) & (E['since_last'] >= lo) & (E['since_last'] <= hi)) for lo, hi in LAG_BINS]
    groups += [('d5=1 & since_junction_last', '>20', (E['d5'] == 1) & (E['since_last'] > 20))]
    groups += [('d5=0 & since_junction_last', '>20', (E['d5'] == 0) & (E['since_last'] > 20))]
    groups += [('since_junction_last>20 & door_distance', f'{lo}-{hi}',
                (E['since_last'] > 20) & (E['dist'] >= lo) & (E['dist'] <= hi)) for lo, hi in DIST_BINS]
    groups += [('silent', v, E['silent'] == bool(v)) for v in (0, 1)]
    rows = []
    for g, b, sel in groups:
        acc, n, ix = score(pred, room, cells, sel, rng)
        acc = merge_path(acc) if n else {k: np.nan for k in ('net_logit', 'mem_logit', 'path_logit')}
        r = dict(network=tag, group=g, bin=b, n_states=int(sel.sum()), n_scored=n,
                 n_paths=int(len(np.unique(E['tid'][ix]))) if n else 0,
                 B_mean=float(E['B'][ix].mean()) if n else np.nan)
        for k in KS:
            dk = E[f'd{k}'][sel]
            r[f'frac_d{k}'] = float((dk[dk >= 0] == 1).mean()) if (dk >= 0).any() else np.nan
        r.update(acc)
        if n:
            F = acc['mem_logit']
            r['rho_memF'] = (acc['net_logit'] - F) / (r['B_mean'] - F) if r['B_mean'] > F else np.nan
        rows.append(r)
    return rows


def part_decode(out_dir, runs, data, max_elig, threads, ckpts=None):
    import sklearn
    import torch
    from scipy.stats import spearmanr
    from project5_symmetry.analysis.room_decoding_block4 import LazyTrajectoryDataset
    from project5_symmetry.analysis.run_compartments import label_rooms
    from project5_symmetry.analysis.l5_room_eval import load as l5_load
    from project5_symmetry.analysis.stage2_retention import logit, null_codes, path_predictions
    from project5_symmetry.environments.compartment_arenas import SIZE
    torch.set_num_threads(threads)
    sklearn.set_config(working_memory=256)
    env = make_world_env('translation')
    W = build_world(env)
    y, tw = twin_map(W)
    inner = W['inner']
    dist = door_distance(set(inner.passable), [inner.door_a, inner.door_b], W['states'])
    vis_link = room_features(W, np.arange(W['N'])[:, None])['seen_link'][:, 0]   # per-state junction in view
    ds = LazyTrajectoryDataset(str(Path(data)))
    E = collect_exact(W, y, tw, dist, vis_link, ds, max_elig)
    out = Path(out_dir)
    ap_ = E['allpost']
    ex = [dict(source='store_paths_all_post_junction_read', n_steps=len(ap_['d5']),
               **{f'frac_d{k}': float((ap_[f'd{k}'][ap_[f'd{k}'] >= 0] == 1).mean()) for k in KS})]
    ex.append(frac_rows('store_paths_eligible_set', E, np.ones(len(E['room']), bool),
                        dict(brute_checked=E['brute_checked'], n_paths_read=E['n_paths_read'])))
    write(out / 'bisim_exact_storepaths.csv', ex)
    room, loc = label_rooms(E['pos'], 'translation')
    assert np.array_equal(room, E['room'])
    cells = loc[:, 0] * SIZE + loc[:, 1]
    tid, elig = E['tid'], np.ones(len(room), bool)
    seed = 0                                              # same folds and balanced draws for every code
    nulls = null_codes(E, seed)
    rng = np.random.default_rng(5)
    oh = np.stack([room == 0, room == 1], 1).astype(np.float32)
    mem = nulls['mem_logit'][0]
    gt = {'gt_room_all': (np.concatenate([mem, oh + rng.normal(0, 0.05, oh.shape).astype(np.float32)], 1), logit),
          'gt_room_d5': (np.concatenate([mem, oh * (E['d5'] == 1)[:, None]
                                         + rng.normal(0, 0.05, oh.shape).astype(np.float32)], 1), logit)}
    pn = path_predictions(nulls | gt, room, cells, tid, elig, seed)
    del nulls, gt, mem
    # ground-truth codes through the same scoring, reported in the 'network' slot
    rows = []
    for g in ('gt_room_all', 'gt_room_d5'):
        p = {k: v for k, v in pn.items() if k not in ('gt_room_all', 'gt_room_d5')} | {'net_logit': pn[g]}
        rows += bin_rows(p, E, cells, seed, g)
    nullp = {k: v for k, v in pn.items() if k not in ('gt_room_all', 'gt_room_d5')}
    allpred = {k: v.astype(np.int8) for k, v in pn.items()}
    allpred.update(tid=tid, t=E['t'], room=room, cells=cells, dist=E['dist'], since_last=E['since_last'],
                   since_first=E['since_first'], **{f'd{k}': E[f'd{k}'] for k in KS})
    summ = []
    if ckpts:   # lines "TAG PATH"; default: j3_comp seeds 20-27, final
        jobs = [ln.split() for ln in Path(ckpts).read_text().splitlines() if ln.strip()]
    else:
        jobs = [(f'seed_{sd}', str(Path(runs) / f'seed_{sd}' / 'ckpt_final.pt')) for sd in range(20, 28)]
    for tag_, ckp in jobs:
        ckp = Path(ckp)
        ck = torch.load(ckp, map_location='cpu', weights_only=False)
        sd = int(ck['meta']['seed'])
        assert ck['meta']['mode'] == 'translation' and ck['meta']['k'] in (1, 5)   # k = 1: round 6 door test; states t <= 194 either way
        model = l5_load(ck).eval()   # handles the L5 LeakyLayerNorm cell; else model_from_checkpoint
        torch.manual_seed(sd)
        H = np.empty((len(room), model.rnn.cell.hidden_size), np.float32)
        uid = np.unique(tid)
        with torch.no_grad():
            for i in range(0, len(uid), 100):
                ids = uid[i:i + 100]
                ob, ac = zip(*[ds[int(j)][:2] for j in ids])
                A = torch.stack(ac); O = torch.stack([o[:A.shape[1]] for o in ob])
                Hb = model._forward_main_trajectory(O, A)[:, :A.shape[1] - model.k].numpy()
                for r, j in enumerate(ids):
                    m = tid == j
                    H[m] = Hb[r, E['t'][m]]
        step = ck.get('step')
        del model, ck
        pnet = path_predictions({'net_logit': (H, logit)}, room, cells, tid, elig, seed)
        del H
        br = bin_rows(nullp | pnet, E, cells, seed, tag_)
        rows += br
        s = dict(network=tag_, checkpoint=str(ckp), step=step)
        for gname, tag in (('door_distance', ''), ('since_junction_last>20 & door_distance', 'lag>20_')):
            dd = [r for r in br if r['group'] == gname and r['n_scored'] >= 50]
            s[f'{tag}n_dist_bins'] = len(dd)
            for k in KS:   # spearmanr is nan when frac_d is constant over bins (k = 1: d_1 = 0 everywhere)
                fr = [r[f'frac_d{k}'] for r in dd]
                s[f'{tag}spearman_acc_vs_frac_d{k}'] = float(spearmanr([r['net_logit'] for r in dd], fr)[0])
                s[f'{tag}spearman_accminusF_vs_frac_d{k}'] = float(
                    spearmanr([r['net_logit'] - r['mem_logit'] for r in dd], fr)[0])
        allpred[tag_] = pnet['net_logit'].astype(np.int8)
        np.savez(out / 'bisim_predictions.npz', **allpred)   # small: 60,000 x int8 per code
        s['peak_rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        summ.append(s)
        print(s, flush=True)
        write(out / 'bisim_decode_bins.csv', rows)
        write(out / 'bisim_decode_spearman.csv', summ)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', choices=('selftest', 'worth', 'decode'), required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--runs', default=str(Path.home() / 'symm/runs_l40s/j3_comp/compartment/translation'))
    ap.add_argument('--data', default=str(Path.home() / 'symm/data/compartment/translation'))
    ap.add_argument('--max-elig', type=int, default=60_000)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--ckpts', default=None, help='file of "TAG PATH" lines (decode part); default j3_comp 20-27')
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if a.part == 'selftest':
        part_selftest(a.out)
    elif a.part == 'worth':
        part_worth(a.out)
    else:
        part_decode(a.out, a.runs, a.data, a.max_elig, a.threads, a.ckpts)


if __name__ == '__main__':
    main()
