#!/usr/bin/env python3
"""Round 3, analysis A.3: teleportation, robust (predictions R1-R3 in program/DESIGN_round3_20261005.md).
Saved j3_comp networks only (final checkpoints, seeds 20-27); no training.

Reuses teleport_jezek.py (walk, twin replacement, sham, Fast readout, logistic decoder, latency, exact
filter with teleport hazard eps = 1e-3 as the ideal observer). Changes from that protocol:
  * no post-30 continuation walk (not needed here);
  * rotation (R1): the teleport step t* is drawn round-robin from four time-since-entry bins
    (steps since the agent entered the origin room interior: 1-5, 6-15, 16-50, 51+), so every bin is
    populated; position class (centre / wall / corner of the 6x6 room, by local cell) and heading
    (room-frame heading at t*) are recorded and stratified after the fact. 400 teleports per network.
  * translation (R3): t* is a room-interior step whose Definition-5 lag (steps since the last
    informative step, stage2_retention.pair / lags) is 3-8; the room decoder is a retention decoder fitted
    on silent room-interior steps with lag 0-30 and exact-filter B >= 0.99 (held-out accuracy reported per
    lag). 300 teleports per network.

Decoder-free readout (R2). At anchor step t (k = 0..25 after the teleport) the network rolls out its own
predicted views for t+1..t+5 (Net.rollout, future speed bits and headings as inputs; same convention as
teleport_jezek). For each room r, E_r = min over the 36 interior states c of room r WITH THE SAME ABSOLUTE
HEADING as the agent at t of the mean squared error between the prediction and the rendered views along c's
future under the agent's actual actions A[t..t+4]. The readout says "other room" when E_other < E_origin
(ties count as no switch and are reported). The heading restriction is needed: matched states of the two
rooms show identical views (asserted in teleport_jezek), so a room hypothesis is only distinguishable
through the compass. Consequence for translation: matched states share the heading, so the two candidate
sets give identical futures and E_A == E_B exactly; the readout is tied by construction (reported, not
hidden). Ground-truth check: an oracle prediction (the true future views) must make the true room win or
tie; its win and tie rates are reported per network.

Peak memory: decoder fit/test 450 paths x 200 steps x 500 x 4 B = 180 MB (+ sklearn copies); probe hidden
states at 26 anchors 400 x 26 x 500 x 4 B = 21 MB; per-anchor candidate futures 400 x 72 x 5 x 147 x 4 B
= 85 MB; filter beliefs 400 x ~600 x 8 B per step. Previous teleport_jezek run measured 1.19 GB; bound < 2 GB.
One network at a time, one process.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.run_spectrum import model_from_checkpoint  # noqa: E402
from project5_symmetry.analysis.stage2_subspace import World, Net, load_paths, h0_for  # noqa: E402
from project5_symmetry.analysis.stage2_retention import pair, lags  # noqa: E402
from project5_symmetry.analysis.teleport_jezek import (link_visible, Filter, walk, pad, Fast, decoder,  # noqa: E402
                                                       latency)
from project5_symmetry.environments.compartment_arenas import SIZE  # noqa: E402

torch.set_grad_enabled(False)
POST = 30
EPS = 1e-3
TSE_BINS = ((1, 5), (6, 15), (16, 50), (51, 10 ** 6))
LAG_RANGE = (3, 8)
CENSOR = 30          # "never switched by k = 29" is counted as 30 in medians


def informative(world):
    """Definition 5 (stage2_retention): paired state missing, view differs, or heading differs."""
    out = np.zeros(len(world.states), bool)
    for i, (r, c, h) in enumerate(world.states):
        q = pair(world.mode, int(r), int(c), int(h))
        j = world.index.get(q)
        out[i] = j is None or not np.array_equal(world.views[i], world.views[j]) or q[2] != h
    return out


def pos_class(world, s):
    i, j = world.local[s]
    return ('centre', 'wall', 'corner')[int(i in (0, SIZE - 1)) + int(j in (0, SIZE - 1))]


def run_starts(inroom):
    """For each t, the first step of the current run of True values (or -1 if inroom[t] is False)."""
    out = np.full(len(inroom), -1)
    for t in range(len(inroom)):
        if inroom[t]:
            out[t] = out[t - 1] if t > 0 and inroom[t - 1] else t
    return out


def make_probes(world, vis, inf, filt, n, rng, pre_min=30, pre_max=300):
    starts = np.flatnonzero(vis)
    probes, tries = [], 0
    while len(probes) < n:
        tries += 1
        i = len(probes)
        origin = i % 2
        S, A = walk(world, rng.choice(starts), pre_max, rng)
        S = np.array(S)
        inr = world.room[S] == origin
        entry = run_starts(inr)
        lag5 = lags(inf[S])
        ok = [t for t in range(pre_min, pre_max) if inr[t] and inr[t - 1]]
        if world.mode == 'rotation':
            lo, hi = TSE_BINS[(i // 2) % len(TSE_BINS)]
            ok = [t for t in ok if entry[t] > 0 and lo <= t - entry[t] <= hi]
        else:
            ok = [t for t in ok if LAG_RANGE[0] <= lag5[t] <= LAG_RANGE[1]]
        if not ok:
            continue
        L = max(ok)
        post_room = filt.run(S[None, :L], (np.array(A[:L]) == 2)[None], 0.)[0]
        ok = [t for t in ok if post_room[t - 1, origin] >= .99]
        if not ok:
            continue
        ts = int(rng.choice(ok))
        sham, pa = walk(world, int(S[ts]), POST, rng, stay_room=origin)
        tele = [int(world.twin[x]) for x in sham]
        for x, a, y in zip(sham[:-1], pa, sham[1:]):
            assert world.next[world.twin[x], a] == world.twin[y]
            assert np.array_equal(world.views[x], world.views[world.twin[x]])
        last_a = int(rng.choice(4, p=world.probs))
        seen = np.flatnonzero(vis[S[:ts + 1]])
        conds = {name: dict(X=np.array(list(S[:ts]) + post), A=np.array(list(A[:ts]) + pa + [last_a]))
                 for name, post in (('teleport', tele), ('sham', sham))}
        probes.append(dict(origin=origin, ts=ts, tse=int(ts - entry[ts]), lag5=int(lag5[ts]),
                           since_link=int(ts - seen[-1]) if len(seen) else -1,
                           poscls=pos_class(world, int(S[ts])), key_heading=int(world.key_heading[S[ts]]),
                           **conds))
    return probes, tries


def candidates(world):
    """cand[h] (2, 36): room-interior states of room 0 / room 1 with absolute heading h."""
    out = {}
    for h in range(4):
        rows = [np.flatnonzero((world.room == r) & (world.states[:, 2] == h)) for r in (0, 1)]
        assert all(len(x) == SIZE * SIZE for x in rows)
        out[h] = np.stack(rows)
    return out


def df_readout(world, cand, X, A, ts, origin, preds, K):
    """Decoder-free readout at anchors ts + j, j = 0..J-1. preds (n, J, K, 147) torch.
    Returns E (n, J, 2) min error per room (index = room), and oracle (n, J, 2)."""
    n, J = preds.shape[:2]
    E = np.empty((n, J, 2)); O = np.empty((n, J, 2))
    V = torch.from_numpy(world.views)
    for j in range(J):
        t = ts + j
        x = X[np.arange(n), t]
        acts = np.stack([A[np.arange(n), t + q] for q in range(K)], 1)            # (n, K)
        true_f = np.stack([X[np.arange(n), t + 1 + q] for q in range(K)], 1)      # (n, K)
        c = np.stack([cand[h] for h in world.states[x, 2]]).reshape(n, -1)          # (n, 72)
        fut = np.empty((n, c.shape[1], K), int)
        cur = c
        for q in range(K):
            cur = world.next[cur, acts[:, q][:, None]]
            fut[:, :, q] = cur
        assert (world.states[fut, 2] == world.states[true_f, 2][:, None, :]).all(), 'heading sequences differ'
        assert (world.next[x, acts[:, 0]] == true_f[:, 0]).all()
        Vf = V[fut]                                                                 # (n, 72, K, 147)
        err = ((preds[:, j][:, None] - Vf) ** 2).mean((2, 3)).numpy().reshape(n, 2, -1)
        E[:, j] = err.min(2)
        oerr = ((V[true_f][:, None] - Vf) ** 2).mean((2, 3)).numpy().reshape(n, 2, -1)
        O[:, j] = oerr.min(2)
        del Vf
    return E, O


def network(path, mode, world, vis, inf, filt, cand, args, rng):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    assert ck['meta']['mode'] == mode
    model = model_from_checkpoint(ck, torch.device('cpu'))
    net = Net(model)
    seed = ck['meta']['seed']
    K = net.k

    # ---- decoder on intact dataset paths
    order = rng.permutation(args.n_files)[:args.n_fit + args.n_test]
    obs, act, st = load_paths(world, args.data / mode, order)
    obs_t, act_t = torch.from_numpy(obs), torch.from_numpy(act)
    h0 = h0_for(len(order), seed)
    ref = model._forward_main_trajectory(obs_t[:4], act_t[:4], state=h0[:4])
    replica_err = float((ref - net.run(obs_t[:4], act_t[:4], h0[:4])).abs().max())
    assert replica_err < 1e-5, replica_err
    H = net.run(obs_t, act_t, h0).numpy()
    post = filt.run(st, act[..., 0] > .5, 0.)
    Bmax = post[..., :2].max(-1)
    tg = np.broadcast_to(np.arange(st.shape[1]), st.shape)
    inroom = world.room[st] >= 0
    lag = np.stack([lags(inf[s]) for s in st])
    fit = np.zeros(st.shape, bool); fit[:args.n_fit] = True
    if mode == 'rotation':
        elig = inroom & (tg >= 10) & (Bmax >= .99)
    else:
        elig = inroom & ~inf[st] & (lag >= 0) & (lag <= 30) & (Bmax >= .99)
    sel = elig & fit
    dec, w, b, n_dec = decoder(H[sel], world.room[st][sel], world.cell[st][sel], rng)
    te = elig & ~fit
    acc = float(balanced_accuracy_score(world.room[st][te], dec.predict(H[te])))
    lag_rows = []
    for L in range(0, 31):
        m = te & (lag == L)
        if m.sum() and len(np.unique(world.room[st][m])) == 2:
            lag_rows.append(dict(mode=mode, seed=seed, lag=L, n=int(m.sum()),
                                 acc=float(balanced_accuracy_score(world.room[st][m], dec.predict(H[m])))))
    m38 = te & (lag >= LAG_RANGE[0]) & (lag <= LAG_RANGE[1])
    acc38 = float(balanced_accuracy_score(world.room[st][m38], dec.predict(H[m38]))) if m38.any() else np.nan
    fast = Fast(net, world, w, b)
    pf, _ = fast.run(st[:4], np.where(act[:4, :, 0] > .5, 2, 0), h0[:4])
    p_ref = dec.predict_proba(H[:4].reshape(-1, H.shape[-1]))[:, 1].reshape(4, -1)
    fast_err = float(np.abs(pf - p_ref).max())
    assert fast_err < 1e-4, fast_err
    del H, obs, act, obs_t, act_t, post

    # ---- probes
    probes, tries = make_probes(world, vis, inf, filt, args.n_probe[mode], rng)
    n = len(probes)
    ts = np.array([q['ts'] for q in probes]); origin = np.array([q['origin'] for q in probes])
    other = 1 - origin
    hp = h0_for(n, seed + 7)
    J = POST - K + 1
    ks = np.arange(-5, POST)
    res = {}
    for cond in ('teleport', 'sham'):
        X = pad([q[cond]['X'] for q in probes]); A = pad([q[cond]['A'] for q in probes])
        keep = ts[:, None] + np.arange(J)[None]
        p, Hk = fast.run(X, A, hp, keep=keep)
        cols = ts[:, None] + ks[None]
        P = np.take_along_axis(np.where(other[:, None] == 1, p, 1 - p), cols, 1)       # P(other room)
        f = filt.run(X, A == 2, EPS)
        I = np.take_along_axis(np.where(other[:, None] == 1, f[..., 1], f[..., 0]), cols, 1)
        idx = ts[:, None, None] + np.arange(J)[None, :, None] + 1 + np.arange(K)[None, None, :]
        fut_a = np.take_along_axis(A, idx.reshape(n, -1), 1).reshape(idx.shape)
        fut_x = np.take_along_axis(X, idx.reshape(n, -1), 1).reshape(idx.shape)
        enc = torch.from_numpy(np.concatenate([(fut_a == 2)[..., None], np.eye(4)[world.states[fut_x, 2]]], -1)
                               .astype(np.float32))
        preds = net.rollout(Hk.reshape(-1, Hk.shape[-1]), enc.reshape(-1, K, 5)).reshape(n, J, K, -1)
        E, O = df_readout(world, cand, X, A, ts, origin, preds, K)
        Eo, Ex = E[np.arange(n), :, origin], E[np.arange(n), :, other]                 # (n, J)
        true_room = other if cond == 'teleport' else origin
        Ot, Of = O[np.arange(n), :, true_room], O[np.arange(n), :, 1 - true_room]
        res[cond] = dict(P=P, I=I, Q=(Ex < Eo).astype(float), tie=(Ex == Eo), margin=Eo - Ex,
                         o_win=(Ot < Of), o_tie=(Ot == Of), X=X)
        del Hk, preds, f

    post_k = (ks >= 0)
    diff = float(np.abs(res['teleport']['P'][:, post_k] - res['sham']['P'][:, post_k]).max())
    curve_rows, trial_rows = [], []
    for cond, R in res.items():
        P, I, Q = R['P'], R['I'], R['Q']
        for jk, k in enumerate(ks):
            row = dict(mode=mode, seed=seed, cond=cond, k=int(k), n=n, p_other_mean=float(P[:, jk].mean()),
                       dec_frac_other=float((P[:, jk] > .5).mean()), ideal_p_other_mean=float(I[:, jk].mean()),
                       ideal_frac_other=float((I[:, jk] > .5).mean()))
            if 0 <= k < J:
                row.update(df_frac_other=float(Q[:, k].mean()), df_frac_tie=float(R['tie'][:, k].mean()),
                           df_margin_mean=float(R['margin'][:, k].mean()))
            else:
                row.update(df_frac_other=np.nan, df_frac_tie=np.nan, df_margin_mean=np.nan)
            curve_rows.append(row)
        Pp, Ip = P[:, post_k], I[:, post_k]
        df_, ds_ = latency(Q)
        f_, s_ = latency(Pp); fi, si = latency(Ip)
        fJ, _ = latency(Pp[:, :J])
        for i, q in enumerate(probes):
            trial_rows.append(dict(
                mode=mode, seed=seed, cond=cond, trial=i, origin=int(origin[i]), t_star=int(ts[i]), tse=q['tse'],
                lag5=q['lag5'], since_link=q['since_link'], poscls=q['poscls'], key_heading=q['key_heading'],
                abs_heading=int(world.states[R['X'][i, ts[i]], 2]),
                p_pre1=float(P[i, 4]), dec_lat_first=f_[i], dec_lat_stable=s_[i], dec_lat_first_k0_25=fJ[i],
                df_lat_first=df_[i], df_lat_stable=ds_[i], df_tie_frac=float(R['tie'][i].mean()),
                ideal_lat_first=fi[i], ideal_lat_stable=si[i],
                oracle_win_frac=float(R['o_win'][i].mean()), oracle_tie_frac=float(R['o_tie'][i].mean())))
    net_row = dict(mode=mode, seed=seed, replica_err=replica_err, fast_err=fast_err, dec_fit_states=n_dec,
                   dec_acc_heldout=acc, dec_acc_lag3_8=acc38, n_probe=n, probe_tries=tries,
                   max_abs_p_tel_minus_sham=diff)
    return net_row, curve_rows, trial_rows, lag_rows


def write(path, rows):
    with path.open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('wrote', path, len(rows), 'rows', flush=True)


def selftest():
    assert list(run_starts(np.array([0, 1, 1, 0, 1], bool))) == [-1, 1, 1, -1, 4]
    p = np.array([[.1, .9, .9], [.1, .1, .1]])
    f, s = latency(p)
    assert f[0] == 1 and np.isnan(f[1])
    for mode in ('rotation', 'translation'):
        w = World(mode)
        cand = candidates(w)
        # oracle on random in-room walks: the true room must win or tie, never lose
        rng = np.random.default_rng(0)
        win = tie = lose = 0
        for _ in range(200):
            r = int(rng.integers(2))
            s0 = int(rng.choice(np.flatnonzero(w.room == r)))
            S, A = walk(w, s0, 5, rng, stay_room=r)
            c = cand[w.states[s0, 2]]
            fut = c.copy()
            err = np.zeros(c.shape)
            for q in range(5):
                fut = w.next[fut, A[q]]
                err += ((w.views[fut] - w.views[S[q + 1]]) ** 2).mean(-1)
            e = err.min(1)
            win += e[r] < e[1 - r]; tie += e[r] == e[1 - r]; lose += e[r] > e[1 - r]
        print(f'selftest oracle {mode}: win {win} tie {tie} lose {lose} of 200', flush=True)
        assert lose == 0
        if mode == 'translation':
            assert tie == 200, 'translation candidate futures should be identical across rooms'


def strata(out):
    """Stratum medians for R1/R2 (rotation) and the R3 summary (translation), from the trial CSV."""
    import pandas as pd
    T = pd.read_csv(out / 'r3tele_trials.csv')
    for c in ('dec_lat_first', 'df_lat_first', 'ideal_lat_first', 'dec_lat_stable', 'df_lat_stable',
              'dec_lat_first_k0_25'):
        T[c + '_c'] = T[c].fillna(CENSOR)
    T['tse_bin'] = pd.cut(T.tse, [0, 5, 15, 50, 10 ** 6], labels=['1-5', '6-15', '16-50', '51+'])
    rows = []
    for mode in ('rotation', 'translation'):
        t = T[T['mode'] == mode]
        for by in ('all', 'tse_bin', 'poscls', 'key_heading', 'origin'):
            groups = [('all', t)] if by == 'all' else list(t.groupby(by, observed=True))
            for lvl, g in groups:
                for cond, gg in g.groupby('cond'):
                    per_net = gg.groupby('seed').dec_lat_first_c.median()
                    rows.append(dict(mode=mode, stratum=by, level=str(lvl), cond=cond, n=len(gg),
                                     n_networks=gg.seed.nunique(),
                                     dec_median=gg.dec_lat_first_c.median(),
                                     dec_net_median_min=per_net.min(), dec_net_median_max=per_net.max(),
                                     dec_k0_25_median=gg.dec_lat_first_k0_25_c.median(),
                                     dec_never=float(gg.dec_lat_first.isna().mean()),
                                     dec_stable_median=gg.dec_lat_stable_c.median(),
                                     df_median=gg.df_lat_first_c.median(), df_never=float(gg.df_lat_first.isna().mean()),
                                     df_stable_median=gg.df_lat_stable_c.median(),
                                     df_tie_frac=gg.df_tie_frac.mean(),
                                     ideal_median=gg.ideal_lat_first_c.median(),
                                     ideal_never=float(gg.ideal_lat_first.isna().mean()),
                                     p_pre1_mean=gg.p_pre1.mean(),
                                     oracle_win=gg.oracle_win_frac.mean(), oracle_tie=gg.oracle_tie_frac.mean()))
    S = pd.DataFrame(rows)
    S.to_csv(out / 'r3tele_strata.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(S.round(3).to_string(index=False))
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=Path, default=Path.home() / 'symm/runs_l40s/j3_comp/compartment')
    ap.add_argument('--data', type=Path, default=Path.home() / 'symm/data/compartment')
    ap.add_argument('--out', type=Path, default=Path.home() / 'symm/results/round3_teleport')
    ap.add_argument('--modes', nargs='+', default=['rotation', 'translation'])
    ap.add_argument('--seeds', type=int, nargs='+', default=list(range(20, 28)))
    ap.add_argument('--n-files', type=int, default=10000)
    ap.add_argument('--n-fit', type=int, default=300)
    ap.add_argument('--n-test', type=int, default=150)
    ap.add_argument('--n-rot', type=int, default=400)
    ap.add_argument('--n-trans', type=int, default=300)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--strata', action='store_true')
    a = ap.parse_args()
    a.n_probe = {'rotation': a.n_rot, 'translation': a.n_trans}
    torch.set_num_threads(a.threads)
    if a.strata:
        strata(a.out); return
    selftest()
    if a.selftest:
        return
    a.out.mkdir(parents=True, exist_ok=True)
    nets, curves, trials, lagr = [], [], [], []
    for mode in a.modes:
        world = World(mode)
        vis, inf, filt, cand = link_visible(world, mode), informative(world), Filter(world), candidates(world)
        for s in a.seeds:
            t = time.time()
            row, cr, tr, lr = network(a.runs / mode / f'seed_{s}' / 'ckpt_final.pt', mode, world, vis, inf, filt,
                                      cand, a, np.random.default_rng(5000 + s))
            nets.append(row); curves += cr; trials += tr; lagr += lr
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}),
                  f'[{time.time() - t:.0f}s]', flush=True)
            write(a.out / 'r3tele_networks.csv', nets)
            write(a.out / 'r3tele_curves.csv', curves)
            write(a.out / 'r3tele_trials.csv', trials)
            write(a.out / 'r3tele_decoder_lag.csv', lagr)
    strata(a.out)


if __name__ == '__main__':
    main()
