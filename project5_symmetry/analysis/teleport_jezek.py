#!/usr/bin/env python3
"""Teleportation (Jezek, Henriksen, Treves, Moser & Moser 2011, Nature 478:246) in silico, on the
saved two-room networks (j3_comp, final checkpoints). Evaluation only; no training.

Protocol, per network (declared predictions J1-J3 in program/PREDICTIONS_novel_20261005.md):
  pre    the agent starts at a state from which a junction cell is in view, and walks with the
         training policy. The teleport step t* is a random step with t* >= 30, the agent in the
         origin room interior at t*-1 and t*, and the exact filter's room posterior >= 0.99 at
         t*-1 (so B = 1 and the room is identified). Origin alternates A, B (half each).
  teleport  the state at t* is replaced by its matched state in the other room (World.twin: the
         group image; same within-room position, same heading in the room's own frame; for
         translation, the shifted state). The walk continues for 30 actions restricted to the room
         interior (no corridor). The hidden state is continuous across the teleport.
  sham   the same path without the replacement (same room, same position): the control.
  continuation (J2, second clause)  after the 30 in-room actions, an unrestricted walk until the
         first room-interior step after a junction cell has been in view (cap 600 steps).
Step k = 0 is the first input from the destination room. The post-teleport walk of the teleport
condition is the twin image of the sham walk with the same actions (asserted state by state).

Readout: logistic room decoder (StandardScaler + LogisticRegression, balanced per cell) fitted on
intact dataset paths, room-interior steps t >= 10 where the exact filter's room posterior is >= 0.99;
its accuracy is reported on held-out dataset paths. p = P(destination room).
Ideal observer: the exact forward filter of ceiling_exact.py (view x heading likelihood, speed bit
fixes the action set) with a teleport hazard eps: b' ∝ L ⊙ ((1-eps) P_speed^T b + eps u), u
uniform over all states. eps = 1e-3 (primary) and 1e-6. With eps = 0 it is the ceiling filter.
Predicted-view error against each room: in-room views of matched states are identical
(asserted), so the error against room A and room B is the same number by construction. We report
the k=5 rollout error against the true future views, teleport vs sham.

Noise off (model.eval(), no hidden noise), as in stage2_subspace.Net (replica checked here).

Peak memory: decoder fit 300 x 200 x 500 x 4 B = 120 MB; probes are run step by step from state
indices, storing only p (300 x ~1000 x 8 B) and hidden states at 26 post steps (300 x 26 x 500 x 4 B
= 16 MB); filter beliefs 300 x ~520 x 8 B = 1.2 MB. Estimated peak < 1 GB. One network at a time.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.run_spectrum import model_from_checkpoint  # noqa: E402
from project5_symmetry.analysis.stage2_subspace import World, Net, load_paths, h0_for  # noqa: E402
from project5_symmetry.environments import compartment_arenas as ca  # noqa: E402

torch.set_grad_enabled(False)
POST = 30          # post-teleport actions in the room
PRE_K = 5          # pre-teleport steps reported
EPS = (1e-3, 1e-6)


# --------------------------------------------------------------------------- world extras
def link_visible(world, mode):
    """Per state: a junction (link) cell is in view (same definition as ceiling_exact.room_features)."""
    env = ca.make_compartment_env(mode)
    env.reset(seed=0)
    inner = env.unwrapped
    A0, SIZE, DL, J, AR = ca.A0, ca.SIZE, ca.DOOR_LOCAL, ca.JUNCTION, ca.ARENA
    rA = A0[0] + DL[0]
    if mode == 'translation':
        rB = ca.B0[0] + DL[0]
        link = {(r, J) for r in range(rA, rB + 1)}
    else:
        rB = ca.B0[0] + (SIZE - 1 - DL[0])
        link = ({(r, J) for r in range(rA, AR - 1)} | {(AR - 2, c) for c in range(1, J + 1)}
                | {(r, 1) for r in range(rB, AR - 1)})
    out = np.zeros(len(world.states), bool)
    for i, (r, c, h) in enumerate(world.states):
        inner.agent_pos = np.array([c, r]); inner.agent_dir = int(h)
        _, vis = inner.gen_obs_grid()
        for (rr, cc) in link:
            vx, vy = inner.get_view_coords(cc, rr)
            if 0 <= vx < 7 and 0 <= vy < 7 and vis[vx, vy]:
                out[i] = True
                break
    env.close()
    return out


class Filter:
    """Exact room filter on the enumerated world, optionally with a teleport hazard eps."""

    def __init__(self, world):
        _, vid = np.unique(world.views, axis=0, return_inverse=True)
        self.key = vid.ravel() * 4 + world.states[:, 2]
        N = len(world.states)
        T = [np.zeros((N, N)) for _ in range(4)]
        for a in range(4):
            T[a][np.arange(N), world.next[:, a]] = 1.
        p = world.probs                                     # left, right, forward, stop
        assert np.allclose(p, [.15, .15, .6, .1])
        self.M1 = T[2]
        self.M0 = (p[0] * T[0] + p[1] * T[1] + p[3] * T[3]) / (1 - p[2])
        self.Y = np.zeros((N, 3)); self.Y[np.arange(N), np.where(world.room < 0, 2, world.room)] = 1
        self.N = N

    def run(self, X, fwd, eps):
        """X (n,L) presented states, fwd (n,L) speed bit of the action taken at each step.
        Returns room posterior (n,L,3): A, B, neither."""
        n, L = X.shape
        u = np.full(self.N, 1. / self.N)
        out = np.empty((n, L, 3))
        b = None
        for t in range(L):
            Lk = (self.key[None, :] == self.key[X[:, t]][:, None])
            if t == 0:
                b = u[None, :] * Lk
            else:
                pred = np.where(fwd[:, t - 1][:, None], b @ self.M1, b @ self.M0)
                b = Lk * ((1 - eps) * pred + eps * u[None, :])
            z = b.sum(1)
            if np.any(z <= 0) or np.any(b[np.arange(n), X[:, t]] <= 0):
                raise AssertionError(f'filter lost the true state at t={t} (eps={eps})')
            b = b / z[:, None]
            out[:, t] = b @ self.Y
        return out


# --------------------------------------------------------------------------- probes
def walk(world, s, n, rng, stay_room=None):
    """n actions of the training policy from s. stay_room: resample actions that leave that room."""
    S, A = [s], []
    while len(A) < n:
        a = rng.choice(4, p=world.probs)
        nxt = world.next[S[-1], a]
        if stay_room is not None and world.room[nxt] != stay_room:
            continue
        A.append(a); S.append(nxt)
    return S, A


def continuation(world, vis, s, rng, cap=600):
    """Unrestricted walk until the first room-interior step after a junction view. Returns
    states, actions (one per state), index of first junction view, index of re-entry (or -1)."""
    S, A, j, r = [s], [], -1, -1
    for t in range(cap):
        if j < 0 and vis[S[-1]]:
            j = len(S) - 1
        if j >= 0 and world.room[S[-1]] >= 0 and len(S) - 1 > j:
            r = len(S) - 1
            break
        a = rng.choice(4, p=world.probs)
        A.append(a); S.append(world.next[S[-1], a])
    A.append(rng.choice(4, p=world.probs))          # action at the last state: gives it an input
    return S, A, j, r


def make_probes(world, vis, filt, n, rng, pre_min=30, pre_max=300):
    starts = np.flatnonzero(vis)
    probes, tries = [], 0
    while len(probes) < n:
        tries += 1
        origin = len(probes) % 2
        S, A = walk(world, rng.choice(starts), pre_max, rng)
        S = np.array(S)
        ok = [t for t in range(pre_min, pre_max) if world.room[S[t]] == origin and world.room[S[t - 1]] == origin]
        if not ok:
            continue
        L = max(ok)                                           # filter only as far as needed
        post_room = filt.run(S[None, :L], (np.array(A[:L]) == 2)[None], 0.)[0]
        ok = [t for t in ok if post_room[t - 1, origin] >= .99]
        if not ok:
            continue
        ts = int(rng.choice(ok))
        pre_S, pre_A = list(S[:ts]), list(A[:ts])             # states 0..t*-1, actions 0..t*-1
        sham, pa = walk(world, int(S[ts]), POST, rng, stay_room=origin)
        tele = [int(world.twin[x]) for x in sham]
        for x, a, y in zip(sham[:-1], pa, sham[1:]):
            assert world.next[world.twin[x], a] == world.twin[y]
            assert np.array_equal(world.views[x], world.views[world.twin[x]])
        conds = {}
        for name, post in (('teleport', tele), ('sham', sham)):
            cS, cA, j, r = continuation(world, vis, post[-1], rng)
            conds[name] = dict(X=np.array(pre_S + post[:-1] + cS), A=np.array(pre_A + pa + cA),
                               junction=(ts + POST + j) if j >= 0 else -1,
                               reentry=(ts + POST + r) if r >= 0 else -1)
            assert len(conds[name]['X']) == len(conds[name]['A'])
        probes.append(dict(origin=origin, ts=ts, **conds))
    return probes, tries


def pad(seqs):
    L = max(len(s) for s in seqs)
    out = np.zeros((len(seqs), L), int)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = s
        out[i, len(s):] = s[-1]
    return out


# --------------------------------------------------------------------------- network
class Fast:
    """Net.cell driven from state indices (views and headings), reading the room decoder per step."""

    def __init__(self, net, world, w, b):
        Wv, Wa = net.Wih[:, :147], net.Wih[:, 147:]
        self.net = net
        self.Vp = torch.from_numpy(world.views) @ Wv.T                  # (N, H)
        self.Hp = Wa[:, 1:].T.clone()                                    # (4, H): heading one-hot
        self.sp = Wa[:, 0].clone()                                       # speed bit
        self.head = torch.from_numpy(world.states[:, 2])
        self.w, self.b = torch.from_numpy(w).float(), float(b)

    def run(self, X, A, h0, keep=None):
        """X, A (n,L) int; returns p (n,L) and hidden states at keep (n,K) indices."""
        X, A = torch.from_numpy(X), torch.from_numpy(A)
        n, L = X.shape
        h, p = h0, torch.empty(n, L)
        kept = None if keep is None else torch.empty(n, keep.shape[1], h0.shape[1])
        for t in range(L):
            xin = self.Vp[X[:, t]] + self.Hp[self.head[X[:, t]]] + (A[:, t] == 2).float()[:, None] * self.sp
            h = self.net.cell(xin, h)
            p[:, t] = torch.sigmoid(h @ self.w + self.b)
            if keep is not None:
                for j, i in zip(*np.nonzero(keep == t)):
                    kept[j, i] = h[j]
        return p.numpy(), kept


def decoder(H, room, cell, rng):
    keep = []
    for c in np.unique(cell):
        a, b = [np.flatnonzero((cell == c) & (room == r)) for r in (0, 1)]
        m = min(len(a), len(b))
        if m:
            keep += list(rng.choice(a, m, replace=False)) + list(rng.choice(b, m, replace=False))
    keep = np.asarray(keep)
    dec = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(H[keep], room[keep])
    sc, lr = dec[0], dec[-1]
    assert list(lr.classes_) == [0, 1]
    w = lr.coef_[0] / sc.scale_
    b = lr.intercept_[0] - (sc.mean_ / sc.scale_) @ lr.coef_[0]
    return dec, w, b, len(keep)


def latency(p, thr=.5):
    """p (n,K) over post steps k = 0..K-1. First switch and first stable switch (NaN if none)."""
    sw = p > thr
    first = np.where(sw.any(1), sw.argmax(1), np.nan)
    stay = np.flip(np.logical_and.accumulate(np.flip(sw, 1), 1), 1)    # switched from k to the end
    stable = np.where(stay.any(1), stay.argmax(1), np.nan)
    return first, stable


# --------------------------------------------------------------------------- one network
def network(path, mode, world, vis, filt, args, rng):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    assert ck['meta']['mode'] == mode
    model = model_from_checkpoint(ck, torch.device('cpu'))
    net = Net(model)
    seed = ck['meta']['seed']

    # ---- decoder on intact dataset paths
    order = rng.permutation(args.n_files)[:args.n_fit + args.n_test]
    obs, act, st = load_paths(world, args.data / mode, order)
    assert np.array_equal(act[..., 1:], np.eye(4, dtype=np.float32)[world.states[st, 2]]), 'heading code is not full'
    obs_t, act_t = torch.from_numpy(obs), torch.from_numpy(act)
    h0 = h0_for(len(order), seed)
    ref = model._forward_main_trajectory(obs_t[:4], act_t[:4], state=h0[:4])
    mine = net.run(obs_t[:4], act_t[:4], h0[:4])
    replica_err = float((ref - mine).abs().max())
    assert replica_err < 1e-5, replica_err
    H = net.run(obs_t, act_t, h0).numpy()
    post = filt.run(st, act[..., 0] > .5, 0.)
    Bmax = post[..., :2].max(-1)
    T = st.shape[1]
    tg = np.broadcast_to(np.arange(T), st.shape)
    inroom = world.room[st] >= 0
    resolved = inroom & (tg >= 10) & (Bmax >= .99)
    fit = np.zeros(st.shape, bool); fit[:args.n_fit] = True
    sel = resolved & fit
    dec, w, b, n_dec = decoder(H[sel], world.room[st][sel], world.cell[st][sel], rng)
    te_res, te_all = resolved & ~fit, inroom & (tg >= 10) & ~fit
    acc_res = float(balanced_accuracy_score(world.room[st][te_res], dec.predict(H[te_res])))
    acc_all = float(balanced_accuracy_score(world.room[st][te_all], dec.predict(H[te_all])))
    share_resolved = float(resolved[~fit].sum() / (inroom & (tg >= 10))[~fit].sum())
    # fast replica of the decoder probability
    fast = Fast(net, world, w, b)
    pf, _ = fast.run(st[:4], np.where(act[:4, :, 0] > .5, 2, 0), h0[:4])
    p_ref = dec.predict_proba(H[:4].reshape(-1, H.shape[-1]))[:, 1].reshape(4, -1)
    fast_err = float(np.abs(pf - p_ref).max())
    assert fast_err < 1e-4, fast_err
    del H, obs, act, obs_t, act_t

    # ---- probes
    probes, tries = make_probes(world, vis, filt, args.n_probe, rng)
    n = len(probes)
    ts = np.array([q['ts'] for q in probes]); origin = np.array([q['origin'] for q in probes])
    dest = {'teleport': 1 - origin, 'sham': 1 - origin}       # p(other room) in both conditions
    hp = h0_for(n, seed + 7)
    K = net.k
    ks = np.arange(-PRE_K, POST + 1)
    res = {}
    for cond in ('teleport', 'sham'):
        X = pad([q[cond]['X'] for q in probes]); A = pad([q[cond]['A'] for q in probes])
        keep = ts[:, None] + np.arange(POST - K + 1)[None]       # post steps with a k-step future in the room
        p, Hk = fast.run(X, A, hp, keep=keep)
        pd = np.where(dest[cond][:, None] == 1, p, 1 - p)                  # P(destination / other room)
        cols = ts[:, None] + ks[None]
        P = np.take_along_axis(pd, cols, 1)                       # (n, len(ks))
        ideal, full = {}, {}
        for e in EPS:
            full[e] = filt.run(X, A == 2, e)
            ideal[e] = np.take_along_axis(np.where(dest[cond][:, None] == 1, full[e][..., 1], full[e][..., 0]),
                                          cols, 1)
        # rollout error at horizon 1..K against the true future views (identical in both rooms);
        # same convention as stage2_subspace: anchor t, inputs and targets at t+1..t+K
        idx = ts[:, None, None] + np.arange(keep.shape[1])[None, :, None] + 1 + np.arange(K)[None, None, :]
        fut_a = np.take_along_axis(A, idx.reshape(n, -1), 1).reshape(idx.shape)
        fut_x = np.take_along_axis(X, idx.reshape(n, -1), 1).reshape(idx.shape)
        assert (world.room[fut_x] == dest[cond][:, None, None]).all() if cond == 'teleport' else \
            (world.room[fut_x] == origin[:, None, None]).all()
        enc = torch.from_numpy(np.concatenate([(fut_a == 2)[..., None], np.eye(4)[world.states[fut_x, 2]]], -1)
                               .astype(np.float32))
        pred = net.rollout(Hk.reshape(-1, Hk.shape[-1]), enc.reshape(-1, K, 5))
        true = torch.from_numpy(world.views[fut_x.reshape(-1, K)])
        mse = ((pred - true) ** 2).mean((1, 2)).reshape(n, -1).numpy()
        # continuation: readout of the TRUE room at the first room step after a junction view
        re = np.array([q[cond]['reentry'] for q in probes])
        found = re >= 0
        true_room = np.array([world.room[q[cond]['X'][r]] if r >= 0 else -1 for q, r in zip(probes, re)])
        p_true_re = np.where(found, np.where(true_room == 1, p[np.arange(n), np.maximum(re, 0)],
                                             1 - p[np.arange(n), np.maximum(re, 0)]), np.nan)
        r0 = full[EPS[0]]
        i_true_re = np.where(found, r0[np.arange(n), np.maximum(re, 0), np.maximum(true_room, 0)], np.nan)
        res[cond] = dict(P=P, ideal=ideal, mse=mse, p_true_re=p_true_re, i_true_re=i_true_re, found=found,
                         X=X, re=re)

    # translation: teleport and sham inputs are identical in the room; check it on the network
    post_slice = (ks >= 0) & (ks < POST)                      # k = POST already carries a continuation action
    diff_tel_sham = float(np.abs(res['teleport']['P'][:, post_slice] - res['sham']['P'][:, post_slice]).max())

    curve_rows, trial_rows = [], []
    for cond in ('teleport', 'sham'):
        R = res[cond]; P = R['P']; I1, I6 = R['ideal'][EPS[0]], R['ideal'][EPS[1]]
        for j, k in enumerate(ks):
            m = R['mse'][:, k] if 0 <= k < R['mse'].shape[1] else None
            curve_rows.append(dict(
                mode=mode, seed=seed, cond=cond, k=int(k), n=n,
                p_mean=float(P[:, j].mean()), p_sd=float(P[:, j].std(ddof=1)),
                frac_switched=float((P[:, j] > .5).mean()), frac_mixed=float(((P[:, j] > .2) & (P[:, j] < .8)).mean()),
                frac_gt_08=float((P[:, j] > .8).mean()),
                ideal_p_mean=float(I1[:, j].mean()), ideal_frac_switched=float((I1[:, j] > .5).mean()),
                ideal_eps1e6_p_mean=float(I6[:, j].mean()), ideal_eps1e6_frac_switched=float((I6[:, j] > .5).mean()),
                rollout_mse_k5=float(m.mean()) if m is not None else np.nan))
        post = P[:, ks >= 0][:, :POST]                           # k = 0..29
        ipost = I1[:, ks >= 0][:, :POST]
        f, s = latency(post); fi, si = latency(ipost)
        mixed = (post > .2) & (post < .8)
        for i in range(n):
            trial_rows.append(dict(
                mode=mode, seed=seed, cond=cond, trial=i, origin=int(origin[i]), t_star=int(ts[i]),
                p_pre1=float(P[i, PRE_K - 1]), p_k0=float(post[i, 0]), p_k1=float(post[i, 1]),
                lat_first=f[i], lat_stable=s[i], ideal_lat_first=fi[i], ideal_lat_stable=si[i],
                mixed_frac_k0_29=float(mixed[i].mean()), mixed_frac_k0_4=float(mixed[i, :5].mean()),
                reentry_found=bool(R['found'][i]), reentry_step=int(R['re'][i]),
                p_true_room_at_reentry=float(R['p_true_re'][i]), ideal_true_room_at_reentry=float(R['i_true_re'][i])))
    tel = [r for r in trial_rows if r['cond'] == 'teleport']
    lf = np.array([r['lat_first'] for r in tel])
    net_row = dict(mode=mode, seed=seed, step=ck['step'], replica_max_abs_err=replica_err, fast_readout_err=fast_err,
                   dec_fit_states=n_dec, dec_acc_resolved=acc_res, dec_acc_all_room_steps=acc_all,
                   share_room_steps_resolved=share_resolved, n_probe=n, probe_tries=tries,
                   max_abs_p_teleport_minus_sham=diff_tel_sham,
                   frac_switch_within1=float(np.mean(lf <= 1)),
                   frac_never_switch=float(np.mean(np.isnan(lf))),
                   mixed_frac_k0_29=float(np.mean([r['mixed_frac_k0_29'] for r in tel])),
                   mixed_frac_k0_4=float(np.mean([r['mixed_frac_k0_4'] for r in tel])))
    return net_row, curve_rows, trial_rows


def write(path, rows):
    with path.open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('wrote', path, len(rows), 'rows', flush=True)


def selftest():
    p = np.array([[.1, .9, .9, .9], [.1, .6, .4, .9], [.1, .1, .1, .1]])
    f, s = latency(p)
    assert f[0] == 1 and s[0] == 1 and f[1] == 1 and s[1] == 3 and np.isnan(f[2]) and np.isnan(s[2]), (f, s)
    print('selftest latency ok', f, s)


def summary(out):
    """Pooled numbers for J1-J3, recomputed from the three CSVs."""
    import pandas as pd
    N = pd.read_csv(out / 'teleport_networks.csv'); C = pd.read_csv(out / 'teleport_curves.csv')
    T = pd.read_csv(out / 'teleport_trials.csv')
    for mode in ('rotation', 'translation'):
        n, c, t = N[N['mode'] == mode], C[C['mode'] == mode], T[T['mode'] == mode]
        if not len(n):
            continue
        tel, sh = t[t.cond == 'teleport'], t[t.cond == 'sham']
        print(f'== {mode}: networks {len(n)}, teleports {len(tel)}, shams {len(sh)}')
        print('decoder acc on resolved held-out steps: median %.4f range %.4f-%.4f' % (
            n.dec_acc_resolved.median(), n.dec_acc_resolved.min(), n.dec_acc_resolved.max()))
        print('share of room steps resolved (exact filter, held-out dataset paths): %.4f' % n.share_room_steps_resolved.mean())
        print('max |p_tel - p_sham| over k=0..29, per network:', n.max_abs_p_teleport_minus_sham.round(4).tolist())
        print('per-network frac switched within 1 step:', n.frac_switch_within1.round(3).tolist())
        print('per-network mixed frac k0-29:', n.mixed_frac_k0_29.round(3).tolist(), 'k0-4:', n.mixed_frac_k0_4.round(3).tolist())
        for name, d in (('teleport', tel), ('sham', sh)):
            lf = d.lat_first.to_numpy()
            print(f'{name}: pooled frac lat_first<=1 {np.mean(lf <= 1):.4f}; never switched by k=29 {np.mean(np.isnan(lf)):.4f}; '
                  f'lat_first median {np.nanmedian(lf) if np.isfinite(lf).any() else np.nan}, '
                  f'q25 {np.nanpercentile(lf, 25) if np.isfinite(lf).any() else np.nan}, q75 {np.nanpercentile(lf, 75) if np.isfinite(lf).any() else np.nan}; '
                  f'lat_stable median {np.nanmedian(d.lat_stable) if d.lat_stable.notna().any() else np.nan}; '
                  f'ideal lat_first<=1 {np.mean(d.ideal_lat_first.to_numpy() <= 1):.4f}, ideal never {d.ideal_lat_first.isna().mean():.4f}, '
                  f'ideal median {np.nanmedian(d.ideal_lat_first) if d.ideal_lat_first.notna().any() else np.nan}')
            print(f'  mixed frac k0-29 {d.mixed_frac_k0_29.mean():.4f}, k0-4 {d.mixed_frac_k0_4.mean():.4f}; p_pre1 mean {d.p_pre1.mean():.4f}; '
                  f'reentry found {d.reentry_found.mean():.4f} (n={int(d.reentry_found.sum())}); p_true_room at reentry mean '
                  f'{d.p_true_room_at_reentry.mean():.4f}, frac>0.5 {(d.p_true_room_at_reentry.dropna() > .5).mean():.4f}; '
                  f'ideal {d.ideal_true_room_at_reentry.mean():.4f}')
        g = c.groupby(['cond', 'k']).agg(p=('p_mean', 'mean'), sw=('frac_switched', 'mean'), mix=('frac_mixed', 'mean'),
                                         gt8=('frac_gt_08', 'mean'), ip=('ideal_p_mean', 'mean'),
                                         isw=('ideal_frac_switched', 'mean'), ip6=('ideal_eps1e6_p_mean', 'mean'),
                                         mse=('rollout_mse_k5', 'mean')).reset_index()
        print(g[g.k.isin([-1, 0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 29])].round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=Path, default=Path.home() / 'symm/runs_l40s/j3_comp/compartment')
    ap.add_argument('--data', type=Path, default=Path.home() / 'symm/data/compartment')
    ap.add_argument('--out', type=Path, default=Path.home() / 'symm/results/teleport')
    ap.add_argument('--modes', nargs='+', default=['rotation', 'translation'])
    ap.add_argument('--seeds', type=int, nargs='+', default=list(range(20, 28)))
    ap.add_argument('--n-files', type=int, default=10000)
    ap.add_argument('--n-fit', type=int, default=300)
    ap.add_argument('--n-test', type=int, default=150)
    ap.add_argument('--n-probe', type=int, default=300)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--summary', action='store_true')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    selftest()
    if a.selftest:
        return
    if a.summary:
        summary(a.out); return
    a.out.mkdir(parents=True, exist_ok=True)
    nets, curves, trials = [], [], []
    for mode in a.modes:
        world = World(mode)
        vis = link_visible(world, mode)
        filt = Filter(world)
        for s in a.seeds:
            t = time.time()
            row, cr, tr = network(a.runs / mode / f'seed_{s}' / 'ckpt_final.pt', mode, world, vis, filt, a,
                                  np.random.default_rng(3000 + s))
            nets.append(row); curves += cr; trials += tr
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}),
                  f'[{time.time() - t:.0f}s]', flush=True)
            write(a.out / 'teleport_networks.csv', nets)
            write(a.out / 'teleport_curves.csv', curves)
            write(a.out / 'teleport_trials.csv', trials)


if __name__ == '__main__':
    main()
