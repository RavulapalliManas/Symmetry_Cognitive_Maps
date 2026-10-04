#!/usr/bin/env python3
"""Stage 2, Definition 9: the unfolding subspace U of saved two-room networks. No training.

Rotation networks (final checkpoints), standing U:
  differing part = room-mean state at a matched room-interior position minus the mean of the
  two rooms there; U = principal directions holding 95% of its variance (80/90/99 reported).
  Interventions act on the hidden state h_t = ReLU(LN(W_ih x_t + W_hh h_{t-1}) + b), i.e. AFTER
  the layer norm and the ReLU, on the state that is both read out and fed back. They are applied
  at every room-interior step t >= t0 of the main trajectory:
    ablate   h <- h - P_U (h - mu)              (mu = mean intact room-interior state)
    random   the same with a random subspace of equal dimension and equal variance (20 draws)
    block    W_ih x -> (I - P_U) W_ih x          (input drive into U removed, before the LN)
    swap     h <- h - P_U h + P_U h_twin          (h_twin: twin path, other room, same local
                                                  heading, same actions, same initial state)
    control  the same with the within-room 180-degree image path (same room)
  Two matched keys define the differing part: 'cell' (36 room-interior cells, the declared
  primary) and 'cell_heading' (144 twin-state pairs, cell x heading in room A's frame).
  Overlap with the position code: principal angles between U and the effective weights of the
  within-room position ridge decoder, and mean cos^2 with the map subspace (PCs of the
  room-averaged cell means, 95%).
Translation networks (final checkpoints), evoked U and holding time tau_U.

Inputs are noise-free and dropout is off (model.eval()), as in run_compartments.collect.

Peak memory (default arguments): rotation fit codes 300 paths x 200 steps x 500 x 4 B = 120 MB,
one test condition at a time 150 x 200 x 500 x 4 B = 60 MB (x3 copies inside the loop),
translation codes 400 x 200 x 500 x 4 B = 160 MB; observations 400 x 201 x 147 x 4 B = 47 MB.
Estimated peak < 1 GB. One network is held at a time.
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
from scipy.linalg import subspace_angles
from scipy.optimize import curve_fit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.run_spectrum import model_from_checkpoint  # noqa: E402
from project5_symmetry.environments.arena import PAPER_ACTION_PROBS  # noqa: E402
from project5_symmetry.environments.compartment_arenas import (A0, B0, SIZE,  # noqa: E402
                                                               make_compartment_env)

FRACS = (.80, .90, .95, .99)
torch.set_grad_enabled(False)


# --------------------------------------------------------------------------- world
class World:
    """Enumerated states (row, col, heading), views, transitions, rooms, matched keys."""

    def __init__(self, mode):
        self.mode = mode
        env = make_compartment_env(mode)
        env.reset(seed=0)
        e = env.unwrapped
        self.states = np.array([(r, c, h) for c, r in sorted(e.passable_positions)
                                for h in range(4)], dtype=int)
        self.index = {tuple(s): i for i, s in enumerate(self.states)}
        n = len(self.states)
        self.room = np.full(n, -1)
        self.local = np.full((n, 2), -1)
        self.key_heading = np.full(n, -1)          # heading in room A's frame
        self.twin = np.full(n, -1)
        self.views = np.zeros((n, 147), np.float32)
        self.next = np.zeros((n, 4), int)
        for i, (r, c, h) in enumerate(self.states):
            e.agent_pos = np.array([c, r]); e.agent_dir = int(h)
            self.views[i] = env.observation(e.gen_obs())['image'].reshape(-1) / 255.
            for a in range(4):
                e.agent_pos = np.array([c, r]); e.agent_dir = int(h)
                e.step(a)
                cc, rr = e.agent_pos
                self.next[i, a] = self.index[(int(rr), int(cc), int(e.agent_dir))]
            room = 0 if (r, c) in e.room_a else 1 if (r, c) in e.room_b else -1
            self.room[i] = room
            if room >= 0:
                pos, hh = e.group_action((r, c), h)
                self.twin[i] = self.index[(*pos, hh)]
                rr, cc = (r, c) if room == 0 else pos
                self.local[i] = (rr - A0[0], cc - A0[1])
                self.key_heading[i] = h if room == 0 else hh
        env.close()
        self.cell = np.where(self.room >= 0, self.local[:, 0] * SIZE + self.local[:, 1], -1)
        self.key = np.where(self.room >= 0, self.cell * 4 + self.key_heading, -1)
        probs = np.asarray(PAPER_ACTION_PROBS[:4], float)
        self.probs = probs / probs.sum()

    def state_ids(self, pos, heading):
        return np.array([self.index[(int(p[1]), int(p[0]), int(h))] for p, h in zip(pos, heading)])

    def act_enc(self, states, actions):
        return np.column_stack([actions == 2, np.eye(4)[self.states[states[:-1], 2]]]).astype(np.float32)

    def within_room_image(self, s):
        """180-degree rotation of a room-interior state about its own room's centre."""
        r, c, h = self.states[s]
        r0, c0 = (A0 if self.room[s] == 0 else B0)
        return self.index[(r0 + SIZE - 1 - (r - r0), c0 + SIZE - 1 - (c - c0), (h + 2) % 4)]


def load_paths(world, data_dir, idx):
    obs, act, st = [], [], []
    for i in idx:
        with np.load(Path(data_dir) / f'traj_{i:05d}.npz') as d:
            s = world.state_ids(d['pos'], d['heading'])
            T = d['act_enc'].shape[0]
            obs.append(d['obs'][:T]); act.append(d['act_enc']); st.append(s[:T])
    obs, act, st = np.stack(obs), np.stack(act), np.stack(st)
    # the views the network saw must be the views we enumerate (else every label is suspect)
    err = np.abs(obs - world.views[st]).max()
    assert err < 1e-5, f'dataset views differ from rendered views by {err}'
    return obs, act, st


# --------------------------------------------------------------------------- network
class Net:
    """Step-by-step replica of pRNN_th._forward_main_trajectory with hooks (checked exactly)."""

    def __init__(self, model):
        cell = model.rnn.cell
        self.Wih, self.Whh, self.b = cell.weight_ih, cell.weight_hh, cell.bias
        self.model = model
        self.k = model.k

    def cell(self, xin, h):
        x = xin + h @ self.Whh.T
        x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True, unbiased=False) + 1e-4)
        return torch.relu(x + self.b)

    def run(self, obs, act, h0, mask=None, hook=None, block=None):
        """obs (B,T,147), act (B,T,5), h0 (B,H); mask (B,T) bool marks intervened steps.
        hook(h, t, m) returns the intervened h for rows m; block = Q (H,d) blocks input into U."""
        B, T, _ = act.shape
        xin_all = torch.cat([obs[:, :T], act], -1) @ self.Wih.T
        h, out = h0, torch.empty(B, T, h0.shape[1])
        for t in range(T):
            xin = xin_all[:, t]
            if block is not None and mask is not None and mask[:, t].any():
                m = mask[:, t]
                xin = xin.clone()
                xin[m] = xin[m] - (xin[m] @ block) @ block.T
            h = self.cell(xin, h)
            if hook is not None and mask is not None and mask[:, t].any():
                h = h.clone()
                m = mask[:, t]
                h[m] = hook(h[m], t, m)
            out[:, t] = h
        return out

    def rollout(self, h, fut_act):
        """Predicted views th = 1..k from anchor states h (N,H) with future actions (N,k,5)."""
        preds = []
        zeros = torch.zeros(h.shape[0], 147)
        for th in range(self.k):
            h = self.cell(torch.cat([zeros, fut_act[:, th]], -1) @ self.Wih.T, h)
            preds.append(self.model.outlayer(h))
        return torch.stack(preds, 1)


def h0_for(n, seed, width=500, sigma=0.1):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, width, generator=g) * sigma


# --------------------------------------------------------------------------- geometry
def differing_subspace(H, room, key, n_keys, min_count=5):
    """Uncentred SVD of the differing part d = m_room - (m_0 + m_1)/2 over matched keys."""
    D = []
    for k in range(n_keys):
        a, b = (room == 0) & (key == k), (room == 1) & (key == k)
        if a.sum() >= min_count and b.sum() >= min_count:
            D.append((H[a].mean(0) - H[b].mean(0)) / 2)
    D = np.asarray(D)
    D2 = np.concatenate([D, -D])
    _, s, Vt = np.linalg.svd(D2, full_matrices=False)
    lam = s ** 2
    cum = np.cumsum(lam) / lam.sum()
    dims = {f: int(np.searchsorted(cum, f) + 1) for f in FRACS}
    return Vt, lam, dims, len(D)


def participation_ratio(lam):
    lam = np.asarray(lam, float)
    return float(lam.sum() ** 2 / np.square(lam).sum())


def random_equal_variance(Q, Sigma, rng, tol=.10, tries=300):
    """d-dim random subspace orthogonal to U whose variance matches var(U) within tol."""
    d = Q.shape[1]
    target = float(np.trace(Q.T @ Sigma @ Q))
    P = np.eye(len(Sigma)) - Q @ Q.T
    lam, V = np.linalg.eigh(P @ Sigma @ P)
    lam, V = lam[::-1], V[:, ::-1]
    expected = np.array([d * lam[:m].mean() for m in range(d, len(lam) + 1)])
    m = d + int(np.argmin(np.abs(expected - target)))
    best, best_err = None, np.inf
    for _ in range(tries):
        R = V[:, :m] @ np.linalg.qr(rng.standard_normal((m, d)))[0]
        err = abs(np.trace(R.T @ Sigma @ R) - target) / target
        if err < best_err:
            best, best_err = R, err
        if err <= tol:
            break
    return best, float(np.trace(best.T @ Sigma @ best) / target), m


# --------------------------------------------------------------------------- decoders
def fit_decoders(H, room, cell, local, obs_act, rng):
    keep = []
    for c in np.unique(cell):
        a, b = [np.flatnonzero((cell == c) & (room == r)) for r in (0, 1)]
        n = min(len(a), len(b))
        if n:
            keep += list(rng.choice(a, n, replace=False)) + list(rng.choice(b, n, replace=False))
    keep = np.asarray(keep)
    room_dec = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(H[keep], room[keep])
    pos_dec = make_pipeline(StandardScaler(), Ridge(alpha=1.)).fit(H, local.astype(float))
    mem_dec = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(obs_act[keep], room[keep])
    # effective readout weights of the SAME position decoder, mapped back to h space
    W = (pos_dec[-1].coef_ / pos_dec[0].scale_[None, :]).T
    return room_dec, pos_dec, mem_dec, W


def map_subspace(H, room, cell, frac=.95, min_count=5):
    """Encoding subspace of within-room position: PCs of the room-averaged cell means."""
    M = []
    for c in range(SIZE * SIZE):
        a, b = (room == 0) & (cell == c), (room == 1) & (cell == c)
        if a.sum() >= min_count and b.sum() >= min_count:
            M.append((H[a].mean(0) + H[b].mean(0)) / 2)
    M = np.asarray(M); M = M - M.mean(0)
    _, s, Vt = np.linalg.svd(M, full_matrices=False)
    cum = np.cumsum(s ** 2) / np.sum(s ** 2)
    return Vt[:int(np.searchsorted(cum, frac) + 1)].T


def score(H, room, local, paths, room_dec, pos_dec, retrain=True):
    out = dict(room_acc=float(balanced_accuracy_score(room, room_dec.predict(H))),
               within_r2=float(r2_score(local, pos_dec.predict(H))))
    if retrain:     # linear room information left in the intervened states, paths held out
        pred = np.empty_like(room)
        for tr, te in GroupKFold(5).split(H, room, paths):
            pred[te] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)) \
                .fit(H[tr], room[tr]).predict(H[te])
        out['room_acc_retrained'] = float(balanced_accuracy_score(room, pred))
    return out


# --------------------------------------------------------------------------- probes
def probe_paths(world, n, length, rng):
    """In-room paths whose twin (other room) and within-room image stay valid step by step."""
    interior = np.flatnonzero(world.room >= 0)
    S, Tw, Im, A = [], [], [], []
    for i in range(n):
        s = [rng.choice(interior[world.room[interior] == i % 2])]
        acts = []
        while len(s) <= length:
            a = rng.choice(4, p=world.probs)
            nxt = world.next[s[-1], a]
            if world.room[nxt] != world.room[s[-1]]:
                continue
            img = world.next[world.within_room_image(s[-1]), a]
            if world.room[img] != world.room[s[-1]] or img != world.within_room_image(nxt):
                continue
            assert world.next[world.twin[s[-1]], a] == world.twin[nxt]
            s.append(nxt); acts.append(a)
        s, acts = np.array(s), np.array(acts)
        S.append(s); Tw.append(world.twin[s]); Im.append(np.array([world.within_room_image(x) for x in s]))
        A.append(acts)
    return np.stack(S), np.stack(Tw), np.stack(Im), np.stack(A)


def probe_tensors(world, S, A):
    obs = torch.from_numpy(world.views[S][:, :-1])
    act = torch.from_numpy(np.stack([world.act_enc(s, a) for s, a in zip(S, A)]))
    return obs, act


# --------------------------------------------------------------------------- rotation
def rotation_network(path, world, args, rng):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    model = model_from_checkpoint(ck, torch.device('cpu'))
    net = Net(model)
    seed = ck['meta']['seed']
    n_fit, n_test = args.n_fit, args.n_test
    order = rng.permutation(args.n_files)[:n_fit + n_test]
    obs, act, st = load_paths(world, args.data / 'rotation', order)
    obs_t, act_t = torch.from_numpy(obs), torch.from_numpy(act)
    h0 = h0_for(len(order), seed)

    # replica check: identical to the model's own forward pass
    ref = model._forward_main_trajectory(obs_t[:4], act_t[:4], state=h0[:4])
    mine = net.run(obs_t[:4], act_t[:4], h0[:4])
    replica_err = float((ref - mine).abs().max())
    assert replica_err < 1e-5, replica_err

    fit, test = np.arange(n_fit), np.arange(n_fit, n_fit + n_test)
    Hfit = net.run(obs_t[fit], act_t[fit], h0[fit]).numpy()
    T = st.shape[1]
    tgrid = np.broadcast_to(np.arange(T), st.shape)
    pid = np.broadcast_to(np.arange(len(order))[:, None], st.shape)
    sel = (world.room[st[fit]] >= 0) & (tgrid[fit] >= 10)
    H = Hfit[sel]; s_fit = st[fit][sel]; p_fit = pid[fit][sel]
    room, cell, key, local = world.room[s_fit], world.cell[s_fit], world.key[s_fit], world.local[s_fit]
    oa = np.concatenate([obs[fit], act[fit]], -1)[sel]
    del Hfit

    # ---- shared pieces: decoders, code covariance, map subspace
    mu = H.mean(0)
    Sigma = np.cov(H, rowvar=False)
    lam_code = np.linalg.eigvalsh(Sigma)[::-1]
    room_dec, pos_dec, mem_dec, Wpos = fit_decoders(H, room, cell, local, oa, rng)
    Mmap = map_subspace(H, room, cell)
    s_te = st[test]
    mask_np = (world.room[s_te] >= 0) & (tgrid[test] >= args.t0)
    mask = torch.from_numpy(mask_np)
    ev = mask_np
    room_te, local_te, paths_te = world.room[s_te][ev], world.local[s_te][ev], pid[test][ev]
    mut = torch.from_numpy(mu).float()

    def evaluate(hook=None, block=None, retrain=True):
        Hc = net.run(obs_t[test], act_t[test], h0[test], mask=mask, hook=hook, block=block).numpy()
        return score(Hc[ev], room_te, local_te, paths_te, room_dec, pos_dec, retrain)

    def ablate(Qx):
        return lambda h, t, m: h - ((h - mut) @ Qx) @ Qx.T

    Hint = net.run(obs_t[test], act_t[test], h0[test]).numpy()[ev]
    intact = score(Hint, room_te, local_te, paths_te, room_dec, pos_dec, True)
    oa_te = np.concatenate([obs[test], act[test]], -1)[ev]
    memoryless = float(balanced_accuracy_score(room_te, mem_dec.predict(oa_te)))

    S, Tw, Im, A = probe_paths(world, args.n_probe, args.probe_len, rng)
    hp = h0_for(len(S), seed + 1)
    runs = {}
    for name, X in (('self', S), ('twin', Tw), ('image', Im)):
        o, a = probe_tensors(world, X, A)
        runs[name] = (o, a, net.run(o, a, hp))
    o, a, Hs = runs['self']
    Lp = a.shape[1]
    pmask_np = np.zeros((len(S), Lp), bool); pmask_np[:, args.t0_probe:] = True
    pmask = torch.from_numpy(pmask_np)
    lab_intact = room_dec.predict(Hs.numpy()[pmask_np])
    probe_acc = float(balanced_accuracy_score(world.room[S[:, :-1]][pmask_np], lab_intact))
    k = net.k
    ts = np.arange(args.t0_probe, Lp - k)
    fut = torch.stack([a[:, t + 1:t + 1 + k] for t in ts], 1).reshape(-1, k, 5)
    true_fut = torch.from_numpy(np.stack([world.views[S[:, t + 1:t + 1 + k]] for t in ts], 1)).reshape(-1, k, 147)

    def swap(src, Qx):
        return lambda h, t, m: h - (h @ Qx) @ Qx.T + (src[m, t] @ Qx) @ Qx.T

    def preds(Hx):
        return net.rollout(Hx[:, ts].reshape(-1, Hx.shape[-1]), fut)
    pA, pB = preds(Hs), preds(runs['twin'][2])
    dBA = (pB - pA).reshape(len(pA), -1)
    shift_of = lambda p: float(((p - pA).reshape(len(pA), -1) * dBA).sum() / (dBA ** 2).sum())
    mse = lambda p: float(((p - true_fut) ** 2).mean())
    flip_of = lambda Hx: float(np.mean(room_dec.predict(Hx.numpy()[pmask_np]) != lab_intact))

    halves_p = [p_fit % 2 == j for j in (0, 1)]
    rows, rnd_rows = [], []
    for udef, keys, n_keys_ in (('cell', cell, SIZE * SIZE), ('cell_heading', key, SIZE * SIZE * 4)):
        Vt, lam, dims, n_matched = differing_subspace(H, room, keys, n_keys_)
        d = dims[.95]
        Q = Vt[:d].T                                            # (500, d)
        var_U = float(np.trace(Q.T @ Sigma @ Q) / np.trace(Sigma))
        halves = [differing_subspace(H[hp_], room[hp_], keys[hp_], n_keys_) for hp_ in halves_p]
        dh = min(h_[2][.95] for h_ in halves)
        half_overlap = float(np.mean(np.cos(subspace_angles(halves[0][0][:dh].T, halves[1][0][:dh].T)) ** 2))
        cos_pos = np.cos(subspace_angles(Q, Wpos))           # 2 principal angles
        pos_norm_in_U = float(np.linalg.norm(Q.T @ Wpos) ** 2 / np.linalg.norm(Wpos) ** 2)
        cos2_map = float(np.mean(np.cos(subspace_angles(Q, Mmap)) ** 2))
        Qt = torch.from_numpy(Q).float()

        abl = evaluate(ablate(Qt))
        static = score(Hint - ((Hint - mu) @ Q) @ Q.T, room_te, local_te, paths_te, room_dec, pos_dec, False)
        blk = evaluate(block=Qt)
        Hsw = net.run(o, a, hp, mask=pmask, hook=swap(runs['twin'][2], Qt))
        Hct = net.run(o, a, hp, mask=pmask, hook=swap(runs['image'][2], Qt))
        pS, pC = preds(Hsw), preds(Hct)
        rr = []
        for j in range(args.n_random):
            R, vratio, m = random_equal_variance(Q, Sigma, rng)
            Rt = torch.from_numpy(R).float()
            r = evaluate(ablate(Rt), retrain=False)
            Hr = net.run(o, a, hp, mask=pmask, hook=swap(runs['twin'][2], Rt))
            rr.append(dict(seed=seed, U_def=udef, draw=j, var_ratio=vratio, pool_dim=m,
                           cos2_with_U=float(np.mean(np.cos(subspace_angles(Q, R)) ** 2)), **r,
                           swap_flip=flip_of(Hr), pred_shift_to_twin=shift_of(preds(Hr))))
        rnd_rows += rr
        mean_r = lambda f: float(np.mean([x[f] for x in rr]))
        rows.append(dict(
            seed=seed, step=ck['step'], U_def=udef, replica_max_abs_err=replica_err,
            n_fit_paths=n_fit, n_test_paths=n_test, n_fit_states=int(sel.sum()),
            n_test_states=int(ev.sum()), t0=args.t0, n_matched=n_matched,
            **{f'dimU_{int(f*100)}': dims[f] for f in FRACS},
            pr_code=participation_ratio(lam_code), pr_U=participation_ratio(lam),
            var_share_U=var_U, half_split_cos2=half_overlap, half_split_dim=dh,
            cos_angle_pos_max=float(cos_pos.max()), cos_angle_pos_min=float(cos_pos.min()),
            pos_weight_share_in_U=pos_norm_in_U, random_cos2_expect=d / Q.shape[0],
            map_dim=Mmap.shape[1], cos2_U_map=cos2_map,
            memoryless_acc=memoryless,
            **{f'intact_{k_}': v for k_, v in intact.items()},
            **{f'ablate_{k_}': v for k_, v in abl.items()},
            **{f'ablate_static_{k_}': v for k_, v in static.items()},
            **{f'block_{k_}': v for k_, v in blk.items()},
            random_room_acc_mean=mean_r('room_acc'),
            random_room_acc_min=float(np.min([x['room_acc'] for x in rr])),
            random_within_r2_mean=mean_r('within_r2'),
            random_var_ratio_mean=mean_r('var_ratio'), random_cos2_with_U_mean=mean_r('cos2_with_U'),
            n_random=len(rr),
            n_probe_paths=len(S), probe_len=args.probe_len, t0_probe=args.t0_probe,
            probe_intact_acc=probe_acc, swap_flip=flip_of(Hsw), swap_flip_control=flip_of(Hct),
            swap_flip_random_mean=mean_r('swap_flip'),
            swap_flip_random_max=float(np.max([x['swap_flip'] for x in rr])),
            pred_shift_to_twin=shift_of(pS), pred_shift_to_twin_control=shift_of(pC),
            pred_shift_to_twin_random_mean=mean_r('pred_shift_to_twin'),
            pred_mse_intact=mse(pA), pred_mse_swap=mse(pS), pred_mse_control=mse(pC),
            pred_mse_twin_state=mse(pB)))
    return rows, rnd_rows


# --------------------------------------------------------------------------- translation
def translation_maps(world):
    """Translation image of every state (rows +-13, same column and heading) and silence."""
    shift = B0[0] - A0[0]
    tw = np.full(len(world.states), -1)
    for i, (r, c, h) in enumerate(world.states):
        rr = r + shift if r < (A0[0] + B0[0]) // 2 + 1 else r - shift
        tw[i] = world.index.get((rr, c, h), -1)
    silent = (tw >= 0) & np.array([tw[i] >= 0 and np.array_equal(world.views[i], world.views[tw[i]])
                                   for i in range(len(tw))])
    return tw, silent


def fit_decay(y):
    tau = np.arange(len(y), dtype=float)
    f = lambda t, c, lt: c + (1 - c) * np.exp(-t / np.exp(lt))
    try:
        p, _ = curve_fit(f, tau, y, p0=(.05, np.log(2.)), bounds=([0, np.log(.01)], [1, np.log(1e4)]),
                         maxfev=20000)
        return float(np.exp(p[1])), float(p[0])
    except (RuntimeError, ValueError):
        return np.nan, np.nan


def translation_network(path, world, args, rng, tw, silent):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    model = model_from_checkpoint(ck, torch.device('cpu'))
    net = Net(model)
    seed = ck['meta']['seed']
    order = rng.permutation(args.n_files)[:args.n_trans]
    obs, act, st = load_paths(world, args.data / 'translation', order)
    obs_t, act_t = torch.from_numpy(obs), torch.from_numpy(act)
    h0 = h0_for(len(order), seed)
    Hall = net.run(obs_t, act_t, h0)
    T = st.shape[1]

    # ---- paired trajectories after room entries
    lookup = {}
    for p in range(len(st)):
        for t in range(20, T):
            lookup.setdefault(int(st[p, t]), []).append((p, t))
    deltas, d_norms, n_entries = [], [], 0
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
            d_norms.append(np.linalg.norm(np.concatenate([(Hall[p, tj] - Hall[q, u]).numpy()[None], D]), axis=1))
            n_entries += 1
    deltas = np.concatenate(deltas)
    _, s_, Vt = np.linalg.svd(deltas, full_matrices=False)
    cum = np.cumsum(s_ ** 2) / np.sum(s_ ** 2)
    dims = {f: int(np.searchsorted(cum, f) + 1) for f in FRACS}
    Q = torch.from_numpy(Vt[:dims[.95]].T).float()
    u1 = torch.from_numpy(Vt[0]).float()
    lag_norm = np.array([np.mean([dn[i] for dn in d_norms if len(dn) > i]) for i in range(8)])

    # ---- nudge-and-follow on silent steps
    H_norm = float(Hall.norm(dim=-1).median())
    eps = args.nudge * H_norm
    cand = [(p, t) for p in range(len(st)) for t in range(20, T - args.follow)
            if silent[st[p, t:t + args.follow + 1]].all()]
    pick = [cand[i] for i in rng.permutation(len(cand))[:args.n_nudge]]
    dirs = {'u1': lambda: u1,
            'randU': lambda: (Q @ torch.from_numpy(rng.standard_normal(Q.shape[1])).float()),
            'randFull': lambda: torch.from_numpy(rng.standard_normal(500)).float()}
    curves = {}
    fits = {}
    for name, draw in dirs.items():
        ys = []
        for p, t in pick:
            v = draw(); v = v / v.norm()
            seg = slice(t + 1, t + args.follow + 1)
            hn = Hall[p, t] + eps * v
            Hn = torch.cat([hn[None], net.run(obs_t[p:p + 1, seg], act_t[p:p + 1, seg], hn[None])[0]])
            dlt = Hn - Hall[p, t:t + args.follow + 1]
            proj = (dlt @ Q).norm(dim=-1) if name != 'randFull' else dlt.norm(dim=-1)
            ys.append((proj / proj[0]).numpy())
        ys = np.array(ys)
        curves[name] = ys
        fits[name] = np.array([fit_decay(y) for y in ys])
    row = dict(seed=seed, step=ck['step'], n_paths=len(st), n_entries=n_entries,
               **{f'dimU_evoked_{int(f*100)}': dims[f] for f in FRACS},
               delta_norm_at_informative=float(lag_norm[0]),
               delta_norm_at_entry_mean=float(np.mean([np.linalg.norm(x) for x in deltas])),
               median_h_norm=H_norm, nudge_eps=eps, n_nudges=len(pick), follow=args.follow)
    for name in dirs:
        tau, c = fits[name][:, 0], fits[name][:, 1]
        ok = np.isfinite(tau)
        row.update({f'tau_{name}_median': float(np.median(tau[ok])),
                    f'tau_{name}_q25': float(np.quantile(tau[ok], .25)),
                    f'tau_{name}_q75': float(np.quantile(tau[ok], .75)),
                    f'plateau_{name}_median': float(np.median(c[ok])),
                    f'fit_ok_{name}': int(ok.sum()),
                    f'tau_{name}_of_median_curve': fit_decay(np.median(curves[name], 0))[0]})
    curve_rows = [dict(seed=seed, direction=name, lag=i, median_ratio=float(np.median(curves[name][:, i])),
                       q25=float(np.quantile(curves[name][:, i], .25)),
                       q75=float(np.quantile(curves[name][:, i], .75)))
                  for name in dirs for i in range(args.follow + 1)]
    return row, curve_rows


# --------------------------------------------------------------------------- self-test
def selftest():
    """Ground truth: U recovered, ablation kills room, random does not; tau recovered."""
    rng = np.random.default_rng(0)
    n, N, k = 500, 20000, 3
    loc = rng.integers(0, SIZE, (N, 2)); room = rng.integers(0, 2, N); cell = loc[:, 0] * SIZE + loc[:, 1]
    E = rng.standard_normal((SIZE * SIZE, n)) * .5
    U = np.linalg.qr(rng.standard_normal((n, k)))[0]
    for amp, label in ((1., 'positive'), (0., 'negative')):
        H = E[cell] + amp * np.outer(2 * room - 1, U.sum(1)) + amp * (2 * room[:, None] - 1) * (E[cell] @ U @ U.T) \
            + .3 * rng.standard_normal((N, n))
        Vt, lam, dims, _ = differing_subspace(H, room, cell, 36)
        Q = Vt[:dims[.95]].T
        tr = np.arange(N) < N // 2
        dec, pos, _, _ = fit_decoders(H[tr], room[tr], cell[tr], loc[tr], H[tr][:, :5], rng)
        mu = H[tr].mean(0)
        abl = H[~tr] - ((H[~tr] - mu) @ Q) @ Q.T
        R, vr, _ = random_equal_variance(Q, np.cov(H[tr], rowvar=False), rng)
        rnd = H[~tr] - ((H[~tr] - mu) @ R) @ R.T
        acc = lambda X: balanced_accuracy_score(room[~tr], dec.predict(X))
        print(f'selftest {label}: dimU95={dims[.95]} (true {k if amp else 0}), '
              f'cos2(U,true)={np.mean(np.cos(subspace_angles(Q[:, :k], U))**2):.3f}, '
              f'room intact={acc(H[~tr]):.3f} ablate={acc(abl):.3f} random={acc(rnd):.3f} (var ratio {vr:.2f}), '
              f'R2 intact={r2_score(loc[~tr], pos.predict(H[~tr])):.3f} ablate={r2_score(loc[~tr], pos.predict(abl)):.3f}')
    for tau_true, c_true in ((3., .1), (1., 0.)):
        y = c_true + (1 - c_true) * np.exp(-np.arange(21) / tau_true) + .01 * rng.standard_normal(21)
        y[0] = 1.
        print(f'selftest decay: true tau={tau_true} c={c_true} -> fit {fit_decay(y)}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=Path, default=Path.home() / 'symm/runs_l40s/j3_comp/compartment')
    ap.add_argument('--data', type=Path, default=Path.home() / 'symm/data/compartment')
    ap.add_argument('--out', type=Path, default=Path.home() / 'symm/results/stage2')
    ap.add_argument('--seeds', type=int, nargs='+', default=list(range(20, 28)))
    ap.add_argument('--part', choices=('rotation', 'translation', 'both'), default='both')
    ap.add_argument('--n-files', type=int, default=10000)
    ap.add_argument('--n-fit', type=int, default=300)
    ap.add_argument('--n-test', type=int, default=150)
    ap.add_argument('--t0', type=int, default=50)
    ap.add_argument('--n-random', type=int, default=20)
    ap.add_argument('--n-probe', type=int, default=200)
    ap.add_argument('--probe-len', type=int, default=60)
    ap.add_argument('--t0-probe', type=int, default=20)
    ap.add_argument('--n-trans', type=int, default=400)
    ap.add_argument('--n-nudge', type=int, default=300)
    ap.add_argument('--follow', type=int, default=20)
    ap.add_argument('--nudge', type=float, default=.05, help='nudge size as a fraction of median |h|')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.selftest:
        selftest(); return
    a.out.mkdir(parents=True, exist_ok=True)

    def write(name, rows):
        f = a.out / name
        with f.open('w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print('wrote', f, len(rows), 'rows', flush=True)

    if a.part in ('rotation', 'both'):
        world = World('rotation')
        rows, rnd = [], []
        for s in a.seeds:
            t = time.time()
            rr_rows, rr = rotation_network(a.runs / 'rotation' / f'seed_{s}' / 'ckpt_final.pt', world, a,
                                           np.random.default_rng(1000 + s))
            rows += rr_rows; rnd += rr
            for row in rr_rows:
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}),
                      f'[{time.time()-t:.0f}s]', flush=True)
            write('subspace_rotation_networks.csv', rows); write('subspace_rotation_random.csv', rnd)
    if a.part in ('translation', 'both'):
        world = World('translation')
        tw, silent = translation_maps(world)
        rows, curves = [], []
        for s in a.seeds:
            t = time.time()
            row, cr = translation_network(a.runs / 'translation' / f'seed_{s}' / 'ckpt_final.pt', world, a,
                                          np.random.default_rng(2000 + s), tw, silent)
            rows.append(row); curves += cr
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}),
                  f'[{time.time()-t:.0f}s]', flush=True)
            write('subspace_translation_networks.csv', rows); write('subspace_translation_decay.csv', curves)


if __name__ == '__main__':
    main()
