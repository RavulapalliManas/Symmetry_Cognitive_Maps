#!/usr/bin/env python3
"""Round 3, analysis A.2: does the room-specific attractor cause the teleport lag? (rotation two-room
networks, j3_comp, final checkpoints). No training.
Declared predictions C1-C3: program/DESIGN_round3_20261005.md, section A.2 (binding, not edited).

Reused without change: teleport_jezek (link_visible, Filter, make_probes: teleport protocol with the exact
filter's B >= 0.99 at t*-1; Fast; decoder; latency), stage2_subspace (World, Net exact replica, load_paths, h0_for).

Per teleport (step k = 0 is the first input from the destination room, at index t*):
  h_pre      the network state at t*-1 (last origin-room state, intact run).
  h_B        'the B-room state at the same position, heading and input': among the network states of dataset
             paths at twin(s_{t*-1}) (destination room, same within-room position, same heading in the room's
             frame, identical view), exact-filter resolved (B >= 0.99) and read by the decoder as the destination
             room (a state of the new room's basin), the one nearest to h_pre.
  kick B     h(t*-1) <- h_B, then the actual post-teleport inputs (C1).
  kick rand  h(t*-1) <- h_pre + |h_B - h_pre| v / |v|, v isotropic Gaussian, 5 draws (C3).
  lag        first k in 0..29 with p(dest) > 0.5 (teleport_jezek.latency, 'first'); never -> 30 (censored).
             'Within 1 step' = lag <= 1.
  depth (C2) along the line h(a) = h_pre + a (h_B - h_pre), a in {0, 0.05, ..., 1}:
     primary  'held'  the input held at the teleport-step input x_{t*}; iterate the cell 300 steps; basin B if
                       p(dest) > 0.5 (mean of the last 20 iterates). a* = first a in basin B; depth = a* |h_B - h_pre|.
                       a* = 0 when h_pre already lies in basin B (no old basin under the new input).
     secondary 'dyn'  basin B = the actual post-teleport inputs switch the readout within 1 step from h(a).
  C2 = Spearman(lag, depth) pooled over teleports (>= 0.3) and positive in >= 6 of 8 networks.

Validation (--selftest): a planted bistable attractor m <- tanh(2 m + cue(x)) along a direction u orthogonal to the
position code (cue magnitude 0.6-1.0 on 20 % of (view, heading) keys, else 0.05-0.4; per (view, heading) key; bistable under held input for |cue| < 0.53), and a
null without an attractor (m <- 0.85 m + 0.15 cue: one stable point under any held input).

Peak memory (stated before the run): dataset codes 450 x 200 x 500 x 4 B = 180 MB (kept for the h_B lookup);
probe runs 300 x ~1000 steps, only p and the t*-1 state kept; held-input batch 2,100 x 500 x 4 B. Estimate < 1 GB;
the measured value is written as peak_rss_mb.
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
from sklearn.metrics import balanced_accuracy_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.run_spectrum import model_from_checkpoint  # noqa: E402
from project5_symmetry.analysis.stage2_subspace import Net, World, h0_for, load_paths  # noqa: E402
from project5_symmetry.analysis.teleport_jezek import (POST, Fast, Filter, decoder, latency,  # noqa: E402
                                                       link_visible, make_probes, pad)

torch.set_grad_enabled(False)
ALPHAS = np.round(np.arange(0, 1.0001, .05), 2)
N_HELD = 300


class SynthNet(Net):
    """h = B_pos tanh(R x) + m u. bistable: m <- tanh(g m + cue); null: m <- lam m + (1 - lam) cue."""

    def __init__(self, world, kind, seed=0, width=500, k=64, g=2., lam=.85):
        r = np.random.default_rng(seed)
        self.k = 5
        self.Wih = torch.eye(152)
        V, vid = np.unique(world.views, axis=0, return_inverse=True)
        self.V = torch.from_numpy(V).float()
        key = vid.ravel() * 4 + world.states[:, 2]
        cue = np.zeros(len(V) * 4)
        for kk in np.unique(key):
            rooms = set(world.room[key == kk])
            if rooms in ({0}, {1}):
                cue[kk] = (1. if rooms == {0} else -1.) * (r.uniform(.6, 1.) if r.random() < .2 else r.uniform(.05, .4))
        self.cue = torch.from_numpy(cue).float()
        Q = np.linalg.qr(r.standard_normal((width, k + 1)))[0]
        self.u = torch.from_numpy(Q[:, 0]).float()
        self.Bpos = torch.from_numpy(Q[:, 1:]).float()
        self.R = torch.from_numpy(r.standard_normal((k, 152)) * .3).float()
        self.kind, self.g, self.lam = kind, g, lam

    def cell(self, xin, h):
        vid = torch.cdist(xin[:, :147], self.V).argmin(1)
        c = self.cue[vid * 4 + xin[:, 148:152].argmax(1)]
        m0 = h @ self.u
        m = torch.tanh(self.g * m0 + c) if self.kind == 'bistable' else self.lam * m0 + (1 - self.lam) * c
        return torch.tanh(xin @ self.R.T) @ self.Bpos.T + m[:, None] * self.u[None]


def inputs(fast, X, A):
    return fast.Vp[X] + fast.Hp[fast.head[X]] + (A == 2).float()[..., None] * fast.sp


def run_from(fast, h, Xin):
    """Xin (n,K,H) precomputed inputs; returns p(room B decoder) (n,K)."""
    out = torch.empty(Xin.shape[:2])
    for k in range(Xin.shape[1]):
        h = fast.net.cell(Xin[:, k], h)
        out[:, k] = torch.sigmoid(h @ fast.w + fast.b)
    return out.numpy()


def held_basin(fast, h, x, n_iter=N_HELD):
    """p(room B decoder) averaged over the last 20 of n_iter iterates under the held input x (n,H)."""
    acc = torch.zeros(len(h))
    for i in range(n_iter):
        h = fast.net.cell(x, h)
        if i >= n_iter - 20:
            acc += torch.sigmoid(h @ fast.w + fast.b)
    return (acc / 20).numpy()


def first_alpha(inB):
    """inB (n, len(ALPHAS)) bool -> first alpha in basin B (nan if none)."""
    return np.where(inB.any(1), ALPHAS[np.argmax(inB, 1)], np.nan)


def analyse(net, world, vis, filt, args, rng, seed, tag, model=None):
    order = rng.permutation(args.n_files)[:args.n_fit + args.n_test]
    obs, act, st = load_paths(world, args.data / 'rotation', order)
    obs_t, act_t = torch.from_numpy(obs), torch.from_numpy(act)
    h0 = h0_for(len(order), seed)
    replica_err = np.nan
    if model is not None:
        ref = model._forward_main_trajectory(obs_t[:4], act_t[:4], state=h0[:4])
        replica_err = float((ref - net.run(obs_t[:4], act_t[:4], h0[:4])).abs().max())
        assert replica_err < 1e-5, replica_err
    H = net.run(obs_t, act_t, h0)
    post = filt.run(st, act[..., 0] > .5, 0.)
    T = st.shape[1]
    tg = np.broadcast_to(np.arange(T), st.shape)
    resolved = (world.room[st] >= 0) & (tg >= 10) & (post[..., :2].max(-1) >= .99)
    fitm = np.zeros(st.shape, bool); fitm[:args.n_fit] = True
    sel = resolved & fitm
    dec, w, b, n_dec = decoder(H[sel].numpy(), world.room[st][sel], world.cell[st][sel], rng)
    te = resolved & ~fitm
    acc = float(balanced_accuracy_score(world.room[st][te], dec.predict(H[te].numpy())))
    fast = Fast(net, world, w, b)
    visits = {}
    reads_room = dec.predict(H[resolved].numpy()) == world.room[st][resolved]
    for (p, t), r_ok in zip(zip(*np.nonzero(resolved)), reads_room):
        if not r_ok:
            continue
        visits.setdefault(int(st[p, t]), []).append((p, t))

    probes, tries = make_probes(world, vis, filt, args.n_probe, rng)
    n = len(probes)
    ts = np.array([q['ts'] for q in probes]); origin = np.array([q['origin'] for q in probes])
    dest = 1 - origin
    X = pad([q['teleport']['X'] for q in probes]); A = pad([q['teleport']['A'] for q in probes])
    hp = h0_for(n, seed + 7)
    p_full, kept = fast.run(X, A, hp, keep=(ts - 1)[:, None])
    h_pre = kept[:, 0]
    pd = lambda p: np.where(dest[:, None] == 1, p, 1 - p)  # noqa: E731
    cols = ts[:, None] + np.arange(POST)[None]
    P_int = np.take_along_axis(pd(p_full), cols, 1)
    Xa, Aa = np.take_along_axis(X, cols, 1), np.take_along_axis(A, cols, 1)
    Xin = inputs(fast, torch.from_numpy(Xa), torch.from_numpy(Aa))
    P_chk = pd(run_from(fast, h_pre, Xin))
    align_err = float(np.abs(P_chk - P_int).max())
    assert align_err < 1e-4, align_err

    # h_B: nearest resolved dataset state at twin(s_{t*-1}), destination room
    sB = world.twin[X[np.arange(n), ts - 1]]
    assert (world.room[X[np.arange(n), ts - 1]] == origin).all() and (world.room[sB] == dest).all()
    hB = torch.full_like(h_pre, np.nan); n_cand = np.zeros(n, int)
    for i in range(n):
        c = visits.get(int(sB[i]), [])
        n_cand[i] = len(c)
        if c:
            Hc = torch.stack([H[p, t] for p, t in c])
            hB[i] = Hc[(Hc - h_pre[i]).norm(dim=-1).argmin()]
    ok = n_cand > 0
    del H
    dist = (hB - h_pre).norm(dim=-1).numpy()
    lag = lambda P: np.nan_to_num(latency(P)[0], nan=POST)  # noqa: E731
    lag_int = lag(P_int)
    P_B = pd(run_from(fast, torch.where(torch.from_numpy(ok)[:, None], hB, h_pre), Xin))
    lag_B = lag(P_B)
    pB_at_kick = pd(torch.sigmoid(torch.nan_to_num(hB) @ fast.w + fast.b).numpy()[:, None])[:, 0]
    lag_R = []
    for j in range(args.n_random):
        v = torch.from_numpy(rng.standard_normal(h_pre.shape)).float()
        v = v / v.norm(dim=-1, keepdim=True) * torch.from_numpy(np.nan_to_num(dist)).float()[:, None]
        lag_R.append(lag(pd(run_from(fast, h_pre + v, Xin))))
    lag_R = np.array(lag_R)                                  # (n_random, n)

    # depth along the line
    na = len(ALPHAS)
    Hl = (h_pre[:, None] + torch.from_numpy(ALPHAS).float()[None, :, None] * (torch.nan_to_num(hB) - h_pre)[:, None])
    Hl = Hl.reshape(-1, h_pre.shape[1])
    x0 = Xin[:, 0][:, None].expand(n, na, -1).reshape(-1, Xin.shape[-1])
    pheld = np.concatenate([held_basin(fast, Hl[i:i + 2100], x0[i:i + 2100]) for i in range(0, len(Hl), 2100)])
    pheld = pd(pheld.reshape(n, na))
    Xin_rep = Xin[:, :2][:, None].expand(n, na, 2, -1).reshape(-1, 2, Xin.shape[-1])
    pdyn = np.concatenate([run_from(fast, Hl[i:i + 2100], Xin_rep[i:i + 2100]) for i in range(0, len(Hl), 2100)])
    pdyn = pd(pdyn.reshape(n, na, 2).max(-1))
    a_held, a_dyn = first_alpha(pheld > .5), first_alpha(pdyn > .5)
    trials = []
    for i in range(n):
        trials.append(dict(tag=tag, seed=seed, trial=i, origin=int(origin[i]), t_star=int(ts[i]),
                           n_hB_candidates=int(n_cand[i]), kick_size=float(dist[i]),
                           kick_rel=float(dist[i] / h_pre[i].norm()), pB_of_hB=float(pB_at_kick[i]),
                           lag_intact=float(lag_int[i]), lag_kickB=float(lag_B[i]) if ok[i] else np.nan,
                           lag_kickRand_mean=float(lag_R[:, i].mean()) if ok[i] else np.nan,
                           frac_rand_draws_within1=float((lag_R[:, i] <= 1).mean()) if ok[i] else np.nan,
                           held_old_basin_at0=bool(pheld[i, 0] <= .5), held_B_at1=bool(pheld[i, -1] > .5),
                           alpha_held=float(a_held[i]), depth_held=float(a_held[i] * dist[i]),
                           alpha_dyn=float(a_dyn[i]), depth_dyn=float(a_dyn[i] * dist[i])))
    ok_tr = [t for t in trials if np.isfinite(t['lag_kickB'])]
    L = np.array([t['lag_intact'] for t in ok_tr])

    def rho(key):
        d = np.array([t[key] for t in ok_tr]); m = np.isfinite(d)
        if m.sum() < 10 or np.ptp(d[m]) == 0 or np.ptp(L[m]) == 0:
            return np.nan, int(m.sum())
        return float(spearmanr(L[m], d[m])[0]), int(m.sum())
    r_held, n_held = rho('depth_held'); r_dyn, n_dyn = rho('depth_dyn')
    row = dict(tag=tag, seed=seed, replica_max_abs_err=replica_err, align_err=align_err, dec_fit_states=n_dec,
               dec_acc_resolved_heldout=acc, n_probe=n, probe_tries=tries, n_with_hB=int(ok.sum()),
               median_kick_rel=float(np.median([t['kick_rel'] for t in ok_tr])),
               frac_hB_reads_dest=float(np.mean([t['pB_of_hB'] > .5 for t in ok_tr])),
               lag_intact_median=float(np.median(L)), frac_intact_within1=float(np.mean(L <= 1)),
               frac_intact_never=float(np.mean(L >= POST)),
               frac_kickB_within1=float(np.mean([t['lag_kickB'] <= 1 for t in ok_tr])),
               lag_kickB_median=float(np.median([t['lag_kickB'] for t in ok_tr])),
               frac_kickRand_within1=float(np.mean([t['frac_rand_draws_within1'] for t in ok_tr])),
               lag_kickRand_median=float(np.median([t['lag_kickRand_mean'] for t in ok_tr])),
               frac_old_basin_held=float(np.mean([t['held_old_basin_at0'] for t in ok_tr])),
               frac_B_at1_held=float(np.mean([t['held_B_at1'] for t in ok_tr])),
               frac_depth_held_defined=float(np.mean([np.isfinite(t['depth_held']) for t in ok_tr])),
               spearman_lag_depth_held=r_held, n_held=n_held, spearman_lag_depth_dyn=r_dyn, n_dyn=n_dyn,
               peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    return row, trials


def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print('wrote', path, len(rows), 'rows', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=Path, default=Path.home() / 'symm/runs_l40s/j3_comp/compartment')
    ap.add_argument('--data', type=Path, default=Path.home() / 'symm/data/compartment')
    ap.add_argument('--out', type=Path, default=Path.home() / 'symm/results/round3_causal')
    ap.add_argument('--seeds', type=int, nargs='+', default=list(range(20, 28)))
    ap.add_argument('--n-files', type=int, default=10000)
    ap.add_argument('--n-fit', type=int, default=300)
    ap.add_argument('--n-test', type=int, default=150)
    ap.add_argument('--n-probe', type=int, default=300)
    ap.add_argument('--n-random', type=int, default=5)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)
    world = World('rotation')
    vis = link_visible(world, 'rotation')
    filt = Filter(world)
    rows, trials = [], []
    if a.selftest:
        for kind in ('bistable', 'leaky_null'):
            row, tr = analyse(SynthNet(world, kind), world, vis, filt, a, np.random.default_rng(11), 0, f'synth_{kind}')
            rows.append(row); trials += tr
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        write(a.out / 'r3causal_attractor_selftest_networks.csv', rows)
        write(a.out / 'r3causal_attractor_selftest_trials.csv', trials)
        return
    for s in a.seeds:
        t = time.time()
        ck = torch.load(a.runs / 'rotation' / f'seed_{s}' / 'ckpt_final.pt', map_location='cpu', weights_only=False)
        assert ck['meta']['mode'] == 'rotation'
        model = model_from_checkpoint(ck, torch.device('cpu'))
        row, tr = analyse(Net(model), world, vis, filt, a, np.random.default_rng(6000 + s), s, 'network', model)
        rows.append(row); trials += tr
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}),
              f'[{time.time() - t:.0f}s]', flush=True)
        write(a.out / 'r3causal_attractor_networks.csv', rows)
        write(a.out / 'r3causal_attractor_trials.csv', trials)


if __name__ == '__main__':
    main()
