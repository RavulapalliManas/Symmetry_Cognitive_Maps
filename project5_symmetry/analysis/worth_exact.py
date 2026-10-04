#!/usr/bin/env python3
"""Exact predictive worth V (PROGRAM.md, Definition 6) of the room label, two-room maze.

    V_k = E[ L*_k(Z_noY) - L*_k(Z) ]

Z      = exact belief b_t(s) = P(s_t = s | x_0..x_t) (forward filter of ceiling_exact.py).
Z_noY  = the same belief with the room label marginalised to its prior on silent steps:
         for every twin pair (s, g.s) whose inputs are identical, the pair mass
         m = b(s) + b(g.s) is split as m * p_t(s) / (p_t(s) + p_t(g.s)), p_t = exact state
         marginal at step t. A step is silent when the input at the true state equals the
         input at its twin. On other steps Z_noY = Z. Mass outside the rooms is untouched.
L*_k   = expected squared error of the prediction of each of the next k views, averaged over
         the k views and the 147 pixels (views in [0, 1]); this is the training loss's
         normalisation (F.mse_loss over (k+1) x pixels; see the note on th = 0 below).

Two predictive conditionings are computed:
  policy   -- future actions marginalised under the random-walk policy (the definition as
              specified). Step t -> t+1 uses the known speed bit s_t (it is part of x_t);
              later steps use P. Then V_k = d1' K_k d1 with d1 = M_{s_t}' (b - b_noY),
              K_k = (1/(147 k)) sum_{i<k} (P^i O)(P^i O)'.
  rollout  -- conditioned on the future action inputs m_{t+1..t+k} that the network's rollout
              receives (Architectures.pRNN_th._rollout_from_anchors feeds act[t+th+1] with a
              zeroed view): q_j ∝ 1[hd(s) = hd_{t+j}] * M_{s_{t+j-1}}' q_{j-1}.
The V reported is the excess loss of the plug-in predictor that uses Z_noY's predictive mean.
If Z_noY's room split is not the Bayes posterior given the forgetter's information, the true
L*(Z_noY) is lower, so the reported V is an upper bound on Definition 6's V.

Peak memory (stated before launch): per (arrangement, signal) job, beliefs n x N x 8 B with
n = 2000, N <= 600: 9.6 MB per array, ~8 live arrays -> ~80 MB; per-step records n x T x 8 B
= 3.2 MB, 16 of them -> 51 MB; trajectories n x 250 x 8 B = 4 MB; kernels 4 x N^2 x 8 B
= 11.5 MB. Plus the imports (~0.4 GB per process, shared torch/minigrid). 4 workers -> < 2 GB.
L_ref part: one network at a time, 200 trajectories x T = 200, prediction tensor
200 x 6 x 195 x 147 x 4 B = 138 MB, run in batches of 50.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import deque
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.ceiling_exact import (FORWARD, LEFT, RIGHT, STOP,  # noqa: E402
                                                      build_world, hd_class, make_world_env,
                                                      room_label, run_filter,
                                                      sample_trajectories)

KS = (1, 5, 20, 50)
NPIX = 147
EPS_NZ = 1e-12            # V above this counts as non-zero payoff


# ---------------------------------------------------------------- toy world
def toy_world():
    """Two identical 3x3 rooms (rows 0-2 and 4-6, cols 0-2). Each room's exit (row 1/5, col 3)
    has its own colour (red / blue); a grey corridor (col 4, rows 1-5) joins them. The view is
    the colour of the current cell (heading-independent); room cells carry a local pattern
    identical in both rooms, so position within a room is known and the room is not.
    From a room centre the exit is 2 forward steps away."""
    room_a = {(r, c) for r in range(3) for c in range(3)}
    room_b = {(r + 4, c) for (r, c) in room_a}
    exit_a, exit_b = (1, 3), (5, 3)
    corr = {(r, 4) for r in range(1, 6)}
    cells = sorted(room_a | room_b | {exit_a, exit_b} | corr)
    colour = {}
    for (r, c) in room_a:
        colour[(r, c)] = 1 + 3 * r + c
        colour[(r + 4, c)] = 1 + 3 * r + c
    colour[exit_a], colour[exit_b] = 10, 11
    for rc in corr:
        colour[rc] = 12
    states = [(c, r, h) for (r, c) in cells for h in range(4)]
    index = {s: i for i, s in enumerate(states)}
    N = len(states)
    obs = np.zeros((N, NPIX), np.uint8)
    nxt = np.empty((4, N), np.int64)
    dc = {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}   # MiniGrid 0=E 1=S 2=W 3=N, (dcol, drow)
    for i, (c, r, h) in enumerate(states):
        obs[i, colour[(r, c)]] = 255
        nxt[LEFT, i] = index[(c, r, (h - 1) % 4)]
        nxt[RIGHT, i] = index[(c, r, (h + 1) % 4)]
        nxt[STOP, i] = i
        c2, r2 = c + dc[h][0], r + dc[h][1]
        nxt[FORWARD, i] = index[(c2, r2, h)] if (r2, c2) in cells else i
    _, obs_id = np.unique(obs, axis=0, return_inverse=True)
    rows = np.arange(N)

    def T(a):
        return sp.csr_matrix((np.ones(N), (rows, nxt[a])), shape=(N, N))
    M1 = T(FORWARD)
    M0 = 0.375 * T(LEFT) + 0.375 * T(RIGHT) + 0.25 * T(STOP)
    S = np.array(states, np.int64)
    y = np.array([0 if (r, c) in room_a else 1 if (r, c) in room_b else 2 for c, r, _ in S])
    tw = np.array([index[(c, r + 4 if y[i] == 0 else r - 4, h)] if y[i] < 2 else -1
                   for i, (c, r, h) in enumerate(S)])
    W = dict(states=S, index=index, N=N, obs=obs, obs_id=obs_id.ravel(), nxt=nxt,
             M1=M1.tocsr(), M0=M0.tocsr(), P=(0.6 * M1 + 0.4 * M0).tocsr())
    dist = door_distance(cells, [exit_a, exit_b], S)
    return W, y, tw, dist


def toy_trajectories(W, n, T, seed):
    rng = np.random.default_rng(seed)
    S = np.empty((n, T), np.int64)
    speed = np.empty((n, T), np.int8)
    S[:, 0] = rng.integers(W['N'], size=n)            # uniform cell x uniform heading
    for t in range(T):
        a = rng.choice(4, size=n, p=[0.15, 0.15, 0.60, 0.10])   # LEFT RIGHT FORWARD STOP
        speed[:, t] = (a == FORWARD)
        if t < T - 1:
            S[:, t + 1] = W['nxt'][a, S[:, t]]
    return S, speed


# ---------------------------------------------------------------- real world
def real_world(mode, n, T, seed):
    env = make_world_env(mode)
    W = build_world(env)
    inner = W['inner']
    y = room_label(W)
    tw = np.full(W['N'], -1, np.int64)
    for i, (c, r, h) in enumerate(W['states']):
        if y[i] < 2:
            (r2, c2), h2 = inner.group_action((int(r), int(c)), int(h))
            tw[i] = W['index'][(c2, r2, h2)]
    assert np.all(y[tw[y < 2]] == 1 - y[y < 2])
    dist = door_distance(set(inner.passable), [inner.door_a, inner.door_b], W['states'])
    S, speed = sample_trajectories(env, W, n, T, seed)
    return W, y, tw, dist, S, speed


def door_distance(cells, doors, states):
    """Shortest path length in cell moves (turns not counted) from each state's cell to the
    nearest door."""
    cells = set(cells)
    d = {dr: 0 for dr in doors}
    q = deque(doors)
    while q:
        r, c = q.popleft()
        for nb in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if nb in cells and nb not in d:
                d[nb] = d[(r, c)] + 1
                q.append(nb)
    return np.array([d[(int(r), int(c))] for c, r, _ in states])


# ---------------------------------------------------------------- worth
def kernels(W, Of, ks=KS):
    """K_k = (1/(147 k)) sum_{i<k} G_i G_i', G_i = P^i O; E_k = (1/k) sum_{i<k} P^i e."""
    e = (Of ** 2).sum(1) / NPIX
    G, Pe = Of.copy(), e.copy()
    acc, acce = np.zeros((W['N'], W['N'])), np.zeros(W['N'])
    K, E = {}, {}
    for i in range(max(ks)):
        acc += G @ G.T
        acce += Pe
        if i + 1 in ks:
            K[i + 1] = acc / (NPIX * (i + 1))
            E[i + 1] = acce / (i + 1)
        G = W['P'] @ G
        Pe = W['P'] @ Pe
    return K, E


def step_move(W, q, sp_bits):
    """Row-wise q <- M_{speed}' q."""
    out = np.empty_like(q)
    f = sp_bits == 1
    if f.any():
        out[f] = (W['M1'].T @ q[f].T).T
    if (~f).any():
        out[~f] = (W['M0'].T @ q[~f].T).T
    return out


def worth(W, y, tw, S, speed, signal, T, ks=KS, check=False):
    """Returns per-step arrays over anchors t = 0..T-1 (S must extend to T + max(ks))."""
    n = S.shape[0]
    N = W['N']
    kmax = max(ks)
    assert S.shape[1] >= T + kmax
    hcls = hd_class(signal, W['states'][:, 2])
    key = W['obs_id'] * 4 + hcls
    Of = W['obs'].astype(np.float64) / 255.0
    K, E = kernels(W, Of, ks)
    room = y < 2
    sA = np.where(y == 0)[0]
    sB = tw[sA]
    silent_pair = key[sA] == key[sB]
    sA, sB = sA[silent_pair], sB[silent_pair]
    silent_state = np.zeros(N, bool)
    silent_state[sA] = silent_state[sB] = True
    rows = np.arange(n)
    out = {f'{v}{k}': np.zeros((n, T)) for v in ('Vp', 'Va', 'Lp') for k in ks}
    out['B'] = np.empty((n, T))
    out['dnorm'] = np.zeros((n, T))
    p_t = np.full(N, 1.0 / N)
    b = None
    for t in range(T):
        kt = key[S[:, t]]
        L = key[None, :] == kt[:, None]
        b = (p_t[None, :] if t == 0 else b) * L
        b /= b.sum(1, keepdims=True)
        assert np.all(b[rows, S[:, t]] > 0)
        Ym = np.stack([b[:, y == c].sum(1) for c in range(3)], 1)
        out['B'][:, t] = Ym.max(1)
        # forgetter
        sil = room[S[:, t]] & silent_state[S[:, t]]
        bn = b.copy()
        den = p_t[sA] + p_t[sB]
        wA = np.where(den > 0, p_t[sA] / np.where(den > 0, den, 1), 0.5)
        m = b[sil][:, sA] + b[sil][:, sB]
        tmp = bn[sil]
        tmp[:, sA] = m * wA
        tmp[:, sB] = m * (1 - wA)
        bn[sil] = tmp
        d = b - bn
        out['dnorm'][:, t] = np.abs(d).sum(1)
        # policy conditioning
        b1 = step_move(W, b, speed[:, t])
        d1 = step_move(W, d, speed[:, t])
        for k in ks:
            out[f'Vp{k}'][:, t] = np.einsum('ij,ij->i', d1 @ K[k], d1)
            out[f'Lp{k}'][:, t] = b1 @ E[k] - np.einsum('ij,ij->i', b1 @ K[k], b1)
        # rollout conditioning (only rows with d != 0; others are exactly 0)
        act = np.where(out['dnorm'][:, t] > 0)[0]
        if act.size:
            qb, qn = b[act], bn[act]
            acc = np.zeros(act.size)
            for j in range(1, kmax + 1):
                lh = hcls[None, :] == hcls[S[act, t + j]][:, None]
                qb = step_move(W, qb, speed[act, t + j - 1]) * lh
                qn = step_move(W, qn, speed[act, t + j - 1]) * lh
                zb, zn = qb.sum(1, keepdims=True), qn.sum(1, keepdims=True)
                assert np.all(zb > 0)
                qb, qn = qb / zb, qn / np.where(zn > 0, zn, 1)
                diff = (qb - qn) @ Of
                acc += (diff ** 2).sum(1) / NPIX
                if j in ks:
                    out[f'Va{j}'][act, t] = acc / j
        if check and t in (T // 2,):
            # kernel identity against explicit propagation, policy conditioning
            r = np.argsort(-out['dnorm'][:, t])[:20]
            q, acc = d1[r].copy(), np.zeros(len(r))
            for j in range(1, kmax + 1):
                acc += ((q @ Of) ** 2).sum(1) / NPIX
                if j in ks:
                    err = np.abs(acc / j - out[f'Vp{j}'][r, t]).max()
                    assert err < 1e-12, (j, err)
                q = (W['P'].T @ q.T).T
        if t < T - 1:
            b = step_move(W, b, speed[:, t])
            p_t = W['P'].T @ p_t
    return out


# ---------------------------------------------------------------- summaries
def gaps(nz, mask):
    """Gaps (in steps) between successive non-zero-payoff steps within each trajectory,
    over steps in mask."""
    g = []
    for i in range(nz.shape[0]):
        t = np.where(nz[i] & mask[i])[0]
        if t.size > 1:
            g.append(np.diff(t))
    return np.concatenate(g) if g else np.array([])


def summarise(name, signal, out, y, S, dist, T, L_ref):
    yS, dS = y[S[:, :T]], dist[S[:, :T]]
    room = yS < 2
    post = room & (out['B'] >= 0.99)
    rows, drows = [], []
    for var, pre in (('policy', 'Vp'), ('rollout', 'Va')):
        for k in KS:
            V = out[f'{pre}{k}']
            Lp = out[f'Lp{k}']
            for sub, m in (('room_all', room), ('post_junction_B>=0.99', post)):
                v = V[m]
                nz = V > EPS_NZ
                g = gaps(nz, m)
                rows.append(dict(
                    arrangement=name, signal=signal, conditioning=var, k=k, subset=sub,
                    n_steps=int(m.sum()), n_traj=S.shape[0],
                    V_mean=float(v.mean()), V_se=float(v.std(ddof=1) / np.sqrt(v.size)),
                    L_ref=L_ref, v=float(v.mean() / L_ref) if L_ref else np.nan,
                    Lstar_Z_policy_mean=float(Lp[m].mean()),
                    frac_steps_nonzero=float(nz[m].mean()),
                    V_mean_on_nonzero=float(v[v > EPS_NZ].mean()) if (v > EPS_NZ).any() else 0.0,
                    V_p99=float(np.percentile(v, 99)), V_max=float(v.max()),
                    gap_median=float(np.median(g)) if g.size else np.nan,
                    gap_mean=float(g.mean()) if g.size else np.nan, n_gaps=int(g.size)))
                for dd in np.unique(dS[m]):
                    mm = m & (dS == dd)
                    drows.append(dict(arrangement=name, signal=signal, conditioning=var, k=k,
                                      subset=sub, door_distance=int(dd), n_steps=int(mm.sum()),
                                      V_mean=float(V[mm].mean()),
                                      v=float(V[mm].mean() / L_ref) if L_ref else np.nan,
                                      frac_steps_nonzero=float((V[mm] > EPS_NZ).mean())))
    return rows, drows


# ---------------------------------------------------------------- jobs
def job_toy(args):
    n, T, seed = args
    W, y, tw, dist = toy_world()
    S, speed = toy_trajectories(W, n, T + max(KS), seed)
    ks = (1, 2) + KS[1:]
    out = worth(W, y, tw, S, speed, 'full', T, ks=ks, check=True)
    rows = []
    cell = W['states'][S[:, :T]]
    centre = np.isin(cell[..., 1], (1, 5)) & (cell[..., 0] == 1)
    edge_e = np.isin(cell[..., 1], (1, 5)) & (cell[..., 0] == 2) & (cell[..., 2] == 0)
    known = out['B'] >= 0.99
    for lab, m in (('centre, B>=0.99', centre & known), ('centre facing E, B>=0.99',
                                                          centre & known & (cell[..., 2] == 0)),
                   ('east edge cell facing E (next to exit), B>=0.99', edge_e & known),
                   ('room cells, B<0.6', (y[S[:, :T]] < 2) & (out['B'] < 0.6))):
        for var, pre in (('policy', 'Vp'), ('rollout', 'Va')):
            for k in ks:
                V = out[f'{pre}{k}'][m]
                rows.append(dict(world='toy_two_3x3', where=lab, conditioning=var, k=k,
                                 n_steps=int(m.sum()), V_mean=float(V.mean()),
                                 V_max=float(V.max()), frac_nonzero=float((V > EPS_NZ).mean())))
    return rows


def job_room(args):
    mode, signal, n, T, seed, L_ref = args
    W, y, tw, dist, S, speed = real_world(mode, n, T + max(KS), seed)
    out = worth(W, y, tw, S, speed, signal, T, check=True)
    # the filter here must reproduce ceiling_exact.run_filter exactly
    ref, _ = run_filter(W, S[:, :T], speed[:, :T], signal, {'room': (y, 3, None)})
    err = float(np.abs(ref['room'] - out['B']).max())
    assert err < 1e-10, err
    rows, drows = summarise(mode, signal, out, y, S, dist, T, L_ref)
    for r in rows:
        r['filter_match_maxerr'] = err
    print(f'{mode}/{signal}: N={W["N"]} filter max|dB|={err:.1e}', flush=True)
    return rows, drows


# ---------------------------------------------------------------- L_ref
def lref(runs, n_traj, seed, batch):
    import torch
    from project5_symmetry.analysis.run_spectrum import model_from_checkpoint
    from project5_symmetry.environments.generate_trajectories import collect_trajectory
    torch.set_num_threads(8)
    env = make_world_env('translation')
    rng = np.random.default_rng(seed)
    tr = [collect_trajectory(env, 200, rng=rng) for _ in range(n_traj)]
    obs = torch.from_numpy(np.stack([x['obs'] for x in tr]))
    act = torch.from_numpy(np.stack([x['act_enc'] for x in tr]))
    del tr
    rows = []
    for p in sorted(Path(runs).glob('seed_*/ckpt_final.pt')):
        ck = torch.load(p, map_location='cpu', weights_only=False)
        assert ck['meta']['mode'] == 'translation' and ck['meta']['k'] == 5
        model = model_from_checkpoint(ck, torch.device('cpu'))
        g = torch.Generator().manual_seed(1000 + ck['meta']['seed'])
        h0 = torch.rand(n_traj, model.rnn.cell.hidden_size, generator=g) * ck['meta']['hidden_init_sigma']
        se_all, se_fut, cnt_all, cnt_fut = 0.0, 0.0, 0, 0
        with torch.no_grad():
            for i in range(0, n_traj, batch):
                pred, _, tgt = model(obs[i:i + batch], act[i:i + batch], state=h0[i:i + batch])
                e = (pred - tgt) ** 2
                se_all += float(e.sum()); cnt_all += e.numel()
                se_fut += float(e[:, 1:].sum()); cnt_fut += e[:, 1:].numel()
        log = json.load(open(p.parent / 'training_log.json'))
        rows.append(dict(seed=ck['meta']['seed'], step=ck['step'], n_traj=n_traj,
                         val_loss_th0to5=se_all / cnt_all, val_loss_th1to5=se_fut / cnt_fut,
                         train_log_loss_last10_mean=float(np.mean(log['loss'][-10:]))))
        print(rows[-1], flush=True)
        del model, ck
    return rows


def write(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('wrote', path, len(rows), 'rows', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--part', choices=('toy', 'lref', 'room'), required=True)
    ap.add_argument('--n-traj', type=int, default=2000)
    ap.add_argument('--T', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--runs', default=str(Path.home() / 'symm/runs_l40s/j3_comp/compartment/translation'))
    ap.add_argument('--lref-csv', default=None, help='worth_lref.csv; L_ref = mean val_loss_th0to5')
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.part == 'toy':
        write(out / 'worth_validation_toy.csv', job_toy((a.n_traj, a.T, a.seed)))
    elif a.part == 'lref':
        write(out / 'worth_lref.csv', lref(a.runs, 200, 12345, 50))
    else:
        L_ref = np.nan
        if a.lref_csv:
            with open(a.lref_csv) as f:
                L_ref = float(np.mean([float(r['val_loss_th0to5']) for r in csv.DictReader(f)]))
        jobs = [(m, s, a.n_traj, a.T, a.seed, L_ref) for m in ('translation', 'rotation')
                for s in ('full', 'const')]
        with Pool(min(a.workers, len(jobs))) as pool:
            res = pool.map(job_room, jobs)
        write(out / 'worth_summary.csv', [r for rr, _ in res for r in rr])
        write(out / 'worth_by_door_distance.csv', [r for _, dr in res for r in dr])


if __name__ == '__main__':
    main()
