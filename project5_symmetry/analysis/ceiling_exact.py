#!/usr/bin/env python3
"""Exact ceiling B (PROGRAM.md, Definition 3) by enumeration and an exact forward filter.

    B_Y(t) = E[ max_y P(Y_t = y | H_t) ],   H_t = x_1..x_t,  x_t = (o_t, m_t)

World: states s = (col, row, heading) over the passable cells of the real arena. Views are
rendered once per state with the real MiniGrid pixel renderer (PixelObsWrapper, tile_size=1);
transitions are taken once per (state, action) from the real env.step. Actions: left, right,
forward, stop (= MiniGrid pickup, a no-op on floor), probabilities 0.15/0.15/0.60/0.10, the
same in every state. Start: uniform cell x uniform heading (collect_trajectory). Input at step
t (as the network sees it, run_ensemble_sweep / Architectures._forward_main_trajectory):
(obs[t], act_enc[t]) with act_enc[t] = [1(a_t = forward), M onehot(heading_t)], t = 0..T-1.

Filter (exact, not a heuristic): b_t(s) = P(s_t = s | x_0..x_t).
    b_0 ∝ mu(s) L_0(s);  b_{t+1} ∝ L_{t+1}(s') sum_s b_t(s) sum_a P(a | speed_t) 1[T(s,a) = s']
L_t(s) = 1[view(s) = o_t] 1[M e_h(s) = hd_t]. The speed bit has likelihood 0.6 or 0.4 in every
state (policy is state-independent), so it cancels from the posterior but fixes the action set:
speed 1 -> forward; speed 0 -> left/right/stop with 0.375/0.375/0.25.

Observation noise: training applies input dropout p=0.15 to the view (pRNN droplayer) and
hidden-state noise; neither is modelled here. This B is the noise-free ceiling, an upper bound.

Current-input limit (CIL): the same max-posterior given x_t alone, with the prior equal to the
exact state marginal p_t at step t (Jensen guarantees B_t >= CIL_t), and, for reference, with
the stationary distribution pi. Also the fold paper's pairwise limit (SI Eq. si:eq:bound),
recomputed: 1/2 + 1/2 Pr[(x,h) and (rho^2 x, h+2) give different inputs].

Labels: half-turn twin member and four-way member are `orbit_and_phase` of the paper's phase
decoder (run_phase_decoding.py), applied to (col, row). Room label: A / B / neither.

Peak memory (stated before launch): beliefs n_traj x N x 8 B. Open arena N = 324 x 4 = 1296,
n_traj = 2000 -> 20.7 MB per belief array, about 6 live copies -> ~125 MB; per-step records
n_traj x T x 8 B = 3.2 MB each, ~10 of them; trajectories keep pos/heading/speed only
(obs checked and dropped per trajectory). Measured (cpu-angad, 2026-10-04, 2000 x 200, 7
forked workers): max RSS of any single process 387 MB (/usr/bin/time -v), most of it the
shared torch/sklearn import; the summed total across workers was not measured.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.environments import compartment_arenas as ca  # noqa: E402
from project5_symmetry.environments.arena import (BLUE, PixelObsWrapper,  # noqa: E402
                                                  SymmetryArena)
from project5_symmetry.environments.generate_trajectories import collect_trajectory  # noqa: E402
from project5_symmetry.analysis.run_phase_decoding import orbit_and_phase  # noqa: E402

LEFT, RIGHT, FORWARD, STOP = 0, 1, 2, 3
SIGNALS = ('full', 'flip', 'axis', 'const')     # 'flip' = 'parity' in hd_encodings.py


def hd_class(signal: str, h: np.ndarray) -> np.ndarray:
    """Class of the column M e_h, i.e. which headings the signal cannot tell apart."""
    if signal == 'full':
        return h.copy()
    if signal == 'flip':                         # {E,S} vs {W,N}; parity matrix blocks 0:2, 2:4
        return h // 2
    if signal == 'axis':                         # {E,W} vs {S,N}; (I + P^2)/2
        return h % 2
    if signal == 'const':
        return np.zeros_like(h)
    raise ValueError(signal)


# ---------------------------------------------------------------- worlds
class ToyArena(SymmetryArena):
    """4x4 square with explicit floor tiles (row, col) -> colour."""

    def __init__(self, tiles, **kw):
        self._toy_tiles = tiles
        super().__init__(shape='square', size=4, U=0, F=7, seed=0, use_landmarks=True,
                         symmetry_condition=None)

    def _get_landmark_tiles(self):
        return dict(self._toy_tiles)


def make_world_env(name: str):
    if name in ('s1', 's2', 's4'):
        return PixelObsWrapper(SymmetryArena(shape='square', size=18, U=0, F=7, seed=0,
                                             use_landmarks=True, symmetry_condition=name), 1)
    if name in ('translation', 'rotation'):
        return ca.make_compartment_env(name)
    if name == 'toy_c2':                         # half-turn symmetric: (1,1) and (4,4)
        return PixelObsWrapper(ToyArena({(1, 1): BLUE, (4, 4): BLUE}), 1)
    if name == 'toy_unique':                     # one landmark, no symmetry
        return PixelObsWrapper(ToyArena({(1, 1): BLUE}), 1)
    raise ValueError(name)


def build_world(env):
    inner = env.unwrapped
    env.reset(seed=0)
    cells = inner.passable_positions             # (col, row)
    states = [(c, r, h) for (c, r) in cells for h in range(4)]
    index = {s: i for i, s in enumerate(states)}
    N = len(states)
    obs = np.empty((N, 147), np.uint8)
    nxt = np.empty((4, N), np.int64)
    for i, (c, r, h) in enumerate(states):
        inner.agent_pos = np.array([c, r]); inner.agent_dir = h
        obs[i] = env.observation(inner.gen_obs())['image'].reshape(-1)
        for a in (LEFT, RIGHT, FORWARD, STOP):
            inner.agent_pos = np.array([c, r]); inner.agent_dir = h; inner.step_count = 0
            inner.step(a)
            nxt[a, i] = index[(int(inner.agent_pos[0]), int(inner.agent_pos[1]), int(inner.agent_dir))]
    _, obs_id = np.unique(obs, axis=0, return_inverse=True)
    S = np.array(states, np.int64)
    rows = np.arange(N)

    def T(a):
        return sp.csr_matrix((np.ones(N), (rows, nxt[a])), shape=(N, N))
    M1 = T(FORWARD)                                         # speed = 1
    M0 = 0.375 * T(LEFT) + 0.375 * T(RIGHT) + 0.25 * T(STOP)  # speed = 0
    return dict(inner=inner, states=S, index=index, N=N, obs=obs, obs_id=obs_id.ravel(),
                nxt=nxt, M1=M1.tocsr(), M0=M0.tocsr(), P=(0.6 * M1 + 0.4 * M0).tocsr())


def sample_trajectories(env, world, n_traj, T, seed):
    """Real generator, one seeded rng; checks every rendered view against the state table."""
    rng = np.random.default_rng(seed)
    S = np.empty((n_traj, T), np.int64)
    speed = np.empty((n_traj, T), np.int8)
    obs_f = world['obs'].astype(np.float32) / 255.0
    for n in range(n_traj):
        tr = collect_trajectory(env, T, rng=rng)
        idx = np.array([world['index'][(int(p[0]), int(p[1]), int(h))]
                        for p, h in zip(tr['pos'][:T], tr['heading'][:T])])
        if not np.array_equal(tr['obs'][:T], obs_f[idx]):
            raise AssertionError('rendered view differs from the state table: views not deterministic')
        if not np.array_equal(tr['act_enc'][:, 1:].argmax(1), tr['heading'][:T]):
            raise AssertionError('heading block misaligned')
        S[n] = idx
        speed[n] = tr['act_enc'][:, 0].astype(np.int8)
    return S, speed


# ---------------------------------------------------------------- labels
def half_four_labels(world, arena):
    pos = world['states'][:, :2]                            # (col, row)
    out = {}
    for name, g in (('half', 'c2'), ('four', 'c4')):
        orbit, phase = orbit_and_phase(pos, g, arena)
        out[name] = (phase.astype(np.int64), np.unique(orbit, return_inverse=True)[1].ravel())
    return out


def room_label(world):
    inner = world['inner']
    y = np.full(world['N'], 2, np.int64)                    # 2 = neither room
    for i, (c, r, _) in enumerate(world['states']):
        if (r, c) in inner.room_a:
            y[i] = 0
        elif (r, c) in inner.room_b:
            y[i] = 1
    return y


# ---------------------------------------------------------------- filter
def onehot(y, K):
    return sp.csr_matrix((np.ones(len(y)), (np.arange(len(y)), y)), shape=(len(y), K))


def run_filter(world, S, speed, signal, labels):
    """labels: dict name -> (y (N,), K, orbit (N,) or None). Returns per-step arrays."""
    N = world['N']
    n, T = S.shape
    key = world['obs_id'] * 4 + hd_class(signal, world['states'][:, 2])
    mu = np.full(N, 1.0 / N)
    p_t = mu.copy()
    Y1 = {k: onehot(y, K) for k, (y, K, _) in labels.items()}
    Yorb = {}
    for k, (y, K, orb) in labels.items():
        if orb is not None:
            nO = orb.max() + 1
            Yorb[k] = (onehot(orb * K + y, nO * K), nO)
    out = {k: np.empty((n, T)) for k in labels}
    out.update({k + '_pair': np.empty((n, T)) for k in Yorb})
    out.update({k + '_cil': np.empty((n, T)) for k in labels})
    out.update({k + '_post': np.empty((n, T, labels[k][1])) for k in labels if labels[k][1] == 3})
    cil_exact = {k: np.empty(T) for k in labels}
    rows = np.arange(n)
    b = None
    for t in range(T):
        kt = key[S[:, t]]                                   # observed input key per trajectory
        L = (key[None, :] == kt[:, None])                   # (n, N) likelihood
        b = (mu[None, :] if t == 0 else b) * L
        z = b.sum(1)
        if np.any(z <= 0) or np.any(b[rows, S[:, t]] <= 0):
            raise AssertionError(f'filter lost the true state at t={t}')
        b /= z[:, None]
        # input-only posterior under the exact marginal p_t
        nk = key.max() + 1
        for k, (y, K, orb) in labels.items():
            mass = Y1[k].T @ b.T                            # (K, n)
            out[k][:, t] = mass.max(0)
            if K == 3:
                out[k + '_post'][:, t, :] = mass.T
            if k in Yorb:
                Mo, nO = Yorb[k]
                m = (Mo.T @ b.T).T.reshape(n, nO, K)        # (n, orbits, K)
                mo = m[rows, orb[S[:, t]]]                  # true orbit
                out[k + '_pair'][:, t] = mo.max(1) / mo.sum(1)
            tab = np.zeros((nk, K))
            np.add.at(tab, (key, y), p_t)
            cil_exact[k][t] = tab.max(1).sum()
            out[k + '_cil'][:, t] = tab.max(1)[kt] / tab.sum(1)[kt]
        # predict
        if t < T - 1:
            fwd = speed[:, t] == 1
            nb = np.empty_like(b)
            if fwd.any():
                nb[fwd] = (world['M1'].T @ b[fwd].T).T
            if (~fwd).any():
                nb[~fwd] = (world['M0'].T @ b[~fwd].T).T
            b = nb
            p_t = world['P'].T @ p_t
    return out, cil_exact


def stationary(world, n_iter=20000):
    p = np.full(world['N'], 1.0 / world['N'])
    PT = world['P'].T.tocsr()
    for _ in range(n_iter):
        q = PT @ p
        if np.abs(q - p).max() < 1e-13:
            return q
        p = q
    return p


def cil_under(world, signal, y, K, prior):
    key = world['obs_id'] * 4 + hd_class(signal, world['states'][:, 2])
    tab = np.zeros((key.max() + 1, K))
    np.add.at(tab, (key, y), prior)
    return float(tab.max(1).sum())


def pairwise_limit(world, signal, arena):
    """SI Eq. si:eq:bound: 1/2 + 1/2 Pr[(x,h) input differs from (rho^2 x, h+2)]."""
    key = world['obs_id'] * 4 + hd_class(signal, world['states'][:, 2])
    c, r, h = world['states'].T
    tw = np.array([world['index'][(arena + 1 - ci, arena + 1 - ri, (hi + 2) % 4)]
                   for ci, ri, hi in zip(c, r, h)])
    return 0.5 + 0.5 * float(np.mean(key != key[tw]))


def curve_rows(world_name, signal, label, out, cil_exact, cil_pi, pairlim):
    B = out[label]
    rows = []
    n = B.shape[0]
    for t in range(B.shape[1]):
        r = dict(world=world_name, signal=signal, label=label, t=t + 1, n_traj=n,
                 B_mean=B[:, t].mean(), B_se=B[:, t].std(ddof=1) / np.sqrt(n),
                 B_p5=np.percentile(B[:, t], 5), B_p95=np.percentile(B[:, t], 95),
                 CIL_exact_t=cil_exact[label][t], CIL_sampled_t=out[label + '_cil'][:, t].mean(),
                 CIL_stationary=cil_pi, pairwise_limit_SI=pairlim)
        r['B_pair_mean'] = out[label + '_pair'][:, t].mean() if label + '_pair' in out else np.nan
        rows.append(r)
    return rows


# ---------------------------------------------------------------- jobs
def job_open(args):
    name, n_traj, T, seed = args
    t0 = time.time()
    env = make_world_env(name)
    W = build_world(env)
    arena = 4 if name.startswith('toy') else 18
    S, speed = sample_trajectories(env, W, n_traj, T, seed)
    lab = half_four_labels(W, arena)
    labels = {'half': (lab['half'][0], 2, lab['half'][1])}
    if name == 's4':
        labels['four'] = (lab['four'][0], 4, lab['four'][1])
    pi = stationary(W)
    rows = []
    signals = ('const',) if name.startswith('toy') else SIGNALS
    for sig in signals:
        out, ce = run_filter(W, S, speed, sig, labels)
        pl = pairwise_limit(W, sig, arena)
        for lb, (y, K, _) in labels.items():
            rows += curve_rows(name, sig, lb, out, ce, cil_under(W, sig, y, K, pi),
                               pl if lb == 'half' else np.nan)
    print(f'{name}: N={W["N"]} views={W["obs_id"].max() + 1} {time.time() - t0:.0f}s', flush=True)
    return rows


def room_features(world, S):
    """Per-step room bookkeeping: room-interior flag, steps since last room entry, and
    whether the corridor / junction has been in view and both doors visited, by step t."""
    inner, st = world['inner'], world['states']
    mode = inner.mode
    A0, SIZE, DL, J, AR = ca.A0, ca.SIZE, ca.DOOR_LOCAL, ca.JUNCTION, ca.ARENA
    rA = A0[0] + DL[0]
    if mode == 'translation':
        rB = ca.B0[0] + DL[0]
        link = {(r, J) for r in range(rA, rB + 1)}
    else:
        rB = ca.B0[0] + (SIZE - 1 - DL[0])
        link = ({(r, J) for r in range(rA, AR - 1)} | {(AR - 2, c) for c in range(1, J + 1)}
                | {(r, 1) for r in range(rB, AR - 1)})
    corridor = set(inner.passable) - inner.room_a - inner.room_b - {inner.door_a, inner.door_b}
    assert link <= corridor
    N = world['N']
    vis_corr = np.zeros(N, bool)
    vis_link = np.zeros(N, bool)
    blank = None
    for i, (c, r, h) in enumerate(st):
        inner.agent_pos = np.array([c, r]); inner.agent_dir = h
        _, vis = inner.gen_obs_grid()
        assert inner.get_view_coords(c, r) == (3, 6) and vis[3, 6]
        img = world['obs'][i].reshape(7, 7, 3)
        for (rr, cc) in corridor:
            vx, vy = inner.get_view_coords(cc, rr)
            if 0 <= vx < 7 and 0 <= vy < 7 and vis[vx, vy]:
                vis_corr[i] = True
                vis_link[i] |= (rr, cc) in link
                if blank is not None:
                    assert not np.array_equal(img[vy, vx], blank)
        # an occluded cell renders as the empty tile; record its colour once
        if blank is None:
            hid = [(vx, vy) for vx in range(7) for vy in range(7) if not vis[vx, vy]]
            if hid:
                blank = img[hid[0][1], hid[0][0]].copy()
    y = room_label(world)
    cell = [(int(r), int(c)) for c, r, _ in st]
    is_door_a = np.array([x == inner.door_a for x in cell])
    is_door_b = np.array([x == inner.door_b for x in cell])
    inroom = (y[S] < 2)
    n, T = S.shape
    since = np.full((n, T), -1, np.int64)                    # -1: no entry yet
    for k in range(n):
        last = None
        for t in range(1, T):
            if not inroom[k, t]:
                last = None
            elif not inroom[k, t - 1]:
                last = t
            since[k, t] = -1 if last is None else t - last
    seen_corr = np.maximum.accumulate(vis_corr[S], axis=1)
    seen_link = np.maximum.accumulate(vis_link[S], axis=1)
    trav = np.maximum.accumulate(is_door_a[S], axis=1) & np.maximum.accumulate(is_door_b[S], axis=1)
    return dict(y=y, inroom=inroom, since=since, seen_corr=seen_corr, seen_link=seen_link,
                trav=trav)


def summarise(mask, B):
    v = B[mask]
    if v.size == 0:
        return dict(n_steps=0, B_mean=np.nan, frac_ge_099=np.nan, B_p5=np.nan, B_p95=np.nan)
    return dict(n_steps=int(v.size), B_mean=float(v.mean()), frac_ge_099=float((v >= 0.99).mean()),
                B_p5=float(np.percentile(v, 5)), B_p95=float(np.percentile(v, 95)))


def job_room(args):
    mode, n_traj, T, seed = args
    t0 = time.time()
    env = make_world_env(mode)
    W = build_world(env)
    S, speed = sample_trajectories(env, W, n_traj, T, seed)
    F = room_features(W, S)
    tt = np.broadcast_to(np.arange(1, T + 1), S.shape)
    rows = {'time': [], 'entry': [], 'flag': [], 'summary': [], 'entries': []}
    pi = stationary(W)
    for sig in ('full', 'const'):
        out, ce = run_filter(W, S, speed, sig, {'room': (F['y'], 3, None)})
        B = out['room']
        post = out['room_post']
        ir = F['inroom']
        Bcond = post[..., :2].max(-1) / post[..., :2].sum(-1)   # given "in a room"
        base = dict(world=mode, signal=sig)
        for lo, hi in ((1, 10), (11, 20), (21, 50), (51, 100), (101, 200)):
            rows['time'].append(base | dict(t_lo=lo, t_hi=hi) | summarise(ir & (tt >= lo) & (tt <= hi), B))
        s = F['since']
        for lo, hi, lab in ((-1, -1, 'no entry yet'), (0, 0, '0'), (1, 1, '1'), (2, 2, '2'), (3, 3, '3'),
                            (4, 4, '4'), (5, 5, '5'), (6, 10, '6-10'), (11, 20, '11-20'),
                            (21, 50, '21-50'), (51, 10**6, '51+')):
            rows['entry'].append(base | dict(since_entry=lab) | summarise(ir & (s >= lo) & (s <= hi), B))
        cats = {
            'no corridor cell seen yet': ~F['seen_corr'],
            'corridor seen, junction not seen': F['seen_corr'] & ~F['seen_link'],
            'junction seen, no full traversal': F['seen_link'] & ~F['trav'],
            'after first full traversal (both doors visited)': F['trav'],
            'junction not seen (any)': ~F['seen_link'],
        }
        for lab, m in cats.items():
            rows['flag'].append(base | dict(category=lab) | summarise(ir & m, B))
        # per room entry, B at k steps after entry while still in the room
        ent = (s == 0) & ir
        for k in range(0, 21):
            m = ir & (s == k)
            rows['entries'].append(base | dict(k_since_entry=k) | summarise(m, B))
        n_ent = int(ent.sum())
        reached5 = []
        stay = []
        for a, t in zip(*np.where(ent)):
            seg = []
            u = t
            while u < T and F['inroom'][a, u] and F['since'][a, u] == u - t:
                seg.append(B[a, u]); u += 1
            seg = np.array(seg)
            if len(seg) > 5:
                reached5.append(bool(seg[:6].max() >= 0.99))
                stay.append(float((seg[5:] >= 0.99).mean()))
        rows['summary'].append(base | dict(
            n_traj=n_traj, room_steps=int(ir.sum()),
            frac_room_steps_ge_099=float((B[ir] >= 0.99).mean()),
            B_room_mean=float(B[ir].mean()),
            B_room_given_in_room_mean=float(Bcond[ir].mean()),
            P_in_room_mean_on_room_steps=float(post[..., :2].sum(-1)[ir].mean()),
            CIL_sampled_room_mean=float(out['room_cil'][ir].mean()),
            CIL_stationary_all_steps=cil_under(W, sig, F['y'], 3, pi),
            n_room_entries=n_ent, n_entries_visit_gt5=len(reached5),
            frac_entries_ge099_by_k5=float(np.mean(reached5)) if reached5 else np.nan,
            frac_steps_ge099_k_ge5=float(np.mean(stay)) if stay else np.nan,
            frac_traj_ever_traversed=float(F['trav'][:, -1].mean())))
    print(f'{mode}: N={W["N"]} views={W["obs_id"].max() + 1} {time.time() - t0:.0f}s', flush=True)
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
    ap.add_argument('--n-traj', type=int, default=2000)
    ap.add_argument('--T', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--part', choices=('toy', 'open', 'room', 'all'), default='all')
    ap.add_argument('--workers', type=int, default=7)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    jobs_open = []
    if a.part in ('toy', 'all'):
        jobs_open += [('toy_c2', a.n_traj, a.T, a.seed), ('toy_unique', a.n_traj, a.T, a.seed)]
    if a.part in ('open', 'all'):
        jobs_open += [(w, a.n_traj, a.T, a.seed) for w in ('s1', 's2', 's4')]
    jobs_room = [(m, a.n_traj, a.T, a.seed) for m in ('translation', 'rotation')] \
        if a.part in ('room', 'all') else []
    with Pool(min(a.workers, len(jobs_open) + len(jobs_room))) as pool:
        ro = pool.map_async(job_open, jobs_open)
        rr = pool.map_async(job_room, jobs_room)
        res_open, res_room = ro.get(), rr.get()
    if res_open:
        rows = [r for rs in res_open for r in rs]
        toy = [r for r in rows if r['world'].startswith('toy')]
        opn = [r for r in rows if not r['world'].startswith('toy')]
        if toy:
            write(out / 'ceiling_validation_curves.csv', toy)
        if opn:
            write(out / 'ceiling_open_curves.csv', opn)
    if res_room:
        for k in ('summary', 'time', 'entry', 'flag', 'entries'):
            write(out / f'ceiling_tworoom_{k}.csv', [r for rs in res_room for r in rs[k]])


if __name__ == '__main__':
    main()
