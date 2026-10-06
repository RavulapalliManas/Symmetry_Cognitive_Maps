#!/usr/bin/env python3
"""Round-4 fixed points: dynamics_jacobian.py (j3_comp / round-3 protocol) on cued inputs, three held-input
variants. Analysis only. Design: program/DESIGN_round4_cue_20261006.md.

Unchanged from dynamics_jacobian.py: network loading and replica check, path sampling (same rng seeds), the
20 matched positions (room-A state s whose untinted view equals its room-B twin's, >= 5 visits each, distinct
cells first), 100 initial states (50 actual hidden states at visits to s, 50 at visits to twin(s)), the iterate
finder (1,000 steps, float64), |F(h) - h| < 1e-4, clustering at 1e-2 x median |h|, room purity.

Changed (two patches, nothing else):
  load_paths   the stored views are checked against the rendered untinted views (as before), then the training
               cue is applied: obs + TINT * inB + SIGMA * N(0, 1) (r4_eval_cue; one numpy generator per path file).
               Hidden states and initial states therefore come from cued, noisy inputs, as in training.
  fixed_points held inputs, noise-free (the mean of the cued input):
                 x_A = (view(s),               heading a_A)   room A's own input (no tint)
                 x_B = (view(twin(s)) + TINT,  heading g(a_A))  room B's own input (tinted, rotated heading)
               conditions (each: A inits and B inits, points pooled):
                 identical    both under x_A  -> variant (i); the round-3 'identical' protocol (round 3 held x_A)
                 identical_B  both under x_B  -> variant (ii)
                 actual       A under x_A, B under x_B -> variant (iii), each room's own cued input
               The noise-free held input is a choice: a fixed point needs a constant input; the training inputs
               are noisy around this mean.

Peak memory: as dynamics_jacobian rotation (0.82 GB measured in round 3); one extra finder call per position.
usage: same flags as dynamics_jacobian.py (use --parts rotation).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis import dynamics_jacobian as dj  # noqa: E402
from project5_symmetry.analysis import r4_eval_cue as cue  # noqa: E402
from project5_symmetry.analysis.stage2_subspace import load_paths as load_paths_untinted  # noqa: E402


def load_paths_cued(world, data_dir, idx):
    obs, act, st = load_paths_untinted(world, data_dir, idx)      # asserts stored == rendered untinted views
    for k, i in enumerate(idx):
        with np.load(Path(data_dir) / f'traj_{int(i):05d}.npz') as d:
            m = cue.in_b(d['pos'])[:obs.shape[1]]
        assert np.array_equal(m, world.room[st[k]] == 1), 'label_rooms room B != World room B'
        rng = np.random.default_rng(cue.NOISE_STREAM + int(i))
        obs[k] = obs[k] + np.float32(cue.TINT) * m[:, None].astype(np.float32) \
            + (cue.SIGMA * rng.standard_normal(obs[k].shape)).astype(np.float32)
    return obs, act, st


def fixed_points(mode, net, world, obs, act, st, Hall, hnorm, silent, args, rng, seed):
    """dynamics_jacobian.fixed_points with the cued held inputs and three conditions (see module doc)."""
    assert mode == 'rotation'
    F64 = dj.make_cell64(net)
    Wih = net.Wih.detach().double()
    gh = dj.heading_map(world)
    T = st.shape[1]
    visits = {}
    for p in range(len(st)):
        for t in range(20, T):
            visits.setdefault(int(st[p, t]), []).append((p, t))
    cand = [s for s in np.flatnonzero((world.room == 0) & silent)
            if len(visits.get(int(s), [])) >= 5 and len(visits.get(int(world.twin[s]), [])) >= 5]
    cand = [cand[i] for i in rng.permutation(len(cand))]
    pos, seen = [], set()
    for s in cand:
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
        vB = world.views[tw_s] + np.float32(cue.TINT)
        x = {0: torch.from_numpy(np.concatenate([world.views[s], aA])).double() @ Wih.T,
             1: torch.from_numpy(np.concatenate([vB, aB])).double() @ Wih.T}
        iA = [visits[int(s)][i] for i in rng.integers(len(visits[int(s)]), size=args.n_init // 2)]
        iB = [visits[tw_s][i] for i in rng.integers(len(visits[tw_s]), size=args.n_init // 2)]
        HA = torch.stack([Hall[p, t] for p, t in iA]).double()
        HB = torch.stack([Hall[p, t] for p, t in iB]).double()
        room = np.r_[np.zeros(len(HA), int), np.ones(len(HB), int)]
        res = {}
        for key, H0, xi in (('A_xA', HA, x[0]), ('B_xB', HB, x[1]), ('B_xA', HB, x[0]), ('A_xB', HA, x[1])):
            res[key] = dj.find_points(F64, xi, H0, args.n_iter, args.n_adam, args.lr, args.n_lbfgs)
        conds = (('actual', 'A_xA', 'B_xB', {0: x[0], 1: x[1]}, 'iii'),
                 ('identical', 'A_xA', 'B_xA', {0: x[0], 1: x[0]}, 'i'),
                 ('identical_B', 'A_xB', 'B_xB', {0: x[1], 1: x[1]}, 'ii'))
        for cname, akey, bkey, xr, var in conds:
            for finder, js in (('iterate', (0,)), ('speed', (2,)), ('union', (0, 2))):
                P = torch.cat([res[k][j] for j in js for k in (akey, bkey)]).numpy()
                R = torch.cat([res[k][j + 1] for j in js for k in (akey, bkey)]).numpy()
                room_ = np.tile(room, len(js))
                row = dict(group=mode, seed=seed, state=int(s), twin=tw_s, cell=int(world.cell[s]),
                           heading=int(world.states[s, 2]), speed=float(aA[0]), same_held_input=False,
                           condition=cname, variant=var, finder=finder, n_init=len(P), fp_tol=args.fp_tol,
                           median_h_norm=hnorm, held_input_noise='none (mean cued input)')
                row.update(dj.summarise_points(P, R, room_, args.fp_tol, hnorm, F64, xr))
                row['n_fp_single_input'] = row['n_fp_tol0.01'] if cname != 'actual' else np.nan
                out.append(row)
    return out


if __name__ == '__main__':
    dj.load_paths = load_paths_cued
    dj.fixed_points = fixed_points
    _load_net = dj.load_net

    def load_net_checked(path):
        ck, model, net = _load_net(path)
        cue.check_meta(ck['meta'])
        return ck, model, net
    dj.load_net = load_net_checked
    dj.main()
