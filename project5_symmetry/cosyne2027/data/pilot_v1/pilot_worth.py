#!/usr/bin/env python3
"""Predictive worth W, payoff frequency F, and silent knowable counts for room-B visual-difference conditions.
No training. worth_exact.worth / summarise and ceiling_exact.run_filter are called UNCHANGED; the only change
is the world's observation table (pilot_common.landmark_world: the condition's float views and their key).

W = worth_summary.csv quantity v for translation / full / rollout / k = 5 / post_junction_B>=0.99:
    mean rollout-conditioned excess k = 5 loss on room steps with B >= 0.99, divided by L_ref (mean
    val_loss_th0to5 of the 8 main-text translation networks, ~/symm/results/worth/worth_lref.csv).
    Paths: worth_exact.real_world('translation', n = 2000, T = 200 + 50, seed 0) -- the main-text paths.
F = frac_steps_nonzero of the same row (V_k=5 > 1e-12).

Silent knowable counts (Part 2): 2,000 paths of the training length (600 steps) from the pilot's training
generator (run_overfolding.path_bank logic, seed --count-seed). Lag = steps since the last informative input
(stage2 rule on the condition's views). Count = room steps, not informative, lag > 30, exact-filter B >= 0.99.

Landmarks at any room-B cell (--grid all): views rendered exactly as overfolding.Maze renders its three named
placements (Floor('green') at B0 + (i, j), float interpolation by contrast); checked against Maze for the three.

Peak memory (stated before launch): worth() for n = 2000, N = 400: beliefs 2000 x 400 x 8 B = 6.4 MB, ~10 live
arrays and per-step records 2000 x 200 x 8 B x ~12 = 38 MB; paths 2000 x 250 x 8 B = 4 MB; run_filter for counts
2000 x 600 x 3 x 8 B = 29 MB plus 2000 x 600 x 8 B x 4 = 38 MB; imports ~0.4 GB. Bound < 1 GB per process.

usage: pilot_worth.py --part worth --conditions NAME ... --out CSV
       pilot_worth.py --part counts --conditions NAME ... --out CSV
       pilot_worth.py --part check --out JSON
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

import pilot_common as pc
from pilot_common import ce, s2
from project5_symmetry.analysis import worth_exact as we

LREF_CSV = pc.HOME / 'symm/results/cosyne_pilot_v1/input/worth_lref.csv'
EPS_NZ = we.EPS_NZ


def lref():
    with open(LREF_CSV) as f:
        return float(np.mean([float(r['val_loss_th0to5']) for r in csv.DictReader(f)]))


def custom_maze(i, j, contrast):
    """overfolding.Maze with the landmark at room-B local cell (i, j); the Maze rendering block, verbatim logic."""
    base = pc.maze_for(pc.condition('baseline'))
    from minigrid.core.world_object import Floor
    from project5_symmetry.environments.compartment_arenas import B0, make_compartment_env
    env = make_compartment_env('translation'); env.reset(seed=0)
    inner = env.unwrapped
    rr, cc = B0[0] + i, B0[1] + j
    inner.grid.set(cc, rr, Floor('green'))
    views = base.views.copy()
    changed = np.zeros(len(base.states), bool)
    for k, (r, c, h) in enumerate(base.states):
        inner.agent_pos = np.array([c, r]); inner.agent_dir = int(h)
        view = env.observation(inner.gen_obs())['image'].reshape(-1) / 255.
        changed[k] = np.any(np.abs(view - base.views[k]) > 1e-10)
        views[k] += contrast * (view - base.views[k])
    env.close()
    base.views, base.changed = views, changed
    base.condition = replace(base.condition, name=f'landmark_cell{i}{j}_c{contrast:g}', dial='landmark',
                             placement=f'cell{i}{j}', contrast=contrast)
    silent = np.zeros(len(base.states), bool)
    for a, b in base.pairs:
        same = np.allclose(views[a], views[b], atol=1e-10) and np.array_equal(base.heading_code[a], base.heading_code[b])
        silent[[a, b]] = same
    base.silent = silent
    return base


def get_maze(name):
    if name.startswith('cell'):                       # cellIJ_cC
        ij, c = name[4:].split('_c')
        return custom_maze(int(ij[0]), int(ij[1]), float(c))
    return pc.maze_for(pc.condition(name))


def k5_summary(name, out, y, S, T, L_ref):
    """worth_exact.summarise, rollout / k = 5 / post_junction_B>=0.99 row only (same formulas)."""
    room = y[S[:, :T]] < 2
    post = room & (out['B'] >= 0.99)
    V = out['Va5']
    v = V[post]
    return dict(condition=name, n_steps=int(post.sum()), n_traj=S.shape[0], V_mean=float(v.mean()),
                V_se=float(v.std(ddof=1) / np.sqrt(v.size)), L_ref=L_ref, W=float(v.mean() / L_ref),
                F=float((V > EPS_NZ)[post].mean()), frac_room_B_ge099=float(post.sum() / room.sum()))


def part_worth(names, outpath, full_ks):
    L_ref = lref()
    base = ce.build_world(ce.make_world_env('translation'))
    W, y, tw, dist, S, speed = we.real_world('translation', 2000, 200 + max(we.KS), 0)
    rows = []
    for name in names:
        t0 = time.time()
        maze = get_maze(name)
        W2, _, _ = pc.landmark_world(maze, base)
        ks = we.KS if full_ks else (1, 5)
        out = we.worth(W2, y, tw, S, speed, 'full', 200, ks=ks, check=True)
        ref, _ = ce.run_filter(W2, S[:, :200], speed[:, :200], 'full', {'room': (y, 3, None)})
        err = float(np.abs(ref['room'] - out['B']).max())
        assert err < 1e-10, err
        row = k5_summary(name, out, y, S, 200, L_ref) | dict(filter_match_maxerr=err, n_obs_keys=int(W2['obs_id'].max() + 1),
                                                              seconds=round(time.time() - t0, 1))
        if full_ks:   # the unchanged summarise, for the reproduction check
            full, _ = we.summarise('translation', 'full', out, y, S, dist, 200, L_ref)
            r = [x for x in full if x['conditioning'] == 'rollout' and x['k'] == 5 and x['subset'] == 'post_junction_B>=0.99'][0]
            row |= dict(summarise_v=r['v'], summarise_frac_nonzero=r['frac_steps_nonzero'], summarise_n_steps=r['n_steps'])
        rows.append(row)
        print(row, flush=True)
        write(outpath, rows)


def part_counts(names, outpath, n, T, seed):
    base = ce.build_world(ce.make_world_env('translation'))
    y = ce.room_label(base)
    rows = []
    for name in names:
        t0 = time.time()
        maze = get_maze(name)
        W2, _, _ = pc.landmark_world(maze, base)
        views, informative = pc.stage2_tables(maze)
        inf_w = np.array([informative[(int(r), int(c), int(h))] for c, r, h in base['states']])
        S, speed, _ = pc.maze_paths(maze, base, n, T, seed)
        res, _ = ce.run_filter(W2, S, speed, 'full', {'room': (y, 3, None)})
        post = res['room_post']
        ab = post[..., 0] + post[..., 1]
        B = np.where(ab > 0, np.maximum(post[..., 0], post[..., 1]) / np.where(ab > 0, ab, 1), np.nan)
        inf = inf_w[S]
        lag = np.stack([s2.lags(x) for x in inf])
        room = y[S] < 2
        silent = room & ~inf & (lag >= 0)
        know = B >= 0.99
        row = dict(condition=name, n_paths=n, T=T, seed=seed, n_room_steps=int(room.sum()),
                   frac_room_informative=float((room & inf).sum() / room.sum()),
                   n_silent_knowable=int((silent & know).sum()),
                   n_silent_knowable_lag_ge20=int((silent & know & (lag >= 20)).sum()),
                   n_silent_knowable_lag_gt30=int((silent & know & (lag > 30)).sum()),
                   n_silent_lag_gt30_anyB=int((silent & (lag > 30)).sum()),
                   n_paths_with_lag_gt30=int((silent & know & (lag > 30)).any(1).sum()),
                   seconds=round(time.time() - t0, 1))
        rows.append(row)
        print(row, flush=True)
        write(outpath, rows)


def part_check(outpath):
    """Table and filter validations (baseline equivalence; Maze.filter vs run_filter; custom placements)."""
    res = {}
    base = ce.build_world(ce.make_world_env('translation'))
    mz = pc.maze_for(pc.condition('baseline'))
    v_pc, i_pc = pc.stage2_tables(mz)
    v_s2, i_s2 = s2.render_table('translation', 0.0)
    res['baseline_views_equal_stage2'] = bool(set(v_pc) == set(v_s2) and all(np.array_equal(v_pc[k], v_s2[k]) for k in v_s2))
    res['baseline_informative_equal_stage2'] = bool(i_pc == i_s2)
    W2, views, _ = pc.landmark_world(mz, base)
    a, b = base['obs_id'], W2['obs_id']
    res['baseline_obs_partition_equal'] = bool(len(set(zip(a, b))) == len(set(a)) == len(set(b)))
    res['baseline_obs_float_equal'] = bool(np.array_equal(base['obs'].astype(np.float64) / 255.0, views))
    for name in ('landmark_corner_c1', 'landmark_wall_c0.1', 'landmark_centre_c0.25'):
        m = pc.maze_for(pc.condition(name))
        loc = {'corner': (0, 0), 'wall': (0, 3), 'centre': (2, 2)}[m.condition.placement]
        cm = custom_maze(*loc, m.condition.contrast)
        res[f'{name}_custom_views_maxdiff'] = float(np.abs(cm.views - m.views).max())
        res[f'{name}_custom_silent_equal'] = bool(np.array_equal(cm.silent, m.silent))
        W2, _, _ = pc.landmark_world(m, base)
        y = ce.room_label(base)
        S, speed, st = pc.maze_paths(m, base, 50, 200, 7)
        ref, _ = ce.run_filter(W2, S, speed, 'full', {'room': (y, 3, None)})
        post = ref['room_post']; ab = post[..., 0] + post[..., 1]
        B = np.maximum(post[..., 0], post[..., 1]) / np.where(ab > 0, ab, 1)
        diffs = []
        for p in range(50):
            obs = m.views[st[p]]
            act = np.column_stack([speed[p], m.heading_code[st[p]]])
            Bm = m.filter(obs, act)
            ok = ab[p] > 1e-12
            if ok.any():
                diffs.append(float(np.max(np.abs(Bm[ok] - B[p][ok]))))
        res[f'{name}_maze_filter_vs_run_filter_maxdiff'] = max(diffs)
        res[f'{name}_maze_filter_n_paths_compared'] = len(diffs)
        res[f'{name}_n_obs_keys'] = int(W2['obs_id'].max() + 1)
        res[f'{name}_n_informative_states'] = int(sum(pc.stage2_tables(m)[1].values()))
    res['baseline_n_informative_states'] = int(sum(i_pc.values()))
    Path(outpath).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    tmp = f'{path}.tmp'
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    Path(tmp).rename(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', choices=('worth', 'counts', 'check'), required=True)
    ap.add_argument('--conditions', nargs='*', default=[])
    ap.add_argument('--out', required=True)
    ap.add_argument('--full-ks', action='store_true', help='all worth_exact horizons and the unchanged summarise')
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--T', type=int, default=600)
    ap.add_argument('--count-seed', type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(4)
    if Path(a.out).exists():
        raise FileExistsError(a.out)
    if a.part == 'worth':
        part_worth(a.conditions, a.out, a.full_ks)
    elif a.part == 'counts':
        part_counts(a.conditions, a.out, a.n, a.T, a.count_seed)
    else:
        part_check(a.out)


if __name__ == '__main__':
    main()
