#!/usr/bin/env python3
"""Exp 4 phase 1 (program/DESIGN_round3_20261005.md, section B.4): search two-room translation maze variants for pairs
with predictive worth v within 10% and mean clue-to-payoff delay differing by >= 2x. No training.

Family: CompartmentArena('translation') with two geometry knobs (rooms, pattern and room positions unchanged):
  door_row  local row of each room's door on its right wall, 0..5 (j3_comp: 2)
  junction  column where the two straight corridors meet the vertical link (j3_comp: 22; run = junction - 15 cells)
The arena grows to max(24, junction + 2) so the link fits; every non-passable cell renders as wall either way.
door_row = 2, junction = 22 must reproduce j3_comp's world (state table identical; checked at start).

Worth: worth_exact.worth(), signal 'full', rollout reading, k = 5, v = V_mean / L_ref on room steps with B >= 0.99
(the 'post_junction_B>=0.99' subset of worth_summary.csv), L_ref = 3.60e-4 (worth_lref.csv, 8 j3_comp networks;
the same reference for every variant, so the v ratio of a pair equals its V ratio).
Clue: an informative step as stage2_retention defines it (the translated twin cell (r -/+ 13, c, h) is not passable,
or its view differs). Delay at a payoff step (V > 1e-12 on the same subset) = steps since the last informative step
(the retention lag tau). Reported: mean and median delay over payoff steps, and the V-weighted mean.

Peak memory: as worth_exact (n x N x 8 B per belief array, N <= ~560, n = 2000: 9 MB; ~8 arrays) + trajectories;
< 0.6 GB per process. One process, 4 threads.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import project5_symmetry.environments.compartment_arenas as ca  # noqa: E402
from project5_symmetry.analysis.ceiling_exact import (build_world, room_label,  # noqa: E402
                                                      sample_trajectories)
from project5_symmetry.analysis.worth_exact import EPS_NZ, worth  # noqa: E402
from project5_symmetry.environments.arena import PixelObsWrapper, SymmetryArena  # noqa: E402

L_REF = 3.600510524534834e-4
K = 5


def variant_cells(door_row, junction):
    A = {(ca.A0[0] + i, ca.A0[1] + j) for i in range(ca.SIZE) for j in range(ca.SIZE)}
    B = {(r + 13, c) for (r, c) in A}
    dA = (ca.A0[0] + door_row, ca.A0[1] + ca.SIZE)
    dB = (dA[0] + 13, dA[1])
    runA = {(dA[0], c) for c in range(dA[1] + 1, junction + 1)}
    runB = {(dB[0], c) for c in range(dB[1] + 1, junction + 1)}
    link = {(r, junction) for r in range(dA[0], dB[0] + 1)}
    return A | B | {dA, dB} | runA | runB | link, A, B, dA, dB


class VariantArena(ca.CompartmentArena):
    def __init__(self, door_row, junction, F=7, seed=0):
        self.mode, self.tint_b = 'translation', 0.0
        self.passable, self.room_a, self.room_b, self.door_a, self.door_b = variant_cells(door_row, junction)
        SymmetryArena.__init__(self, shape='square', size=max(ca.ARENA, junction + 2), U=0, F=F, seed=seed,
                               use_landmarks=True, symmetry_condition=None)


def make_env(door_row, junction):
    return PixelObsWrapper(VariantArena(door_row, junction), tile_size=1)


def informative_table(W):
    """stage2_retention.render_table's rule on the state table: twin (r -/+ 13, c, h) absent or view differs."""
    inf = np.ones(W['N'], bool)
    for i, (c, r, h) in enumerate(W['states']):
        j = W['index'].get((int(c), int(r + 13 if r <= 11 else r - 13), int(h)))
        inf[i] = j is None or W['obs_id'][j] != W['obs_id'][i]
    return inf


def lags(inf_path):
    """Steps since the last informative step, per path (n, T); -1 before the first."""
    n, T = inf_path.shape
    out = np.full((n, T), -1)
    last = np.full(n, -1)
    for t in range(T):
        last = np.where(inf_path[:, t], t, last)
        out[:, t] = np.where(last >= 0, t - last, -1)
    return out


def evaluate(door_row, junction, n, T, seed):
    t0 = time.perf_counter()
    env = make_env(door_row, junction)
    W = build_world(env)
    inner = W['inner']
    y = room_label(W)
    tw = np.full(W['N'], -1, np.int64)
    for i, (c, r, h) in enumerate(W['states']):
        if y[i] < 2:
            (r2, c2), h2 = inner.group_action((int(r), int(c)), int(h))
            tw[i] = W['index'][(c2, r2, h2)]
    S, speed = sample_trajectories(env, W, n, T + 50, seed)
    out = worth(W, y, tw, S, speed, 'full', T, ks=(1, 5, 20, 50))
    V = out[f'Va{K}']
    room = y[S[:, :T]] < 2
    sub = room & (out['B'] >= 0.99)
    lag = lags(informative_table(W)[S[:, :T]])
    pay = sub & (V > EPS_NZ)
    d = lag[pay]
    if (d < 0).any():
        raise AssertionError('payoff step with B >= 0.99 but no informative step yet')
    row = dict(door_row=door_row, junction=junction, corridor_run=junction - 15, n_traj=n, T=T, seed=seed,
               N_states=W['N'], n_steps=int(sub.sum()), V_mean=float(V[sub].mean()),
               V_se=float(V[sub].std(ddof=1) / np.sqrt(sub.sum())), v=float(V[sub].mean() / L_REF),
               n_payoff=int(pay.sum()), frac_payoff=float(pay.sum() / sub.sum()),
               delay_mean=float(d.mean()) if d.size else np.nan,
               delay_median=float(np.median(d)) if d.size else np.nan,
               delay_Vweighted=float((d * V[pay]).sum() / V[pay].sum()) if d.size else np.nan,
               v_room_all=float(V[room].mean() / L_REF),
               sec=round(time.perf_counter() - t0, 1),
               peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
    env.close()
    return row, W


def pairs(rows, tol=0.10, ratio=2.0):
    out = []
    for a, b in itertools.combinations([r for r in rows if r['n_payoff'] > 0 and r['v'] > 0], 2):
        lo, hi = sorted((a['v'], b['v']))
        dl, dh = sorted((a['delay_mean'], b['delay_mean']))
        if (hi - lo) / hi <= tol and dh >= ratio * dl:
            out.append(dict(a=f"d{a['door_row']}_j{a['junction']}", b=f"d{b['door_row']}_j{b['junction']}",
                            v_a=a['v'], v_b=b['v'], v_rel_diff=(hi - lo) / hi,
                            delay_a=a['delay_mean'], delay_b=b['delay_mean'], delay_ratio=dh / dl))
    return out


def write(path, rows):
    if not rows:
        Path(path).write_text('')
        return
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-traj', type=int, default=500)
    ap.add_argument('--T', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--door-rows', type=int, nargs='+', default=list(range(6)))
    ap.add_argument('--junctions', type=int, nargs='+', default=list(range(16, 31)))
    ap.add_argument('--check-only', action='store_true')
    a = ap.parse_args()
    ref = build_world(ca.make_compartment_env('translation'))
    mine = build_world(make_env(2, 22))
    same = (np.array_equal(ref['states'], mine['states']) and np.array_equal(ref['obs'], mine['obs'])
            and np.array_equal(ref['nxt'], mine['nxt']))
    print('variant d2_j22 vs j3_comp world:', 'IDENTICAL' if same else 'DIFFERENT', flush=True)
    if not same:
        raise SystemExit(1)
    if a.check_only:
        return
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for d, j in itertools.product(a.door_rows, a.junctions):
        r, _ = evaluate(d, j, a.n_traj, a.T, a.seed)
        rows.append(r)
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        write(f'{a.out}_variants.csv', rows)
    write(f'{a.out}_pairs.csv', pairs(rows))
    print(f'{len(pairs(rows))} pairs', flush=True)


if __name__ == '__main__':
    main()
