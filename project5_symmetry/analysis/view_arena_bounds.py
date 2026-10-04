#!/usr/bin/env python3
"""Current-input limit (Eq. 1) across view size F and arena side N, before any training.

Layouts for N != 18: the 18x18 landmark layouts (s1, s2) scaled to N by nearest-neighbour index mapping
f(i) = floor((i - 0.5) * 18 / N) + 1, which commutes with the half-turn i -> N + 1 - i whenever (i - 0.5) * 18 / N
is never an integer (true for N = 12 and 24). The checks below verify the symmetry directly anyway.

Checks, per (N, arena):
  (a) s2: every position-heading pair gives the same view as its half-turn partner (zero pixel mismatch);
  (b) s1: the landmark set is not mapped onto itself by any rotation;
  (c) landmark fraction of the floor (should stay near the 18x18 value).
Limit, per (F, N, arena, signal): fraction of position-heading pairs whose current input (view + signal)
differs from that of the half-turn partner; acc_max = 1/2 + fraction / 2. For full and half the signal itself
always differs, so their limit is 1; only axis and const depend on the views.

Peak memory: N*N*4 views of F*F*3 bytes, under 3 MB at N = 24, F = 9.
usage: view_arena_bounds.py --out <csv>
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.environments import arena as A  # noqa: E402

VIEWS = (3, 5, 7, 9)
SIZES = (12, 18, 24)
N0 = 18


def base_tiles(cond):
    if cond == 's2':
        q1, q2 = A._staircase_q1(A.BLUE), A._cross_q2(A.RED)
        t = {}; t.update(q1); t.update(A._rotate180(q1)); t.update(q2); t.update(A._rotate180(q2))
        return t
    if cond == 's1':
        t = {}
        for f, col in ((A._staircase_q1, A.BLUE), (A._cross_q2, A.RED), (A._chevron_q3, A.GREEN),
                       (A._castle_q4, A.YELLOW)):
            t.update(f(col))
        return t
    raise ValueError(cond)


def scaled_tiles(cond, N):
    base = base_tiles(cond)
    f = lambda i: int(np.floor((i - 0.5) * N0 / N)) + 1
    return {(r, c): base[(f(r), f(c))] for r in range(1, N + 1) for c in range(1, N + 1)
            if (f(r), f(c)) in base}


class ScaledArena(A.SymmetryArena):
    def _get_landmark_tiles(self):
        return scaled_tiles(self.symmetry_condition, self.arena_size)


def make(cond, N, F):
    return A.PixelObsWrapper(ScaledArena(shape='square', size=N, U=0, F=F, seed=0, use_landmarks=True,
                                         symmetry_condition=cond), tile_size=1)


def views(env, N):
    inner = env.unwrapped
    env.reset(seed=0)
    V = {}
    for c in range(1, N + 1):
        for r in range(1, N + 1):
            for h in range(4):
                inner.agent_pos, inner.agent_dir = np.array([c, r]), h
                V[(c, r, h)] = env.observation(inner.gen_obs())['image'].copy()
    return V


def rotated_onto_itself(tiles, N, k):
    rot = lambda rc: (rc[1], N + 1 - rc[0])                       # quarter turn on (row, col)
    keys = set(tiles)
    t = keys
    for _ in range(k):
        t = {rot(x) for x in t}
    return t == keys and all(np.allclose(tiles[x], tiles[y]) for x, y in zip(sorted(keys), sorted(t)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
    rows = []
    for N in SIZES:
        for cond in ('s1', 's2'):
            tiles = scaled_tiles(cond, N)
            frac_land = len(tiles) / N ** 2
            sym = {k: rotated_onto_itself(tiles, N, k) for k in (1, 2)}
            for F in VIEWS:
                V = views(make(cond, N, F), N)
                pair = lambda c, r, h: (N + 1 - c, N + 1 - r, (h + 2) % 4)
                same = np.array([np.array_equal(V[s], V[pair(*s)]) for s in V])
                frac_view_diff = float(1 - same.mean())
                for sig in ('full', 'half', 'axis', 'const'):
                    frac = 1.0 if sig in ('full', 'half') else frac_view_diff
                    rows.append(dict(N=N, arena=cond, F=F, signal=sig, landmark_frac=round(frac_land, 4),
                                     sym_quarter=sym[1], sym_half=sym[2],
                                     view_mismatch_pairs=int((~same).sum()), n_pairs=len(same),
                                     frac_distinguished=round(frac, 4), acc_max=round(0.5 + frac / 2, 4)))
                print(f'N={N} {cond} F={F}: landmark frac {frac_land:.3f}; quarter/half-turn symmetric '
                      f'{sym[1]}/{sym[2]}; views differing from half-turn partner {frac_view_diff:.3f} '
                      f'-> axis/const limit {0.5 + frac_view_diff / 2:.3f}', flush=True)
    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('wrote', a.out, len(rows))


if __name__ == '__main__':
    main()
