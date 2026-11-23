#!/usr/bin/env python3
"""Design numbers for Phase 1, per room side, from the world tables and long random walks. No network.

Per side: number of states (cell x heading), the training steps that match visits per state to the
paper's 80,000 steps at side 6, and the visit length (room states per visit) under the paper's walk
on 300 paths of 30,000 steps (no 200-step cut). Memory: 300 x 30,001 int32 = 36 MB per side.

usage: side_table.py --sides 6 8 9 10 12 18 --out FILE.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis import ceiling_exact as ce  # noqa: E402
from project5_symmetry.analysis import stage2_retention as s2  # noqa: E402
from project7_retention import worlds  # noqa: E402
from project7_retention.analysis.stays import visits  # noqa: E402
from project7_retention.generate import PathSet  # noqa: E402
from project7_retention.policies import RandomWalk  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sides', type=int, nargs='+', default=[6, 8, 9, 10, 12, 18])
    ap.add_argument('--paths', type=int, default=300)
    ap.add_argument('--T', type=int, default=30_000)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rows, n6 = [], None
    for s in a.sides:
        w = ce.build_world(worlds.make_env(s))
        n6 = n6 or (w['N'] if s == 6 else None)
        lab = ce.room_label(w)
        ps = PathSet.generate(w, RandomWalk(), a.paths, a.T, seed=20261013 + s)
        L, ob = visits(lab[ps.states])
        L = L[ob]
        rows.append(dict(side=s, n_states=int(w['N']), room_cells=2 * s * s, frac_room_states=float((lab < 2).mean()),
                         visits=int(len(L)), stay_mean=float(L.mean()), stay_median=float(np.median(L)),
                         stay_p90=float(np.percentile(L, 90)), occ_room=float((lab[ps.states] < 2).mean())))
        print(rows[-1], flush=True)
    for r in rows:
        r['steps_matched_to_80k_at_side6'] = int(round(80_000 * r['n_states'] / n6)) if n6 else None
    s2.write(a.out, rows)


if __name__ == '__main__':
    main()
