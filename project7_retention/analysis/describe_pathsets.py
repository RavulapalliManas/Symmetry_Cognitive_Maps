#!/usr/bin/env python3
"""Occupancy and visit lengths of every saved path set of one room side: what each policy does,
measured before any network sees the paths. Memory: one path set at a time (< 20 MB).

usage: describe_pathsets.py --dir ~/symm/results/project7/pathsets --side 6 --out FILE.csv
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
from project7_retention.analysis.retention import occupancy  # noqa: E402
from project7_retention.generate import PathSet  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--side', type=int, default=6)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    world = ce.build_world(worlds.make_env(a.side))
    lab = ce.room_label(world)
    rows = []
    for f in sorted(Path(a.dir).expanduser().glob(f'*_side{a.side}.npz')):
        ps = PathSet.load(world, f)
        room = lab[ps.states]
        stays = {}
        for k in (0, 1):   # complete visits per room
            L = []
            for path in room:
                edges = np.flatnonzero(np.diff(path) != 0) + 1
                b = np.concatenate([[0], edges, [len(path)]])
                L += [hi - lo for lo, hi in zip(b[:-1], b[1:]) if path[lo] == k and lo > 0 and hi < len(path)]
            stays[k] = np.asarray(L)
        cells = ps.states.ravel()
        cov = np.bincount(cells, minlength=world['N'])
        rows.append(dict(pathset=f.stem, policy=ps.meta['policy'], n=len(ps), T=ps.meta['T'], sha256=ps.meta['sha256'],
                         **occupancy(ps, world, len(ps)),
                         stay_mean_A=float(stays[0].mean()) if len(stays[0]) else np.nan,
                         stay_mean_B=float(stays[1].mean()) if len(stays[1]) else np.nan,
                         stay_sd_A=float(stays[0].std()) if len(stays[0]) else np.nan,
                         states_visited=int((cov > 0).sum()), states_total=int(world['N'])))
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items() if k != 'sha256'}, flush=True)
    s2.write(a.out, rows)


if __name__ == '__main__':
    main()
