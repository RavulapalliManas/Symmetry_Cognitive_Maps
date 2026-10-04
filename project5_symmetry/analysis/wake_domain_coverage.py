#!/usr/bin/env python3
"""Waking reference for within-copy replay coverage (Fig 3b).

run_replay.py divides offline coverage by the coverage of the first `rollout_len` waking positions that
run_spectrum.collect draws (seeded permutation, seed 0). Those positions depend only on the dataset and on the
number of states each trajectory contributes (T - k for horizon k), not on the network. This script rebuilds
them, checks the raw coverage against the wake_cov stored in Report/data/replay_k{k}.csv, and computes the same
path's coverage in the fundamental domain (run_phase_decoding.canonical), the reference that dom_cov needs.
Peak memory: one trajectory at a time (< 50 MB).
usage: wake_domain_coverage.py --data-dir ~/symm/data/symmetry/s2 --csv-dir <dir with replay_k*.csv>
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.run_phase_decoding import canonical  # noqa: E402
from project5_symmetry.analysis.run_replay import path_stats  # noqa: E402
from project5_symmetry.training.dataset import TrajectoryDataset  # noqa: E402


def wake_positions(ds, per_traj, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    ps, tot = [], 0
    for idx in torch.randperm(len(ds), generator=g):
        _, _, pos, _ = ds[int(idx)]
        take = min(per_traj, n - tot)
        ps.append(pos.numpy()[:per_traj][:take]); tot += take
        if tot >= n:
            break
    return np.concatenate(ps, 0).astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--csv-dir", required=True)
    ap.add_argument("--rollout-len", type=int, default=200)
    a = ap.parse_args()
    ds = TrajectoryDataset(a.data_dir)
    T = ds[0][1].shape[0]
    for k in (0, 1, 3, 5):
        rows = [r for r in csv.DictReader(open(Path(a.csv_dir) / f"replay_k{k}.csv")) if r["condition"] == "s2"]
        stored = sorted({round(float(r["wake_cov"]), 6) for r in rows})
        for per in (T - k, T - k + 1):
            P = wake_positions(ds, per, a.rollout_len)
            raw = path_stats(P.astype(float), 18)["coverage"]
            dom = path_stats(canonical(P, "c2").astype(float), 18)["coverage"]
            print(f"k={k} states/traj={per}: raw wake cov {raw:.6f} (stored {stored}) | domain wake cov {dom:.6f}")


if __name__ == "__main__":
    main()
