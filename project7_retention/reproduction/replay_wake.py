#!/usr/bin/env python3
"""X0.1, R3: the replay wake baseline from many stored paths instead of one.

    python -m project7_retention.reproduction.replay_wake --data-root DATA/symmetry --condition s2 \
        --n-paths 50 --replay K=CSV [...] --published K=CSV [...] --out PREFIX

run_replay.py divides offline coverage by `wake_cov`, the coverage of ONE wake path: the first
--rollout-len collected positions, which come from a single stored trajectory (run_spectrum.collect,
randperm with seed 0). That baseline depends on which trajectory is first in the store. Here the wake
baseline is the mean of run_replay.path_stats over --n-paths stored trajectories (the first n_paths of the
same randperm order, so the old single path is path 1 of the set), each cut to --rollout-len steps.
run_replay.py is not changed; this is a separate computation on the same store and the same path_stats.

Outputs: PREFIX_paths.csv (one row per wake path), PREFIX_ratios.csv (per network: off_cov, the
single-path wake_cov stored in its replay CSV, the multi-path baseline, and both ratios), for the
reproduced (--replay) and the published (--published) replay tables. The multi-path baseline comes from
the archived store; the published networks were scored on another copy of the store, so for them only
the numerator is their own.
Memory: one trajectory file at a time (LazyTrajectoryDataset), below 0.5 GB.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from project5_symmetry.analysis.room_decoding_block4 import LazyTrajectoryDataset
from project5_symmetry.analysis.run_replay import path_stats


def wake_baseline(dataset, n_paths: int, length: int, arena: int = 18, seed: int = 0) -> pd.DataFrame:
    """path_stats of the first n_paths trajectories in run_spectrum.collect's order, each cut to length."""
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:n_paths]
    rows = []
    for rank, idx in enumerate(order.tolist()):
        pos = dataset[idx][2].numpy()[:length].astype(float)
        rows.append(dict(rank=rank, store_index=idx, **path_stats(pos, arena)))
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--condition', default='s2')
    ap.add_argument('--n-paths', type=int, default=50)
    ap.add_argument('--rollout-len', type=int, default=200)
    ap.add_argument('--replay', nargs='+', required=True, help='K=CSV, reproduced replay tables')
    ap.add_argument('--published', nargs='+', required=True, help='K=CSV, published replay tables')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    paths = wake_baseline(LazyTrajectoryDataset(str(Path(a.data_root) / a.condition)), a.n_paths, a.rollout_len)
    paths.to_csv(f'{a.out}_paths.csv', index=False)
    wake = paths.coverage.mean()
    print(f'wake coverage over {len(paths)} paths: mean {wake:.4f}, SD {paths.coverage.std():.4f}, '
          f'min {paths.coverage.min():.4f}, max {paths.coverage.max():.4f}; single path (rank 0) '
          f'{paths.coverage.iloc[0]:.4f}', flush=True)
    rows = []
    for lineage, items in (('reproduced', a.replay), ('published', a.published)):
        for item in items:
            k, path = item.split('=', 1)
            d = pd.read_csv(path)
            d = d[d.condition == a.condition]
            for r in d.itertuples():
                rows.append(dict(lineage=lineage, k=int(k), hd_mode=r.hd_mode, seed=r.seed, off_cov=r.off_cov,
                                 wake_cov_single=r.wake_cov, wake_cov_multi=wake, n_wake_paths=len(paths),
                                 ratio_single=r.off_cov / r.wake_cov, ratio_multi=r.off_cov / wake))
    with open(f'{a.out}_ratios.csv', 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
