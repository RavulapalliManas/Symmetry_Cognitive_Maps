#!/usr/bin/env python3
"""Why does the orbit-held-out phase decoder read above chance on codes with no phase information?

Hypothesis: the decoder (run_phase_decoding.decode) holds out whole orbits but not whole paths. A path
stays in one phase (one half of the C2 arena) for long stretches, and its states carry a path-specific
fingerprint, so the decoder can learn "this path's fingerprint -> its usual phase" and carry it to the
held-out orbits that the same path visits.

Measured here, on the s2 dataset's own paths (100 paths, 20,000 states, the sampling of
phase_decoding_block.collect_with_ids):
  1. phase persistence: P(phase at t + lag == phase at t) along a path, against 0.5 for independence;
  2. the paper's decoder and the block scheme on two codes with NO position information:
       path_id     one-hot path identity (100 dims)
       path_drift  a 500-dim random walk per path (a slowly drifting fingerprint, no position)
     A position-free code can only score above 0.5 through path identity.

Peak memory: 20,000 x 500 x 8 bytes (80 MB).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.phase_decoding_block import block_decode  # noqa: E402
from project5_symmetry.analysis.run_phase_decoding import decode, orbit_and_phase  # noqa: E402
from project5_symmetry.training.dataset import TrajectoryDataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="s2 trajectory dir")
    ap.add_argument("--n-states", type=int, default=20_000)
    a = ap.parse_args()
    ds = TrajectoryDataset(a.data_dir)
    ps, ids, total = [], [], 0
    for idx in torch.randperm(len(ds), generator=torch.Generator().manual_seed(0)):
        pos = ds[int(idx)][2].numpy().astype(np.int64)
        take = min(len(pos), a.n_states - total)
        ps.append(pos[:take]); ids.append(np.full(take, int(idx))); total += take
        if total >= a.n_states:
            break
    pos, tid = np.concatenate(ps), np.concatenate(ids)
    phase = orbit_and_phase(pos, "c2")[1]
    print(f"{len(pos)} states, {len(np.unique(tid))} paths")

    for lag in (1, 10, 25, 50, 100, 150):
        same = [np.mean(phase[tid == t][lag:] == phase[tid == t][:-lag]) for t in np.unique(tid)]
        print(f"phase persistence, lag {lag:>3}: P(same phase) = {np.mean(same):.3f}")
    maj = np.mean([max(np.mean(phase[tid == t]), 1 - np.mean(phase[tid == t])) for t in np.unique(tid)])
    print(f"mean share of a path's states in its majority phase: {maj:.3f}")

    rng = np.random.default_rng(0)
    uniq = np.unique(tid)
    onehot = (tid[:, None] == uniq[None, :]).astype(float)
    drift = np.zeros((len(pos), 500))
    for t in uniq:
        m = tid == t
        drift[m] = np.cumsum(rng.normal(size=(m.sum(), 500)), 0) / np.sqrt(np.arange(1, m.sum() + 1))[:, None]
    for name, H in (("path_id", onehot), ("path_drift", drift)):
        print(f"{name:10s}: paper's orbit decoder {decode(H, pos, 'c2')[0]:.3f}   block scheme {block_decode(H, pos, tid, 'c2')[0]:.3f}")


if __name__ == "__main__":
    main()
