#!/usr/bin/env python3
"""Which Betti-1 readout recovers the right answer on codes whose topology we chose?

Ideal place codes (srsa_reference.place_code: 500 Gaussian fields, centres uniform on [1, 18]^2) on the
passable cells of five arenas with known b1: open 18x18 square (0), annulus (1), annulus folded onto
X/C2 (1: the quotient of an annulus by a free half-turn is an annulus), theta (2), figure-8 (2).
Field width sigma in {1.5, 2.4, 3.5} x centre seeds {0, 1, 2} -> n = 9 codes per arena.
Each code is scored with the four embeddings of topology_robustness.embeddings (PCA-6, PCA-20,
Isomap-6, Spectral-6) and tda.betti1 with a 16-shuffle null, as in topology_robustness.py.

Output: one row per (arena, sigma, seed, embedding) -> Report/data/b1_readout_groundtruth.csv.
Peak memory: 324 cells x 500 units x 8 bytes per code, one code per worker; under 1 GB at 45 workers.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.srsa_reference import place_code  # noqa: E402
from project5_symmetry.analysis.tda import betti1  # noqa: E402
from project5_symmetry.analysis.topology_robustness import embeddings  # noqa: E402
from project5_symmetry.environments.topology_arenas import is_passable  # noqa: E402

CASES = {"open": ("open", None, 0), "annulus": ("annulus", None, 1), "annulus_folded": ("annulus", "C2", 1),
         "theta": ("theta", None, 2), "figure8": ("figure8", None, 2)}


def cells(layout):
    return np.array([(c, r) for r in range(1, 19) for c in range(1, 19) if is_passable(layout, r, c)], float)


def one(case, sigma, seed):
    layout, fold, want = CASES[case]
    X = place_code(cells(layout), np.random.default_rng(seed).uniform(1, 18, size=(500, 2)), sigma, fold)
    rows = []
    for name, (Y, metric) in embeddings(X, seed).items():
        b, conf = betti1(Y, metric=metric, n_shuffles=16, seed=0)
        rows.append({"arena": case, "b1_true": want, "sigma": sigma, "seed": seed, "embedding": name,
                     "b1_hat": int(b), "b1_conf": round(float(conf), 3), "correct": int(b == want)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=45)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = [(c, s, k) for c in CASES for s in (1.5, 2.4, 3.5) for k in (0, 1, 2)]
    rows = [r for rs in Parallel(n_jobs=a.jobs)(delayed(one)(*j) for j in jobs) for r in rs]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for emb in ("pca6", "pca20", "isomap6", "spectral6"):
        cells_ = [(c, sum(r["correct"] for r in rows if r["embedding"] == emb and r["arena"] == c),
                   sum(1 for r in rows if r["embedding"] == emb and r["arena"] == c)) for c in CASES]
        tot = sum(x[1] for x in cells_), sum(x[2] for x in cells_)
        print(f"{emb:10s} " + "  ".join(f"{c} {k}/{n}" for c, k, n in cells_) + f"  | total {tot[0]}/{tot[1]}", flush=True)


if __name__ == "__main__":
    main()
