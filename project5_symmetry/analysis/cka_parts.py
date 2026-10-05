#!/usr/bin/env python3
"""Cross-seed universality of the folded and the twin-separating parts of the code (prediction N2,
program/PREDICTIONS_interpretability_20261004.md). Saved networks only (j1_main s2 final); no training.

Per network (s2 = half-turn arena; HD signal full, flip = 'parity', axis; seeds 20-29): the position-mean code M
(cells x 500) from 60,000 states (phase_decoding_block.collect_with_ids, trajectory draw seed 0, the same draw for
every seed, so every network sees the same cells), training_dynamics.cell_means (>= 8 states per cell, >= 1 in each
path half), restricted to cells whose half-turn twin is also present (spectral_learning.orbit_index, 'c2').
  symmetric part      S(x) = (M(x) + M(rho^2 x)) / 2   (the folded part: identical at the two twins)
  antisymmetric part  A(x) = (M(x) - M(rho^2 x)) / 2   (the twin-separating part); M = S + A, S and A orthogonal.
Linear CKA (Kornblith et al. 2019, ICML, Eq. 5 on column-centred matrices) between every pair of the 10 seeds (45
pairs), for S, A and M. Control: CKA between seed a and seed b after a random permutation of seed b's twin pairs
(orbits; members of an orbit stay together, so S stays twin-constant and A twin-odd), mean of 10 draws per pair.
Ceiling: CKA between the even-path and odd-path cell means of the same network (split-half), per part.
Every seed sees the SAME trajectory draw, so cross-seed CKA on all paths shares the sampling noise of the cell means
(axis: A is noise within a network, split-half CKA 0.1, yet cross-seed CKA 0.98). cka_<part>_xhalf removes it: seed a
on even paths vs seed b on odd paths, mean of both assignments. This is the cross-seed number to read.
Peak memory: 60,000 x 500 x 4 bytes (120 MB) of states + model + 10 x (cells x 500 x 8 bytes, ~1 MB each); < 0.5 GB.
One network in memory at a time.

usage: cka_parts.py --hd full --out-dir ~/symm/results/remap_cka
       cka_parts.py --selftest
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import project5_symmetry.analysis.spectral_learning as SL  # noqa: E402
from project5_symmetry.analysis.phase_decoding_block import collect_with_ids  # noqa: E402
from project5_symmetry.analysis.run_spectrum import model_from_checkpoint  # noqa: E402
from project5_symmetry.analysis.training_dynamics import cell_means  # noqa: E402

RUNS = Path.home() / "symm/runs_l40s/j1_main/s2"
DATA = Path.home() / "symm/data/symmetry/s2"
SEEDS = tuple(range(20, 30))
N_PERM = 10


def cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    return float(np.linalg.norm(Y.T @ X) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


def parts(M, O):
    tw = M[O[:, 1]]
    return {"S": (M + tw) / 2, "A": (M - tw) / 2, "M": M}


def orbit_perm(O, rng):
    """Row permutation sending each twin pair to a random other pair, member order kept (element 0 = self)."""
    reps = np.flatnonzero(O[:, 0] < O[:, 1])                       # one row per pair: (row, twin row)
    tgt = reps[rng.permutation(len(reps))]
    perm = np.empty(len(O), int)
    perm[O[reps, 0]] = O[tgt, 0]
    perm[O[reps, 1]] = O[tgt, 1]
    return perm


def run(a):
    torch.set_num_threads(a.threads)
    ds = SL.LazyTrajectories(DATA)
    codes, halves, cells0, O0 = {}, {}, None, None
    for s in SEEDS:
        ck = torch.load(RUNS / a.hd / f"seed_{s}" / "ckpt_final.pt", map_location="cpu", weights_only=False)
        model = model_from_checkpoint(ck, torch.device("cpu"))
        H, pos, tid = collect_with_ids(model, ds, a.hd, a.n_states)
        cells, M, hv = cell_means(H, pos, tid)
        sub, O = SL.orbit_index(cells, "c2")
        if cells0 is None:
            cells0, O0 = cells[sub], O
        assert np.array_equal(cells[sub], cells0) and np.array_equal(O, O0), "cells differ between seeds"
        codes[s] = parts(M[sub], O)
        halves[s] = [parts(x[sub], O) for x in hv]
        print(f"{a.hd} seed {s}: step {ck['step']}, {len(sub)} cells, "
              f"A share {np.sum(codes[s]['A'] ** 2) / np.sum((codes[s]['M'] - codes[s]['M'].mean(0)) ** 2):.3f}",
              flush=True)
        del model, H, pos, tid, ck
    rows = []
    for k, (s1, s2) in enumerate(itertools.combinations(SEEDS, 2)):
        rng = np.random.default_rng(1000 + k)
        perms = [orbit_perm(O0, rng) for _ in range(N_PERM)]
        r = dict(hd=a.hd, seed_a=s1, seed_b=s2, n_cells=len(cells0))
        for p in ("S", "A", "M"):
            X, Y = codes[s1][p], codes[s2][p]
            r[f"cka_{p}"] = cka(X, Y)
            r[f"cka_{p}_perm"] = float(np.mean([cka(X, Y[q]) for q in perms]))
            r[f"cka_{p}_xhalf"] = (cka(halves[s1][0][p], halves[s2][1][p]) + cka(halves[s1][1][p], halves[s2][0][p])) / 2
        rows.append(r)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    SL.write_csv(out / f"cka_pairs_{a.hd}.csv", rows)
    rel = [dict(hd=a.hd, seed=s, n_cells=len(cells0),
                a_share=float(np.sum(codes[s]["A"] ** 2) / np.sum((codes[s]["M"] - codes[s]["M"].mean(0)) ** 2)))
           | {f"cka_{p}_splithalf": cka(halves[s][0][p], halves[s][1][p]) for p in ("S", "A", "M")} for s in SEEDS]
    SL.write_csv(out / f"cka_splithalf_{a.hd}.csv", rel)


def selftest(a):
    """Known answers: CKA(X, X Q) = 1 for orthogonal Q; independent random codes and the orbit-permuted copy of X
    score low; orbit_perm keeps twins together; S + A = M and S, A orthogonal."""
    rng = np.random.default_rng(0)
    D = 500
    cells = np.argwhere(np.ones((18, 18), bool)) + 1                  # every cell: complete orbits
    sub, O = SL.orbit_index(cells, "c2")
    X = rng.normal(size=(len(sub), 30)) @ rng.normal(size=(30, D))
    Q, _ = np.linalg.qr(rng.normal(size=(D, D)))
    P = parts(X, O)
    perm = orbit_perm(O, rng)
    checks = {"CKA(X, XQ) = 1": abs(cka(X, X @ Q) - 1) < 1e-9,
              "CKA(X, indep) < 0.3": cka(X, rng.normal(size=(len(sub), 30)) @ rng.normal(size=(30, D))) < 0.3,
              "CKA(X, X[perm]) < 0.3": cka(X, X[perm]) < 0.3,
              "perm keeps twins": np.array_equal(perm[O[:, 1]], O[perm, 1]),
              "S + A = M": np.allclose(P["S"] + P["A"], X),
              "S orthogonal A": abs(np.sum(P["S"] * P["A"])) < 1e-6 * np.sum(X ** 2),
              "S twin-constant": np.allclose(P["S"], P["S"][O[:, 1]])}
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k, flush=True)
    if not all(checks.values()):
        raise SystemExit("selftest failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hd", choices=["full", "parity", "axis"])
    ap.add_argument("--n-states", type=int, default=60_000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out-dir", default=str(Path.home() / "symm/results/remap_cka"))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    (selftest if a.selftest else run)(a)


if __name__ == "__main__":
    main()
