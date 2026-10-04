#!/usr/bin/env python3
"""B1: the topological signature of the fold on the annulus with C2 landmarks (arena a2).

Prediction declared before data (NETWORK_ANALYSES_PLAN.md): b1 = 1 for every encoding (the quotient
of an annulus by a free half-turn is again an annulus), and the neural loop winds once per physical
revolution under full and parity, twice under axis and const.

Winding estimator:
  1. position-conditioned means h(x), one per passable cell (run_tda.position_means);
  2. mean state m_k in each of 36 angle bins around the arena centre (9.5, 9.5);
  3. similarity profile S(d) = mean_k cos(m_k, m_{k+d}) over angular separation d;
  4. the dominant Fourier harmonic of S(d) among m = 1..4, its share of the power in m >= 1, and
     P2/P1. An unfolded loop gives m = 1; a code that writes x and its half-turn image as one
     state gives m = 2. A code with no loop structure gives a low power share.
Loop topology: tda.betti1 (16-shuffle null) on the Spectral-6 embedding of topology_robustness.py,
declared before any a2 network data existed. Reason: on ideal place codes with known b1
(analysis/b1_readout_groundtruth.py, Report/data/b1_readout_groundtruth.csv) Spectral-6 is right in
44/45 codes; the run_tda.py setting (PCA-6, cosine) is right in 15/45. Isomap-6 and PCA-6 are
reported alongside for comparison, not for inference.

Peak memory: n_states x 500 x 4 bytes (20,000 states: 40 MB); one network at a time.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.run_spectrum import collect, identify, model_from_checkpoint  # noqa: E402
from project5_symmetry.analysis.run_tda import position_means  # noqa: E402
from project5_symmetry.analysis.srsa_reference import place_code  # noqa: E402
from project5_symmetry.analysis.tda import betti1  # noqa: E402
from project5_symmetry.analysis.topology_robustness import embeddings  # noqa: E402
from project5_symmetry.environments.topology_arenas_c2 import make_annulus_c2_env  # noqa: E402

N_BINS = 36
CENTRE = 9.5     # interior 1..18; the annulus hole is rows and cols 7..12


def winding(means, cells):
    ang = np.arctan2(cells[:, 1] - CENTRE, cells[:, 0] - CENTRE) % (2 * np.pi)
    bins = np.floor(ang / (2 * np.pi) * N_BINS).astype(int) % N_BINS
    mk = np.stack([means[bins == k].mean(0) for k in range(N_BINS)])
    mk = mk / (np.linalg.norm(mk, axis=1, keepdims=True) + 1e-12)
    C = mk @ mk.T
    S = np.array([np.mean(C[np.arange(N_BINS), (np.arange(N_BINS) + d) % N_BINS]) for d in range(N_BINS)])
    P = np.abs(np.fft.rfft(S - S.mean())) ** 2
    m = int(np.argmax(P[1:5]) + 1)
    return {"winding_harmonic": m, "power_share": round(float(P[m] / P[1:].sum()), 3),
            "P2_over_P1": round(float(P[2] / (P[1] + 1e-12)), 3),
            "sim_half_turn": round(float(S[N_BINS // 2]), 3), "sim_quarter_turn": round(float(S[N_BINS // 4]), 3)}


def quotient_means(means, cells):
    """Average each cell with its half-turn partner: one point per C2 orbit (the X/C2 cloud)."""
    key = {tuple(c): i for i, c in enumerate(cells.astype(int))}
    seen, out = set(), []
    for i, c in enumerate(cells.astype(int)):
        j = key.get((19 - c[0], 19 - c[1]))
        if j is None or i in seen:
            continue
        seen |= {i, j}
        out.append((means[i] + means[j]) / 2)
    return np.array(out)


def analyse(means, cells, n_shuffles=16):
    row = winding(means, cells)
    # Diagnostic added 2026-10-02 AFTER the a2 results (post hoc): b1 on the orbit-averaged cloud.
    Yq, mq = embeddings(quotient_means(means, cells), 0)["spectral6"]
    bq, cq = betti1(Yq, metric=mq, n_shuffles=n_shuffles, seed=0)
    row["b1q_spectral6"], row["confq_spectral6"] = int(bq), round(float(cq), 3)
    for name, (Y, metric) in embeddings(means, 0).items():
        if name == "pca20":
            continue
        b, conf = betti1(Y, metric=metric, n_shuffles=n_shuffles, seed=0)
        row[f"b1_{name}"], row[f"conf_{name}"] = int(b), round(float(conf), 3)
    return row | {"n_cells": len(cells)}


def selftest():
    """Ground truth on the a2 cells: an ideal place code, unfolded (m = 1, b1 = 1) and folded onto
    X/C2 (m = 2, b1 = 1). Negatives: the unfolded code with its cell labels shuffled (the cloud is
    unchanged, so only the winding estimator can and must lose its harmonic), and an ideal code on
    the open 18x18 square (b1 = 0)."""
    cells = np.array(make_annulus_c2_env().unwrapped.passable_positions, float)
    square = np.array([(c, r) for r in range(1, 19) for c in range(1, 19)], float)
    centres = np.random.default_rng(0).uniform(1, 18, size=(500, 2))
    ideal = place_code(cells, centres, 2.4, None)
    cases = [("ideal", cells, ideal, lambda r: r["winding_harmonic"] == 1 and r["b1_spectral6"] == 1),
             ("ideal_folded", cells, place_code(cells, centres, 2.4, "C2"),
              lambda r: r["winding_harmonic"] == 2 and r["b1_spectral6"] == 1),
             ("labels_shuffled", cells, ideal[np.random.default_rng(1).permutation(len(cells))],
              lambda r: r["power_share"] < 0.5),
             ("open_square", square, place_code(square, centres, 2.4, None), lambda r: r["b1_spectral6"] == 0)]
    # Post hoc (2026-10-02, after the a2 results): a LIFTED code that keeps a partner-shared component.
    # It is injective (b1 = 1, no fold), yet partners are more alike than quarter-turn cells.
    for a in (0.3, 0.5, 0.7):
        mixed = a * place_code(cells, centres, 2.4, "C2") + (1 - a) * ideal
        print("DIAGNOSTIC mixed", a, analyse(mixed, cells), flush=True)
    # Post hoc: does per-cell noise on an exact fold (near-duplicate partners) create spurious loops?
    for sd in (0.01, 0.03, 0.05):
        for k in range(3):
            noisy = place_code(cells, centres, 2.4, "C2") + np.random.default_rng(10 + k).normal(0, sd, (len(cells), 500))
            r = analyse(noisy, cells)
            print("DIAGNOSTIC folded+noise", sd, k, {x: r[x] for x in ("sim_half_turn", "b1_spectral6", "b1q_spectral6")}, flush=True)
    good = True
    for name, cl, code, want in cases:
        r = analyse(code, cl)
        hit = bool(want(r))
        print("PASS" if hit else "FAIL", name, r, flush=True)
        good &= hit
    print("SELFTEST", "PASS" if good else "FAIL", flush=True)
    return good


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--runs", help="root with */ckpt_final.pt for the a2 arena")
    ap.add_argument("--data-dir", help="a2 trajectory dir")
    ap.add_argument("--n-states", type=int, default=20_000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    from project5_symmetry.training.dataset import TrajectoryDataset
    ds = TrajectoryDataset(a.data_dir)
    for ck in sorted(Path(a.runs).rglob("ckpt_final.pt")):
        payload = torch.load(ck, map_location="cpu")
        cond, hd, seed = identify(ck, payload.get("meta", {}))
        if cond != "a2":
            continue
        model = model_from_checkpoint(payload, torch.device("cpu"))
        H, pos = collect(model, ds, hd, a.n_states, torch.device("cpu"), seed=0)
        means, cells = position_means(H, pos)
        row = {"path": str(ck), "hd_mode": hd, "seed": seed} | analyse(means, cells.astype(float))
        print(row, flush=True)
        new = not Path(a.out).exists()
        with open(a.out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        del H, pos, model, payload


if __name__ == "__main__":
    main()
