#!/usr/bin/env python3
"""A2: shuffle-calibrated Skaggs spatial information, per unit.

run_map_quality.py reports the median Skaggs information of the 100 most variable units, with no
null. Place-cell work instead asks, per unit, whether the information beats a circular-shift
shuffle. This script does that for every checkpoint.

Per network: 20,000 states (100 trajectories), tuning on the 18 x 18 grid cells, Skaggs bits per
activation (the formula of evaluation/metrics.spatial_information, vectorized; the selftest checks
the two agree). Null: 1,000 circular shifts of the activity time series against position, each shift
at least one trajectory (200 steps), one shift for all units. A unit passes if its information
exceeds the 95th percentile of its own null. Silent units (zero mean) cannot pass and are counted.

Prediction (NETWORK_ANALYSES_PLAN.md A2): most units pass under every encoding (folded, not broken).

Peak memory: 20,000 x 500 x 4 bytes (40 MB) plus a (1,000 x 500) null; one network at a time.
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
from project5_symmetry.analysis.srsa_reference import place_code, trajectories  # noqa: E402
from project5_symmetry.evaluation.metrics import spatial_information  # noqa: E402

N_SIDE, N_SHUF, MIN_SHIFT = 18, 1000, 200


def cell_index(pos):
    return (pos[:, 1].astype(int) - 1) * N_SIDE + (pos[:, 0].astype(int) - 1)   # pos is (col, row)


def skaggs(H, idx):
    """(units,) Skaggs bits per activation; H (T, U) non-negative, idx (T,) cell index."""
    n = np.bincount(idx, minlength=N_SIDE ** 2).astype(float)
    S = np.zeros((N_SIDE ** 2, H.shape[1]))
    np.add.at(S, idx, H)
    seen = n > 0
    tc = S[seen] / n[seen, None]
    p = n[seen] / n.sum()
    mean = p @ tc
    ratio = np.divide(tc, mean, out=np.zeros_like(tc), where=mean > 0)
    logr = np.log2(ratio, out=np.zeros_like(ratio), where=ratio > 0)
    return (p[:, None] * ratio * logr).sum(0)


def shuffle_test(H, pos, seed=0):
    idx = cell_index(pos)
    si = skaggs(H, idx)
    rng = np.random.default_rng(seed)
    null = np.stack([skaggs(np.roll(H, int(s), axis=0), idx)
                     for s in rng.integers(MIN_SHIFT, len(H) - MIN_SHIFT, size=N_SHUF)])
    active = H.mean(0) > 0
    passed = active & (si > np.percentile(null, 95, axis=0))
    return si, passed, active


def summary(si, passed, active):
    return {"n_units": len(si), "n_active": int(active.sum()), "n_pass": int(passed.sum()),
            "frac_pass": round(float(passed.mean()), 4), "frac_pass_of_active": round(float(passed.sum() / max(active.sum(), 1)), 4),
            "median_si_all": round(float(np.median(si)), 4),
            "median_si_pass": round(float(np.median(si[passed])), 4) if passed.any() else float("nan")}


def selftest():
    trajs, _ = trajectories("s2", 100, seed=7)
    pos = np.concatenate([t["pos"] for t in trajs], 0)[:20_000]
    other = np.concatenate([t["pos"] for t in trajectories("s2", 100, seed=8)[0]], 0)[:len(pos)]
    rng = np.random.default_rng(0)
    centres = rng.uniform(1, 18, size=(500, 2))
    noisy = lambda X: np.maximum(X + rng.normal(0, 0.05, X.shape), 0)
    ideal, folded = noisy(place_code(pos, centres, 2.4)), noisy(place_code(pos, centres, 2.4, "C2"))
    ok = True
    # 1. vectorized Skaggs equals evaluation/metrics.spatial_information on the same tuning curves
    idx = cell_index(pos)
    n = np.bincount(idx, minlength=N_SIDE ** 2).astype(float)
    S = np.zeros((N_SIDE ** 2, 500)); np.add.at(S, idx, ideal)
    tc = {u: np.divide(S[:, u], n, out=np.zeros(N_SIDE ** 2), where=n > 0).reshape(N_SIDE, N_SIDE) for u in range(500)}
    ref = spatial_information(tc, (n / n.sum()).reshape(N_SIDE, N_SIDE))
    diff = float(np.abs(ref - skaggs(ideal, idx)).max())
    print(("PASS" if diff < 1e-9 else "FAIL"), f"vectorized == metrics.spatial_information (max diff {diff:.2e})"); ok &= diff < 1e-9
    for name, X, p, lo, hi in (("ideal", ideal, pos, 0.90, 1.0), ("ideal_folded_C2", folded, pos, 0.90, 1.0),
                               ("ideal_vs_unrelated_positions", ideal, other, 0.0, 0.10)):
        s = summary(*shuffle_test(X, p))
        hit = lo <= s["frac_pass"] <= hi
        print("PASS" if hit else "FAIL", name, s, flush=True); ok &= hit
    print("SELFTEST", "PASS" if ok else "FAIL", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--runs")
    ap.add_argument("--data-root", help="dir holding s1/, s2/, s4/ trajectories")
    ap.add_argument("--n-states", type=int, default=20_000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out")
    ap.add_argument("--untrained", help="cond[:hd] -- score untrained pRNN_th (A1 constructor), seeds 0-2")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    from project5_symmetry.training.dataset import TrajectoryDataset
    if a.untrained:
        # Baseline added 2026-10-03: without it, "99.7% of units pass" has no reference point.
        from utils.Architectures import pRNN_th
        from utils.thetaRNN import LayerNormRNNCellEager
        cond, _, hd = a.untrained.partition(":")
        hd = hd or "full"
        ds = TrajectoryDataset(str(Path(a.data_root) / cond))
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            model = pRNN_th(obs_size=147, act_size=5, k=5, hidden_size=500, cell=LayerNormRNNCellEager, dropp=0.0,
                            trunc=200, neuralTimescale=2, predOffset=0, hidden_init_sigma=0.1).eval()
            with torch.no_grad():
                H, pos = collect(model, ds, hd, a.n_states, torch.device("cpu"), seed=0)
            row = {"path": f"untrained:{seed}", "condition": cond, "hd_mode": hd, "seed": seed} | summary(
                *shuffle_test(np.asarray(H, float), pos))
            print(row, flush=True)
            new = not Path(a.out).exists()
            with open(a.out, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                if new:
                    w.writeheader()
                w.writerow(row)
        return
    done = set()
    if Path(a.out).exists():
        done = {r["path"] for r in csv.DictReader(open(a.out))}
    stores = {}
    for ck in sorted(Path(a.runs).rglob("ckpt_final.pt")):
        if str(ck) in done:
            continue
        payload = torch.load(ck, map_location="cpu")
        cond, hd, seed = identify(ck, payload.get("meta", {}))
        if cond not in ("s1", "s2", "s4"):
            continue
        if cond not in stores:
            stores[cond] = TrajectoryDataset(str(Path(a.data_root) / cond))
        H, pos = collect(model_from_checkpoint(payload, torch.device("cpu")), stores[cond], hd, a.n_states,
                         torch.device("cpu"), seed=0)
        row = {"path": str(ck), "condition": cond, "hd_mode": hd, "seed": seed} | summary(*shuffle_test(np.asarray(H, float), pos))
        print(row, flush=True)
        new = not Path(a.out).exists()
        with open(a.out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        del H, pos, payload


if __name__ == "__main__":
    main()
