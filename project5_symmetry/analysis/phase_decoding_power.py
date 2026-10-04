#!/usr/bin/env python3
"""Is the block scheme's chance-level C2 phase accuracy under axis a power failure?

phase_decoding_block.py found trained axis networks at 0.501 under the block scheme (trajectories and
orbits both held out) against 0.540 under the paper's orbit scheme. Two objections, each tested:

  1. Training size. The block scheme trains on about 1/4 of the balanced states; the orbit scheme on
     4/5. -> acc_orbit_25pct: the orbit scheme with each training fold subsampled to 25% of all
     states. If it still reads ~0.54, training size does not explain the gap.
  2. Power, first attempt (FAILED as a test, kept for the record): inject a known phase signal into
     the network's own states: standardized states + a * (2 phase - 1) * u, u a random unit vector,
     a = z * sd(states @ u), with z = 0.126 / 0.253 / 0.524 so that a matched filter on u alone
     scores Phi(z) = 0.55 / 0.60 / 0.70. The injected signal is the same at every visit, so a powered
     leakage-free decoder must recover it. Measured: both schemes recover every z at 0.999-1.000.
     The states are low-rank, so a random direction is nearly noise-free: the calibration is wrong.
  3. Power, label noise (--label-noise): on networks where phase IS decodable (C1 arena), flip each
     phase label with probability r, in training and test alike. With clean accuracy A the expected
     accuracy is A(1 - r) + (1 - A)r; r = 0.446 / 0.391 give about 0.55 / 0.60 at A = 0.96. A powered
     leakage-free decoder must read those values.

Peak memory: 20,000 x 500 x 8 bytes (80 MB) plus a few copies; one network per process.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.phase_decoding_block import block_decode, collect_with_ids  # noqa: E402
from project5_symmetry.analysis.run_phase_decoding import _balance, decode, orbit_and_phase  # noqa: E402
from project5_symmetry.analysis.run_spectrum import identify, model_from_checkpoint  # noqa: E402
from project5_symmetry.training.dataset import TrajectoryDataset  # noqa: E402

ZS = (0.126, 0.253, 0.524)          # Phi(z) = 0.55, 0.60, 0.70


def orbit_small(H, pos, frac=0.25, seed=0):
    """The paper's orbit scheme (decode), each training fold subsampled to `frac` of all states."""
    rng = np.random.default_rng(seed)
    orbit, phase = orbit_and_phase(pos, "c2")
    keep = _balance(phase, rng)
    H, y, g = H[keep], phase[keep], orbit[keep]
    accs = []
    for tr, te in GroupKFold(n_splits=5).split(H, y, groups=g):
        tr = rng.choice(tr, size=int(frac * len(y)), replace=False)
        sc = StandardScaler().fit(H[tr])
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(H[tr]), y[tr])
        accs.append(clf.score(sc.transform(H[te]), y[te]))
    return float(np.mean(accs))


def schemes_with_labels(H, pos, tid, y_all, seed=0):
    """decode() and block_decode() with explicit labels, line for line otherwise."""
    rng = np.random.default_rng(seed)
    orbit, phase = orbit_and_phase(pos, "c2")
    keep = _balance(phase, rng)
    Hk, y, g, t = H[keep], y_all[keep], orbit[keep], tid[keep]
    fit = lambda tr, te: LogisticRegression(max_iter=2000, C=1.0).fit(
        (sc := StandardScaler().fit(Hk[tr])).transform(Hk[tr]), y[tr]).score(sc.transform(Hk[te]), y[te])
    acc_o = float(np.mean([fit(tr, te) for tr, te in GroupKFold(n_splits=5).split(Hk, y, groups=g)]))
    trajs, orbs = np.unique(t), np.unique(g)
    rng.shuffle(trajs); rng.shuffle(orbs)
    th, oh = np.array_split(trajs, 2), np.array_split(orbs, 2)
    acc_b = float(np.mean([fit(np.where(np.isin(t, th[i]) & np.isin(g, oh[j]))[0],
                               np.where(np.isin(t, th[1 - i]) & np.isin(g, oh[1 - j]))[0])
                           for i in (0, 1) for j in (0, 1)]))
    return acc_o, acc_b


def label_noise_rows(a, H, pos, tid, cond, hd, seed):
    phase = orbit_and_phase(pos, "c2")[1]
    rows = []
    for r in (0.0, 0.391, 0.446):
        flip = np.random.default_rng(seed + 7).random(len(phase)) < r
        acc_o, acc_b = schemes_with_labels(H, pos, tid, np.where(flip, 1 - phase, phase))
        rows.append({"checkpoint": a.checkpoint, "condition": cond, "hd_mode": hd, "seed": seed, "flip_rate": r,
                     "acc_orbit": round(acc_o, 4), "acc_block": round(acc_b, 4)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--n-states", type=int, default=20_000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label-noise", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(4)
    payload = torch.load(a.checkpoint, map_location="cpu")
    cond, hd, seed = identify(Path(a.checkpoint), payload.get("meta", {}))
    H, pos, tid = collect_with_ids(model_from_checkpoint(payload, torch.device("cpu")),
                                   TrajectoryDataset(str(Path(a.data_root) / cond)), hd, a.n_states)
    H = np.asarray(H, float)
    if a.label_noise:
        rows = label_noise_rows(a, H, pos, tid, cond, hd, seed)
        for r in rows:
            print(r, flush=True)
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        return
    row = {"checkpoint": a.checkpoint, "condition": cond, "hd_mode": hd, "seed": seed,
           "acc_orbit": round(decode(H, pos, "c2")[0], 4), "acc_orbit_25pct": round(orbit_small(H, pos), 4),
           "acc_block": round(block_decode(H, pos, tid, "c2")[0], 4)}
    Hs = StandardScaler().fit_transform(H)
    u = np.random.default_rng(seed + 99).normal(size=Hs.shape[1]); u /= np.linalg.norm(u)
    sd_u = float((Hs @ u).std())
    sign = 2.0 * orbit_and_phase(pos, "c2")[1] - 1.0
    for z in ZS:
        Hz = Hs + (z * sd_u) * sign[:, None] * u[None, :]
        row[f"inj{z}_orbit"] = round(decode(Hz, pos, "c2")[0], 4)
        row[f"inj{z}_block"] = round(block_decode(Hz, pos, tid, "c2")[0], 4)
    print(row, flush=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader(); w.writerow(row)


if __name__ == "__main__":
    main()
