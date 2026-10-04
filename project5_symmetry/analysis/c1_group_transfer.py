#!/usr/bin/env python3
"""Group-graded generalization: a goal learned in one copy of a symmetric arena -- which other copies
does a frozen code carry it to? (C1 redone with a within-copy control, in C2 and C4 arenas.)

Copies are the phase classes of run_phase_decoding.orbit_and_phase: phase k holds the positions whose
k-th group image is the orbit's canonical cell. In C4, phase 2 is the 180-degree image of phase 0;
phases 1 and 3 are the 90-degree images. In C2, phase 1 is the 180-degree image.

Readout: ridge on standardized states (the stable readout of C1). Target: a goal-value field on the
canonical (within-copy) coordinate, sigma 3. Every split is disjoint in PATHS and in ORBITS (the decoder
leak found on 2026-10-02): train on (path half i, orbit half j), test on (other path half, other orbit
half); mean over the 4 assignments and 3 random splits.
  transfer_k  train on copy 0 only; R^2 on copy k. k = 0 is the within-copy control.
  leak_k      a goal in copy 0 only (0 in the other copies), trained on all copies: mean prediction in
              copy k's goal region over mean prediction in copy 0's goal region. 0 = the code keeps the
              goal in its copy; 1 = the goal spreads to copy k.
Prediction (declared before data): the set of copies a code transfers to and leaks into is the orbit
of its heading input's invariance group. C4 arena: const -> all of 1, 2, 3; axis -> copy 2 only;
full and parity -> none. C2 arena: axis, const, learned -> copy 1; full, parity -> none.

Peak memory: 20,000 x 500 x 8 bytes (80 MB) per code.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.phase_decoding_block import collect_with_ids  # noqa: E402
from project5_symmetry.analysis.run_phase_decoding import canonical, orbit_and_phase  # noqa: E402
from project5_symmetry.analysis.run_spectrum import identify, model_from_checkpoint  # noqa: E402
from project5_symmetry.analysis.srsa_reference import place_code, trajectories  # noqa: E402

SIGMA = 3.0


def r2(y, p):
    ss = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - p) ** 2).sum() / ss) if ss > 0 else float("nan")


def analyse(H, pos, tid, group, n_splits=3):
    orbit, phase = orbit_and_phase(pos, group)
    canon = canonical(pos, group).astype(float)
    goal_xy = np.median(canon, 0)
    goal = np.exp(-((canon - goal_xy) ** 2).sum(1) / (2 * SIGMA ** 2))
    in_goal = goal > 0.5
    K = int(phase.max()) + 1
    tr_k = {k: [] for k in range(K)}
    lk = {k: [] for k in range(K)}
    for s in range(n_splits):
        rng = np.random.default_rng(s)
        paths, orbs = np.unique(tid), np.unique(orbit)
        rng.shuffle(paths); rng.shuffle(orbs)
        ph, oh = np.array_split(paths, 2), np.array_split(orbs, 2)
        for i in (0, 1):
            for j in (0, 1):
                trm = np.isin(tid, ph[i]) & np.isin(orbit, oh[j])
                tem = np.isin(tid, ph[1 - i]) & np.isin(orbit, oh[1 - j])
                a = trm & (phase == 0)
                sc = StandardScaler().fit(H[a])
                # RidgeCV (2026-10-03): with Ridge(alpha=1) the within-copy control failed in the C4 arena
                # (R^2 -11 to -84 for axis/full/parity; ~1,250 training states x 500 units). leak_k unchanged.
                m = RidgeCV(alphas=np.logspace(-1, 5, 13)).fit(sc.transform(H[a]), goal[a])
                for k in range(K):
                    b = tem & (phase == k)
                    if b.sum() > 20:
                        tr_k[k].append(r2(goal[b], m.predict(sc.transform(H[b]))))
                y_spec = goal * (phase == 0)
                sc2 = StandardScaler().fit(H[trm])
                m2 = Ridge(alpha=1.0).fit(sc2.transform(H[trm]), y_spec[trm])
                p = m2.predict(sc2.transform(H[tem]))
                ref = p[(phase[tem] == 0) & in_goal[tem]].mean()
                for k in range(K):
                    sel = (phase[tem] == k) & in_goal[tem]
                    if sel.sum() > 5 and ref > 0:
                        lk[k].append(float(p[sel].mean() / ref))
    row = {}
    for k in range(K):
        row[f"transfer_{k}"] = round(float(np.mean(tr_k[k])), 4) if tr_k[k] else float("nan")
        row[f"leak_{k}"] = round(float(np.mean(lk[k])), 4) if lk[k] else float("nan")
    return row


def ideal_set(cond, seed=0, n_traj=100):
    trajs, _ = trajectories(cond, n_traj, seed=4000 + seed)
    pos = np.concatenate([t["pos"] for t in trajs], 0).astype(np.int64)
    tid = np.concatenate([np.full(len(t["pos"]), i) for i, t in enumerate(trajs)])
    centres = np.random.default_rng(seed).uniform(1, 18, size=(500, 2))
    noise = np.random.default_rng(seed + 1)
    code = lambda fold: place_code(pos, centres, 2.4, fold) + noise.normal(0, 0.05, (len(pos), 500))
    return pos, tid, {"ideal": code(None), "ideal_foldC2": code("C2"), "ideal_foldC4": code("C4")}


def selftest():
    ok = True
    pos, tid, codes = ideal_set("s4")
    want = {"ideal": (), "ideal_foldC2": (2,), "ideal_foldC4": (1, 2, 3)}
    for name, H in codes.items():
        r = analyse(H, pos, tid, "c4")
        print(name, r, flush=True)
        good = r["transfer_0"] > 0.7
        for k in (1, 2, 3):
            hit = k in want[name]
            good &= (r[f"transfer_{k}"] > 0.7) if hit else (r[f"transfer_{k}"] < 0.3)
            good &= (r[f"leak_{k}"] > 0.6) if hit else (r[f"leak_{k}"] < 0.3)
        print("PASS" if good else "FAIL", name, flush=True)
        ok &= good
    print("SELFTEST", "PASS" if ok else "FAIL", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--checkpoint")
    ap.add_argument("--data-root")
    ap.add_argument("--group", choices=["c2", "c4"])
    ap.add_argument("--n-states", type=int, default=20_000)
    ap.add_argument("--out")
    a = ap.parse_args()
    torch.set_num_threads(4)
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    from project5_symmetry.training.dataset import TrajectoryDataset
    payload = torch.load(a.checkpoint, map_location="cpu")
    cond, hd, seed = identify(Path(a.checkpoint), payload.get("meta", {}))
    H, pos, tid = collect_with_ids(model_from_checkpoint(payload, torch.device("cpu")),
                                   TrajectoryDataset(str(Path(a.data_root) / cond)), hd, a.n_states)
    row = {"checkpoint": a.checkpoint, "condition": cond, "hd_mode": hd, "seed": seed, "group": a.group} | analyse(
        np.asarray(H, float), pos, tid, a.group)
    print(row, flush=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader(); w.writerow(row)


if __name__ == "__main__":
    main()
