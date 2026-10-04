#!/usr/bin/env python3
"""Recompute orbit-phase decoding for every checkpoint with a leakage-free cross-validation.

Why: E1 (analysis/e1_mirror_test.py) showed that the paper's orbit-held-out decoder reads 0.55-0.58
on UNTRAINED networks whose mirrored hidden states are bit-identical (no phase information), and
0.49-0.50 once whole trajectories are also held out. The orbit-held-out scheme leaks phase through
trajectory identity: a trajectory stays in one half of the arena for stretches, and its history
fingerprint carries the label to held-out orbits on the same trajectory.

Two schemes per network, same states, same balancing:
  orbit   the paper's decoder (run_phase_decoding.decode): folds hold out whole orbits
  block   trajectories and orbits both split in halves; train on (traj half i, orbit half j),
          test on the other halves; mean over the four assignments
For C4 arenas the four-way (c4) decoding is reported under both schemes as well.

Peak memory: n_states x 500 x 4 bytes (20,000 states: 40 MB) per network; one network at a time.
Usage: phase_decoding_block.py --runs <root with */ckpt_final.pt> --data-root <traj root> --out <csv>
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.run_phase_decoding import _balance, decode, orbit_and_phase  # noqa: E402
from project5_symmetry.analysis.run_spectrum import identify, model_from_checkpoint  # noqa: E402
from project5_symmetry.environments.hd_encodings import apply_hd  # noqa: E402
from project5_symmetry.training.dataset import TrajectoryDataset  # noqa: E402


@torch.no_grad()
def collect_with_ids(model, dataset, hd_mode, n_states, seed=0):
    hs, ps, ids, total = [], [], [], 0
    g = torch.Generator().manual_seed(seed)
    for idx in torch.randperm(len(dataset), generator=g):
        obs, act, pos, _ = dataset[int(idx)]
        _, h, _ = model(obs.unsqueeze(0), apply_hd(act, hd_mode).unsqueeze(0))
        h = h.squeeze(0).cpu().numpy()
        if h.ndim == 3:
            h = h[0]
        take = min(h.shape[0], n_states - total)
        hs.append(h[:take]); ps.append(pos.numpy()[:h.shape[0]][:take]); ids.append(np.full(take, int(idx)))
        total += take
        if total >= n_states:
            break
    return np.concatenate(hs), np.concatenate(ps).astype(np.int64), np.concatenate(ids)


def block_decode(H, pos, tid, group, seed=0):
    rng = np.random.default_rng(seed)
    orbit, phase = orbit_and_phase(pos, group)
    keep = _balance(phase, rng)
    H, y, g, t = H[keep], phase[keep], orbit[keep], tid[keep]
    trajs, orbs = np.unique(t), np.unique(g)
    rng.shuffle(trajs); rng.shuffle(orbs)
    th, oh = np.array_split(trajs, 2), np.array_split(orbs, 2)
    accs = []
    for i in (0, 1):
        for j in (0, 1):
            tr = np.isin(t, th[i]) & np.isin(g, oh[j])
            te = np.isin(t, th[1 - i]) & np.isin(g, oh[1 - j])
            if tr.sum() < 50 or te.sum() < 50 or len(np.unique(y[tr])) < 2:
                continue
            sc = StandardScaler().fit(H[tr])
            clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(H[tr]), y[tr])
            accs.append(clf.score(sc.transform(H[te]), y[te]))
    return float(np.mean(accs)) if accs else float("nan"), len(accs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--data-root", required=True, help="dir holding s1/, s2/, s4/ trajectories")
    ap.add_argument("--n-states", type=int, default=20_000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ckpts = sorted(Path(a.runs).rglob("ckpt_final.pt"))
    if not ckpts:
        raise SystemExit(f"no ckpt_final.pt under {a.runs}")
    done = set()
    if Path(a.out).exists():
        with open(a.out) as f:
            done = {r["path"] for r in csv.DictReader(f)}
    stores = {}
    for i, ck in enumerate(ckpts):
        if str(ck) in done:
            continue
        payload = torch.load(ck, map_location="cpu")
        cond, hd, seed = identify(ck, payload.get("meta", {}))
        if cond not in stores:
            stores[cond] = TrajectoryDataset(str(Path(a.data_root) / cond))
        model = model_from_checkpoint(payload, torch.device("cpu"))
        H, pos, tid = collect_with_ids(model, stores[cond], hd, a.n_states)
        row = {"path": str(ck), "condition": cond, "hd_mode": hd, "seed": seed}
        row["phase_orbit"], _, _ = decode(H, pos, "c2")
        row["phase_block"], row["block_folds"] = block_decode(H, pos, tid, "c2")
        if cond == "s4":
            row["c4_orbit"], _, _ = decode(H, pos, "c4")
            row["c4_block"], _ = block_decode(H, pos, tid, "c4")
        print(f"[{i + 1}/{len(ckpts)}] {cond}/{hd}/{seed}: orbit {row['phase_orbit']:.3f} block {row['phase_block']:.3f}"
              + (f"  c4 orbit {row['c4_orbit']:.3f} block {row['c4_block']:.3f}" if cond == "s4" else ""), flush=True)
        fields = ["path", "condition", "hd_mode", "seed", "phase_orbit", "phase_block", "block_folds", "c4_orbit", "c4_block"]
        new = not Path(a.out).exists()
        with open(a.out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)
        del H, pos, tid, model, payload


if __name__ == "__main__":
    main()
