#!/usr/bin/env python3
"""C1: what does a folded map buy and cost downstream? Readouts on frozen codes, C2 arena.

"Copy A" and "copy B" are the two halves of the C2 orbit partition (orbit phase 0 and 1).
Tasks (targets are functions of position only):
  T1 transfer_pos   regress the within-domain coordinate; train on copy A, test on copy B.
  T2 transfer_goal  a goal-value field defined on the domain coordinate (the same at partners);
                    train on copy A, test on copy B.
  T3 discriminate   a goal-value field in copy A only (0 in copy B); train and test on both copies,
                    folds hold out whole orbits. A code that writes partners as one state cannot fit it.
Each task is scored with ridge, kNN and a small MLP, over learning curves (fraction of training
orbits used: 0.05, 0.1, 0.25, 0.5, 1.0).

Codes: a trained checkpoint, an untrained pRNN_th, the raw inputs, and two ground-truth controls
built with the A1 generator: an ideal place code (must NOT transfer: copy-B fields belong to units
never active in training) and the same code folded onto X/C2 (must transfer perfectly).

Peak memory: n_states x units x 8 bytes (20,000 x 500: 80 MB) plus sklearn copies; under 1 GB.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.run_phase_decoding import canonical, orbit_and_phase  # noqa: E402
from project5_symmetry.analysis.run_spectrum import collect, model_from_checkpoint  # noqa: E402
from project5_symmetry.analysis.srsa_reference import place_code, trajectories  # noqa: E402
from project5_symmetry.environments.hd_encodings import apply_hd  # noqa: E402
from utils.Architectures import pRNN_th  # noqa: E402
from utils.thetaRNN import LayerNormRNNCellEager  # noqa: E402

FRACS = (0.05, 0.1, 0.25, 0.5, 1.0)
GOAL = np.array([5.0, 6.0])      # in canonical (domain) coordinates
SIGMA_GOAL = 3.0


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss = ((y - y.mean(0)) ** 2).sum()
    return float(1 - ((y - p) ** 2).sum() / ss) if ss > 0 else float("nan")


def readouts(seed):
    return {"ridge": lambda: Ridge(alpha=1.0),
            "knn": lambda: KNeighborsRegressor(n_neighbors=10),
            "mlp": lambda: MLPRegressor(hidden_layer_sizes=(128,), max_iter=300, random_state=seed)}


def targets(pos):
    canon = canonical(pos, "c2").astype(float)
    _, phase = orbit_and_phase(pos, "c2")
    goal = np.exp(-((canon - GOAL) ** 2).sum(1) / (2 * SIGMA_GOAL ** 2))
    return canon, goal, goal * (phase == 0), phase


def fit_score(make, Xtr, ytr, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    m = make().fit(sc.transform(Xtr), ytr)
    return r2(yte, m.predict(sc.transform(Xte)))


def probe(H, pos, label, seed=0):
    rng = np.random.default_rng(seed)
    orbit, phase = orbit_and_phase(pos, "c2")
    canon, goal, goal_a, _ = targets(pos)
    orbs = np.unique(orbit)
    rows = []
    for frac in FRACS:
        n = max(4, int(round(frac * len(orbs) / 2)))
        test_orbs = rng.permutation(orbs)[: len(orbs) // 2]
        train_pool = np.setdiff1d(orbs, test_orbs)
        tr_orbs = rng.choice(train_pool, size=min(n, len(train_pool)), replace=False)
        trA = np.isin(orbit, tr_orbs) & (phase == 0)
        teB = np.isin(orbit, test_orbs) & (phase == 1)
        tr_both = np.isin(orbit, tr_orbs)
        te_both = np.isin(orbit, test_orbs)
        for name, make in readouts(seed).items():
            rows.append({"code": label, "readout": name, "frac": frac,
                         "T1_transfer_pos": fit_score(make, H[trA], canon[trA], H[teB], canon[teB]),
                         "T2_transfer_goal": fit_score(make, H[trA], goal[trA], H[teB], goal[teB]),
                         "T3_discriminate": fit_score(make, H[tr_both], goal_a[tr_both], H[te_both], goal_a[te_both])})
    return rows


def network_hidden(ckpt, hd_mode, data_dir, n_states, seed):
    if ckpt:
        model = model_from_checkpoint(torch.load(ckpt, map_location="cpu"), torch.device("cpu"))
        ds = None
        from project5_symmetry.training.dataset import TrajectoryDataset
        ds = TrajectoryDataset(data_dir)
    else:
        torch.manual_seed(seed)
        model = pRNN_th(obs_size=147, act_size=5, k=5, hidden_size=500, cell=LayerNormRNNCellEager, dropp=0.0,
                        trunc=200, neuralTimescale=2, predOffset=0, hidden_init_sigma=0.1).eval()
        trajs, _ = trajectories("s2", 110, seed=2000 + seed)
        ds = [(torch.from_numpy(t["obs"]), torch.from_numpy(t["act_enc"]),
               torch.from_numpy(t["pos"].astype(np.float32)), torch.from_numpy(t["heading"])) for t in trajs]
    with torch.no_grad():
        return collect(model, ds, hd_mode, n_states, torch.device("cpu"), seed=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True, choices=["network", "untrained", "views", "ideal", "ideal_folded"])
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--hd-mode", default="full")
    ap.add_argument("--data-dir", default=None, help="trajectory dir for --code network")
    ap.add_argument("--n-states", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(4)
    if a.code in ("network", "untrained"):
        H, pos = network_hidden(a.checkpoint if a.code == "network" else None, a.hd_mode, a.data_dir,
                                a.n_states, a.seed)
        label = f"{a.code}:{a.hd_mode}:{Path(a.checkpoint).parent if a.checkpoint else a.seed}"
    else:
        trajs, _ = trajectories("s2", 110, seed=3000 + a.seed)
        pos = np.concatenate([t["pos"] for t in trajs], 0)[: a.n_states]
        if a.code == "views":
            obs = np.concatenate([t["obs"] for t in trajs], 0)[: a.n_states]
            act = np.concatenate([np.vstack([t["act_enc"], t["act_enc"][-1:]]) for t in trajs], 0)[: a.n_states]
            act = apply_hd(torch.from_numpy(act).float(), a.hd_mode).numpy()
            H = np.concatenate([obs, act], 1)
        else:
            centres = np.random.default_rng(a.seed).uniform(1, 18, size=(500, 2))
            H = place_code(pos, centres, 2.4, "C2" if a.code == "ideal_folded" else None)
        label = f"{a.code}:{a.hd_mode if a.code == 'views' else '-'}:{a.seed}"
    rows = probe(H, pos.astype(np.int64), label, a.seed)
    for r in rows:
        if r["frac"] == 1.0:
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    new = not Path(a.out).exists()
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
