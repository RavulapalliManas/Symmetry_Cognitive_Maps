#!/usr/bin/env python3
"""Is the two-room "entry memory" (room decoded at 0.634 in the first 0-2 steps after entry, translation
rooms, paths held out; room_decoding_block.py) memory, or the mix of local cells at entry?

room_decoding_block scores path_logit accuracy inside dwell bins without balancing local cells. If the
rooms are entered through different local cells, a code with NO memory can still read above 0.5 in the
entry bin (the value readout had this bias: a memoryless code read 0.34 before stratification).

Two tests, same states and same pipeline as room_decoding_block (balance, GroupKFold(5) by path, logistic):
  memoryless   code = one-hot local cell + N(0, 0.05) noise; carries no room information except through
               the cell mix. Its entry-bin accuracy is the cell-mix artefact.
  network      the checkpoint's hidden states, path_logit predictions as in room_decoding_block.
For both, the entry-bin accuracy is reported raw and STRATIFIED: inside the bin, every local cell
contributes equal numbers of room-A and room-B states (min count per cell; cells with one room dropped).
Memory that generalizes across paths must survive stratification; a cell-mix artefact must not.

Ground truth (--selftest, no checkpoint): the memoryless code must read 0.5 +- 0.03 stratified.
Peak memory: 40,000 x 500 x 4 bytes (80 MB) per network; one network per call.
usage: room_dwell_control.py --checkpoint <ckpt> --data-root ~/symm/data/compartment --out <csv>
       room_dwell_control.py --selftest --mode translation --data-root ~/symm/data/compartment --out <csv>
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.room_decoding_block import BINS, collect_with_ids, dwell, fit_score  # noqa: E402
from project5_symmetry.analysis.run_compartments import _balance, label_rooms  # noqa: E402
from project5_symmetry.analysis.run_spectrum import model_from_checkpoint  # noqa: E402
from project5_symmetry.environments.compartment_arenas import SIZE  # noqa: E402
from project5_symmetry.training.dataset import TrajectoryDataset  # noqa: E402


def positions_only(ds, n_states, seed=0):
    """The states collect_with_ids visits (same permutation), without running a model."""
    ps, ids, tot = [], [], 0
    g = torch.Generator().manual_seed(seed)
    for idx in torch.randperm(len(ds), generator=g):
        _, act, pos, _ = ds[int(idx)]
        take = min(act.shape[0], n_states - tot)
        ps.append(pos.numpy()[:take].astype(int)); ids.append(np.full(take, int(idx)))
        tot += take
        if tot >= n_states:
            break
    return np.concatenate(ps, 0), np.concatenate(ids)


def stratified_acc(ok, y, cells, sel, rng):
    """Accuracy in `sel` with equal room-A and room-B states per local cell."""
    take = []
    for c in np.unique(cells[sel]):
        a = np.where(sel & (cells == c) & (y == 0))[0]
        b = np.where(sel & (cells == c) & (y == 1))[0]
        n = min(len(a), len(b))
        if n:
            take += list(rng.choice(a, n, replace=False)) + list(rng.choice(b, n, replace=False))
    take = np.array(take, dtype=int)
    return (float(ok[take].mean()) if len(take) else float("nan")), len(take)


def score(H, P, tid, mode, seed):
    room, loc = label_rooms(P, mode)
    d_all = dwell(room, tid)
    rng = np.random.default_rng(seed)
    m = room >= 0
    Hm, y, L, t, d = H[m], room[m], loc[m], tid[m], d_all[m]
    keep = _balance(y, rng)
    Hm, y, L, t, d = Hm[keep], y[keep], L[keep], t[keep], d[keep]
    cells = L[:, 0] * SIZE + L[:, 1]
    pred = np.empty_like(y)
    for tr, te in GroupKFold(n_splits=5).split(Hm, y, groups=t):
        pred[te] = fit_score(lambda: LogisticRegression(max_iter=2000), Hm, y, tr, te)
    ok = pred == y
    row = {"path_logit": round(float(ok.mean()), 4)}
    for lo, hi in BINS:
        sel = (d >= lo) & (d <= hi)
        tag = f"{lo}_{min(hi, 99)}"
        row[f"dwell_{tag}_raw"] = round(float(ok[sel].mean()), 4)
        acc, n = stratified_acc(ok, y, cells, sel, np.random.default_rng(seed + 1))
        row[f"dwell_{tag}_strat"] = round(acc, 4)
        row[f"n_{tag}_strat"] = n
        # how unequal is the room mix of cells in this bin? (0 = every cell balanced)
        fa = [np.mean(y[sel & (cells == c)] == 0) for c in np.unique(cells[sel])]
        row[f"cellmix_{tag}"] = round(float(np.mean(np.abs(np.array(fa) - 0.5))), 4)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--mode", default=None, help="translation | rotation (selftest only)")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--n-states", type=int, default=40_000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(4)
    rows = []
    if a.selftest:
        mode, seed = a.mode, 0
        P, tid = positions_only(TrajectoryDataset(str(Path(a.data_root) / mode)), a.n_states, seed)
    else:
        ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
        mode, seed = ck["meta"]["mode"], ck["meta"]["seed"]
        H, P, tid = collect_with_ids(model_from_checkpoint(ck, torch.device("cpu")),
                                     TrajectoryDataset(str(Path(a.data_root) / mode)), a.n_states, seed)
        rows.append({"code": "network", "mode": mode, "seed": seed, **score(H, P, tid, mode, seed)})
        del H
    room, loc = label_rooms(P, mode)
    oh = np.zeros((len(P), SIZE * SIZE), dtype=np.float32)
    inside = room >= 0
    oh[np.where(inside)[0], (loc[inside, 0] * SIZE + loc[inside, 1])] = 1.0
    oh += np.random.default_rng(seed).normal(0, 0.05, oh.shape).astype(np.float32)
    rows.append({"code": "memoryless", "mode": mode, "seed": seed, **score(oh, P, tid, mode, seed)})
    for r in rows:
        print(r, flush=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    if a.selftest:
        s = rows[-1]["dwell_0_2_strat"]
        print(("PASS" if abs(s - 0.5) <= 0.03 else "FAIL"), f"memoryless stratified entry-bin accuracy {s}")


if __name__ == "__main__":
    main()
