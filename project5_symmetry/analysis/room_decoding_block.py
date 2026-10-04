#!/usr/bin/env python3
"""Is the two-room residual (room decoded at 0.515 under translation) real, or path identity?

run_compartments.decode_room scores room identity with two decoders that both let one path supply
training AND test states: `gen` holds out local cells, `seen` splits at random. A path stays in one
room for long stretches, so either can learn path identity (see analysis/leak_mechanism.py for the
phase decoder). Unlike the C2 arena, the two rooms have no exact path-to-image identity (the corridor
junction differs), so a real residual is possible, e.g. a memory of the corridor just walked.

Per network (one checkpoint), on the same balanced states as decode_room:
  gen, seen          decode_room unchanged (the paper's numbers)
  path_logit         logistic, GroupKFold(5) by PATH (cells may repeat; paths never do)
  path_knn           k-NN (15, distance), GroupKFold(5) by path
  block_logit        logistic, paths AND local cells both split in halves, 2 x 2
  path_logit_dwell*  path_logit accuracy by steps since entering the current room: 0-2, 3-9, 10+.
                     Real room information that generalizes across paths should show here.

Peak memory: 40,000 x 500 x 8 bytes (160 MB) per network.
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
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.run_compartments import _balance, decode_room, label_rooms, repetition_index  # noqa: E402
from project5_symmetry.analysis.run_spectrum import model_from_checkpoint  # noqa: E402
from project5_symmetry.environments.compartment_arenas import SIZE  # noqa: E402
from project5_symmetry.training.dataset import TrajectoryDataset  # noqa: E402

BINS = ((0, 2), (3, 9), (10, 10 ** 6))


@torch.no_grad()
def collect_with_ids(model, ds, n_states, seed=0, lesion_p=0.0):
    """run_compartments.collect, plus the path index; optional test-time 'silence' HD lesion."""
    hs, ps, ids, dw, tot = [], [], [], [], 0
    g = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    for idx in torch.randperm(len(ds), generator=g):
        obs, act, pos, _ = ds[int(idx)]
        if lesion_p > 0:
            act = act.clone()
            act[torch.from_numpy(rng.random(act.shape[0]) < lesion_p), 1:] = 0.0
        _, h, _ = model(obs.unsqueeze(0), act.unsqueeze(0))
        h = h.squeeze(0).numpy()
        take = min(h.shape[0], n_states - tot)
        p = pos.numpy()[:h.shape[0]][:take].astype(int)
        hs.append(h[:take]); ps.append(p); ids.append(np.full(take, int(idx)))
        tot += take
        if tot >= n_states:
            break
    return np.concatenate(hs, 0), np.concatenate(ps, 0), np.concatenate(ids)


def dwell(room, tid):
    """Steps since the path entered its current room (-1 outside rooms)."""
    out = np.full(len(room), -1)
    for t in np.unique(tid):
        ix = np.where(tid == t)[0]
        prev, k = -2, 0
        for i in ix:
            k = k + 1 if room[i] == prev else 0
            prev = room[i]
            out[i] = k if room[i] >= 0 else -1
    return out


def fit_score(make, H, y, tr, te):
    sc = StandardScaler().fit(H[tr])
    return make().fit(sc.transform(H[tr]), y[tr]).predict(sc.transform(H[te]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-root", required=True, help="dir holding translation/ and rotation/")
    ap.add_argument("--n-states", type=int, default=40_000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--use-store", action="store_true",
                    help="read data from <data-root>/<meta store> (weak-break sweep: one store per cue strength)")
    ap.add_argument("--lesion-p", type=float, default=0.0,
                    help="test-time HD lesion ('silence', as lesion_compartments.collect_lesioned)")
    a = ap.parse_args()
    torch.set_num_threads(4)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    mode, seed = ck["meta"]["mode"], ck["meta"]["seed"]
    store = ck["meta"]["store"] if a.use_store else mode
    H, P, tid = collect_with_ids(model_from_checkpoint(ck, torch.device("cpu")),
                                 TrajectoryDataset(str(Path(a.data_root) / store)), a.n_states, seed, a.lesion_p)
    room, loc = label_rooms(P, mode)
    dw_all = dwell(room, tid)
    gen, seen, r2 = decode_room(H, room, loc, seed=seed)

    rng = np.random.default_rng(seed)
    m = room >= 0
    Hm, y, L, t, d = H[m], room[m], loc[m], tid[m], dw_all[m]
    keep = _balance(y, rng)
    Hm, y, L, t, d = Hm[keep], y[keep], L[keep], t[keep], d[keep]
    cells = L[:, 0] * SIZE + L[:, 1]
    logit = lambda: LogisticRegression(max_iter=2000)
    knn = lambda: KNeighborsClassifier(n_neighbors=15, weights="distance")

    pred_l, pred_k = np.empty_like(y), np.empty_like(y)
    for tr, te in GroupKFold(n_splits=5).split(Hm, y, groups=t):
        pred_l[te] = fit_score(logit, Hm, y, tr, te)
        pred_k[te] = fit_score(knn, Hm, y, tr, te)
    ok_l = pred_l == y

    paths, cs = np.unique(t), np.unique(cells)
    rng.shuffle(paths); rng.shuffle(cs)
    ph, chh = np.array_split(paths, 2), np.array_split(cs, 2)
    blk = []
    for i in (0, 1):
        for j in (0, 1):
            tr = np.where(np.isin(t, ph[i]) & np.isin(cells, chh[j]))[0]
            te = np.where(np.isin(t, ph[1 - i]) & np.isin(cells, chh[1 - j]))[0]
            blk.append(np.mean(fit_score(logit, Hm, y, tr, te) == y[te]))

    rep, _ = repetition_index(H, room, loc)
    row = {"checkpoint": a.checkpoint, "mode": mode, "seed": seed, "store": store, "lesion_p": a.lesion_p,
           "d_prime": ck["meta"].get("d_prime", float("nan")), "repetition": round(float(rep), 4),
           "n_states_rooms": int(len(y)),
           "gen": round(gen, 4), "seen": round(seen, 4), "within_r2": round(r2, 4),
           "path_logit": round(float(ok_l.mean()), 4), "path_knn": round(float(np.mean(pred_k == y)), 4),
           "block_logit": round(float(np.mean(blk)), 4)}
    for lo, hi in BINS:
        sel = (d >= lo) & (d <= hi)
        row[f"path_logit_dwell_{lo}_{min(hi, 99)}"] = round(float(ok_l[sel].mean()), 4) if sel.any() else float("nan")
        row[f"n_dwell_{lo}_{min(hi, 99)}"] = int(sel.sum())
    print(row, flush=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader(); w.writerow(row)


if __name__ == "__main__":
    main()
