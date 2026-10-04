#!/usr/bin/env python3
"""L5: room decoding by steps since entry, for slow-context networks (and the j3_comp reference).

Computes every column of analysis/room_decoding_block.py with the same code path (its
collect_with_ids, dwell, fit_score; run_compartments' decode_room, _balance, label_rooms,
repetition_index), so for a j3_comp checkpoint the shared columns must equal the stored
room_block CSV exactly (--validate checks this). Additions:
  path_logit_dwell_{10_29, 30_59, 60_99}   finer bins of the same cross-validated predictions
  units0_99_dwell_*, units100_199_dwell_*  the same path-held-out logistic decoder on units 0-99
      (the slow units in a slow network) and on units 100-199 (fast in both arms): where the
      room code lives.

Ground truth (--selftest, rules in GT_RULES, declared before any network was scored): synthetic
codes on real translation trajectories -- a folded local place code shared by both rooms plus a
room code of amplitude a(dwell): persistent (a = 1), decaying (a = exp(-dwell / 2)), absent
(a = 0); and a globally remapped code for the repetition index.

Peak memory: 40,000 x 500 x 4 B hidden states (80 MB) + scaler copies in float64 (160 MB) per
network, as room_decoding_block. One network per process.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.l4_e4_eval import LazyTrajectories  # noqa: E402
from project5_symmetry.analysis.room_decoding_block import BINS, collect_with_ids, dwell, fit_score  # noqa: E402
from project5_symmetry.analysis.run_compartments import _balance, decode_room, label_rooms, repetition_index  # noqa: E402
from project5_symmetry.analysis.run_spectrum import model_from_checkpoint  # noqa: E402
from project5_symmetry.environments.compartment_arenas import SIZE  # noqa: E402
from project5_symmetry.experiments.l5_cell import LeakyLayerNormRNNCell  # noqa: E402
from utils.Architectures import load_prnn_state_dict, pRNN_th  # noqa: E402

FINE = ((10, 29), (30, 59), (60, 10 ** 6))
UNIT_SETS = {"units0_99": slice(0, 100), "units100_199": slice(100, 200)}
GT_RULES = {  # declared before any network was scored
    "persist": "every path_logit_dwell bin >= 0.95",
    "decay": "path_logit_dwell_0_2 >= 0.75 and path_logit_dwell_10_99 <= 0.56",
    "none": "every path_logit_dwell bin in [0.44, 0.56] and repetition >= 0.90",
    "remap": "repetition <= 0.30",
}
# Second set, declared after the first run of the 'none' rule FAILED on plain accuracy
# (dwell_0_2 = 0.566: within-bin room imbalance), still before any L5 network was scored.
GT_RULES_BAL = {
    "persist": "every bal_dwell bin >= 0.95",
    "decay": "bal_dwell_0_2 >= 0.75 and bal_dwell_10_99 <= 0.56",
    "none": "every bal_dwell bin in [0.45, 0.55]",
}
VALIDATE_COLS = ("gen", "seen", "within_r2", "path_logit", "path_knn", "block_logit", "path_logit_dwell_0_2",
                 "path_logit_dwell_3_9", "path_logit_dwell_10_99", "n_dwell_0_2", "n_dwell_3_9", "n_dwell_10_99")


def bin_name(lo, hi):
    return f"{lo}_{min(hi, 99)}"


def room_rows(H, P, tid, mode, seed):
    """room_decoding_block.main's computation on (H, P, tid), plus the finer bins and unit subsets."""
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
    pred_u = {k: np.empty_like(y) for k in UNIT_SETS}
    for tr, te in GroupKFold(n_splits=5).split(Hm, y, groups=t):
        pred_l[te] = fit_score(logit, Hm, y, tr, te)
        pred_k[te] = fit_score(knn, Hm, y, tr, te)
        for k, sl in UNIT_SETS.items():
            pred_u[k][te] = fit_score(logit, Hm[:, sl], y, tr, te)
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
    row = {"repetition": round(float(rep), 4), "n_states_rooms": int(len(y)),
           "gen": round(gen, 4), "seen": round(seen, 4), "within_r2": round(r2, 4),
           "path_logit": round(float(ok_l.mean()), 4), "path_knn": round(float(np.mean(pred_k == y)), 4),
           "block_logit": round(float(np.mean(blk)), 4)}
    for lo, hi in BINS + FINE:
        sel = (d >= lo) & (d <= hi)
        row[f"path_logit_dwell_{bin_name(lo, hi)}"] = round(float(ok_l[sel].mean()), 4) if sel.any() else float("nan")
        row[f"n_dwell_{bin_name(lo, hi)}"] = int(sel.sum())
    # Added after the synthetic null failed (2026-10-03, before any L5 network was scored): within a
    # dwell bin the two rooms need not be equally frequent, so plain accuracy of an uninformative but
    # biased classifier can exceed 0.5. Balanced accuracy (mean per-room recall) has chance 0.5.
    for lo, hi in BINS + FINE:
        sel = (d >= lo) & (d <= hi)
        row[f"bal_dwell_{bin_name(lo, hi)}"] = balanced(pred_l[sel], y[sel])
        row[f"frac_roomB_dwell_{bin_name(lo, hi)}"] = round(float(y[sel].mean()), 4) if sel.any() else float("nan")
    for k in UNIT_SETS:
        ok_u = pred_u[k] == y
        row[f"{k}_path_logit"] = round(float(ok_u.mean()), 4)
        for lo, hi in BINS:
            sel = (d >= lo) & (d <= hi)
            row[f"{k}_dwell_{bin_name(lo, hi)}"] = round(float(ok_u[sel].mean()), 4) if sel.any() else float("nan")
            row[f"{k}_bal_dwell_{bin_name(lo, hi)}"] = balanced(pred_u[k][sel], y[sel])
    return row


def balanced(pred, y):
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")
    return round(float(np.mean([np.mean(pred[y == c] == c) for c in (0, 1)])), 4)


def load(ck):
    meta = ck["meta"]
    if meta.get("runner") == "run_l5_slow_context":
        m = pRNN_th(obs_size=meta["obs_size"], act_size=meta["act_size"], k=meta["k"], hidden_size=meta["hidden_size"],
                    cell=LeakyLayerNormRNNCell, dropp=meta.get("dropout_p", 0.0), trunc=meta["trunc"],
                    neuralTimescale=2, predOffset=meta.get("pred_offset", 0),
                    hidden_init_sigma=meta.get("hidden_init_sigma", 0.1))
        load_prnn_state_dict(m, ck["model"])
        return m.eval()
    return model_from_checkpoint(ck, torch.device("cpu"))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def run_network(ckpt, data_root, n_states):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    meta = ck["meta"]
    mode, seed = meta["mode"], meta["seed"]
    model = load(ck)
    H, P, tid = collect_with_ids(model, LazyTrajectories(str(Path(data_root) / mode)), n_states, seed)
    row = {"checkpoint": ckpt, "mode": mode, "arm": meta.get("arm", "j3_comp"), "seed": seed, "step": ck.get("step", ""),
           "frac_slow": meta.get("frac_slow", 0.0), "tau_slow": meta.get("tau_slow", 1.0),
           "n_slow_units": int((model.rnn.cell.alpha < 1).sum()) if hasattr(model.rnn.cell, "alpha") else 0}
    return row | room_rows(H, P, tid, mode, seed)


def null_reps(data_root, out_dir, n_states, reps):
    """Null distribution of every readout for a code with NO room information: the 'none' code
    on path sets drawn with seeds 100..100+reps-1 and fresh centres / noise per repetition."""
    rows = []
    for k in range(reps):
        r = selftest(data_root, None, n_states, path_seed=100 + k, code_seed=1 + k, cases=("none",))
        rows.append(r[0] | {"rep": k, "path_seed": 100 + k, "code_seed": 1 + k})
    keys = [c for c in rows[0] if c.startswith(("path_logit", "bal_dwell", "units", "block_logit", "gen", "seen",
                                                "repetition"))]
    summ = []
    for c in keys:
        v = np.array([float(r[c]) for r in rows])
        summ.append({"readout": c, "n_reps": len(v), "mean": round(float(v.mean()), 4), "sd": round(float(v.std(ddof=1)), 4),
                     "min": round(float(v.min()), 4), "max": round(float(v.max()), 4),
                     "q95": round(float(np.quantile(v, 0.95)), 4)})
        print(summ[-1], flush=True)
    write(Path(out_dir) / "l5_room_null_reps.csv", rows)
    write(Path(out_dir) / "l5_room_null_summary.csv", summ)


def selftest(data_root, out_dir, n_states, path_seed=20, code_seed=0, cases=("persist", "decay", "none", "remap")):
    """Synthetic codes on real translation trajectories (path order of network seed 20 by default)."""
    ds = LazyTrajectories(str(Path(data_root) / "translation"))
    hs, ps, ids, tot = [], [], [], 0
    g = torch.Generator().manual_seed(path_seed)
    for idx in torch.randperm(len(ds), generator=g):          # same path order as collect_with_ids(seed 20)
        _, act, pos, _ = ds[int(idx)]
        take = min(195, n_states - tot)
        ps.append(pos.numpy()[:take].astype(int)); ids.append(np.full(take, int(idx)))
        tot += take
        if tot >= n_states:
            break
    P, tid = np.concatenate(ps), np.concatenate(ids)
    room, loc = label_rooms(P, "translation")
    dw = dwell(room, tid)
    rng = np.random.default_rng(code_seed)
    U = 500
    cA = rng.uniform(0, SIZE - 1, (U, 2)); cB = rng.uniform(0, SIZE - 1, (U, 2))
    cX = rng.uniform(0, 24, (U, 2))
    u = rng.normal(size=U); u /= np.linalg.norm(u)

    def local_code(centres, L):
        return np.exp(-((L[:, None, :] - centres[None]) ** 2).sum(-1) / (2 * 1.2 ** 2))

    inroom = room >= 0
    base = np.exp(-((P[:, None, ::-1] - cX[None]) ** 2).sum(-1) / (2 * 2.0 ** 2))      # corridor: absolute position
    rows, ok = [], True
    for name in cases:
        H = base.copy()
        H[inroom] = local_code(cA, loc[inroom].astype(float))
        if name == "remap":
            mB = room == 1
            H[mB] = local_code(cB, loc[mB].astype(float))
        amp = {"persist": np.ones(len(P)), "decay": np.exp(-np.maximum(dw, 0) / 2.0),
               "none": np.zeros(len(P)), "remap": np.zeros(len(P))}[name]
        sign = np.where(room == 1, 1.0, -1.0) * inroom
        H = H + (amp * sign)[:, None] * u[None] * 3.0 + rng.normal(0, 0.3, H.shape)
        r = {"case": name, "rule": GT_RULES[name]} | room_rows(H.astype(np.float32), P, tid, "translation", path_seed)
        bins = [r[f"path_logit_dwell_{bin_name(lo, hi)}"] for lo, hi in BINS]
        hit = {"persist": all(b >= 0.95 for b in bins),
               "decay": r["path_logit_dwell_0_2"] >= 0.75 and r["path_logit_dwell_10_99"] <= 0.56,
               "none": all(0.44 <= b <= 0.56 for b in bins) and r["repetition"] >= 0.90,
               "remap": r["repetition"] <= 0.30}[name]
        r["pass"] = hit
        ok &= hit
        if name in GT_RULES_BAL:
            bb = [r[f"bal_dwell_{bin_name(lo, hi)}"] for lo, hi in BINS]
            hit_b = {"persist": all(b >= 0.95 for b in bb),
                     "decay": r["bal_dwell_0_2"] >= 0.75 and r["bal_dwell_10_99"] <= 0.56,
                     "none": all(0.45 <= b <= 0.55 for b in bb)}[name]
            r["rule_bal"], r["pass_bal"] = GT_RULES_BAL[name], hit_b
            print("PASS" if hit_b else "FAIL", name, "balanced", bb, flush=True)
        rows.append(r)
        print("PASS" if hit else "FAIL", name, {k: r[k] for k in ("repetition", "path_logit", "path_logit_dwell_0_2",
                                                                   "path_logit_dwell_3_9", "path_logit_dwell_10_99")},
              flush=True)
    if out_dir is None:
        return rows
    write(Path(out_dir) / "l5_room_groundtruth.csv", rows)
    print("SELFTEST", "PASS" if ok else "FAIL", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--validate", help="stored room_block CSV row to reproduce (with --checkpoint)")
    ap.add_argument("--checkpoint")
    ap.add_argument("--data-root", required=True, help="dir holding translation/ and rotation/")
    ap.add_argument("--n-states", type=int, default=40_000)
    ap.add_argument("--out")
    ap.add_argument("--out-dir")
    ap.add_argument("--torch-seed", type=int, default=0,
                    help="seeds torch's global RNG, which draws the initial hidden state inside model(); "
                         "room_decoding_block.py leaves it unseeded, so its reruns differ")
    ap.add_argument("--null-reps", type=int, default=0, help="with --selftest: repeat the 'none' code N times")
    a = ap.parse_args()
    torch.manual_seed(a.torch_seed)
    torch.set_num_threads(4)
    if a.selftest and a.null_reps:
        null_reps(a.data_root, a.out_dir, a.n_states, a.null_reps)
        return
    if a.selftest:
        raise SystemExit(0 if selftest(a.data_root, a.out_dir, a.n_states) else 1)
    row = run_network(a.checkpoint, a.data_root, a.n_states)
    if a.validate:
        with open(a.validate) as f:
            ref = next(csv.DictReader(f))
        diffs = {c: (row[c], float(ref[c])) for c in VALIDATE_COLS if abs(float(row[c]) - float(ref[c])) > 1e-9}
        row["validate_ref"] = a.validate
        row["validate_pass"] = not diffs
        row["validate_diffs"] = str(diffs)
        print("VALIDATE", "PASS" if not diffs else f"FAIL {diffs}", flush=True)
    print(row, flush=True)
    write(Path(a.out), [row])


if __name__ == "__main__":
    main()
