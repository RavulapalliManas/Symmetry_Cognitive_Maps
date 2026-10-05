#!/usr/bin/env python3
"""Remapping class of the two-room networks (prediction N1, program/PREDICTIONS_interpretability_20261004.md).
Saved networks only (j3_comp final); no training.

Categories follow the place-cell literature (Leutgeb et al. 2005, Science 309:619; Fuhs et al. 2005):
  global remapping  population-vector (PV) correlation between rooms near 0, fields move or appear/disappear;
  rate remapping    fields stay at the same place, rates change; PV correlation stays high.

Per network: hidden states of 60,000 steps (room_decoding_block.collect_with_ids, trajectory draw seed 0).
Rate maps (U, 6, 6) per room on matched local coordinates:
  room frame   room B pulled back through the compartment group (run_compartments.label_rooms): the same local
               cell is the same place relative to the room's landmarks (rotation: B is rotated by a half-turn);
  arena frame  room B in raw local coordinates (r - B0r, c - B0c): rotation is undone, the landmarks are not matched.
  For translation the two frames are the same map.
PV correlation (Leutgeb): Pearson correlation across units of the two rooms' rate vectors at one local cell, mean over
the 36 cells. Reported raw (Leutgeb's convention) and unit-centred (each unit's mean over the room subtracted, so a
unit's baseline rate does not count as a shared place code). Context numbers: the same quantities between NON-matched
cells (p != q, the different-place level) and between even and odd paths in room A at matched cells (the
split-half ceiling).
Place cells (cell_properties.py criterion, per room): Skaggs information >= 0.3 bits and >= 1 field, field =
contiguous region of the smoothed map (field_stats._smooth, sigma 0.9) >= 50% of its peak covering >= 3 cells.
Rates are shifted to be non-negative only if a unit has a negative rate (Skaggs needs r >= 0); the shift count is
written (n_units_shifted). For each unit that is a place cell in at least one room (room frame):
  kept      place cell in both rooms, |centroid shift| <= 1 cell (field centroid = rate-weighted centroid of the
            qualifying field with the highest smoothed peak); rate_ratio = smoothed peak B / peak A
  moved     place cell in both rooms, shift > 1 cell
  one_room  place cell in one room only
Peak memory: 60,000 x 500 x 4 bytes = 120 MB of states + model + (U, 6, 6) maps; < 0.5 GB per process.

usage: remapping_class.py --mode rotation --seed 20 --out-dir ~/symm/results/remap_cka
       remapping_class.py --selftest
       remapping_class.py --summarize --out-dir ~/symm/results/remap_cka
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import label

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import project5_symmetry.analysis.spectral_learning as SL  # noqa: E402
from project5_symmetry.analysis.cell_properties import _skaggs  # noqa: E402
from project5_symmetry.analysis.field_stats import _smooth  # noqa: E402
from project5_symmetry.analysis.room_decoding_block import collect_with_ids  # noqa: E402
from project5_symmetry.analysis.run_compartments import label_rooms  # noqa: E402
from project5_symmetry.analysis.run_spectrum import model_from_checkpoint  # noqa: E402
from project5_symmetry.environments.compartment_arenas import B0, SIZE  # noqa: E402

RUNS = Path.home() / "symm/runs_l40s/j3_comp/compartment"
DATA = Path.home() / "symm/data/compartment"
SI_MIN, PEAK_FRAC, MIN_AREA, SHIFT_MAX = 0.3, 0.5, 3, 1.0


def room_maps(H, loc):
    """(U, SIZE, SIZE) mean rate maps and (SIZE, SIZE) occupancy from local coordinates."""
    S = np.zeros((SIZE, SIZE, H.shape[1])); C = np.zeros((SIZE, SIZE))
    np.add.at(S, (loc[:, 0], loc[:, 1]), H.astype(np.float64))
    np.add.at(C, (loc[:, 0], loc[:, 1]), 1)
    if (C == 0).any():
        raise SystemExit(f"{int((C == 0).sum())} room cells never visited")
    return np.moveaxis(S / C[..., None], 2, 0), C


def pv(MA, MB, centre):
    """Matched-cell mean PV correlation and the non-matched (p != q) mean, (U, n) inputs."""
    if centre:
        MA, MB = MA - MA.mean(1, keepdims=True), MB - MB.mean(1, keepdims=True)
    za = (MA - MA.mean(0)) / MA.std(0); zb = (MB - MB.mean(0)) / MB.std(0)
    R = za.T @ zb / MA.shape[0]                                   # (n, n) cell x cell correlations
    off = ~np.eye(len(R), dtype=bool)
    return float(np.diag(R).mean()), float(R[off].mean())


def main_field(m):
    """(centroid (2,), smoothed peak) of the qualifying field with the highest peak, or (None, peak)."""
    ms = _smooth(m, np.zeros_like(m, bool))
    pk = ms.max()
    if pk <= 0:
        return None, 0.0
    lab, n = label(ms >= PEAK_FRAC * pk)
    best, bpk = None, -np.inf
    for k in range(1, n + 1):
        f = lab == k
        if f.sum() >= MIN_AREA and ms[f].max() > bpk:
            best, bpk = f, ms[f].max()
    if best is None:
        return None, float(pk)
    w = np.where(best, ms, 0.0)
    ij = np.indices(m.shape).reshape(2, -1)
    return (ij * w.ravel()).sum(1) / w.sum(), float(pk)


def place_props(M, occ):
    """Per unit: place flag, centroid, smoothed peak. M (U, SIZE, SIZE) non-negative."""
    p = (occ / occ.sum()).ravel()
    si = _skaggs(M.reshape(len(M), -1), p)
    out = []
    for u in range(len(M)):
        c, pk = main_field(M[u])
        out.append((bool(si[u] >= SI_MIN and c is not None), c, pk, float(si[u])))
    return out


def classify(H, pos, tid, mode):
    room, loc = label_rooms(pos, mode)
    a, b = room == 0, room == 1
    r, c = pos[:, 1], pos[:, 0]
    loc_arena = np.stack([r - B0[0], c - B0[1]], 1)
    MA, oA = room_maps(H[a], loc[a])
    MB, oB = room_maps(H[b], loc[b])
    MBa, _ = room_maps(H[b], loc_arena[b])
    U = H.shape[1]
    fl = lambda M: M.reshape(U, -1)
    row = dict(n_states=len(H), n_units=U, n_room_a=int(a.sum()), n_room_b=int(b.sum()))
    for cen in (0, 1):
        tag = "centred" if cen else "raw"
        row[f"pv_room_{tag}"], row[f"pv_room_nonmatched_{tag}"] = pv(fl(MA), fl(MB), cen)
        row[f"pv_arena_{tag}"], row[f"pv_arena_nonmatched_{tag}"] = pv(fl(MA), fl(MBa), cen)
        ev, od = a & (tid % 2 == 0), a & (tid % 2 == 1)
        row[f"pv_splithalf_A_{tag}"] = pv(fl(room_maps(H[ev], loc[ev])[0]), fl(room_maps(H[od], loc[od])[0]), cen)[0]
    lo = np.minimum(MA.min((1, 2)), MB.min((1, 2)))
    row["n_units_shifted"] = int((lo < 0).sum())
    sh = np.where(lo < 0, lo, 0.0)[:, None, None]
    PA, PB = place_props(MA - sh, oA), place_props(MB - sh, oB)
    units = []
    for u in range(U):
        (pa, ca, ka, sa), (pb, cb, kb, sb) = PA[u], PB[u]
        if not (pa or pb):
            continue
        d = dict(unit=u, place_a=int(pa), place_b=int(pb), si_a=sa, si_b=sb, shift=np.nan, rate_ratio=np.nan)
        if pa and pb:
            d["shift"] = float(np.linalg.norm(ca - cb))
            d["rate_ratio"] = kb / ka if ka > 0 else np.nan
            d["category"] = "kept" if d["shift"] <= SHIFT_MAX else "moved"
        else:
            d["category"] = "one_room"
        units.append(d)
    n_pc = len(units)
    row["n_place"] = n_pc
    for cat in ("kept", "moved", "one_room"):
        k = sum(x["category"] == cat for x in units)
        row[f"n_{cat}"] = k
        row[f"frac_{cat}"] = k / n_pc if n_pc else np.nan
    row["frac_kept_of_units"] = row["n_kept"] / U
    kr = [x["rate_ratio"] for x in units if x["category"] == "kept"]
    row["median_abs_log2_ratio_kept"] = float(np.median(np.abs(np.log2(kr)))) if kr else np.nan
    return row, units


def run_net(a):
    torch.set_num_threads(a.threads)
    ck = torch.load(RUNS / a.mode / f"seed_{a.seed}" / "ckpt_final.pt", map_location="cpu", weights_only=False)
    model = model_from_checkpoint(ck, torch.device("cpu"))
    H, pos, tid = collect_with_ids(model, SL.LazyTrajectories(DATA / a.mode), a.n_states, seed=0)
    row, units = classify(H, pos, tid, a.mode)
    ident = dict(mode=a.mode, seed=a.seed, step=str(ck["step"]), h_min=float(H.min()), h_max=float(H.max()))
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    SL.write_csv(out / f"remap_net_{a.mode}_s{a.seed}.csv", [ident | row])
    SL.write_csv(out / f"remap_units_{a.mode}_s{a.seed}.csv", [ident | u for u in units] or [ident])
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in (ident | row).items()}, flush=True)


def selftest(a):
    """Known answers on the real rotation trajectories with synthetic place codes (+ N(0, 0.05) per state):
    rate remapping (same room-frame centres, rates x U(0.3, 1.5)) -> room-frame centred PV high, kept ~ all;
    global remapping (independent centres per room) -> centred PV ~ 0, kept small; the rate-remapping code
    read in the arena frame -> PV lower than in the room frame."""
    rng = np.random.default_rng(0)
    ds = SL.LazyTrajectories(DATA / "rotation")
    g = torch.Generator().manual_seed(0)
    pos, tid, tot = [], [], 0
    for idx in torch.randperm(len(ds), generator=g):
        p = ds[int(idx)][2].numpy().astype(int)
        pos.append(p); tid.append(np.full(len(p), int(idx))); tot += len(p)
        if tot >= 60000:
            break
    pos, tid = np.concatenate(pos), np.concatenate(tid)
    room, loc = label_rooms(pos, "rotation")
    U = 200
    cA = rng.uniform(0, SIZE - 1, (U, 2))
    res = {}
    for name in ("rate", "global"):
        cB = cA if name == "rate" else rng.uniform(0, SIZE - 1, (U, 2))
        gain = rng.uniform(0.3, 1.5, U) if name == "rate" else np.ones(U)
        H = np.zeros((len(pos), U), np.float32)
        for rm, cc, gg in ((0, cA, np.ones(U)), (1, cB, gain)):
            m = room == rm
            d2 = ((loc[m][:, None, :] - cc[None]) ** 2).sum(2)
            H[m] = gg * np.exp(-d2 / (2 * 1.0 ** 2))
        H += rng.normal(0, 0.05, H.shape).astype(np.float32)
        row, _ = classify(H, pos, tid, "rotation")
        res[name] = row
        print(name, {k: round(v, 3) for k, v in row.items() if k.startswith(("pv", "frac"))}, flush=True)
    r, gl = res["rate"], res["global"]
    checks = {"rate PV room centred > 0.8": r["pv_room_centred"] > 0.8,
              "rate kept > 0.8": r["frac_kept"] > 0.8,
              "global PV room centred < 0.2": abs(gl["pv_room_centred"]) < 0.2,
              "global kept < 0.4": gl["frac_kept"] < 0.4,
              "rate PV arena < room": r["pv_arena_centred"] < r["pv_room_centred"] - 0.3}
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k, flush=True)
    if not all(checks.values()):
        raise SystemExit("selftest failed")


def summarize(a):
    import pandas as pd
    d = Path(a.out_dir)
    nets = pd.concat([pd.read_csv(f) for f in sorted(d.glob("remap_net_*_s*.csv"))])
    units = pd.concat([pd.read_csv(f) for f in sorted(d.glob("remap_units_*_s*.csv"))])
    nets.to_csv(d / "remap_networks.csv", index=False)
    units.to_csv(d / "remap_units.csv", index=False)
    cols = [c for c in nets.columns if c.startswith(("pv_", "frac_", "median_", "n_place", "n_units_shifted"))]
    rows = []
    for mode, x in nets.groupby("mode"):
        rows.append(dict(mode=mode, n_networks=len(x)) | {f"median_{c}": float(x[c].median()) for c in cols}
                    | {f"min_{c}": float(x[c].min()) for c in cols} | {f"max_{c}": float(x[c].max()) for c in cols})
    SL.write_csv(d / "remap_summary.csv", rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["translation", "rotation"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--n-states", type=int, default=60_000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out-dir", default=str(Path.home() / "symm/results/remap_cka"))
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    (selftest if a.selftest else summarize if a.summarize else run_net)(a)


if __name__ == "__main__":
    main()
