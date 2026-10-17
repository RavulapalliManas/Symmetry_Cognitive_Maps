#!/usr/bin/env python
"""Partner-position test on Harland et al. 2017 (Curr Biol 27:2706) place cells.

Question: when a CA1 place cell fires in more than one of four identical
compartments, does the extra field sit at the partner position of the main
field?  Two partner hypotheses are scanned in both layouts:

  rot   : same position relative to the compartment's own walls and door
          (the field turns with the compartment).
  trans : same offset from the compartment centre in room coordinates
          (the field keeps its allocentric direction).

In the parallel layout every compartment has the same orientation, so "trans"
is the identity in compartment coordinates and "rot" is the control mapping
that rotates by 60*(j-i) degrees (the angles the same index pair has in the
radial layout).  In the radial layout "rot" is the identity in compartment
coordinates (the deposit stores radial compartments already rotated, door at
the bottom) and "trans" rotates by theta_i - theta_j, the measured difference
of the compartment directions around the hub.  "trans_mirror" (rotation by
theta_j - theta_i) covers the unverifiable handedness of the deposit rotation.

Data: DataSTORRE hdl 11667/99 (CC-BY 4.0).  Per cell, position_accu and
spikes_accu are 2x5 (Parallel folder) or 3x5 (Radial folder) cell arrays.
Row 1 (0-based) = parallel session, row 2 = radial session; columns 0-3 =
compartments 1-4 (x,y rescaled to a fixed box, radial ones rotated so the door
is at low y), column 4 = connecting corridor in raw camera pixels.  Samples
are in time order within a column; 50 Hz sampling is assumed (Axona default),
which gives about 18-min sessions.  Rats G5419 and G5420 have only deposited
14x12 'ratemap_gauss' maps per compartment (no trajectories); they are flipped up-down
on load so the door is at row 0 as in the trajectory maps.  Files whose rat prefix
differs from the folder ('4616' in G5401/150213 and G5420) are reprocessed duplicates of
the same cells and are skipped.  335 spike rows with NaN position are dropped from maps.

Stages (all in one run, validation first; the run stops if validation fails):
  1. inventory and geometry -> inventory.csv, geometry.csv
  2. synthetic validation on real trajectories -> validation_tests.csv
  3. real cells -> cells.csv, tests.csv, summary.txt, run_meta.json

Peak memory: one session is loaded at a time.  Largest objects are the
positions of one session (< 6e4 samples x 2 x 8 B < 1 MB) and the shuffle
arrays (n_tests x 1 int per iteration, streamed).  The tests table holds
< 1e6 rows x ~15 fields in Python dicts, < 1 GB.  Expected peak < 1 GB.

Usage: python -I harland_partner.py --raw RAW_EXTRACTED_DIR --out OUT_DIR
"""
import argparse
import csv
import glob
import json
import os
import re
import resource
import sys
import time
from math import comb

import numpy as np
import scipy.io as sio
from scipy.ndimage import gaussian_filter, label

# ----------------------------------------------------------------- parameters
NX, NY = 12, 14            # bins across width (x) and length (y); 3 cm bins on a 36 x 42 cm box
BIN_CM = 3.0
BOX_W, BOX_H = NX * BIN_CM, NY * BIN_CM
DT = 0.02                  # s per position sample (50 Hz, assumed)
MIN_DWELL = 0.1            # s; bins with less are unvisited (Grieves et al. 2016)
SIGMA_BINS = 1.0           # Gaussian smoothing of spike and dwell maps, in bins
PEAK_MIN_HZ = 1.0          # cell must reach this peak in the layout (Grieves 2016)
THRESHOLDS = (0.5, 0.3)    # field threshold as a fraction of the cell's layout peak
MIN_FIELD_BINS = 4         # minimum field area (bins, 8-connected)
TOL_BINS = 1               # partner match tolerance (Chebyshev distance, bins)
N_SHUF = 1000
RADIAL_NOMINAL_THETA = np.array([180.0, 120.0, 60.0, 0.0])  # comp 1..4 around hub
SCAN_DELTAS = (0, 60, 120, 180, 240, 300)

# Group labels from the example-cell labels printed in Harland et al. 2017
# Fig. 1B ("Sham": 5419, 5414, 5409; "LMN Lesion": 5417, 5420, 5418).
GROUP = {"5409": "sham", "5414": "sham", "5419": "sham", "5420": "lmn"}

FIG1B = [  # (rat, date, cell id, paper parallel r, paper parallel Hz, paper radial r, paper radial Hz, group)
    ("5419", "160302", "45", 0.75, 1.25, 0.40, 0.44, "sham"),
    ("5419", "160302", "211", 0.76, 2.73, 0.10, 0.61, "sham"),
    ("5414", "150604", "15", 0.77, 27.2, 0.07, 12.6, "sham"),
    ("5409", "150427", "42", 0.80, 12.7, -0.21, 7.4, "sham"),
    ("5417", "160215", "44", 0.89, 1.23, 0.92, 1.59, "lmn"),
    ("5420", "160224", "33", 0.85, 2.38, 0.08, 2.59, "lmn"),
    ("5418", "160302", "33", 0.89, 1.23, 0.92, 1.59, "lmn"),
    ("5418", "160318", "14", 0.95, 1.99, 0.96, 2.01, "lmn"),
]

KERNEL8 = np.ones((3, 3), dtype=int)


# ----------------------------------------------------------------- loading
def list_traj_sessions(raw):
    """Yield (rat, date, cfg, [ (cell_id, spikes_path, position_path) ])."""
    out = {}
    for f in glob.glob(os.path.join(raw, "G*", "*", "*", "*", "*_spikes.mat")):
        parts = f.split(os.sep)
        cfg, date = parts[-2], parts[-3]
        if cfg not in ("Parallel", "Radial"):
            continue
        base = os.path.basename(f)[: -len("_spikes.mat")]
        rat, fdate, cid = base[:4], base[4:10], base[10:]
        assert fdate == date, f
        if rat != parts[-5][1:5]:
            continue  # G5401/150213 also holds '4616'-prefixed reprocessed duplicates; skip them
        pos = f.replace("_spikes.mat", "_position.mat")
        out.setdefault((rat, date, cfg), []).append((cid, f, pos))
    for k in sorted(out):
        yield k[0], k[1], k[2], sorted(out[k])


def list_map_sessions(raw):
    """Deposited rate maps (G5419, G5420).  Files named rat+date+cell+comp.mat."""
    out = {}
    for f in glob.glob(os.path.join(raw, "G*", "*", "*", "Ratemaps", "*", "*.mat")):
        parts = f.split(os.sep)
        cfg, date, folder = parts[-2], parts[-4], parts[-5]
        base = os.path.basename(f)[:-4]
        rat, fdate, cid, comp = base[:4], base[4:10], base[10:-1], int(base[-1])
        assert fdate == date, f
        if rat != folder[1:5]:
            continue  # G5420 also holds '4616'-prefixed reprocessed duplicates; skip them
        out.setdefault((rat, date, cfg), {}).setdefault(cid, {})[comp] = f
    for k in sorted(out):
        yield k[0], k[1], k[2], out[k]


def load_cell_array(path, key):
    return sio.loadmat(path)[key]


# ----------------------------------------------------------------- maps
def comp_box(P):
    return P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max()


def to_bins(A, box):
    x0, x1, y0, y1 = box
    bx = np.clip(((A[:, 0] - x0) / (x1 - x0) * NX).astype(int), 0, NX - 1)
    by = np.clip(((A[:, 1] - y0) / (y1 - y0) * NY).astype(int), 0, NY - 1)
    return by, bx


def hist2(by, bx):
    H = np.zeros((NY, NX))
    np.add.at(H, (by, bx), 1.0)
    return H


def rate_map(dwell, spk):
    vis = dwell >= MIN_DWELL
    Ds = gaussian_filter(dwell, SIGMA_BINS, mode="constant")
    Ks = gaussian_filter(spk, SIGMA_BINS, mode="constant")
    return np.where(vis, Ks / np.maximum(Ds, 1e-12), np.nan)


def skaggs_si(maps, dwells):
    r = np.concatenate([m.ravel() for m in maps])
    d = np.concatenate([d.ravel() for d in dwells])
    ok = np.isfinite(r) & (d > 0)
    p = d[ok] / d[ok].sum()
    lam = r[ok]
    mean = (p * lam).sum()
    if mean <= 0:
        return 0.0
    rr = lam / mean
    nz = rr > 0
    return float((p[nz] * rr[nz] * np.log2(rr[nz])).sum())


# ----------------------------------------------------------------- geometry
def fit_circle(pts):
    x, y = pts[:, 0], pts[:, 1]
    A = np.c_[2 * x, 2 * y, np.ones(len(x))]
    b = x ** 2 + y ** 2
    cx, cy, c = np.linalg.lstsq(A, b, rcond=None)[0]
    return cx, cy, np.sqrt(c + cx ** 2 + cy ** 2)


def door_low_fraction(P, box):
    """Fraction of large-step endpoints (exit/re-entry or tracking jumps) in the
    lowest 15% of the compartment's local y.  Door at local bottom -> high."""
    st = np.hypot(*np.diff(P, axis=0).T)
    j = np.where(st > 15)[0]
    if len(j) == 0:
        return np.nan
    e = np.concatenate([P[j], P[j + 1]])
    v = (e[:, 1] - box[2]) / (box[3] - box[2])
    return float(np.mean(v < 0.15))


def rot_partner(rc, delta_deg):
    """Map bin (row, col) to the bin of the point rotated by delta about the box centre."""
    r, c = rc
    x = (c + 0.5) * BIN_CM - BOX_W / 2
    y = (r + 0.5) * BIN_CM - BOX_H / 2
    t = np.deg2rad(delta_deg)
    xr = np.cos(t) * x - np.sin(t) * y + BOX_W / 2
    yr = np.sin(t) * x + np.cos(t) * y + BOX_H / 2
    if not (0 <= xr < BOX_W and 0 <= yr < BOX_H):
        return None
    return int(yr // BIN_CM), int(xr // BIN_CM)


def mapping_deltas(cfg, theta):
    """Return dict name -> function(i, j) -> delta degrees."""
    if cfg == "Parallel":
        d = {"trans": lambda i, j: 0.0,
             "rot": lambda i, j: 60.0 * (j - i),
             "trans_mirror": lambda i, j: 0.0}
    else:
        d = {"rot": lambda i, j: 0.0,
             "trans": lambda i, j: theta[i] - theta[j],
             "trans_mirror": lambda i, j: theta[j] - theta[i]}
    for D in SCAN_DELTAS:
        d[f"scan{D}"] = (lambda DD: (lambda i, j: float(DD)))(D)
    return d


# ----------------------------------------------------------------- fields
def detect_fields(maps, thr_frac):
    peak = max(np.nanmax(m) if np.isfinite(m).any() else 0.0 for m in maps)
    fields = []  # (comp, (row, col), peak_rate, area)
    if peak <= 0:
        return peak, fields
    for c, m in enumerate(maps):
        mm = np.where(np.isfinite(m), m, -np.inf)
        lab, n = label(mm >= thr_frac * peak, structure=KERNEL8)
        for k in range(1, n + 1):
            idx = np.argwhere(lab == k)
            if len(idx) < MIN_FIELD_BINS:
                continue
            vals = mm[lab == k]
            rc = tuple(idx[np.argmax(vals)])
            fields.append((c, rc, float(vals.max()), len(idx)))
    return peak, fields


def neigh_count(vis, rc):
    r, c = rc
    return int(vis[max(r - TOL_BINS, 0): r + TOL_BINS + 1, max(c - TOL_BINS, 0): c + TOL_BINS + 1].sum())


def cheb(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def partner_tests(maps, vis, fields, mapdeltas):
    """For the main field (global peak) in comp i and every other comp j with fields,
    test each mapping.  Returns list of dicts (one per (j, mapping))."""
    if not fields:
        return [], None
    main = max(fields, key=lambda f: f[2])
    i, p = main[0], main[1]
    rows = []
    for j in range(4):
        if j == i:
            continue
        fj = [f for f in fields if f[0] == j]
        if not fj:
            continue
        V = int(vis[j].sum())
        part = {}
        for name, fn in mapdeltas.items():
            pr = rot_partner(p, fn(i, j))
            valid = pr is not None and bool(vis[j][pr])
            part[name] = pr if valid else None
            if not valid:
                rows.append(dict(i=i, j=j, mapping=name, valid=0, match=np.nan, chance=np.nan,
                                 k=len(fj), V=V, a=0, pr=-1, pc=-1))
                continue
            a = neigh_count(vis[j], pr)
            k = min(len(fj), V)
            chance = 1.0 - comb(V - a, k) / comb(V, k) if V >= k else np.nan
            match = int(min(cheb(f[1], pr) for f in fj) <= TOL_BINS)
            rows.append(dict(i=i, j=j, mapping=name, valid=1, match=match, chance=chance,
                             k=len(fj), V=V, a=a, pr=pr[0], pc=pr[1]))
        # discriminative flag: trans and rot partners both valid and > 2 bins apart
        disc = int(part.get("trans") is not None and part.get("rot") is not None
                   and cheb(part["trans"], part["rot"]) > 2 * TOL_BINS)
        for r in rows:
            if r["j"] == j and "disc" not in r:
                r["disc"] = disc
    return rows, main


# ----------------------------------------------------------------- per-cell metrics
def harland_corr(maps, comp_rates, crit):
    """Mean Pearson r over compartment pairs where one or both comps pass crit (> 1 Hz).
    crit='peak' uses map peaks (Grieves 2016); crit='mean' uses compartment mean rates
    (Harland 2017 text).  Bins unvisited in either map are excluded."""
    if crit == "peak":
        act = [np.isfinite(m).any() and np.nanmax(m) > 1.0 for m in maps]
    else:
        act = [cr > 1.0 for cr in comp_rates]
    rs = []
    for a in range(4):
        for b in range(a + 1, 4):
            if not (act[a] or act[b]):
                continue
            ok = np.isfinite(maps[a]) & np.isfinite(maps[b])
            if ok.sum() < 3:
                continue
            x, y = maps[a][ok], maps[b][ok]
            if x.std() == 0 or y.std() == 0:
                continue
            rs.append(np.corrcoef(x, y)[0, 1])
    return (float(np.mean(rs)) if rs else np.nan), len(rs)


def all_pairs_corr(maps):
    rs = []
    for a in range(4):
        for b in range(a + 1, 4):
            ok = np.isfinite(maps[a]) & np.isfinite(maps[b])
            if ok.sum() >= 3 and maps[a][ok].std() > 0 and maps[b][ok].std() > 0:
                rs.append(np.corrcoef(maps[a][ok], maps[b][ok])[0, 1])
    return float(np.mean(rs)) if rs else np.nan


# ----------------------------------------------------------------- session loaders
def load_traj_block(rat, date, cfg, cells):
    row = 1 if cfg == "Parallel" else 2
    P0 = load_cell_array(cells[0][2], "position_accu")
    pos = [P0[row, c].astype(float) for c in range(5)]
    boxes = [comp_box(pos[c]) for c in range(4)]
    dwell, bins = [], []
    for c in range(4):
        by, bx = to_bins(pos[c], boxes[c])
        bins.append((by, bx))
        dwell.append(hist2(by, bx) * DT)
    vis = [d >= MIN_DWELL for d in dwell]
    t_comp = [len(pos[c]) * DT for c in range(5)]
    centres = np.array([[(b[0] + b[1]) / 2, (b[2] + b[3]) / 2] for b in boxes])
    geo = dict(boxes=boxes, centres=centres, t_comp=t_comp)
    if cfg == "Radial":
        hx, hy, rad = fit_circle(centres)
        theta = np.degrees(np.arctan2(centres[:, 1] - hy, centres[:, 0] - hx))
        geo.update(hub=(hx, hy), radius=rad, theta=theta,
                   corridor_mean=pos[4].mean(0))
    else:
        geo.update(theta=np.full(4, 90.0), corridor_mean=pos[4].mean(0),
                   corridor_below=bool(pos[4][:, 1].mean() < min(b[2] for b in boxes)))
    geo["door_low"] = [door_low_fraction(pos[c], boxes[c]) for c in range(4)]
    pos_sig = [len(p) for p in pos]
    out_cells = []
    n_pos_mismatch = 0
    for cid, fs, fp in cells:
        S = load_cell_array(fs, "spikes_accu")
        Pc = load_cell_array(fp, "position_accu")
        if [Pc[row, c].shape[0] for c in range(5)] != pos_sig:
            n_pos_mismatch += 1
        spk = [S[row, c].astype(float) if S[row, c].size else np.zeros((0, 2)) for c in range(5)]
        smaps, maps = [], []
        for c in range(4):
            sc = spk[c][np.isfinite(spk[c]).all(1)]  # 335 of 7.7e6 spike rows have NaN position
            by, bx = to_bins(sc, boxes[c]) if len(sc) else (np.zeros(0, int), np.zeros(0, int))
            K = hist2(by, bx)
            smaps.append(K)
            maps.append(rate_map(dwell[c], K))
        n_spk = sum(len(s) for s in spk)
        mean_rate = n_spk / sum(t_comp)
        comp_rates = [len(spk[c]) / t_comp[c] for c in range(4)]
        si = skaggs_si(maps, dwell)
        out_cells.append(dict(cell=cid, maps=maps, mean_rate=mean_rate, comp_rates=comp_rates, si=si,
                              n_spikes=n_spk))
    return dict(rat=rat, date=date, cfg=cfg, source="traj", geo=geo, vis=vis, dwell=dwell,
                bins=bins, pos=pos, cells=out_cells, n_pos_mismatch=n_pos_mismatch)


def load_map_block(rat, date, cfg, cellfiles):
    out_cells = []
    for cid in sorted(cellfiles):
        d = cellfiles[cid]
        if not all(k in d for k in (1, 2, 3, 4)):
            continue
        maps = [sio.loadmat(d[k])["ratemap_gauss"].astype(float) for k in (1, 2, 3, 4)]
        if any(m.shape != (NY, NX) for m in maps):
            continue
        # Deposited maps have the door at the last row (unvisited corners flank a visited
        # middle in row 13); the trajectory frame has it at row 0.  Flip to the trajectory frame.
        maps = [np.flipud(m) for m in maps]
        out_cells.append(dict(cell=cid, maps=maps, mean_rate=np.nan,
                              comp_rates=[np.nan] * 4, si=np.nan, n_spikes=np.nan))
    theta = RADIAL_NOMINAL_THETA if cfg == "Radial" else np.full(4, 90.0)
    return dict(rat=rat, date=date, cfg=cfg, source="map", geo=dict(theta=theta), cells=out_cells)


def is_place_cell(c, source):
    peak = max(np.nanmax(m) if np.isfinite(m).any() else 0.0 for m in c["maps"])
    if source == "map":
        return peak >= PEAK_MIN_HZ
    return (0.1 < c["mean_rate"] < 5.0) and c["si"] > 0.5 and peak >= PEAK_MIN_HZ


# ----------------------------------------------------------------- shuffles
def shuffle_uniform(tests, rng, n=N_SHUF):
    """Place each test's k extra fields at k distinct random visited bins of comp j.
    Returns array (n,) of pooled match rates."""
    if not tests:
        return np.full(n, np.nan)
    a = np.array([t["a"] for t in tests]); V = np.array([t["V"] for t in tests])
    k = np.minimum(np.array([t["k"] for t in tests]), V)
    hits = rng.hypergeometric(np.repeat(a[None], n, 0), np.repeat((V - a)[None], n, 0),
                              np.repeat(k[None], n, 0)) > 0
    return hits.mean(1)


def shuffle_cells(tests, pools, rng, n=N_SHUF):
    """Replace comp-j fields of the tested cell with those of a random other cell from the
    same session/layout that has fields in comp j (same threshold).  Returns (n,) rates;
    tests without a donor are dropped (count returned)."""
    usable = [(t, pools[(t["blk"], t["thr"], t["j"])]) for t in tests]
    usable = [(t, [d for d in pool if d[0] != t["cell"]]) for t, pool in usable]
    usable = [(t, pool) for t, pool in usable if pool]
    if not usable:
        return np.full(n, np.nan), 0
    res = np.zeros((n, len(usable)), dtype=bool)
    for q, (t, pool) in enumerate(usable):
        pr = (t["pr"], t["pc"])
        hit = np.array([min(cheb(f, pr) for f in d[1]) <= TOL_BINS for d in pool])
        res[:, q] = hit[rng.integers(0, len(pool), n)]
    return res.mean(1), len(usable)


# ----------------------------------------------------------------- analysis of a block
def analyse_block(blk, blk_id, cells_override=None):
    """Return (cell_rows, test_rows, pools).  cells_override: list of synthetic cells."""
    cfg = blk["cfg"]
    theta = blk["geo"]["theta"]
    mds = mapping_deltas(cfg, theta)
    cell_rows, test_rows = [], []
    pools = {}
    cells = cells_override if cells_override is not None else blk["cells"]
    for c in cells:
        maps = c["maps"]
        if blk["source"] == "traj":
            vis = blk["vis"]
        else:
            vis = [np.isfinite(m) for m in maps]
        pc = is_place_cell(c, blk["source"])
        rpk, npk = harland_corr(maps, c["comp_rates"], "peak")
        rmn, nmn = harland_corr(maps, c["comp_rates"], "mean") if blk["source"] == "traj" else (np.nan, 0)
        peaks = [float(np.nanmax(m)) if np.isfinite(m).any() else 0.0 for m in maps]
        row = dict(blk=blk_id, rat=blk["rat"], date=blk["date"], cfg=cfg, source=blk["source"],
                   group=GROUP.get(blk["rat"], "unknown"), cell=c["cell"], gt=c.get("gt", ""),
                   mean_rate=c["mean_rate"], si=c["si"], peak=max(peaks),
                   peak_c1=peaks[0], peak_c2=peaks[1], peak_c3=peaks[2], peak_c4=peaks[3],
                   place=int(pc), r_peakcrit=rpk, n_pairs_peakcrit=npk,
                   r_meancrit=rmn, n_pairs_meancrit=nmn, r_allpairs=all_pairs_corr(maps))
        for thr in THRESHOLDS:
            peak, fields = detect_fields(maps, thr)
            comps = sorted(set(f[0] for f in fields))
            row[f"n_field_comps_{thr}"] = len(comps)
            if not pc:
                continue
            for cj in comps:
                pools.setdefault((blk_id, thr, cj), []).append(
                    (c["cell"], [f[1] for f in fields if f[0] == cj]))
            tests, main = partner_tests(maps, vis, fields, mds)
            for t in tests:
                t.update(blk=blk_id, rat=blk["rat"], date=blk["date"], cfg=cfg, source=blk["source"],
                         group=GROUP.get(blk["rat"], "unknown"), cell=c["cell"], thr=thr,
                         gt=c.get("gt", ""), main_r=main[1][0], main_c=main[1][1])
                test_rows.append(t)
        cell_rows.append(row)
    return cell_rows, test_rows, pools


# ----------------------------------------------------------------- synthetic cells
def synth_cells(blk, rng, n_per_type=10):
    """Synthetic cells on the block's real trajectory.  Ground truths: 'trans', 'rot', 'random'
    as defined for this layout (see module docstring)."""
    cfg = blk["cfg"]
    mds = mapping_deltas(cfg, blk["geo"]["theta"])
    pos, boxes = blk["pos"], blk["geo"]["boxes"]
    # local cm coordinates of every sample
    loc = []
    for c in range(4):
        P = pos[c]; b = boxes[c]
        loc.append(np.c_[(P[:, 0] - b[0]) / (b[1] - b[0]) * BOX_W, (P[:, 1] - b[2]) / (b[3] - b[2]) * BOX_H])
    t_total = sum(blk["geo"]["t_comp"])
    out = []
    for gt in ("trans", "rot", "random"):
        for n in range(n_per_type):
            # centres uniform over the whole box, so 'random' matches the uniform-shuffle null
            i = int(rng.integers(0, 4))
            p0 = np.array([rng.uniform(0, BOX_W), rng.uniform(0, BOX_H)])
            centres = {i: (p0, 10.0)}
            for j in range(4):
                if j == i:
                    continue
                if gt == "random":
                    q = np.array([rng.uniform(0, BOX_W), rng.uniform(0, BOX_H)])
                else:
                    t = np.deg2rad(mds[gt](i, j))
                    x, y = p0 - [BOX_W / 2, BOX_H / 2]
                    q = np.array([np.cos(t) * x - np.sin(t) * y + BOX_W / 2,
                                  np.sin(t) * x + np.cos(t) * y + BOX_H / 2])
                    if not (0 <= q[0] < BOX_W and 0 <= q[1] < BOX_H):
                        continue
                centres[j] = (q, 10.0 * rng.uniform(0.6, 1.0))
            maps, comp_rates, n_spk = [], [], 0
            for c in range(4):
                lam = np.full(len(loc[c]), 0.2)
                if c in centres:
                    q, pk = centres[c]
                    d2 = ((loc[c] - q) ** 2).sum(1)
                    lam = lam + pk * np.exp(-d2 / (2 * 5.0 ** 2))
                k = rng.poisson(lam * DT)
                by, bx = blk["bins"][c]
                K = np.zeros((NY, NX)); np.add.at(K, (by, bx), k)
                maps.append(rate_map(blk["dwell"][c], K))
                comp_rates.append(k.sum() / blk["geo"]["t_comp"][c])
                n_spk += k.sum()
            n_spk += rng.poisson(0.2 * blk["geo"]["t_comp"][4])  # corridor background
            out.append(dict(cell=f"syn_{gt}_{n}", gt=gt, maps=maps, comp_rates=comp_rates,
                            mean_rate=n_spk / t_total, si=skaggs_si(maps, blk["dwell"]), n_spikes=n_spk))
    return out


# ----------------------------------------------------------------- reporting helpers
def write_csv(path, rows, fields=None):
    if not rows:
        open(path, "w").close()
        return
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def rate_summary(tests, pools, rng, label, lines, do_cell_shuffle=True):
    v = [t for t in tests if t["valid"] == 1]
    if not v:
        lines.append(f"{label}: no testable pairs")
        return None
    obs = np.mean([t["match"] for t in v])
    ch = np.mean([t["chance"] for t in v])
    su = shuffle_uniform(v, rng)
    p_u = (1 + np.sum(su >= obs)) / (1 + len(su))
    msg = (f"{label}: match {obs:.3f} (n_tests={len(v)}, cells={len(set((t['blk'], t['cell']) for t in v))}, "
           f"rats={len(set(t['rat'] for t in v))}, sessions={len(set((t['rat'], t['date']) for t in v))}); "
           f"analytic chance {ch:.3f}; uniform shuffle mean {np.nanmean(su):.3f} "
           f"[95% {np.nanpercentile(su, 2.5):.3f}, {np.nanpercentile(su, 97.5):.3f}] p={p_u:.4f}")
    res = dict(obs=obs, chance=ch, shuf_mean=float(np.nanmean(su)),
               shuf_hi=float(np.nanpercentile(su, 97.5)), n=len(v), p_u=p_u)
    if do_cell_shuffle and pools is not None:
        sc, nu = shuffle_cells(v, pools, rng)
        if nu:
            p_c = (1 + np.sum(sc >= obs)) / (1 + len(sc))
            msg += (f"; cell shuffle mean {np.nanmean(sc):.3f} [95% {np.nanpercentile(sc, 2.5):.3f}, "
                    f"{np.nanpercentile(sc, 97.5):.3f}] p={p_c:.4f} (n_donor_tests={nu})")
            res.update(cshuf_mean=float(np.nanmean(sc)), p_c=p_c)
    lines.append(msg)
    return res


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="extracted deposit root (contains G5401 ...)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-synth", type=int, default=10, help="synthetic cells per type per block")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(20171017)
    lines = []

    # ---------------- stage 1: inventory, geometry, load
    inv, geo_rows, blocks = [], [], []
    for rat, date, cfg, cells in list_traj_sessions(args.raw):
        blk = load_traj_block(rat, date, cfg, cells)
        blocks.append(blk)
        inv.append(dict(rat=rat, date=date, cfg=cfg, source="traj", n_cells=len(cells),
                        group=GROUP.get(rat, "unknown"), n_pos_mismatch=blk["n_pos_mismatch"],
                        minutes=sum(blk["geo"]["t_comp"]) / 60))
        g = blk["geo"]
        for c in range(4):
            b = g["boxes"][c]
            geo_rows.append(dict(rat=rat, date=date, cfg=cfg, comp=c + 1, cx=g["centres"][c][0],
                                 cy=g["centres"][c][1], w_px=b[1] - b[0], h_px=b[3] - b[2],
                                 theta_deg=g["theta"][c], door_low_frac=g["door_low"][c],
                                 hub_x=g.get("hub", (np.nan,))[0], hub_y=g.get("hub", (np.nan, np.nan))[1],
                                 radius=g.get("radius", np.nan),
                                 corridor_x=g["corridor_mean"][0], corridor_y=g["corridor_mean"][1],
                                 corridor_below=g.get("corridor_below", ""),
                                 frac_visited=float(blk["vis"][c].mean()), minutes=g["t_comp"][c] / 60))
    for rat, date, cfg, cellfiles in list_map_sessions(args.raw):
        blk = load_map_block(rat, date, cfg, cellfiles)
        blocks.append(blk)
        inv.append(dict(rat=rat, date=date, cfg=cfg, source="map", n_cells=len(blk["cells"]),
                        group=GROUP.get(rat, "unknown"), n_pos_mismatch=0, minutes=np.nan))
    write_csv(os.path.join(args.out, "inventory.csv"), inv)
    write_csv(os.path.join(args.out, "geometry.csv"), geo_rows)
    lines.append(f"Loaded {len(blocks)} session-layout blocks in {time.time() - t0:.1f} s")
    for rat in sorted(set(r["rat"] for r in inv)):
        rr = [r for r in inv if r["rat"] == rat]
        lines.append(f"inventory {rat} ({GROUP.get(rat, 'unknown')}, {rr[0]['source']}): "
                     f"days {len(set(r['date'] for r in rr))}, "
                     f"parallel blocks {sum(r['cfg'] == 'Parallel' for r in rr)} cells {sum(r['n_cells'] for r in rr if r['cfg'] == 'Parallel')}, "
                     f"radial blocks {sum(r['cfg'] == 'Radial' for r in rr)} cells {sum(r['n_cells'] for r in rr if r['cfg'] == 'Radial')}, "
                     f"position-file mismatches {sum(r['n_pos_mismatch'] for r in rr)}")
    mins = [r["minutes"] for r in inv if r["source"] == "traj"]
    lines.append(f"Traj session length at 50 Hz: median {np.median(mins):.1f} min, range {min(mins):.1f}-{max(mins):.1f}")

    # geometry summary
    rad = [g for g in geo_rows if g["cfg"] == "Radial"]
    for c in range(1, 5):
        th = np.deg2rad([g["theta_deg"] for g in rad if g["comp"] == c])
        z = np.exp(1j * th).mean()
        lines.append(f"Radial comp {c}: theta circular mean {np.degrees(np.angle(z)):.1f} deg, "
                     f"circular sd {np.degrees(np.sqrt(-2 * np.log(abs(z)))):.1f}, n_sessions {len(th)}")
    dth = np.array([[g["theta_deg"] for g in rad if g["comp"] == c] for c in range(1, 5)])
    adj = (dth[:-1] - dth[1:]) % 360
    lines.append(f"Radial adjacent-compartment angle (theta_c - theta_c+1): mean {adj.mean():.1f} deg, "
                 f"min {adj.min():.1f}, max {adj.max():.1f}")
    lines.append(f"Radial hub-to-centre radius: mean {np.mean([g['radius'] for g in rad]):.1f} px")
    dl = np.array([g["door_low_frac"] for g in geo_rows], float)
    lines.append(f"Door check: large-step endpoints in lowest 15% of local y, median over compartments "
                 f"{np.nanmedian(dl):.2f} (uniform expectation 0.15)")
    par = [g for g in geo_rows if g["cfg"] == "Parallel"]
    lines.append(f"Parallel: corridor below compartments in {sum(1 for g in par if g['corridor_below'] is True)}"
                 f"/{len(par)} compartment-sessions")

    # map-orientation diagnostic: unvisited fraction per row, traj vs deposited maps
    tr = np.mean([np.mean(~v, axis=1) for b in blocks if b["source"] == "traj" for v in b["vis"]], axis=0)
    mp = np.mean([np.mean(~np.isfinite(m), axis=1) for b in blocks if b["source"] == "map"
                  for c in b["cells"] for m in c["maps"]], axis=0)
    lines.append("Unvisited fraction by row (row 0 = local low y, door side), traj: "
                 + " ".join(f"{x:.2f}" for x in tr))
    lines.append("NaN fraction by row in deposited maps (G5419/G5420):           "
                 + " ".join(f"{x:.2f}" for x in mp))

    # ---------------- stage 2: synthetic validation
    vt_all, vpools = [], {}
    for bi, blk in enumerate(blocks):
        if blk["source"] != "traj":
            continue
        syn = synth_cells(blk, rng, args.n_synth)
        _, vt, vp = analyse_block(blk, bi, cells_override=syn)
        vt_all += vt
        vpools.update(vp)
    write_csv(os.path.join(args.out, "validation_tests.csv"), vt_all)
    lines.append("")
    lines.append("=== Synthetic validation (real trajectories, Poisson spikes) ===")
    # Pass rules (fixed before the run): own-mapping recovery >= 0.80 on all testable pairs;
    # 'random' ground truth not above the uniform shuffle at one-sided p < 0.05/8 (8 random checks).
    ok = True
    for thr in THRESHOLDS:
        for cfg in ("Parallel", "Radial"):
            for gt in ("trans", "rot", "random"):
                for mp_ in ("trans", "rot"):
                    sel = [t for t in vt_all if t["thr"] == thr and t["cfg"] == cfg and t["gt"] == gt
                           and t["mapping"] == mp_]
                    r = rate_summary(sel, None, rng, f"thr {thr} {cfg} GT={gt} tested={mp_}", lines,
                                     do_cell_shuffle=False)
                    seld = [t for t in sel if t.get("disc") == 1]
                    rd = rate_summary(seld, None, rng, "   discriminative subset", lines, do_cell_shuffle=False)
                    if r is None:
                        continue
                    if gt == mp_ and r["obs"] < 0.8:
                        ok = False; lines.append("   FAIL: recovery < 0.80")
                    if gt == "random" and r["p_u"] < 0.05 / 8:
                        ok = False; lines.append("   FAIL: random GT above uniform shuffle")
                    if gt != "random" and gt != mp_ and rd is not None and rd["p_u"] < 0.05:
                        lines.append("   NOTE: wrong-mapping match above shuffle on discriminative subset")
    lines.append(f"VALIDATION {'PASSED' if ok else 'FAILED'}")
    if not ok:
        finish(args, lines, t0, {})
        sys.exit(2)

    # ---------------- stage 3: real cells
    cell_rows, test_rows, pools = [], [], {}
    for bi, blk in enumerate(blocks):
        cr, tr_, pl = analyse_block(blk, bi)
        cell_rows += cr; test_rows += tr_; pools.update(pl)
    write_csv(os.path.join(args.out, "cells.csv"), cell_rows)
    write_csv(os.path.join(args.out, "tests.csv"), test_rows)

    # Harland statistic, per animal
    lines.append("")
    lines.append("=== Harland statistic: mean compartment-map Pearson r per cell (pairs with peak > 1 Hz in one or both), "
                 "averaged per animal; place cells only ===")
    animal_tab = {}
    for rat in sorted(set(r["rat"] for r in cell_rows)):
        ent = {}
        for cfg in ("Parallel", "Radial"):
            v = [r["r_peakcrit"] for r in cell_rows if r["rat"] == rat and r["cfg"] == cfg and r["place"] == 1
                 and np.isfinite(r["r_peakcrit"])]
            vm = [r["r_meancrit"] for r in cell_rows if r["rat"] == rat and r["cfg"] == cfg and r["place"] == 1
                  and np.isfinite(r["r_meancrit"])]
            ent[cfg] = (np.mean(v) if v else np.nan, len(v), np.mean(vm) if vm else np.nan, len(vm))
        animal_tab[rat] = ent
        src = "map" if rat in ("5419", "5420") else "traj"
        lines.append(f"rat {rat} ({GROUP.get(rat, 'unknown')}, {src}): parallel r {ent['Parallel'][0]:.3f} "
                     f"(n={ent['Parallel'][1]}), radial r {ent['Radial'][0]:.3f} (n={ent['Radial'][1]}); "
                     f"mean>1Hz criterion: parallel {ent['Parallel'][2]:.3f} (n={ent['Parallel'][3]}), "
                     f"radial {ent['Radial'][2]:.3f} (n={ent['Radial'][3]})")
    for grp in ("sham", "lmn", "unknown"):
        ra = [r for r in animal_tab if GROUP.get(r, "unknown") == grp]
        for cfg in ("Parallel", "Radial"):
            v = [animal_tab[r][cfg][0] for r in ra if np.isfinite(animal_tab[r][cfg][0])]
            lines.append(f"group {grp} {cfg}: mean over animals {np.mean(v) if v else np.nan:.3f} (n_animals={len(v)})")
    pr = [(animal_tab[r]["Parallel"][0], animal_tab[r]["Radial"][0]) for r in animal_tab
          if np.isfinite(animal_tab[r]["Parallel"][0]) and np.isfinite(animal_tab[r]["Radial"][0])]
    lines.append(f"Animals with parallel r > radial r: {sum(a > b for a, b in pr)}/{len(pr)}")
    # cell-level pooled (Fig S1B text: sham P .50, R .09; LMN P .47, R .29)
    for grp in ("sham", "lmn"):
        for cfg in ("Parallel", "Radial"):
            v = [r["r_peakcrit"] for r in cell_rows if r["group"] == grp and r["cfg"] == cfg and r["place"] == 1
                 and np.isfinite(r["r_peakcrit"])]
            lines.append(f"cell-pooled {grp} {cfg}: mean r {np.mean(v) if v else np.nan:.3f} (n_cells={len(v)})")

    # Fig 1B example cells
    lines.append("")
    lines.append("=== Fig. 1B example cells: ours vs paper (r = mean over peak>1Hz pairs; all-pairs r in brackets) ===")
    for rat, date, cid, ppr, pph, rpr, rph, grp in FIG1B:
        got = {r["cfg"]: r for r in cell_rows if r["rat"] == rat and r["date"] == date and r["cell"] == cid}
        if not got:
            lines.append(f"{rat} {date} {cid}: not in deposit (paper group {grp})")
            continue
        s = f"{rat} {date} {cid} ({grp}): "
        for cfg, pr_, ph_ in (("Parallel", ppr, pph), ("Radial", rpr, rph)):
            if cfg in got:
                g = got[cfg]
                s += (f"{cfg} r {g['r_peakcrit']:.2f} [{g['r_allpairs']:.2f}] peak {g['peak']:.2f} Hz "
                      f"(paper r {pr_:.2f}, {ph_:.2f} Hz); ")
        lines.append(s)

    # partner tests
    lines.append("")
    lines.append("=== Partner-position tests (main field = global peak; extra compartments with >= 1 field; "
                 f"match = extra field peak within {TOL_BINS} bin of partner) ===")
    for thr in THRESHOLDS:
        for cfg in ("Parallel", "Radial"):
            pcs = [r for r in cell_rows if r["cfg"] == cfg and r["place"] == 1]
            multi = sum(1 for r in pcs if r[f"n_field_comps_{thr}"] > 1)
            lines.append(f"thr {thr} {cfg}: place cells {len(pcs)}, with fields in > 1 compartment {multi}")
            for mp_ in ("trans", "rot", "trans_mirror"):
                sel = [t for t in test_rows if t["thr"] == thr and t["cfg"] == cfg and t["mapping"] == mp_]
                rate_summary(sel, pools, rng, f"  thr {thr} {cfg} {mp_}", lines)
            for mp_ in ("trans", "rot"):
                sel = [t for t in test_rows if t["thr"] == thr and t["cfg"] == cfg and t["mapping"] == mp_
                       and t.get("disc") == 1]
                rate_summary(sel, pools, rng, f"  thr {thr} {cfg} {mp_} discriminative subset", lines)
            if cfg == "Radial":
                for src in ("traj", "map"):
                    for mp_ in ("trans", "rot", "trans_mirror"):
                        sel = [t for t in test_rows if t["thr"] == thr and t["cfg"] == cfg and t["mapping"] == mp_
                               and t["source"] == src]
                        rate_summary(sel, pools, rng, f"    source {src} {mp_}", lines)
            for D in SCAN_DELTAS:
                sel = [t for t in test_rows if t["thr"] == thr and t["cfg"] == cfg and t["mapping"] == f"scan{D}"]
                rate_summary(sel, None, rng, f"    scan rotation {D} deg", lines, do_cell_shuffle=False)
            for grp in ("sham", "lmn", "unknown"):
                for mp_ in ("trans", "rot"):
                    sel = [t for t in test_rows if t["thr"] == thr and t["cfg"] == cfg and t["mapping"] == mp_
                           and t["group"] == grp]
                    rate_summary(sel, pools, rng, f"    group {grp} {mp_}", lines)
    # per-animal, thr 0.5
    lines.append("")
    lines.append("Per animal, thr 0.5 (match rate / analytic chance / n_tests):")
    for rat in sorted(set(t["rat"] for t in test_rows)):
        s = f"  {rat} ({GROUP.get(rat, 'unknown')}):"
        for cfg in ("Parallel", "Radial"):
            for mp_ in ("trans", "rot"):
                v = [t for t in test_rows if t["rat"] == rat and t["thr"] == 0.5 and t["cfg"] == cfg
                     and t["mapping"] == mp_ and t["valid"] == 1]
                if v:
                    s += f" {cfg[:3]}-{mp_} {np.mean([t['match'] for t in v]):.2f}/{np.mean([t['chance'] for t in v]):.2f}/{len(v)}"
        lines.append(s)
    finish(args, lines, t0, dict(n_cells_rows=len(cell_rows), n_test_rows=len(test_rows)))


def finish(args, lines, t0, extra):
    meta = dict(wall_s=time.time() - t0,
                peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                params=dict(NX=NX, NY=NY, BIN_CM=BIN_CM, DT=DT, MIN_DWELL=MIN_DWELL, SIGMA_BINS=SIGMA_BINS,
                            PEAK_MIN_HZ=PEAK_MIN_HZ, THRESHOLDS=THRESHOLDS, MIN_FIELD_BINS=MIN_FIELD_BINS,
                            TOL_BINS=TOL_BINS, N_SHUF=N_SHUF, n_synth=args.n_synth), **extra)
    lines.append("")
    lines.append(f"wall time {meta['wall_s']:.1f} s; peak RSS {meta['peak_rss_mb']:.0f} MB")
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(args.out, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=1, default=str)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
