#!/usr/bin/env python3
"""Summaries for L4 (anchoring) and L5 (slow context): per-group mean [min, max] (n), paired
slow-minus-control differences, and per-network verdicts under the declared decision rules.

Inputs (one row per network, written by l4_e4_eval.py, l4_u1b_eval.py, l5_room_eval.py):
  L4/e4/*.csv, L4/u1b/*_single.csv, L4/u1b/*_pair.csv, L5/room/*.csv
Outputs: L4/L4_e4_summary.csv, L4/L4_e4_networks.csv, L4/L4_u1b_summary.csv, L5/L5_room_summary.csv,
         L5/L5_room_networks.csv, L5/L5_paired.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def read(paths):
    rows = []
    for p in sorted(paths):
        with open(p) as f:
            rows += list(csv.DictReader(f))
    return rows


def fl(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def write(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def agg(rows, group, keys):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[g] for g in group), []).append(r)
    out = []
    for gk, rs in sorted(groups.items()):
        row = dict(zip(group, gk), n=len(rs), seeds=" ".join(sorted(str(r.get("seed", "")) for r in rs)))
        for k in keys:
            v = np.array([fl(r.get(k)) for r in rs])
            v = v[np.isfinite(v)]
            row[k] = (f"{v.mean():.4f} [{v.min():.4f}, {v.max():.4f}] (n={len(v)})" if len(v) else "")
            row[k + "_mean"] = round(float(v.mean()), 4) if len(v) else ""
        out.append(row)
    return out


def verdict_e4(r):
    c, f = fl(r["res_consistency"]), fl(r["res_frac_neg"])
    if c >= 0.90 and 0.30 <= f <= 0.70:
        return "anchoring"
    if c >= 0.90 and f < 0.10:
        return "fixed"
    if c <= 0.65:
        return "fold"
    return "intermediate"


def tag(path):
    p = Path(path)
    parts = p.parts
    if "L4_anchoring" in parts:
        return parts[parts.index("L4_anchoring") + 1], p.stem
    for name in ("j2_learned", "j1_main"):
        if name in parts:
            return f"ref_{parts[parts.index(name) + 2]}", p.stem
    return "other", p.stem


def l4(root):
    e4 = read((root / "L4" / "e4").glob("*.csv"))
    for r in e4:
        r["group"] = tag(r["path"])[0] + ("" if r.get("step", "final") in ("final", "") else f"@{r['step']}")
        r["verdict"] = verdict_e4(r)
    keys = ["consistency", "frac_neg", "med_abs_D", "res_consistency", "res_frac_neg", "res_med_abs_D",
            "res_early_consistency", "res_late_consistency", "follow", "follow_null95", "res_follow",
            "res_follow_null95", "dcos", "res_dcos"]
    summ = agg(e4, ("group",), keys)
    for s in summ:
        vs = [r["verdict"] for r in e4 if r["group"] == s["group"]]
        s["verdicts"] = " ".join(f"{v}:{vs.count(v)}" for v in sorted(set(vs)))
        fo = [r for r in e4 if r["group"] == s["group"] and r["res_follow"] not in ("", None)]
        s["n_res_follow_above_null95"] = sum(fl(r["res_follow"]) > fl(r["res_follow_null95"]) for r in fo)
    write(root / "L4" / "L4_e4_networks.csv", e4)
    write(root / "L4" / "L4_e4_summary.csv", summ)
    single = read((root / "L4" / "u1b").glob("*_single.csv"))
    pair = read((root / "L4" / "u1b").glob("*_pair.csv"))
    for r in single + pair:
        r["group"] = tag(r["path"])[0]
        r["test"] = r.get("design", "single") or "single"
        r["above_null95"] = int(fl(r.get("frame_follow")) > fl(r.get("frame_follow_null95")))
    keys = ["acc_set", "f_true", "f_180", "f_none", "f_both", "matched", "offset2", "frame_follow",
            "frame_follow_null95", "above_null95", "n_frame"]
    write(root / "L4" / "L4_u1b_summary.csv", agg(single + pair, ("group", "test"), keys))


def l5(root):
    rows = read((root / "L5" / "room").glob("*.csv"))
    for r in rows:
        r["group"] = f"{r['mode']}/{r['arm']}@{r['step']}"
    keys = ["repetition", "gen", "seen", "path_logit", "path_knn", "block_logit",
            "path_logit_dwell_0_2", "path_logit_dwell_3_9", "path_logit_dwell_10_99",
            "path_logit_dwell_10_29", "path_logit_dwell_30_59", "path_logit_dwell_60_99",
            "bal_dwell_0_2", "bal_dwell_3_9", "bal_dwell_10_99",
            "units0_99_dwell_0_2", "units0_99_dwell_3_9", "units0_99_dwell_10_99",
            "units100_199_dwell_0_2", "units100_199_dwell_3_9", "units100_199_dwell_10_99",
            "n_dwell_0_2", "n_dwell_10_99"]
    write(root / "L5" / "L5_room_networks.csv", rows)
    write(root / "L5" / "L5_room_summary.csv", agg(rows, ("group",), keys))
    by = {(r["mode"], r["arm"], r["step"], r["seed"]): r for r in rows}
    paired = []
    for (mode, arm, step, seed), r in sorted(by.items()):
        if arm != "slow" or (mode, "control", step, seed) not in by:
            continue
        c = by[(mode, "control", step, seed)]
        row = {"mode": mode, "step": step, "seed": seed}
        for k in keys:
            if not k.startswith("n_"):
                row[f"d_{k}"] = round(fl(r[k]) - fl(c[k]), 4)
        paired.append(row)
    write(root / "L5" / "L5_paired.csv", paired)
    summ = []
    groups = {}
    for p in paired:
        groups.setdefault((p["mode"], p["step"]), []).append(p)
    for (mode, step), ps in sorted(groups.items()):
        row = {"mode": mode, "step": step, "n_pairs": len(ps)}
        for k in [k for k in ps[0] if k.startswith("d_")]:
            v = np.array([fl(p[k]) for p in ps])
            row[k] = f"{v.mean():+.4f} [{v.min():+.4f}, {v.max():+.4f}] pos={int((v > 0).sum())}/{len(v)}"
        summ.append(row)
    write(root / "L5" / "L5_paired_summary.csv", summ)


def losses(runs, out):
    """Final training loss per network: mean of the last 10 logged values (every 200 steps)."""
    import json
    rows = []
    for p in sorted(Path(runs).rglob("training_log.json")):
        d = json.load(open(p))
        rel = p.parent.relative_to(runs).parts
        rows.append({"group": "/".join(rel[:-1]), "seed": rel[-1], "final_loss": round(float(np.mean(d["loss"][-10:])), 6),
                     "last_step": d["steps"][-1]})
    write(out, rows)
    write(Path(str(out).replace(".csv", "_summary.csv")), agg(rows, ("group",), ["final_loss"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path.home() / "symm" / "results" / "checks"))
    ap.add_argument("--runs", default=str(Path.home() / "symm" / "runs_l40s"))
    ap.add_argument("--which", nargs="+", default=["l4", "l5"])
    a = ap.parse_args()
    root = Path(a.root)
    if "l4" in a.which:
        l4(root)
        if (Path(a.runs) / "L4_anchoring").exists():
            losses(Path(a.runs) / "L4_anchoring", root / "L4" / "L4_losses.csv")
    if "l5" in a.which:
        l5(root)
        if (Path(a.runs) / "L5_slowctx").exists():
            losses(Path(a.runs) / "L5_slowctx", root / "L5" / "L5_losses.csv")


if __name__ == "__main__":
    main()
