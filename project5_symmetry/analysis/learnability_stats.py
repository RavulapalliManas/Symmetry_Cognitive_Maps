#!/usr/bin/env python3
"""Every number of the Results section "What the fold makes learnable", from the CSVs of
c1_group_transfer.py, c2_td_discrimination.py (plain, --mask-room-b, --lesion-p) and spectral_learning.py.

Prints mean [min, max] and n per cell, and the tests the text quotes (exact Mann-Whitney between
arrangements, exact Wilcoxon within network). Peak memory: a few MB.
usage: learnability_stats.py --results ~/symm/results
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def cat(paths):
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)


def s(x):
    x = pd.to_numeric(pd.Series(x), errors="coerce").dropna()
    return f"{x.mean():.3f} [{x.min():.3f}, {x.max():.3f}] n={len(x)}"


def mw(a, b):
    return stats.mannwhitneyu(a, b, alternative="two-sided", method="exact").pvalue


def wil(x):
    return stats.wilcoxon(x, method="exact").pvalue


def drop(curve_file):
    c = pd.read_csv(curve_file)
    return float(c.auc_within.max() - c.auc_within.iloc[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    R = Path(ap.parse_args().results).expanduser()
    C = R / "checks"

    print("## A. Goal leak into each copy (c1_group_transfer; paths and orbits held out)")
    gt = cat(sorted((C / "group_transfer").glob("*.csv")))
    for (cond, hd), g in gt.groupby(["condition", "hd_mode"]):
        ks = [k for k in (1, 2, 3) if f"leak_{k}" in g and g[f"leak_{k}"].notna().any()]
        print(f"  {cond} {hd}: " + " | ".join(f"leak_{k} {s(g[f'leak_{k}'])}" for k in ks))

    print("\n## B. TD value readout on frozen two-room codes (c2v2, unmasked)")
    v2 = cat(sorted(p for p in (C / "c2v2").glob("*.csv") if not p.stem.endswith("_curve")))
    for (code, mode), g in v2.groupby(["code", "mode"]):
        reached = int(pd.to_numeric(g.eps_to_crit_cross, errors="coerce").notna().sum())
        print(f"  {code} {mode}: cross {s(g.auc_cross_final)} | within {s(g.auc_within_final)} | "
              f"leak {s(g.leak_final)} | eps_to_crit_cross {s(g.eps_to_crit_cross)} reached {reached}/{len(g)}")

    print("\n## C. Interference: within-room AUC peak minus final (c2v2 unmasked vs c2_maskB masked)")
    rows = []
    for d, mask in (("c2v2", 0), ("c2_maskB", 1)):
        for f in sorted((C / d).glob("net_*_curve.csv")):
            mode, seed = f.stem.split("_")[1], int(f.stem.split("_")[3])
            rows.append({"mode": mode, "seed": seed, "mask": mask, "drop": drop(f)})
    dr = pd.DataFrame(rows)
    for (mode, mask), g in dr.groupby(["mode", "mask"]):
        print(f"  {mode} mask={mask}: drop {s(g['drop'])}")
    piv = dr.pivot_table(index=["mode", "seed"], columns="mask", values="drop")
    for mode in ("translation", "rotation"):
        p = piv.loc[mode]
        d = p[0] - p[1]
        print(f"  {mode}: unmasked - masked {d.mean():.4f} ({int((d > 0).sum())}/{len(d)} positive) "
              f"Wilcoxon p={wil(d):.3g}")
    un = dr[dr["mask"] == 0]
    print(f"  unmasked drop translation vs rotation: Mann-Whitney p="
          f"{mw(un[un['mode'] == 'translation']['drop'], un[un['mode'] == 'rotation']['drop']):.3g}")
    nets = v2[v2.code == "network"]
    print(f"  final within AUC translation vs rotation: Mann-Whitney p="
          f"{mw(nets[nets['mode'] == 'translation'].auc_within_final, nets[nets['mode'] == 'rotation'].auc_within_final):.3g}")
    mk = cat(sorted(p for p in (C / "c2_maskB").glob("*.csv") if not p.stem.endswith("_curve")))
    for mode, g in mk.groupby("mode"):
        print(f"  masked {mode}: within {s(g.auc_within_final)} | cross {s(g.auc_cross_final)} | leak {s(g.leak_final)}")

    print("\n## D. Test-time head-direction lesion ('silence' on a fraction p of steps; c2_lesion)")
    le = []
    for f in sorted((C / "c2_lesion").glob("*.csv")):
        if f.stem.endswith("_curve"):
            continue
        r = pd.read_csv(f)
        r["dose"] = float(f.stem.split("_p")[-1])
        le.append(r)
    le = pd.concat(le, ignore_index=True)
    base = nets.set_index(["mode", "seed"])
    for (mode, dose), g in le.groupby(["mode", "dose"]):
        reached = int(pd.to_numeric(g.eps_to_crit_cross, errors="coerce").notna().sum())
        d = g.set_index("seed").auc_cross_final - base.loc[mode].auc_cross_final.reindex(g.seed).values
        print(f"  {mode} p={dose}: cross {s(g.auc_cross_final)} reached {reached}/{len(g)} | within "
              f"{s(g.auc_within_final)} | leak {s(g.leak_final)} | change in cross {d.mean():+.3f}")
    for dose in sorted(le.dose.unique()):
        eff = {}
        for mode in ("rotation", "translation"):
            g = le[(le["mode"] == mode) & (le.dose == dose)].set_index("seed")
            eff[mode] = (base.loc[mode].auc_cross_final.reindex(g.index) - g.auc_cross_final)
        print(f"  dose {dose}: lesion effect on cross AUC, rotation {eff['rotation'].mean():.3f} vs translation "
              f"{eff['translation'].mean():.3f}; interaction Mann-Whitney p={mw(eff['rotation'], eff['translation']):.3g}")

    print("\n## E. Kernel theory (spectral_learning; nothing fitted)")
    fits = cat(sorted((C / "spectral").glob("fits_*.csv")))
    tr = fits[fits.kind == "trained"]
    for lam, g in tr.groupby("lam_rel"):
        print(f"  trained fits lam_rel={lam}: passed {int(g.passed.sum())}/{len(g)}")
        for tgt, h in g.groupby("target"):
            print(f"    target {tgt}: passed {int(h.passed.sum())}/{len(h)} | err theory {h.err_theory.mean():.3f}"
                  f" | min-shuffle err {h.err_shuf_min.mean():.3f}")
    tp = pd.read_csv(C / "spectral" / "td_pass.csv")
    print("  TD fixed point vs measured value leak:")
    for _, r in tp[(tp.quantity == "leak") & (tp.predictor == "fp")].iterrows():
        print(f"    {r['mode']} mask={r.mask_b}: predicted {r.pred_mean:.3f} measured {r.meas_mean:.3f} "
              f"(n={r.n}) passed={r.passed}")
    td = cat(sorted((C / "spectral").glob("td_net_*.csv")))
    for (mode, mask), g in td.groupby(["mode", "mask_b"]):
        print(f"    fixed-point goal value {mode} mask={mask}: {s(g.fp_V_goalA)}")


if __name__ == "__main__":
    main()
