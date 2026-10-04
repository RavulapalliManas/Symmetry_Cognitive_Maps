#!/usr/bin/env python3
"""Numbers for the 2026-10-04 rewrite that the earlier stats scripts do not print: the spectrum of the code
(variance that differs between symmetry-related positions, effective dimension, target alignment), sample
efficiency (P*, gain from imposing invariance), blind closed-loop navigation (u1b), the annulus arena, the
GRU trained with a five-step rollout (L1b), and the time course of value carried into room B.

Reads per-network CSVs only; prints mean [min, max] and n per cell. With --export <dir> it also writes the
source tables used by the paper's figures and Report/data. Peak memory: a few MB.
usage: learning_physics_stats.py --results ~/symm/results [--export ~/symm/scratch/rd]
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import pandas as pd
from scipy import stats

HD = ["full", "parity", "axis", "const"]


def s(x, d=3):
    x = pd.to_numeric(pd.Series(x), errors="coerce").dropna()
    return f"{x.mean():.{d}f} [{x.min():.{d}f}, {x.max():.{d}f}] n={len(x)}"


def mw(a, b):
    return stats.mannwhitneyu(a, b, alternative="two-sided", method="exact").pvalue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--export", default=None)
    a = ap.parse_args()
    R = Path(a.results).expanduser()
    C = R / "checks"
    out = Path(a.export).expanduser() if a.export else None

    sp = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(C / "spectral" / "spectra_*.csv")))],
                   ignore_index=True)
    sp = sp[sp.sym == 0]
    print("## 1. Spectrum of the code (cell-mean states; trained networks; sym = 0)")
    print("   frac = share of centred variance that differs between positions in one orbit (cross-half estimate);")
    print("   eff_dim = participation ratio; C_inv_10 = share of the invariant goal's power in the top 10 modes")
    for (arena, group), g in sp[sp.kind == "trained"].groupby(["arena", "group"]):
        for hd in HD:
            h = g[g.hd == hd]
            if len(h):
                print(f"  {arena} group {group} {hd}: frac {s(h.frac_nontriv_cen_xhalf, 4)} | eff_dim {s(h.eff_dim, 2)}"
                      f" | C_inv_10 {s(h.C_inv_10)}")
    u = sp[sp.kind == "untrained"]
    for (arena, group, hd), h in u.groupby(["arena", "group", "hd"]):
        print(f"  untrained {arena} group {group} {hd}: frac {s(h.frac_nontriv_cen_xhalf, 4)}")

    fits = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(C / "spectral" / "fits_*.csv")))],
                     ignore_index=True)
    f = fits[(fits.lam_rel == 0.001) & (fits.sym == 0) & (fits.kind == "trained")]
    print("\n## 2. Sample efficiency: P* = training cells needed for relative error 0.1 (ridge 1e-3); E at P = 16")
    for (arena, group, target), g in f.groupby(["arena", "group", "target"]):
        for hd in HD:
            h = g[g.hd == hd]
            reached = int(h["Pstar_meas_0.1"].notna().sum())
            print(f"  {arena} {group} {target} {hd}: P* measured {s(h['Pstar_meas_0.1'], 1)} (reached {reached}/{len(h)})"
                  f" | P* theory {s(h['Pstar_th_0.1'], 1)} | E16 measured {s(h.Emeas_P16)} theory {s(h.Eth_P16)}")
    g2 = f[(f.arena == "s2") & (f.target == "inv")]
    print(f"  s2 inv: axis vs full P* exact MW p={mw(g2[g2.hd == 'axis']['Pstar_meas_0.1'], g2[g2.hd == 'full']['Pstar_meas_0.1']):.3g}"
          f" | const vs full p={mw(g2[g2.hd == 'const']['Pstar_meas_0.1'], g2[g2.hd == 'full']['Pstar_meas_0.1']):.3g}")

    gain = pd.read_csv(C / "spectral" / "gain_per_code.csv")
    gain = gain[(gain.lam_rel == 0.001) & (gain.kind == "trained")]
    print("\n## 3. Gain from imposing invariance by hand (orbit-averaged code): P*(code) / P*(averaged code), invariant goal")
    for (arena, group), g in gain.groupby(["arena", "group"]):
        for hd in HD:
            h = g[g.hd == hd]
            print(f"  {arena} {group} {hd}: measured {s(h['gain_meas_0.1'])} | theory {s(h['gain_th_0.1'])}")

    u1 = pd.read_csv(C / "u1b" / "u1b_networks_single.csv")
    print("\n## 4. Blind closed-loop navigation (views blanked on 5 of every 6 steps): share of trials ending at")
    print("   the goal (f_true), at its images (f_90, f_180, f_270), or nowhere (f_none)")
    for (arena, kind, hd), g in u1.groupby(["arena", "kind", "hd_mode"]):
        print(f"  {arena} {kind} {hd}: true {s(g.f_true)} | 180 {s(g.f_180)} | 90 {g.f_90.mean():.3f} | 270 {g.f_270.mean():.3f}"
              f" | none {g.f_none.mean():.3f}")
    for arena in ("s2", "s4"):
        t = u1[(u1.arena == arena) & (u1.kind == "trained") & (u1.hd_mode == "full")].f_true
        v = u1[(u1.arena == arena) & (u1.kind == "untrained")].f_true
        print(f"  {arena}: trained full vs untrained exact MW p={mw(t, v):.3g} (n={len(t)}, {len(v)})")
    up = pd.read_csv(C / "u1b" / "u1b_networks_pair.csv")
    for (arena, hd, design), g in up[up.kind == "trained"].groupby(["arena", "hd_mode", "design"]):
        print(f"  pair {arena} {hd} {design}: both reached {g.f_both.mean():.3f} | matched {s(g.matched)} | offset2 {s(g.offset2)}")

    an = pd.concat([pd.read_csv(p) for p in sorted((R / "j4_a2").glob("phase_block_*.csv"))], ignore_index=True)
    print("\n## 5. Annulus with a half-turn-symmetric layout (j4_a2): disambiguation accuracy, paths and orbits held out")
    for hd in HD:
        print(f"  {hd}: {s(an[an.hd_mode == hd].phase_block)}")
    print(f"  parity vs axis exact MW p={mw(an[an.hd_mode == 'parity'].phase_block, an[an.hd_mode == 'axis'].phase_block):.3g}")

    b = C / "L1" / "L1b"
    pb = pd.concat([pd.read_csv(p) for p in sorted((b / "pb").glob("*.csv"))], ignore_index=True)
    c1 = pd.concat([pd.read_csv(p) for p in sorted((b / "c1").glob("*.csv"))], ignore_index=True)
    e1 = pd.concat([pd.read_csv(p) for p in sorted((b / "e1").glob("*.csv"))], ignore_index=True)
    print("\n## 6. GRU trained with a five-step rollout (L1b)")
    for hd in HD:
        print(f"  {hd}: accuracy {s(pb[pb.hd_mode == hd].phase_block)} | carried {s(c1[c1.hd_mode == hd].leak_1)}")
    inv = e1[e1.hd_mode.isin(["axis", "const"])]
    print(f"  axis/const mirrored-state difference max {inv.max_hidden_diff.max()} (n={len(inv)})")
    l1 = pd.read_csv(C / "L1" / "l1_networks.csv")
    g = l1[(l1.arch == "gru") & (l1.trained == "trained") & (l1.hd_mode == "parity")].sort_values("seed")
    par = pb[pb.hd_mode == "parity"].sort_values("seed")
    d = par.phase_block.values - g.phase_block.values
    print(f"  parity, five-step minus next-step GRU (paired seeds): {d.mean():+.3f}, {(d > 0).sum()}/{len(d)} positive,"
          f" exact Wilcoxon p={stats.wilcoxon(d, method='exact').pvalue:.3g}; seeds >= 0.93: {(par.phase_block >= 0.93).sum()}/5")

    print("\n## 7. Time course of the goal value carried into room B (c2v2 curves; median over networks)")
    cur = []
    for cond, d_ in (("unmasked", "c2v2"), ("masked", "c2_maskB")):
        for p in sorted((C / d_).glob("net_*_curve.csv")):
            c = pd.read_csv(p)
            c["condition"] = cond
            cur.append(c)
    cur = pd.concat(cur, ignore_index=True)
    un = cur[cur.condition == "unmasked"]
    for mode, g in un.groupby("mode"):
        med = g.groupby("episodes").leak.median()
        print(f"  {mode}: " + ", ".join(f"ep {e}: {med[e]:.3f}" for e in (2, 3, 5, 12, 200, 1000) if e in med.index))

    if out:
        out.mkdir(parents=True, exist_ok=True)
        sp.drop(columns=["n_states", "min_count"], errors="ignore").to_csv(out / "kernel_spectra.csv", index=False)
        gain.to_csv(out / "kernel_invariance_gain.csv", index=False)
        cv = pd.read_csv(C / "spectral" / "curves_s2.csv")
        cv[(cv.kind == "trained") & (cv.sym == 0) & (cv.lam_rel == 0.001)].to_csv(out / "kernel_learning_curves_s2.csv", index=False)
        cur.to_csv(out / "td_value_curves.csv", index=False)
        u1.drop(columns=["path"]).to_csv(out / "blind_navigation.csv", index=False)
        up.drop(columns=["path"]).to_csv(out / "blind_navigation_pair.csv", index=False)
        an.drop(columns=["path"]).to_csv(out / "annulus_phase.csv", index=False)
        e1["seed"] = e1.network.str.extract(r"seed_(\d+)")[0].astype(int)
        k5 = pb.drop(columns=["path"]).merge(c1[["hd_mode", "seed", "leak_1"]], on=["hd_mode", "seed"]).merge(
            e1[["hd_mode", "seed", "max_hidden_diff", "acc_mirror"]], on=["hd_mode", "seed"])
        k5.to_csv(out / "gru_five_step.csv", index=False)
        print(f"\nexported to {out}")


if __name__ == "__main__":
    main()
