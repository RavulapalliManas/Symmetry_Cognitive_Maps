#!/usr/bin/env python3
"""One pass over every result of the 2026-10-02 L40S session (210 networks), from the CSVs.

Reads <root>/{j1_main, j4_a2, j5_d1, j5_d3, j2_learned, j3_comp, checks}; prints mean [min, max] and n
per cell. No number is computed anywhere else; the report quotes this script's output.
usage: summarize_l40s_results.py --root ~/symm/results
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

HD = ["full", "parity", "axis", "const"]


def cat(paths):
    paths = [p for p in paths if p.exists() and p.stat().st_size > 0]
    return pd.concat([pd.read_csv(p).assign(_file=p.stem) for p in paths], ignore_index=True) if paths else pd.DataFrame()


def stat(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return f"{s.mean():.3f} [{s.min():.3f}, {s.max():.3f}] n={len(s)}" if len(s) else "-"


def table(df, by, cols, title):
    print(f"\n## {title}")
    if df.empty:
        print("  (no data)"); return
    for key, g in df.groupby(by, sort=False):
        print(f"  {key}: " + " | ".join(f"{c} {stat(g[c])}" for c in cols if c in g))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    R = Path(ap.parse_args().root).expanduser()

    pb = cat([R / "j1_main" / f"phase_block_{c}.csv" for c in ("s1", "s2", "s4")])
    table(pb, ["condition", "hd_mode"], ["phase_orbit", "phase_block", "c4_orbit", "c4_block"],
          "Phase decoding, fresh seeds (j1_main): paper's orbit scheme vs path+orbit block scheme")

    mq = cat([R / "j1_main" / f"map_quality_{c}.csv" for c in ("s1", "s2", "s4")])
    table(mq, ["condition", "hd_mode"], ["srsa_e", "srsa_c", "spatial_info", "n_place_units", "cross_seed_rho"],
          "Map quality (j1_main)")

    a2 = cat(sorted((R / "j1_main").glob("a2_*.csv")))
    table(a2, ["condition", "hd_mode"], ["frac_pass", "median_si_all"], "A2: units beating a 1,000-shift shuffle (j1_main)")

    e1 = cat(sorted((R / "j1_main" / "e1").glob("*.csv")))
    table(e1, ["hd_mode"], ["max_hidden_diff", "acc_orbit", "acc_block", "acc_mirror"],
          "E1: mirrored paths in trained C2 nets (j1_main)")

    c1 = cat(sorted((R / "j1_main" / "c1").glob("*.csv")))
    if not c1.empty:
        c1["group"] = c1["_file"].str.replace(r"_(seed_)?\d+$", "", regex=True)
        table(c1[c1["frac"] == 1.0], ["group", "readout"], ["T1_transfer_pos", "T2_transfer_goal", "T3_discriminate"],
              "C1: readouts at 100% training (R^2)")
        for f in (0.05, 0.1, 0.25):
            table(c1[(c1["frac"] == f) & (c1["readout"] == "knn")], ["group"], ["T2_transfer_goal", "T3_discriminate"],
                  f"C1: kNN readout at {int(f * 100)}% training (learning speed)")

    e4 = pd.concat([cat([R / "j1_main" / "e4_reference.csv"]), cat([R / "j2_learned" / "e4.csv"])], ignore_index=True)
    table(e4, ["hd_mode"], ["med_abs_D", "frac_neg", "consistency", "early_consistency", "late_consistency"],
          "E4: anchoring vs folding (C2 arena; j1_main references + j2_learned)")

    table(cat([R / "j2_learned" / "phase_block.csv"]), ["hd_mode"], ["phase_orbit", "phase_block"], "Learned compass phase (j2_learned)")
    table(cat([R / "j2_learned" / "map_quality.csv"]), ["hd_mode"], ["srsa_e", "spatial_info"], "Learned compass map quality")

    for j in ("j5_d1", "j5_d3"):
        table(cat(sorted((R / j).glob("map_quality_*.csv"))), ["hd_mode"], ["srsa_e", "spatial_info", "n_place_units"],
              f"E3 {j}: map quality (gate: untrained sRSA 0.24-0.26)")
        table(cat(sorted((R / j).glob("phase_block_*.csv"))), ["hd_mode"], ["phase_orbit", "phase_block"], f"E3 {j}: phase")

    table(cat([R / "j3_comp" / "compartments.csv"]), ["mode"], ["room_gen", "room_seen", "repetition", "within_r2"],
          "Two rooms, paper's readouts (j3_comp)")
    c2 = cat(sorted((R / "j3_comp" / "c2").glob("*[0-9].csv")))
    if not c2.empty:
        table(c2, ["code", "mode"], ["auc_cross_final", "auc_within_final", "eps_to_crit_cross", "eps_to_crit_within"],
              "C2: TD value readout (cross = room A goal vs room B partner; within = positive control)")
        print("  eps_to_crit_cross reached: " + ", ".join(
            f"{k}: {g['eps_to_crit_cross'].notna().sum()}/{len(g)}" for k, g in c2.groupby(['code', 'mode'])))

    rb = cat(sorted((R / "checks" / "room_block").glob("*.csv")))
    table(rb, ["mode"], ["gen", "seen", "path_logit", "path_knn", "block_logit", "path_logit_dwell_0_2",
                         "path_logit_dwell_3_9", "path_logit_dwell_10_99"], "Room decoding with whole paths held out")

    gt = cat(sorted((R / "checks" / "group_transfer").glob("*.csv")))
    if not gt.empty:
        gt["arena"] = gt["condition"]
        cols = [c for c in ("transfer_0", "transfer_1", "transfer_2", "transfer_3", "leak_1", "leak_2", "leak_3") if c in gt]
        table(gt, ["arena", "hd_mode"], cols, "Group-graded generalization (c1_group_transfer.py; paths and orbits held out)")

    c2v = cat(sorted((R / "checks" / "c2v2").glob("*[0-9].csv")))
    table(c2v, ["code", "mode"], ["auc_cross_final", "auc_within_final", "leak_final", "leak_max",
                                  "auc_cross_dwell_0_2", "auc_cross_dwell_3_9", "auc_cross_dwell_10_99"],
          "C2 v2: value leakage into room B; cross AUC by steps since entry (cell-stratified)")

    b1 = cat(sorted((R / "j4_a2").glob("phase_block_*.csv")))
    table(b1, ["hd_mode"], ["phase_orbit", "phase_block"], "Annulus (j4_a2): phase")


if __name__ == "__main__":
    main()
