#!/usr/bin/env python3
"""Statistics quoted in the batch-3 manuscript edits (phase and C4 tables, matched-pair test, floors).

Reads the fresh-seed (j1_main) CSVs only; prints every number the text uses. Peak memory: a few KB.
usage: batch3_phase_stats.py --root ~/symm/results
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from scipy import stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    R = Path(ap.parse_args().root).expanduser()
    pb = pd.concat([pd.read_csv(R / "j1_main" / f"phase_block_{c}.csv") for c in ("s1", "s2", "s4")],
                   ignore_index=True)

    print("## Table cells: mean phase_block (and c4_block in s4), n counted from rows")
    for (c, m), g in pb.groupby(["condition", "hd_mode"], sort=False):
        line = f"  {c} {m}: phase_block {g.phase_block.mean():.3f} n={len(g)}"
        if c == "s4":
            line += f" | c4_block {g.c4_block.mean():.3f} n={g.c4_block.notna().sum()}"
        print(line)

    print("\n## Matched pair: parity vs axis, phase_block, two-sided exact Mann-Whitney (as in Methods); Bonferroni x3")
    for c in ("s1", "s2", "s4"):
        p_ = pb[(pb.condition == c) & (pb.hd_mode == "parity")].phase_block
        a_ = pb[(pb.condition == c) & (pb.hd_mode == "axis")].phase_block
        u, p = stats.mannwhitneyu(p_, a_, alternative="two-sided", method="exact")
        print(f"  {c}: parity {p_.mean():.3f} (n={len(p_)}) axis {a_.mean():.3f} (n={len(a_)}) "
              f"diff {p_.mean() - a_.mean():.3f} U={u:.0f} p={p:.2g} bonf={min(1, 3 * p):.2g}")

    print("\n## One-sample t-tests against the group floor")
    for c, m, col, mu in [("s2", "axis", "phase_block", 0.5), ("s2", "const", "phase_block", 0.5),
                          ("s4", "axis", "phase_block", 0.5), ("s4", "const", "phase_block", 0.5),
                          ("s4", "const", "c4_block", 0.25), ("s4", "axis", "c4_block", 0.5)]:
        x = pb[(pb.condition == c) & (pb.hd_mode == m)][col].dropna()
        t, p = stats.ttest_1samp(x, mu)
        print(f"  {c} {m} {col} vs {mu}: mean {x.mean():.3f} t({len(x) - 1})={t:.2f} p={p:.3g}")

    print("\n## Orbit-held-out decoder (paper's original scheme) on the same fresh seeds")
    for (c, m), g in pb.groupby(["condition", "hd_mode"], sort=False):
        if m in ("axis", "const"):
            print(f"  {c} {m}: phase_orbit {g.phase_orbit.mean():.3f} n={len(g)}")

    # Predicted column of Table tab:bound: bound = d + (1 - d) / 2 for distinguishable fraction d.
    dist = {("s1", "full"): 1.0, ("s1", "parity"): 1.0, ("s1", "axis"): 0.934, ("s1", "const"): 0.934,
            ("s2", "full"): 1.0, ("s2", "parity"): 1.0, ("s2", "axis"): 0.0, ("s2", "const"): 0.0,
            ("s4", "full"): 1.0, ("s4", "parity"): 1.0, ("s4", "axis"): 0.0, ("s4", "const"): 0.0}
    cell = pb.groupby(["condition", "hd_mode"]).phase_block.mean()
    err = [abs(cell[k] - (d + (1 - d) / 2)) for k, d in dist.items()]
    print(f"\n## Bound table: mean |measured - predicted| over {len(err)} cells = {sum(err) / len(err):.3f}")

    lc = pd.concat([pd.read_csv(p) for p in sorted((R / "j2_learned").glob("phase_block*.csv"))], ignore_index=True)
    for (c, m), g in lc.groupby(["condition", "hd_mode"], sort=False):
        print(f"\n## Learned compass (j2_learned) {c} {m}: phase_orbit {g.phase_orbit.mean():.3f} "
              f"phase_block {g.phase_block.mean():.3f} n={len(g)}")

    e1 = pd.concat([pd.read_csv(p) for p in sorted((R / "j1_main" / "e1").glob("*.csv"))], ignore_index=True)
    print("\n## Mirror identity, trained C2 networks (max |h - h_mirror|)")
    for m, g in e1.groupby("hd_mode", sort=False):
        print(f"  {m}: max_hidden_diff max {g.max_hidden_diff.max():.3f} n={len(g)}")


if __name__ == "__main__":
    main()
