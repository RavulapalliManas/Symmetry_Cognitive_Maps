#!/usr/bin/env python3
"""Summaries quoted in batch 4: the C4-arena mirror identity (e1_mirror_test.py --cond s4) and the two-room
entry-bin control (room_dwell_control.py). Reads CSVs only; peak memory a few KB.
usage: batch4_controls_summary.py --checks ~/symm/results/checks
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from scipy import stats


def wil(x):
    return stats.wilcoxon(x, method="exact").pvalue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", required=True)
    R = Path(ap.parse_args().checks).expanduser()

    e = pd.concat([pd.read_csv(p) for p in sorted((R / "e1_s4").glob("*.csv"))], ignore_index=True)
    print("## E1 mirror identity, C4 arena (half-turn image), replicate sweep")
    for m, g in e.groupby("hd_mode"):
        print(f"  {m}: n={len(g)} max view diff {g.max_view_diff.max()} max action diff {g.max_act_diff.max()} "
              f"max hidden diff {g.max_hidden_diff.max():.3f} | acc_block {g.acc_block.mean():.3f} "
              f"acc_mirror {g.acc_mirror.mean():.3f}")

    d = pd.concat([pd.read_csv(p) for p in sorted((R / "room_dwell").glob("translation_seed_*.csv"))],
                  ignore_index=True)
    print("\n## Entry-bin control, translation rooms, paths held out (Wilcoxon against 0.5, exact)")
    for code, g in d.groupby("code"):
        print(f"  {code}: n={len(g)}; entry-bin stratified states {g.n_0_2_strat.min()}-{g.n_0_2_strat.max()}")
        for c in ["path_logit", "dwell_0_2_raw", "dwell_0_2_strat", "dwell_3_9_strat", "dwell_10_99_strat"]:
            x = g[c]
            print(f"    {c}: {x.mean():.3f} [{x.min():.3f}, {x.max():.3f}] p={wil(x - 0.5):.3g}")
        print(f"    cellmix_0_2 (mean |P(room A | cell) - 0.5|): {g.cellmix_0_2.mean():.3f}")
    net = d[d.code == "network"].set_index("seed")
    mem = d[d.code == "memoryless"].set_index("seed")
    diff = net.dwell_0_2_strat - mem.dwell_0_2_strat
    print(f"  network minus memoryless, entry bin, stratified: {diff.mean():.3f} "
          f"({int((diff > 0).sum())}/{len(diff)} positive, p={wil(diff):.3g})")


if __name__ == "__main__":
    main()
