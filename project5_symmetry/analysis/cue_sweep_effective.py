#!/usr/bin/env python3
"""The paper's graded-cue sweep (Report/data/weakbreak_snr.csv) restated by the cue the networks TRAINED on.

Training stored views as uint8 (training/dataset.py, PackedTrajectoryStore: round(obs * 255)), so the
room-B tint was rounded to a multiple of 1/255 during training; evaluation used the float tint. The
effective training d' is d' * round(255 * tint) / (255 * tint).

Prints, from the CSV only: per effective level the mean of each readout (n counted); Spearman rho of each
readout against effective and nominal d' (n = 64); for each rounding pair (two nominal levels, one
effective level) the paired difference higher-minus-lower nominal by seed (exact Wilcoxon signed-rank),
which can only come from the unrounded test-time tint. Peak memory: a few KB.
usage: cue_sweep_effective.py --csv Report/data/weakbreak_snr.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import stats

READOUTS = ["room_gen", "room_seen", "repetition", "rate_asymmetry"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    d = pd.read_csv(ap.parse_args().csv)
    q = np.round(255 * d.tint)
    d["d_eff"] = np.where(d.tint > 0, d.d_prime * q / (255 * d.tint.where(d.tint > 0, 1)), 0.0).round(3)
    print(f"rows {len(d)}; nominal -> effective:")
    for (dn, de), g in d.groupby(["d_prime", "d_eff"]):
        print(f"  d' {dn:.3f} (255*tint = {255 * g.tint.iloc[0]:.2f}) -> {de:.3f}  n={len(g)}")

    print("\n## Means by effective level")
    for de, g in d.groupby("d_eff"):
        print(f"  d'_eff {de:.3f} n={len(g)}: " + " | ".join(f"{c} {g[c].mean():.3f}" for c in READOUTS))

    print("\n## Spearman rho against effective and nominal d' (n = %d)" % len(d))
    for c in READOUTS:
        re_, pe = stats.spearmanr(d.d_eff, d[c])
        rn, pn = stats.spearmanr(d.d_prime, d[c])
        print(f"  {c}: effective rho {re_:.2f} p={pe:.2g} | nominal rho {rn:.2f} p={pn:.2g}")

    print("\n## Rounding pairs: higher minus lower nominal level, paired by seed (exact Wilcoxon)")
    for de, g in d.groupby("d_eff"):
        lv = sorted(g.d_prime.unique())
        if len(lv) != 2:
            continue
        lo = g[g.d_prime == lv[0]].set_index("seed")
        hi = g[g.d_prime == lv[1]].set_index("seed")
        s = lo.index.intersection(hi.index)
        for c in ("room_gen", "room_seen"):
            diff = hi.loc[s, c] - lo.loc[s, c]
            p = stats.wilcoxon(diff, method="exact").pvalue
            print(f"  d'_eff {de:.3f} ({lv[0]:.2f} vs {lv[1]:.2f}) {c}: mean diff {diff.mean():+.4f} "
                  f"({(diff > 0).sum()}/{len(diff)} positive) p={p:.3g}")

    print("\n## Endpoints: room_gen at nominal d' 0 vs 3 (exact Mann-Whitney, as in the paper)")
    a, b = d[d.d_prime == d.d_prime.min()].room_gen, d[d.d_prime == d.d_prime.max()].room_gen
    print(f"  {a.mean():.3f} (n={len(a)}) vs {b.mean():.3f} (n={len(b)}): "
          f"p={stats.mannwhitneyu(a, b, alternative='two-sided', method='exact').pvalue:.3g}")
    z = d[d.d_prime == 0]
    for c in ("room_gen", "room_seen"):
        print(f"  d'=0 {c} {z[c].mean():.3f} vs 0.5: exact Wilcoxon p="
              f"{stats.wilcoxon(z[c] - 0.5, method='exact').pvalue:.3g} n={len(z)}")


if __name__ == "__main__":
    main()
