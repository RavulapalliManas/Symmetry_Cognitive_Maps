#!/usr/bin/env python3
"""Cosyne 2027 Figure 2, drawn at print size.

(a) Twin decoding for the two one-bit heading signals (flip = parity, axis) in C1 (s1) and C2 (s2),
    one dot per network (Report/data/phase_block_fresh.csv).
(b) Room decoding in shifted rooms against steps since the last input that differed between rooms, mean over
    networks: linear (logit) and 15-nearest-neighbour decoders, a memoryless code, and the exact filter
    (Report/data/stage2_retention_bins.csv; translation, step 80000, bins with scored steps).
Peak memory: two small CSVs, under 50 MB.
usage: fig_cosyne_matched.py --phase <phase_block_fresh.csv> --bins <stage2_retention_bins.csv> --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42, "svg.fonttype": "none", "font.size": 7,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.8, "legend.frameon": False,
})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True)
    ap.add_argument("--bins", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    stats = {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.2, 1.9), gridspec_kw={"width_ratios": [1, 1.6]})

    ph = pd.read_csv(a.phase)
    cols = {"parity": "#3b6ea8", "axis": "#b5523b"}
    names = {"parity": "flip (reversed by half-turn)", "axis": "axis (unchanged)"}
    for i, cond in enumerate(["s1", "s2"]):
        for j, m in enumerate(["parity", "axis"]):
            v = ph[(ph.condition == cond) & (ph.hd_mode == m)].phase_acc.values
            x = i + (j - 0.5) * 0.3
            ax1.scatter(x + rng.uniform(-0.05, 0.05, len(v)), v, s=8, color=cols[m],
                        label=names[m] if i == 0 else None, zorder=3)
            stats[f"{cond}_{m}"] = dict(n=int(len(v)), mean=float(v.mean()), min=float(v.min()), max=float(v.max()))
    ax1.axhline(0.5, color="0.55", ls="--", lw=0.8)
    ax1.set_xticks([0, 1], ["no symmetry\n(C1)", "half-turn\n(C2)"])
    ax1.set_ylim(0.4, 1.02)
    ax1.set_ylabel("twin decoding")
    ax1.legend(fontsize=6, loc="center left", bbox_to_anchor=(0.0, 0.45), handletextpad=0.2)
    ax1.text(-0.42, 1.05, "a", transform=ax1.transAxes, fontsize=9, fontweight="bold")

    b = pd.read_csv(a.bins)
    b = b[(b["mode"] == "translation") & (b.step.astype(str) == "80000") & (b.n_scored > 0)]
    g = b.groupby(["lo", "hi"]).agg(lag=("lag_mean", "mean"), net=("net_logit", "mean"), knn=("net_knn", "mean"),
                                    mem=("mem_logit", "mean"), ideal=("B", "mean"),
                                    n_net=("seed", "nunique")).reset_index().sort_values("lag")
    ax2.plot(g.lag, g.ideal, ls=":", color="0.2", lw=1.0, label="exact filter")
    ax2.plot(g.lag, g.net, "-o", ms=2.5, color="#1f3b5c", lw=1.0, label="network, linear")
    ax2.plot(g.lag, g.knn, "-s", ms=2.5, color="#3b6ea8", lw=0.8, label="network, 15-NN")
    ax2.plot(g.lag, g.mem, ls="--", color="0.55", lw=0.8, label="memoryless code")
    ax2.set_xscale("log")
    ax2.set_xticks([5, 10, 20, 50, 100], ["5", "10", "20", "50", "100"])
    ax2.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax2.set_ylim(0.4, 1.05)
    ax2.set_xlabel("steps since last informative input")
    ax2.set_ylabel("room decoding")
    ax2.legend(fontsize=6, loc="center right", bbox_to_anchor=(1.0, 0.62))
    ax2.text(-0.25, 1.05, "b", transform=ax2.transAxes, fontsize=9, fontweight="bold")
    stats["b"] = dict(n_bins=int(len(g)), n_networks=int(b.seed.nunique()))

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_matched_small.{ext}", dpi=300, bbox_inches="tight")
    (out / "fig_matched_small_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
