#!/usr/bin/env python3
"""Cosyne 2027 figure: extra place fields at the symmetry partner, model and rat.

(a) Model, two translated rooms (8 networks): share of extra fields at the twin position, on visits where the
    exact filter knows the room (resolved, B >= 0.99) and where it does not, against the borrow null.
(b) Partner type follows the layout. Model: translated and rotated rooms. Rats (Harland et al. 2017 deposit):
    parallel and radial compartments, each scored under the translation and the rotation mapping, one dot per rat,
    against the pooled cell-shuffle (borrow) null.

Inputs (cpu-angad):
  field_class/field_class_{translation,rotation}.csv   from analysis/field_class.py (field_frac 0.5, tau 0.99)
  harland2017/out/tests.csv, harland2017/out/summary.txt from analysis/harland_partner.py (thr 0.5)
Outputs: fig_fields.{pdf,png} and fig_fields_stats.json in --out.
Peak memory: tests.csv (about 31k rows) plus two small CSVs, under 100 MB.
usage: fig_cosyne_fields.py --root /mnt/data/manasvenkatasairavulapalli/symm_cosyne --out <dir>
"""
from __future__ import annotations

import argparse
import json
import re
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
MODEL_C, RAT_C, NULL_C = "#3b6ea8", "#b5523b", "0.55"


def model_rows(root: Path, env: str) -> pd.DataFrame:
    d = pd.read_csv(root / "field_class" / f"field_class_{env}.csv")
    return d[(d.field_frac == 0.5) & (d.threshold == 0.99) & (d.n_extra_fields > 0)]


def rat_null(summary: Path) -> dict:
    """Pooled cell-shuffle means at thr 0.5, parsed from harland_partner's summary.txt."""
    out = {}
    for line in summary.read_text().splitlines():
        m = re.match(r"\s*thr 0\.5 (Parallel|Radial) (trans|rot): .*cell shuffle mean ([0-9.]+)", line)
        if m:
            out[(m.group(1), m.group(2))] = float(m.group(3))
    return out


def jitter(n, rng, w=0.08):
    return rng.uniform(-w, w, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    stats = {}

    tr = model_rows(root, "translation")
    ro = model_rows(root, "rotation")
    t = pd.read_csv(root / "harland2017" / "out" / "tests.csv")
    t = t[(t.valid == 1) & (t.thr == 0.5)]
    null = rat_null(root / "harland2017" / "out" / "summary.txt")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.2), gridspec_kw={"width_ratios": [1, 2.1]})

    # (a) model translation: resolved vs unresolved, paired by network
    res = tr[tr.visit_set == "resolved"].set_index("network")
    unr = tr[tr.visit_set == "unresolved"].set_index("network")
    nets = sorted(set(res.index) & set(unr.index))
    for n in nets:
        ax1.plot([0, 1], [res.loc[n, "frac_image"], unr.loc[n, "frac_image"]], color=MODEL_C, lw=0.6, alpha=0.6)
    ax1.scatter(np.zeros(len(nets)), res.loc[nets, "frac_image"], s=10, color=MODEL_C, zorder=3)
    ax1.scatter(np.ones(len(nets)), unr.loc[nets, "frac_image"], s=10, color=MODEL_C, zorder=3)
    nb = float(res.loc[nets, "shuffle_borrow_rate"].median())
    ax1.axhline(nb, color=NULL_C, ls="--", lw=0.8)
    ax1.text(1.45, nb, "borrow\nnull", va="center", ha="left", fontsize=6, color=NULL_C)
    ax1.set_xticks([0, 1], ["room known", "room not\nknown"])
    ax1.set_xlim(-0.4, 1.4)
    ax1.set_ylim(0, 1)
    ax1.set_ylabel("extra fields at the twin")
    ax1.set_title("model, translated rooms", fontsize=7)
    ax1.text(-0.25, 1.02, "a", transform=ax1.transAxes, fontsize=9, fontweight="bold")
    stats["a"] = dict(n_networks=len(nets), resolved_median=float(res.loc[nets, "frac_image"].median()),
                      unresolved_median=float(unr.loc[nets, "frac_image"].median()), borrow_null_median=nb)

    # (b) partner type follows the layout
    groups = [("model\ntranslated", tr[tr.visit_set == "resolved"], "model"),
              ("model\nrotated", ro[ro.visit_set == "resolved"], "model")]
    xs, labels = [], []
    x = 0
    for lab, g, _ in groups:
        ax2.scatter(x + jitter(len(g), rng), g.frac_image, s=10, color=MODEL_C, zorder=3)
        bn = float(g.shuffle_borrow_rate.median())
        ax2.hlines(bn, x - 0.3, x + 0.3, color=NULL_C, ls="--", lw=0.8)
        stats[lab.replace("\n", " ")] = dict(n=len(g), median=float(g.frac_image.median()), borrow_null=bn)
        xs.append(x); labels.append(lab); x += 1
    x += 0.4
    for cfg in ("Parallel", "Radial"):
        for mp in ("trans", "rot"):
            g = t[(t.cfg == cfg) & (t.mapping == mp)]
            per = g.groupby("rat").match.mean()
            pooled = float(g.match.mean())
            predicted = (cfg == "Parallel" and mp == "trans") or (cfg == "Radial" and mp == "rot")
            ax2.scatter(x + jitter(len(per), rng), per.values, s=10, color=RAT_C if predicted else "white",
                        edgecolor=RAT_C, lw=0.7, zorder=3)
            ax2.hlines(pooled, x - 0.25, x + 0.25, color=RAT_C, lw=1.4)
            bn = null.get((cfg, mp), np.nan)
            ax2.hlines(bn, x - 0.3, x + 0.3, color=NULL_C, ls="--", lw=0.8)
            lab = f"rat {cfg.lower()}\n{'shift' if mp == 'trans' else 'rotation'}"
            stats[lab.replace("\n", " ")] = dict(n_tests=int(len(g)), n_rats=int(per.size), pooled=pooled,
                                                 per_rat_min=float(per.min()), per_rat_max=float(per.max()),
                                                 cell_shuffle=bn)
            xs.append(x); labels.append(lab); x += 1
    ax2.set_xticks(xs, labels, fontsize=6)
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("extra fields at the partner")
    ax2.text(-0.1, 1.02, "b", transform=ax2.transAxes, fontsize=9, fontweight="bold")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_fields.{ext}", dpi=300, bbox_inches="tight")
    (out / "fig_fields_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
