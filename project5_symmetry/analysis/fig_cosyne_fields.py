#!/usr/bin/env python3
"""Cosyne 2027 figure: extra place fields at the symmetry partner, model and rat.

(a) Model, two translated rooms (8 networks): share of extra fields at the twin position, on visits where the
    exact filter knows the room (resolved, B >= 0.99) and where it does not, against the borrow null.
(b) Partner type follows the layout. Model: translated and rotated rooms. Rats (Harland et al. 2017 deposit):
    parallel and radial compartments, each scored under the translation and the rotation mapping, one dot per rat,
    against the pooled cell-shuffle (borrow) null.
(c) Exact and approximate symmetry in the half-turn arena with a constant heading signal (s2 const, 10 networks):
    share of extra fields at the half-turn image and at the quarter-turn images (a symmetry of the square walls that
    the landmarks break), and the closed-loop goal choices of the same networks (checks/u1/u1_networks.csv, Q readout).

Inputs (cpu-angad):
  field_class/field_class_{translation,rotation}.csv   from analysis/field_class.py (field_frac 0.5, tau 0.99)
  harland2017/out/tests.csv, harland2017/out/summary.txt from analysis/harland_partner.py (thr 0.5)
  field_class/field_class_s2_const_fields.csv (field positions); --u1 path to u1_networks.csv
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


def quarter_shares(fields_csv: Path) -> pd.DataFrame:
    """Per network: share of extra fields within 1 cell (Euclidean) of the half-turn and quarter-turn images of the
    main field, and the uniform-cell chance of a quarter-turn hit. Coordinates are 1..18, centre (9.5, 9.5)."""
    f = pd.read_csv(fields_csv)
    f = f[(f.visit_set == "unresolved") & (f.field_frac == 0.5) & (f.threshold == 0.99)]
    grid = np.array([(i, j) for i in range(1, 19) for j in range(1, 19)], float)

    def rot(r, c, k):
        for _ in range(k):
            r, c = c, 19 - r
        return r, c

    def near(a, b):
        return np.hypot(a[0] - b[0], a[1] - b[1]) <= 1.0

    rows = []
    for net, g in f.groupby("network"):
        half = quarter = 0
        chance = []
        for x in g.itertuples():
            m, p = (x.main_row, x.main_col), (x.row, x.col)
            half += near(p, rot(*m, 2))
            quarter += near(p, rot(*m, 1)) or near(p, rot(*m, 3))
            qa, qb = rot(*m, 1), rot(*m, 3)
            ok = np.hypot(grid[:, 0] - m[0], grid[:, 1] - m[1]) > 1.0
            hit = (np.hypot(grid[:, 0] - qa[0], grid[:, 1] - qa[1]) <= 1.0) | \
                  (np.hypot(grid[:, 0] - qb[0], grid[:, 1] - qb[1]) <= 1.0)
            chance.append((hit & ok).sum() / ok.sum())
        rows.append(dict(network=net, n=len(g), half=half / len(g), quarter=quarter / len(g),
                         chance_quarter=float(np.mean(chance))))
    return pd.DataFrame(rows)


def jitter(n, rng, w=0.08):
    return rng.uniform(-w, w, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--u1", required=True, help="checks/u1/u1_networks.csv")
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

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.2, 2.2), gridspec_kw={"width_ratios": [0.8, 2.0, 1.0]})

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
    ax1.set_xticks([0, 1], ["room\nknown", "room not\nknown"], fontsize=6)
    ax1.set_xlim(-0.4, 1.4)
    ax1.set_ylim(0, 1)
    ax1.set_ylabel("extra fields at the twin")
    ax1.set_title("model, shifted rooms", fontsize=7, pad=8)
    ax1.text(-0.45, 1.08, "a", transform=ax1.transAxes, fontsize=9, fontweight="bold")
    stats["a"] = dict(n_networks=len(nets), resolved_median=float(res.loc[nets, "frac_image"].median()),
                      unresolved_median=float(unr.loc[nets, "frac_image"].median()), borrow_null_median=nb)

    # (b) partner type follows the layout
    groups = [("model\n\nshift", tr[tr.visit_set == "resolved"], "model"),
              ("model\n\nrot.", ro[ro.visit_set == "resolved"], "model")]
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
            lab = f"rat\n{'par.' if cfg == 'Parallel' else 'rad.'}\n{'shift' if mp == 'trans' else 'rot.'}"
            stats[lab.replace("\n", " ")] = dict(n_tests=int(len(g)), n_rats=int(per.size), pooled=pooled,
                                                 per_rat_min=float(per.min()), per_rat_max=float(per.max()),
                                                 cell_shuffle=bn)
            xs.append(x); labels.append(lab); x += 1
    ax2.set_xticks(xs, labels, fontsize=6)
    ax2.set_title("partner type follows the layout", fontsize=7, pad=8)
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("extra fields at the partner")
    ax2.text(-0.12, 1.08, "b", transform=ax2.transAxes, fontsize=9, fontweight="bold")

    # (c) exact and approximate symmetry: fields and behaviour, s2 const
    q = quarter_shares(root / "field_class" / "field_class_s2_const_fields.csv")
    u = pd.read_csv(a.u1)
    u = u[(u.kind == "trained") & (u.readout == "q") & (u.arena == "s2") & (u.hd_mode == "const")]
    fld = [float(q.half.median()), float(q.quarter.median())]
    fld_other = 1 - sum(fld)
    beh = [float(u.f_true.mean()), float(u.f_180.mean()), float((u.f_90 + u.f_270).mean())]
    cols = ["#1f3b5c", "#3b6ea8", "#9db8d9", "0.85"]
    b0 = 0
    for v, c, lab in zip([fld[0], fld[1], fld_other], [cols[1], cols[2], cols[3]],
                         ["half-turn image", "quarter-turn images", "other"]):
        ax3.bar(0, v, bottom=b0, color=c, width=0.6, label=lab); b0 += v
    b0 = 0
    for v, c in zip([beh[0], beh[1], beh[2], 1 - sum(beh)], [cols[0], cols[1], cols[2], cols[3]]):
        ax3.bar(1, v, bottom=b0, color=c, width=0.6); b0 += v
    ax3.bar(1, 0, color=cols[0], label="goal")
    ax3.set_xticks([0, 1], ["extra\nfields", "goal\nchoices"])
    ax3.set_ylim(0, 1)
    ax3.set_ylabel("share")
    ax3.set_title("half-turn arena, no heading", fontsize=7, pad=8)
    ax3.legend(fontsize=5.5, loc="upper left", bbox_to_anchor=(1.0, 1.0), handlelength=1)
    ax3.text(-0.45, 1.08, "c", transform=ax3.transAxes, fontsize=9, fontweight="bold")
    stats["c"] = dict(n_networks=int(len(q)), n_extra_fields=int(q.n.sum()), field_half_median=fld[0],
                      field_quarter_median=fld[1], field_quarter_min=float(q.quarter.min()),
                      field_quarter_max=float(q.quarter.max()), chance_quarter=float(q.chance_quarter.median()),
                      n_behaviour_networks=int(u.seed.nunique()), goal_true=beh[0], goal_180=beh[1],
                      goal_90_plus_270=beh[2])

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_fields.{ext}", dpi=300, bbox_inches="tight")
    (out / "fig_fields_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
