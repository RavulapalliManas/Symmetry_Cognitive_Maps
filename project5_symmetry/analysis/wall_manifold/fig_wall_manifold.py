"""Plot movement and latent geometry under the barrier factorial."""
import argparse
import json
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fig_pca_copy import head, INK, NULL
from wall_train import LAYOUTS

COLORS = {"open": "#626D7D", "marker": "#8272A8",
          "transparent": "#00818A", "solid": "#BC642C"}
LABELS = {"open": "Open", "marker": "Marker only",
          "transparent": "Transparent wall", "solid": "Visible wall"}
LAYOUT_NAMES = {"end_detour": "End detours", "doorway": "Central doorway"}
SHAPES = {"end_detour": "^", "doorway": "o"}
METHODS = ("full", "PCA", "diffusion", "Isomap")
METHOD_LABELS = ("Full", "PCA", "Diffusion", "Isomap")
CHECKPOINTS = [0, 50, 150, 600]


def model_track(ax, data, layout, metric):
    x = data[(data.layout == layout) & (data.method == "full") & (data.seed > 0)]
    for arm, color in COLORS.items():
        v = x[x.arm.eq(arm)].groupby(["seed", "step"])[metric].mean().unstack()
        ax.plot(range(4), v.T, color=color, alpha=.16, lw=.55)
        ax.plot(range(4), v.median(axis=0), marker="o", ms=3.1, lw=1.55, color=color)
    ax.axhline(0, ls="--", lw=.6, color=NULL)
    ax.set_xticks(range(4), CHECKPOINTS)
    ax.set_xlabel("Updates after wall change")
    ax.set_ylim(-.14, .37)


def pair_panel(ax, metrics, metric, methods):
    subset = metrics[metrics.seed.gt(0) & metrics.step.isin([0, 600])]
    by_seed = subset.groupby(["layout", "method", "seed", "step", "arm"])[metric].mean()
    for i, name in enumerate(methods):
        for j, layout in enumerate(LAYOUTS):
            m = by_seed.xs((layout, name), level=("layout", "method")).unstack("arm")
            for arm, baseline in (("transparent", "open"), ("solid", "marker")):
                values = (m[arm] - m[baseline]).unstack("step").dropna()
                y = i + (-.26 if j == 0 else .26) + (-.08 if arm == "transparent" else .08)
                c = COLORS[arm]
                ax.plot(values.median(), [y, y], color=c, lw=.85)
                ax.scatter(values[0].median(), y, s=13, facecolors="white", edgecolors=c,
                           linewidths=.8, marker=SHAPES[layout], zorder=3)
                ax.scatter(values[600].median(), y, s=14, c=c, marker=SHAPES[layout], zorder=4)
    ax.axvline(0, c=NULL, lw=.6, ls="--")
    ax.set_yticks(range(len(methods)), METHOD_LABELS[:len(methods)])
    ax.set_ylim(len(methods)-.52, -.52)


def plot(data, out):
    metrics = pd.read_csv(data / "metrics.csv")
    plants = json.loads((data.parent / "geometry_method_plants.json").read_text())
    fig = plt.figure(figsize=(9.2, 5.9))
    gs = fig.add_gridspec(2, 3, left=.085, right=.963, top=.87, bottom=.205,
                          wspace=.57, hspace=.66)
    band = gs[0, 0].subgridspec(1, 2, wspace=.25)
    for i, (layout, walls) in enumerate(LAYOUTS.items()):
        ax = fig.add_subplot(band[0, i])
        if i == 0:
            head(ax, "a", "Barrier geometry", y=1.13)
        ax.add_patch(Rectangle((.5, .5), 18, 18, facecolor="#edf2f4", edgecolor=NULL, lw=.75))
        for j in walls:
            ax.plot([9.5, 9.5], [j-.5, j+.5], color=INK, lw=1.75, solid_capstyle="butt")
        is_end = layout == "end_detour"
        route_x = [5, 8, 8, 12, 12, 15] if is_end else [5, 15]
        route_y = [9, 9, 2, 2, 9, 9] if is_end else [9, 9]
        ax.plot(route_x[:-1], route_y[:-1], color=COLORS["transparent"], lw=1.0)
        ax.annotate("", xy=(route_x[-1], route_y[-1]), xytext=(route_x[-2], route_y[-2]),
                    arrowprops=dict(arrowstyle="->", color=COLORS["transparent"], lw=1.0))
        ax.set(xlim=(0, 19), ylim=(0, 19), aspect="equal", xticks=[], yticks=[])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel(LAYOUT_NAMES[layout], labelpad=3)

    for i, layout in enumerate(LAYOUTS):
        ax = fig.add_subplot(gs[0, i+1])
        head(ax, "bc"[i], LAYOUT_NAMES[layout])
        model_track(ax, metrics, layout, "stop_preference")
        if i == 0:
            ax.set_ylabel("Next-view stop preference")

    ax = fig.add_subplot(gs[1, 0])
    head(ax, "d", "Distance across the seam")
    pair_panel(ax, metrics, "seam_gap", METHODS)
    ax.set_xlabel("Blocking effect on normalized gap")

    ax = fig.add_subplot(gs[1, 1])
    head(ax, "e", "Detour length")
    pair_panel(ax, metrics, "seam_rho", METHODS)
    ax.set_xlabel("Blocking effect on rank correlation")

    ax = fig.add_subplot(gs[1, 2])
    head(ax, "f", "Known-answer controls")
    for i, method in enumerate(METHODS):
        for j, layout in enumerate(LAYOUTS):
            y = i + (-.13 if j == 0 else .13)
            for mode, color in (("flat", "#747F90"), ("geodesic", "#235087")):
                val = plants[layout][f"{mode}_{method}"]["seam_rho"]
                ax.scatter(val, y, s=15, c=color, marker=SHAPES[layout])
    ax.axvline(0, c=NULL, lw=.6, ls="--")
    ax.set_yticks(range(4), METHOD_LABELS)
    ax.set_ylim(3.52, -.52)
    ax.set_xlim(-.62, 1.1)
    ax.set_xlabel("Detour rank correlation")
    ax.legend(handles=[Line2D([], [], color=c, marker="o", ls="", ms=3.2, label=l)
                       for l, c in (("Flat sheet", "#747F90"), ("Detour code", "#235087"))],
              fontsize=6.4, frameon=False, loc="lower left", bbox_to_anchor=(0., -.60),
              ncol=2, handletextpad=.27, columnspacing=.65)

    fig.legend(handles=[Line2D([0], [0], c=COLORS[a], lw=1.4, label=LABELS[a]) for a in COLORS]
               + [Line2D([0], [0], ls="", c=INK, marker=m, ms=4, label=LAYOUT_NAMES[l])
                  for l, m in SHAPES.items()],
               loc="lower left", bbox_to_anchor=(.098, .039), fontsize=7, frameon=False, ncol=3)
    fig.savefig(out / "fig_wall_manifold.pdf")
    fig.savefig(out / "fig_wall_manifold.png", dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    plot(a.data, a.out)
