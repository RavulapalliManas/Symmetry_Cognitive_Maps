"""Publication figure for the independent wall geometry check."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

INK = "#182435"
NULL = "#b4bec9"
COLORS = {"native": "#1B5479", "PCA12": "#048188", "PC_complement": "#C16632"}
LAYOUT_NAMES = {"end_detour": "End detours", "doorway": "Central doorway"}
ATLAS = {"source": "Source only", "bilateral": "Bilateral"}
GROUPS = [("end_detour", "invisible"), ("end_detour", "visible"),
          ("doorway", "invisible"), ("doorway", "visible")]


def title(ax, letter, text):
    ax.set_title(f"{letter}   {text}", loc="left", fontweight="bold", pad=6)


def group_names():
    return [f"{LAYOUT_NAMES[layout]}\n{visibility.capitalize()} wall" for layout, visibility in GROUPS]


def traces(ax, frame, column, methods):
    for i, (layout, visibility) in enumerate(GROUPS):
        for j, name in enumerate(methods):
            d = frame[frame.layout.eq(layout) & frame.visibility.eq(visibility)
                      & frame.method.eq(name) & frame.atlas.eq("bilateral")].sort_values("seed")
            val = d[column].to_numpy()
            base = i + .2 * (j - (len(methods) - 1) / 2)
            y = base + np.linspace(-.035, .035, len(val))
            ax.scatter(val, y, c=COLORS[name], s=8, linewidths=0, alpha=.46)
            ax.scatter(float(np.median(val)), base, c=COLORS[name], s=19,
                       marker="D", linewidths=.4, edgecolors="white", zorder=3)
    ax.axvline(0, color=NULL, lw=.75, ls="--")
    ax.set_yticks(range(4), group_names())
    ax.set_ylim(3.47, -.47)
    ax.tick_params(axis="y", length=0)


def ctrl_panel(ax, plants):
    i = 0
    for method in ("diffusion", "Isomap"):
        for atlas in ("source", "bilateral"):
            z = [r for r in plants if r["atlas"] == atlas and r["method"] == method]
            for row in z:
                is_flat = row["plant"] == "flat"
                y = i + (-.13 if row["layout"] == "end_detour" else .13)
                ax.scatter(row["seam_rank"], y,
                           color="#758595" if is_flat else "#1B5479",
                           marker="^" if row["layout"] == "end_detour" else "o",
                           s=19, linewidths=0, zorder=3)
            i += 1
    ax.axvspan(-.25, .25, color="#eff2f6")
    ax.axvline(.70, color=NULL, lw=.75, ls="--")
    ax.set_xticks([-.5, 0, .5, 1], labels=["−0.5", "0", "0.5", "1.0"])
    ax.set_xlim(-.55, 1.06)
    ax.set_yticks(range(4), ["Diffusion\nSource only", "Diffusion\nBilateral",
                            "Isomap\nSource only", "Isomap\nBilateral"])
    ax.set_ylim(3.50, -.50)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Detour rank correlation")


def support_panel(ax, frame):
    for i, atlas in enumerate(ATLAS):
        for j, (layout, visibility) in enumerate(GROUPS):
            v = frame[frame.layout.eq(layout) & frame.visibility.eq(visibility)
                      & frame.atlas.eq(atlas) & frame.method.eq("native")]
            vals = v.blocked_checkpoint_target_support
            shade = "#048188" if visibility == "invisible" else "#C16632"
            offset = i + .16 * (j - 1.5)
            ax.scatter(vals, offset + np.linspace(-.03, .03, len(vals)),
                       marker="^" if layout == "end_detour" else "o",
                       s=8, c=shade, alpha=.45, linewidths=0)
            ax.scatter(float(vals.median()), offset, marker="D", s=19,
                       c=shade, linewidths=.4, edgecolors="white", zorder=3)
    ax.set_yticks([0, 1], ["Source only", "Bilateral"])
    ax.set_ylim(1.48, -.48)
    ax.axvline(1, color=NULL, lw=.75, ls="--")
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Target-to-atlas distance\n(relative to anchor spacing)")


def handle(label, shade, marker):
    return Line2D([], [], marker=marker, color=shade, label=label, markersize=4, linewidth=0)


def plot(path):
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 7, "axes.spines.right": False, "axes.spines.top": False,
        "axes.spines.left": False, "axes.edgecolor": "#8e9aa8", "axes.linewidth": .6,
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    frame = pd.read_csv(path / "paired.csv")
    plants = json.loads((path / "plants.json").read_text())
    fig, axs = plt.subplots(2, 2, figsize=(176 / 25.4, 112 / 25.4))
    fig.subplots_adjust(left=.19, right=.97, top=.91, bottom=.19, wspace=.59, hspace=.77)
    a, b, c, d = axs.flat
    title(a, "a", "Weight-dependent separation")
    traces(a, frame, "delta_seam_gap", ["native", "PCA12", "PC_complement"])
    a.set_xlabel("Change in normalized seam gap")
    title(b, "b", "Detour ordering")
    traces(b, frame, "delta_seam_rank", ["native", "PCA12"])
    b.set_xlabel("Change in detour rank correlation")
    title(c, "c", "Known-answer controls")
    ctrl_panel(c, plants)
    title(d, "d", "Atlas support across the wall")
    support_panel(d, frame)
    legend = [handle("Native", COLORS["native"], "D"), handle("12 parent PCs", COLORS["PCA12"], "D"),
              handle("Orthogonal remainder", COLORS["PC_complement"], "D"),
              handle("Flat sheet", "#758595", "s"), handle("Detour code", "#1B5479", "s"),
              handle("End detours", INK, "^"), handle("Central doorway", INK, "o"),
              handle("Invisible wall", "#048188", "s"), handle("Visible wall", "#C16632", "s")]
    fig.legend(handles=legend, loc="lower center", frameon=False, bbox_to_anchor=(.53, .012),
               ncols=5, handletextpad=.28, columnspacing=.88, fontsize=6.5)
    fig.savefig(path / "fig_wall_local_geometry.pdf")
    fig.savefig(path / "fig_wall_local_geometry.png", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("artifacts", type=Path)
    plot(p.parse_args().artifacts)
