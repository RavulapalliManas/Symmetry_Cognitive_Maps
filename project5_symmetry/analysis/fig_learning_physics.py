"""Draw the learning schematic and the saved finite-time response comparisons."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np


INK = "#182c3e"
BLUE = "#12698a"
ORANGE = "#aa481d"
GREEN = "#356c57"
GREY = "#657786"
PALE = "#dbe3e7"


def arrow(ax, start, finish, color=GREY, width=1.05, scale=10, **kwargs):
    ax.add_patch(FancyArrowPatch(
        start, finish, arrowstyle="-|>", color=color, lw=width,
        mutation_scale=scale, shrinkA=2, shrinkB=2, **kwargs,
    ))


def card(ax, x, y, w, h, title, detail, color, face):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.021",
        facecolor=face, edgecolor="none",
    ))
    ax.text(x + 0.020, y + h - 0.061, title, color=color, weight="bold", va="top", fontsize=8.9)
    ax.text(x + 0.020, y + h - 0.122, detail, color=INK, va="top", fontsize=7.8,
            linespacing=1.28)


def points(ax, xy, color=BLUE, alpha=1):
    ax.plot(*xy.T, color=color, lw=1.05, alpha=alpha, zorder=2)
    ax.scatter(*xy.T, color=color, s=12, alpha=alpha, linewidths=0, zorder=4)


def draw_learning(output):
    fig, ax = plt.subplots(figsize=(7.04, 3.05), layout="constrained")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(0.02, .975, "Measuring how a map forms and is used", color=INK, weight="bold", va="top", fontsize=13)
    ax.text(0.02, .900, "Use the same probe histories when comparing checkpoints",
            color=GREY, va="top", fontsize=8)
    panels = [
        (.03, "Training", "Replay the same histories\nbefore and after a weight update.", BLUE, "#eaf4f8"),
        (.36, "Traversal", "Follow a cue perturbation\nwith the weights fixed.", ORANGE, "#f9f0e9"),
        (.69, "Readout", "Fit a new goal on a\nfrozen representation.", GREEN, "#eaf3ef"),
    ]
    for x, title, detail, color, face in panels:
        card(ax, x, .07, .278, .72, title, detail, color, face)
    arrow(ax, (.315, .43), (.352, .43), scale=8)
    arrow(ax, (.645, .43), (.682, .43), scale=8)

    before = np.array([[.075, .252], [.133, .305], [.198, .275], [.257, .315]])
    after = np.array([[.077, .411], [.135, .447], [.204, .354], [.262, .398]])
    points(ax, before, GREY, .63)
    points(ax, after)
    for i in (1, 2):
        arrow(ax, before[i], after[i], BLUE, scale=8, linestyle="dotted")
    ax.plot(*after[1:3].T, lw=1.3, linestyle="--", color=ORANGE)
    ax.text(.054, .491, "Same pair of probe histories", color=BLUE, fontsize=6.9)
    ax.text(.054, .137, "Change in pairwise distance", color=INK, fontsize=7.5)

    route = np.array([[.394, .315], [.445, .367], [.498, .398], [.552, .411], [.603, .395]])
    offset = np.array([[0, .129], [.004, .099], [.009, .065], [.006, .041], [.003, .018]])
    points(ax, route, GREY, .82)
    points(ax, route + offset, ORANGE)
    for i in (0, 2, 4):
        arrow(ax, route[i], route[i] + offset[i], ORANGE, scale=7)
    ax.text(.387, .489, "Cue", color=ORANGE, fontsize=7.1)
    ax.text(.384, .137, "Response along a common drive", color=INK, fontsize=7.5)

    nodes = np.array([[.737, .285], [.787, .337], [.829, .277], [.885, .333], [.935, .282]])
    points(ax, nodes, GREY, .75)
    goal = nodes[1]
    ax.scatter(*goal, s=70, color=GREEN, edgecolor="white", linewidth=0.8, zorder=6)
    ax.annotate("Goal update", xy=goal, xytext=(.728, .480), color=GREEN, fontsize=7.2,
                arrowprops={"arrowstyle": "-", "lw": .7, "color": GREEN})
    arrow(ax, (.806, .346), (.880, .350), GREEN, scale=8, connectionstyle="arc3,rad=-.24")
    ax.text(.714, .137, "Change at another location", color=INK, fontsize=7.5)
    fig.savefig(output, metadata={"Title": "Training, traversal and readout of a predictive map"})
    plt.close(fig)


def rows(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def response_chain(ax):
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    for x, symbol, label, color, face, w in (
        (.02, r"$B_s$", "Cue enters", ORANGE, "#f9f0e9", .23),
        (.35, r"$\Phi(t,s+1)$", "State evolves", BLUE, "#eaf4f8", .28),
        (.73, r"$C_t$", "Output changes", GREEN, "#eaf3ef", .25),
    ):
        ax.add_patch(FancyBboxPatch(
            (x, .36), w, .40, boxstyle="round,pad=0.01,rounding_size=0.021",
            facecolor=face, edgecolor="none",
        ))
        ax.text(x + w / 2, .64, symbol, ha="center", color=color, fontsize=12)
        ax.text(x + w / 2, .44, label, ha="center", color=INK, fontsize=7.0)
    arrow(ax, (.26, .56), (.34, .56))
    arrow(ax, (.64, .56), (.72, .56))
    ax.text(.5, .15, r"$\delta y_t = C_t\Phi(t,s+1)B_s\,\delta u_s$",
            ha="center", color=INK, fontsize=10)


def transient_panel(ax, root):
    example = json.loads((root / "operator_counterexamples.json").read_text())["nonnormal"]
    a = float(example["spectral_radius_all_gains"])
    steps = np.arange(25)
    for g, color, label, style in ((0, GREY, "Uncoupled", "--"), (2, ORANGE, "Coupled", "-")):
        j = np.array([[a, g], [0.0, a]])
        cue = np.asarray(example["cue"])
        readout = np.asarray(example["decision_readout"])
        response = np.array([readout @ np.linalg.matrix_power(j, int(k)) @ cue for k in steps])
        np.testing.assert_allclose(response, steps * g * a ** (steps - 1))
        if g:
            np.testing.assert_allclose(response.max(), example["gain_2_peak_readout"])
            assert np.flatnonzero(np.isclose(response, response.max())).tolist() == example["gain_2_peak_readout_steps"]
        ax.plot(steps, response, color=color, label=label, linestyle=style, lw=1.6)
    ax.set(xlabel="Steps after cue", ylabel="Output response (arbitrary units)")
    ax.text(.97, .63, "Both eigenvalues 0.8", color=GREY, ha="right", transform=ax.transAxes, fontsize=7.4)
    ax.legend(frameon=False, loc="upper right", handlelength=1.6)


def arena_panel(ax, root):
    table = rows(root / "dynamics_open_networks.csv")
    groups = ("s1_full", "s1_axis", "s2_full", "s2_axis")
    assert len(table) == 40
    for i, group in enumerate(groups):
        runs = sorted((row for row in table if row["group"] == group), key=lambda row: int(row["seed"]))
        assert len({row["seed"] for row in runs}) == len(runs) == 10
        for k, row in enumerate(runs):
            offset = (k - 4.5) * .013
            tangent, normal = (float(row[name]) for name in ("ftle_lead_T_median", "ftle_lead_N_median"))
            assert normal < tangent < 0
            ax.plot([i - .12 + offset, i + .12 + offset], [tangent, normal],
                    lw=.55, color=PALE, zorder=1)
            ax.scatter(i - .12 + offset, tangent, color=BLUE, s=11, linewidths=0, zorder=2)
            ax.scatter(i + .12 + offset, normal, color=ORANGE, s=11, linewidths=0, zorder=2)
    ax.axhline(0, lw=.7, color=GREY, ls="--")
    ax.set_ylim(-.39, .032)
    ax.set_xticks(range(4), ["Asym.\nFull", "Asym.\nAxis", "Half-turn\nFull", "Half-turn\nAxis"])
    ax.set_ylabel(r"10-step exponent (step$^{-1}$)")
    ax.text(.025, .95, "Tangent", color=BLUE, transform=ax.transAxes, fontsize=7.8)
    ax.text(.31, .95, "Normal", color=ORANGE, transform=ax.transAxes, fontsize=7.8)


def memory_panel(ax, root):
    table = sorted(rows(root / "dynamics_translation_memory.csv"), key=lambda row: int(row["seed"]))
    fields = ("half_lag_net_logit", "tau_leadW", "tau_leadR")
    assert len({row["seed"] for row in table}) == len(table) == 8
    for j, (field, color) in enumerate(zip(fields, (BLUE, ORANGE, GREY), strict=True)):
        values = [float(row[field]) for row in table]
        offsets = np.linspace(-.08, .08, len(values))
        ax.scatter(j + offsets, values, s=14, color=color, linewidths=0, alpha=.80)
        ax.hlines(median(values), j - .15, j + .15, color=color, lw=1.5, zorder=3)
    assert all(row["F1"] == "False" for row in table)
    ax.set_xticks(range(3), ["Room decoding\nhalf-lag", "Memory-window\ne-fold time", "Random-subspace\ne-fold time"])
    ax.set_ylim(0, 17)
    ax.set_ylabel("Steps")


def draw_response(root, output):
    fig, axes = plt.subplots(2, 2, figsize=(7.04, 4.44), layout="constrained")
    for ax, label, title, plot in (
        (axes[0, 0], "a", "From identifying cue to output", lambda ax: response_chain(ax)),
        (axes[0, 1], "b", "Exact two-state example", lambda ax: transient_panel(ax, root)),
        (axes[1, 0], "c", "Driven contraction in open arenas", lambda ax: arena_panel(ax, root)),
        (axes[1, 1], "d", "Local decay and room decoding", lambda ax: memory_panel(ax, root)),
    ):
        plot(ax)
        ax.set_title(f"{label}   {title}", loc="left", color=INK, fontweight="bold")
    fig.savefig(output, metadata={"Title": "Prediction memory is a finite-time cue-to-output response"})
    plt.close(fig)



def draw_cue_transfer(path, output):
    selected = {}
    methods = [
        ("short", "One view", GREY),
        ("long", "Four views", BLUE),
        ("cue", "Cue edit", ORANGE),
        ("reverse_cue", "Reversed edit", GREEN),
        ("cue_on_memory_axis", "Projected edit", "#886083"),
    ]
    keys = {key for key, _, _ in methods}
    for row in rows(path):
        if (row["folder"], row["width"], row["key"], row["short"]) != ("transfer", "500", "2026112512", "physical"):
            continue
        index = (row["method"], int(row["seed"]))
        if index[0] in keys:
            if index in selected:
                raise ValueError(f"Duplicate cue-transfer row for {index}")
            selected[index] = row
    seeds = range(20, 25)
    if set(selected) != {(key, seed) for key in keys for seed in seeds}:
        raise ValueError("Incomplete cue-transfer summary")
    fig, axes = plt.subplots(1, 2, figsize=(5.9, 2.25), layout="constrained")
    for ax, label, field, title, ylabel in (
        (axes[0], "a", "in_room_switch", "Later room report", "Fraction reporting the cued room"),
        (axes[1], "b", "view_signed", "Native sensory forecast", "Signed forecast contrast"),
    ):
        for j, (key, name, color) in enumerate(methods):
            values = [float(selected[key, seed][field]) for seed in seeds]
            ax.scatter(j + np.linspace(-.115, .115, len(values)), values, s=15, lw=0, alpha=.65, color=color)
            ax.hlines(np.mean(values), j - .18, j + .18, color=color, lw=1.6)
        ax.set_xticks(range(len(methods)), [name.replace(" ", "\n", 1) for _, name, _ in methods])
        ax.set_xlim(-.35, len(methods) - .65)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{label}   {title}", loc="left", color=INK, fontweight="bold")
    axes[0].set_ylim(-.045, 1.04)
    axes[1].axhline(0, ls="--", lw=.7, color=GREY)
    fig.savefig(output, metadata={"Title": "A cue edit changes later report and forecast"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Path to outputs/environment_memory")
    parser.add_argument("figures", type=Path, help="Figure output directory")
    parser.add_argument("--cue-data", type=Path, help="Path to cue_evidence_rows.csv")
    args = parser.parse_args()
    style = {
        "font.size": 8, "font.family": "DejaVu Sans", "text.color": INK,
        "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7.2, "ytick.labelsize": 7.2, "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    }
    with plt.rc_context(style):
        draw_learning(args.figures / "fig_learning_operations.pdf")
        draw_response(args.data, args.figures / "fig_cue_response.pdf")
        if args.cue_data is not None:
            draw_cue_transfer(args.cue_data, args.figures / "fig_cue_transfer.pdf")


if __name__ == "__main__":
    main()
