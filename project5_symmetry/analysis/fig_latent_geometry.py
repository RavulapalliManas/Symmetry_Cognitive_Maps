"""Plot the archived geometry comparisons in What a predictive map keeps."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator


ORDINARY = "#17668b"
HALF_TURN = "#b64e1b"
PREDICTION = "#446c58"
LAYOUTS = {
    "g3_annulus_s1": "Annulus",
    "g3_irregular_n8": "Irregular arena",
    "g3_loops_l8": "Loop maze",
    "g3_mirror": "Mirror layout",
    "g3_rectangle": "Rectangle",
    "g3_tree_c8": "Tree maze",
}


def read_csv(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def checkpoint_panel(ax, root):
    by_step = defaultdict(dict)
    for row in read_csv(root / "symmetry_metric_joint.csv"):
        if row["cond"] == "Y1_s2_full" and row["code"] == "net":
            step, seed = int(row["step"]), int(row["seed"])
            if seed in by_step[step]:
                raise ValueError(f"Duplicate checkpoint row for {step=}, {seed=}")
            by_step[step][seed] = row
    steps = sorted(by_step)
    seeds = range(20, 25)
    if not {0, 4683, 80000}.issubset(steps) or any(
        set(rows) != set(seeds) for rows in by_step.values()
    ):
        raise ValueError("Incomplete full-heading checkpoint series")
    for key, color, label, style in (
        ("D1", ORDINARY, "Ordinary", "-"),
        ("D2", HALF_TURN, "Half-turn", "--"),
    ):
        for seed in seeds:
            values = [float(by_step[step][seed][key]) for step in steps]
            ax.plot(steps, values, color=color, lw=0.6, alpha=0.25)
        values = [median(float(by_step[step][seed][key]) for seed in seeds) for step in steps]
        ax.plot(steps, values, color=color, lw=1.75, label=label, linestyle=style)
    ax.set_xscale("symlog", linthresh=100)
    ax.xaxis.set_major_locator(FixedLocator([0, 100, 1000, 10000, 80000]))
    ax.set_xticklabels(["0", "100", "1k", "10k", "80k"])
    ax.set_xlabel("Training updates")
    ax.set_ylabel("Distance coefficient")
    ax.legend(frameon=False, loc="upper left", handlelength=1.7)
    ax.set_title("Geometry during training", loc="left")


def compass_panel(ax, root):
    rows = read_csv(root / "symmetry_metric_factorial.csv")
    seeds = range(25, 30)
    for x, arena in enumerate(("s1", "s2")):
        for dx, cue, color, marker, label in (
            (-0.16, "full", ORDINARY, "o", "Full heading"),
            (0.16, "harmonic2", HALF_TURN, "D", "Half-turn-invariant"),
        ):
            condition = f"Y1_{arena}_{cue}"
            selected = sorted(
                (int(row["seed"]), float(row["D2"]))
                for row in rows
                if row["cohort"] == "cohortA"
                and row["cond"] == condition
                and row["step"] == "80000"
                and row["fit"] == "base"
            )
            if [seed for seed, _ in selected] != list(seeds):
                raise ValueError(f"Missing or duplicate endpoint rows for {condition}")
            values = [value for _, value in selected]
            center = x + dx
            ax.scatter(
                [center + k * 0.022 for k in range(-2, 3)],
                values,
                color=color,
                marker=marker,
                s=13,
                alpha=0.55,
                linewidths=0,
                label=label if x == 0 else None,
            )
            ax.hlines(median(values), center - 0.082, center + 0.082, color=color, lw=1.5)
    ax.set_xticks([0, 1], ["Asymmetric", "Half-turn"])
    ax.set_xlim(-0.36, 1.36)
    ax.set_ylim(-0.035, 0.73)
    ax.set_xlabel("Arena symmetry")
    ax.set_ylabel("Half-turn distance coefficient")
    ax.legend(frameon=False, loc="upper left", handletextpad=0.35)
    ax.set_title("Arena and heading", loc="left")


def predictive_panel(ax, root):
    parts = root / "retention_inputs" / "geometry_parts"
    coefficients = {}
    for folder in ("g3_step0", "g3_trained"):
        by_run = {}
        for path in sorted((parts / folder).glob("*.json")):
            row = json.loads(path.read_text())
            key = (row["tag"], row["seed"])
            if key in by_run:
                raise ValueError(f"Duplicate predictive-distance row in {folder}: {key}")
            by_run[key] = float(row["g3"]["partial"]["pred_k5|view,euclid,geodesic"])
        if set(by_run) != {(layout, seed) for layout in LAYOUTS for seed in range(20, 25)}:
            raise ValueError(f"Incomplete predictive-distance comparisons in {folder}")
        coefficients[folder] = by_run
    for y, (layout, name) in enumerate(LAYOUTS.items()):
        values = [
            coefficients["g3_trained"][layout, seed] - coefficients["g3_step0"][layout, seed]
            for seed in range(20, 25)
        ]
        ax.scatter(values, [y] * len(values), s=17, color=PREDICTION, alpha=0.45, linewidths=0)
        ax.scatter(mean(values), y, marker="D", s=36, color=PREDICTION, edgecolor="white", lw=0.6)
    ax.set_yticks(range(len(LAYOUTS)), LAYOUTS.values())
    ax.invert_yaxis()
    ax.set_xlabel("Change in partial correlation\n(trained minus initialization)")
    ax.set_title("Predictive distance", loc="left")



def barrier_panel(ax, root, name, measures, ylabel, title):
    by_step = defaultdict(dict)
    for row in read_csv(root / name):
        if row["arm"] != "cross" or row["world"] != "g1_barrier_18":
            continue
        if name == "wall_change_boundary.csv" and row["anchor"] != "face":
            continue
        for key, field, label, color, style in measures:
            if key != row.get("kind", key):
                continue
            step, seed = int(row["step"]), int(row["seed"])
            index = (key, step)
            if seed in by_step[index]:
                raise ValueError(f"Duplicate barrier row for {key=}, {step=}, {seed=}")
            by_step[index][seed] = float(row[field])
    seeds = range(20, 25)
    for key, field, label, color, style in measures:
        steps = sorted(step for measure, step in by_step if measure == key)
        if not {0, 366, 8000, 20000}.issubset(steps) or any(
            set(by_step[key, step]) != set(seeds) for step in steps
        ):
            raise ValueError(f"Incomplete barrier-addition series for {key}")
        for seed in seeds:
            ax.plot(steps, [by_step[key, step][seed] for step in steps], lw=0.6, alpha=0.25, color=color)
        values = [median(by_step[key, step].values()) for step in steps]
        ax.plot(steps, values, lw=1.75, color=color, linestyle=style, label=label)
    ax.set_xscale("symlog", linthresh=100)
    ax.set_xticks([0, 100, 1000, 5000, 20000], ["0", "100", "1k", "5k", "20k"])
    ax.set_xlabel("Updates after barrier addition")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, handlelength=1.7)
    ax.set_title(title, loc="left")


def label_panel(ax, letter):
    title = ax.get_title(loc="left")
    ax.set_title(f"{letter}    {title}", loc="left", fontweight="bold")


def plot_barrier(root, output):
    fig, (displacement, maps) = plt.subplots(1, 2, figsize=(5.9, 2.35), layout="constrained")
    barrier_panel(
        displacement,
        root,
        "wall_change_boundary.csv",
        (
            ("barrier", "disp", "At barrier", HALF_TURN, "-"),
            ("free", "disp", "Free location", ORDINARY, "--"),
        ),
        "Decoded displacement (cells)",
        "Response to forward input",
    )
    barrier_panel(
        maps,
        root,
        "wall_change_codes.csv",
        (
            ("near", "corr_near", "Near barrier", HALF_TURN, "-"),
            ("far", "corr_far", "Far from barrier", ORDINARY, "--"),
        ),
        "Rate-map correlation",
        "Similarity to the parent map",
    )
    label_panel(displacement, "a")
    label_panel(maps, "b")
    fig.savefig(output, metadata={"Title": "Local adaptation after addition of an arena barrier"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Path to project7_retention/reports/data")
    parser.add_argument("output", type=Path, help="Output PDF path")
    parser.add_argument("--barrier-output", type=Path, help="Optional barrier figure PDF")
    args = parser.parse_args()
    with plt.rc_context(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "font.size": 8,
            "legend.fontsize": 7,
            "pdf.fonttype": 42,
        }
    ):
        fig, (left, middle, right) = plt.subplots(
            1, 3, figsize=(7.05, 2.5), width_ratios=[1.12, 1.02, 1.0], layout="constrained"
        )
        checkpoint_panel(left, args.data)
        compass_panel(middle, args.data)
        predictive_panel(right, args.data)
        for label, ax in zip("abc", (left, middle, right), strict=True):
            label_panel(ax, label)
        left.axhline(0, color="#b8bec2", lw=0.6, zorder=0)
        middle.axhline(0, color="#b8bec2", lw=0.6, zorder=0)
        right.axvline(0, color="#b8bec2", lw=0.65, zorder=0)
        fig.savefig(args.output, metadata={"Title": "Geometry changes during predictive training"})
        plt.close(fig)
        if args.barrier_output is not None:
            plot_barrier(args.data, args.barrier_output)


if __name__ == "__main__":
    main()
