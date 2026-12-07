#!/usr/bin/env python3
"""Verify paired continuations and summarize the fixed sRSA/dynamics assays."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/local_worlds/late_learning_analysis"
RULES = ["bptt", "one_step", "head_only"]
KEYS = ["initialization_structure", "initialization_gain", "seed", "experience_seed"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize(out):
    config_path = (
        ROOT / "project5_symmetry/experiments/late_learning_characterization.json"
    )
    cfg = json.loads(config_path.read_text())
    campaign = ROOT / cfg["parent_campaign"]
    arms = json.loads((campaign / "arms.json").read_text())
    assert len(arms) == 108 and all(a["returncode"] == 0 for a in arms)
    assert json.loads((campaign / "record.json").read_text())["status"] == "completed"
    checkpoints = pd.read_csv(out / "checkpoints.csv")
    networks = pd.read_csv(out / "networks.csv")
    traces, readouts, hashes, random_states = [], [], {}, {}
    max_peak = max_swap = 0
    for arm in arms:
        run = next((ROOT / arm["path"]).glob("local-world-*/record.json")).parent
        record = json.loads((run / "record.json").read_text())
        config = record["config"]
        result = record["result"]
        rule = arm["learning_rule"]
        tag = {k: arm[k] for k in KEYS}
        key = tuple(tag.values())
        assert config["checkpoints"] == [600, 800, 1200, 1600, 2000]
        assert result["updates_executed"] == 1400
        max_peak = max(max_peak, result["resources"]["mlx_peak_bytes"])
        max_swap = max(max_swap, result["resources"]["swap_growth_bytes"])
        parent = ROOT / arm["parent_checkpoint"]
        initial = load_file(str(parent / "model.safetensors"))
        reference_population = None
        for step in config["checkpoints"]:
            cp = run / f"checkpoint_{step:04d}"
            readouts.append(
                {
                    **tag,
                    "learning_rule": rule,
                    "step": step,
                    "coordinate_r2": json.loads((cp / "metrics.json").read_text())[
                        "coordinate_r2"
                    ],
                }
            )
            weights = load_file(str(cp / "model.safetensors"))
            if step == 600:
                assert weights.keys() == initial.keys()
                assert all(np.array_equal(weights[k], initial[k]) for k in initial)
                with (
                    np.load(parent / "population.npz") as p,
                    np.load(cp / "population.npz") as q,
                ):
                    assert all(np.array_equal(p[k], q[k]) for k in p.files)
                parent_optimizer = load_file(
                    str(parent / "optimizer_and_rng.safetensors")
                )
                branch_optimizer = load_file(str(cp / "optimizer_and_rng.safetensors"))
                assert parent_optimizer.keys() == branch_optimizer.keys()
                assert all(
                    np.array_equal(parent_optimizer[k], branch_optimizer[k])
                    for k in parent_optimizer
                    if k != "mlx_random_state"
                )
            if rule == "head_only":
                assert all(
                    np.array_equal(weights[k], initial[k])
                    for k in initial
                    if k.startswith(("encoder.", "core."))
                )
                with np.load(cp / "population.npz") as p:
                    if reference_population is None:
                        reference_population = {k: p[k].copy() for k in p.files}
                    assert all(
                        np.array_equal(p[k], reference_population[k]) for k in p.files
                    )
            state = json.loads((cp / "state.json").read_text())
            assert state["step"] == step
            clock = load_file(str(cp / "optimizer_and_rng.safetensors"))["step"]
            assert int(clock) == step
            random_key = (key, step)
            signature = json.dumps(state["numpy_rng"], sort_keys=True)
            assert (
                random_key not in random_states
                or random_states[random_key] == signature
            )
            random_states[random_key] = signature
            hashes[str(cp / "state.json")] = sha(cp / "state.json")
        for item in json.loads((run / "trace.json").read_text()):
            traces.append({**tag, "learning_rule": rule, **item})
        hashes[str(run / "record.json")] = sha(run / "record.json")
    trace = pd.DataFrame(traces)
    trace.to_csv(out / "learning.csv", index=False)
    readout = pd.DataFrame(readouts)
    readout.to_csv(out / "checkpoint_readouts.csv", index=False)
    assert len(networks) == 108 and len(checkpoints) == 540
    per_rule = []
    for rule in RULES:
        n = networks[networks.learning_rule == rule]
        final = checkpoints[
            (checkpoints.learning_rule == rule) & (checkpoints.step == 2000)
        ]
        initial_pass = n.initial_srsa > 0.6
        per_rule.append(
            {
                "learning_rule": rule,
                "parents": len(n),
                "initial_pass_count": int(initial_pass.sum()),
                "final_pass_count": int((n.final_srsa > 0.6).sum()),
                "new_final_pass_count": int(
                    ((n.final_srsa > 0.6) & ~initial_pass).sum()
                ),
                "initially_passing_retained_count": int(
                    ((n.final_srsa > 0.6) & initial_pass).sum()
                ),
                "ever_pass_count": int(n.first_recorded_map_step.notna().sum()),
                "confirmed_pass_count": int(n.map_confirmation_step.notna().sum()),
                "mean_final_srsa": float(n.final_srsa.mean()),
                "minimum_final_srsa": float(n.final_srsa.min()),
                "maximum_final_srsa": float(n.final_srsa.max()),
                "mean_final_coordinate_r2": float(
                    readout[
                        (readout.learning_rule == rule) & (readout.step == 2000)
                    ].coordinate_r2.mean()
                ),
                "balanced_assay_final_pass_count": int(
                    (final.srsa_balanced > 0.6).sum()
                ),
                "position_mean_assay_final_pass_count": int(
                    (final.srsa_position_means > 0.6).sum()
                ),
                "mean_clamped_confirmed_fraction": float(
                    final.clamped_confirmed_fraction.mean()
                ),
                "mean_driven_final_perturbation_ratio": float(
                    final.driven_final_perturbation_ratio.mean()
                ),
                "mean_driven_peak_operator_gain": float(
                    final.driven_peak_operator_gain.mean()
                ),
                "mean_final_prediction_mse": float(
                    trace[
                        (trace.learning_rule == rule) & (trace.step == 2000)
                    ].validation_loss.mean()
                ),
            }
        )
    per_rule = pd.DataFrame(per_rule)
    per_rule.to_csv(out / "rule_summary.csv", index=False)
    condition = (
        checkpoints.groupby(
            ["initialization_structure", "initialization_gain", "learning_rule", "step"]
        )
        .agg(
            srsa_mean=("srsa", "mean"),
            srsa_min=("srsa", "min"),
            srsa_max=("srsa", "max"),
            pass_count=("srsa", lambda a: int((a > 0.6).sum())),
            clamped_mean=("clamped_confirmed_fraction", "mean"),
            driven_recovery_mean=("driven_final_perturbation_ratio", "mean"),
        )
        .reset_index()
    )
    condition.to_csv(out / "condition_summary.csv", index=False)
    pivot = networks.pivot(index=KEYS, columns="learning_rule", values="final_srsa")
    assert len(pivot) == 36 and not pivot.isna().any().any()
    pivot["one_step_minus_bptt"] = pivot.one_step - pivot.bptt
    pivot["head_only_minus_bptt"] = pivot.head_only - pivot.bptt
    pivot.to_csv(out / "paired_final_scores.csv")
    paired = {
        rule: {
            "mean": float(pivot[f"{rule}_minus_bptt"].mean()),
            "minimum": float(pivot[f"{rule}_minus_bptt"].min()),
            "maximum": float(pivot[f"{rule}_minus_bptt"].max()),
            "positive_count": int((pivot[f"{rule}_minus_bptt"] > 0).sum()),
        }
        for rule in ["one_step", "head_only"]
    }
    source = out / "source" / sha(__file__)[:16] / Path(__file__).name
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(Path(__file__).read_bytes())
    checks = {
        "n_paired_parents": 36,
        "n_dependent_branches": 108,
        "n_checkpoints": 540,
        "all_initial_weights_and_activity_match_parent": True,
        "all_parent_clocks_restored": True,
        "all_initial_optimizer_moments_bitwise_match_parent": True,
        "all_triplet_experience_rng_states_match": True,
        "head_only_representation_bitwise_unchanged": True,
        "maximum_tracked_mlx_peak_bytes": max_peak,
        "maximum_recorded_new_swap_bytes": max_swap,
        "paired_final_srsa_differences": paired,
        "rule_summary": per_rule.to_dict("records"),
        "source_hashes": hashes,
        "analysis_source_sha256": sha(__file__),
        "analysis_source_snapshot": str(source),
        "limitations": [
            "Paired exploratory crossed seeds; no independence across branches or checkpoint pairs.",
            "One fixed arena and one common diagnostic history bank; no animal fit or policy intervention.",
            "Two-checkpoint confirmation does not establish permanent memory or an attractor mechanism.",
            "These rules differ only after the same first 600 BPTT updates. One-step credit is not a local eligibility rule.",
        ],
    }
    (out / "verification.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(per_rule.to_string(index=False))
    print(
        json.dumps(
            {
                "paired_final_srsa_differences": paired,
                "maximum_recorded_new_swap_bytes": max_swap,
            },
            indent=2,
        )
    )


def plot(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = pd.read_csv(out / "checkpoints.csv")
    labels = {
        "bptt": "Full temporal credit",
        "one_step": "One-step temporal credit",
        "head_only": "Frozen representation",
    }
    colors = {"bptt": "#0072B2", "one_step": "#D55E00", "head_only": "#555555"}
    styles = {"bptt": "-", "one_step": "--", "head_only": ":"}
    fig, axes = plt.subplots(
        2, 3, figsize=(12, 7), sharex=True, sharey=True, layout="constrained"
    )
    for col, structure in enumerate(["iid", "orthogonal", "identity"]):
        for row, gain in enumerate([0.5, 1.0]):
            ax = axes[row, col]
            for rule in RULES:
                selected = data[
                    (data.initialization_structure == structure)
                    & (data.initialization_gain == gain)
                    & (data.learning_rule == rule)
                ]
                grouped = selected.groupby("step").srsa
                mean = grouped.mean()
                low = grouped.min()
                high = grouped.max()
                ax.fill_between(
                    mean.index, low, high, color=colors[rule], alpha=0.10, lw=0
                )
                ax.plot(
                    mean.index,
                    mean,
                    color=colors[rule],
                    ls=styles[rule],
                    marker="o",
                    ms=3,
                    label=labels[rule],
                )
                end = selected[selected.step == 2000]
                ax.scatter(
                    np.full(len(end), 2000),
                    end.srsa,
                    color=colors[rule],
                    s=11,
                    alpha=0.7,
                )
            ax.axhline(0.6, color="#777777", ls=":", lw=1)
            ax.set(title=f"{structure}, gain {gain:g}", xticks=[600, 1200, 2000])
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=0.12)
    axes[0, 0].legend(fontsize=8, loc="lower right")
    for ax in axes[1]:
        ax.set_xlabel("Absolute optimizer update")
    for ax in axes[:, 0]:
        ax.set_ylabel("Canonical unaveraged sRSA")
    fig.suptitle(
        "Later map development from identical parent circuits\nLines: six crossed instances per condition; shading: observed range, not confidence interval",
        fontsize=12,
    )
    for ext in ["png", "pdf"]:
        fig.savefig(
            out / f"late_map_emergence.{ext}",
            dpi=180,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    final = data[data.step == 2000]
    for rule in RULES:
        d = final[final.learning_rule == rule]
        axes[0].scatter(
            d.weight_spectral_radius,
            d.clamped_confirmed_fraction,
            color=colors[rule],
            s=22,
            alpha=0.7,
            label=labels[rule],
        )
        axes[1].scatter(
            d.srsa, d.clamped_confirmed_fraction, color=colors[rule], s=22, alpha=0.7
        )
        curve = (
            data[data.learning_rule == rule]
            .groupby("step")
            .driven_peak_operator_gain.mean()
        )
        axes[2].plot(
            curve.index, curve, color=colors[rule], ls=styles[rule], marker="o", ms=3
        )
    axes[0].set(
        xlabel="Raw recurrent spectral radius",
        ylabel="Clamped confirmed fraction",
        title="Raw spectrum versus driven settling",
    )
    axes[1].axvline(0.6, color="#777777", ls=":", lw=1)
    axes[1].set(
        xlabel="Canonical unaveraged sRSA",
        ylabel="Clamped confirmed fraction",
        title="Map quality versus settling",
    )
    axes[2].axhline(1, color="#777777", ls=":", lw=1)
    axes[2].set(
        xlabel="Absolute optimizer update",
        ylabel="Peak finite-time operator gain",
        title="Transient amplification during learning",
    )
    axes[0].legend(fontsize=7)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.12)
    for ext in ["png", "pdf"]:
        fig.savefig(
            out / f"late_dynamics.{ext}",
            dpi=180,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    summarize(args.out)
    plot(args.out)
