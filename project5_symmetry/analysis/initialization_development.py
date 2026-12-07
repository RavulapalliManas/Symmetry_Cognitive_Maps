#!/usr/bin/env python3
"""Audit the crossed initialization pilot and measure longitudinal spatial tuning.

Read one checkpoint at a time. A saved population pair is 2*324*24*48*4 bytes.
The largest supplemental inference population is 1024*24*48*4 bytes, excluding
runtime buffers. Inference uses one model under a 1 GiB MLX cap and RAM/swap guards.
No state-by-state dense operator, training, or checkpoint selection is performed.
Run --analyze with the MLX lab Python; --plot uses the existing Matplotlib Python.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def save_rows(path, rows):
    if not rows:
        raise ValueError("Refuse an empty result table")
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def column_correlation(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a - a.mean(0), b - b.mean(0)
    denominator = np.sqrt(np.sum(a * a, 0) * np.sum(b * b, 0))
    return np.divide(
        np.sum(a * b, 0),
        denominator,
        out=np.full(a.shape[1], np.nan),
        where=denominator > 1e-12,
    )


def linear_cka(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    cross = np.einsum("ni,nj->ij", a, b)
    aa = np.einsum("ni,nj->ij", a, a)
    bb = np.einsum("ni,nj->ij", b, b)
    denominator = np.linalg.norm(aa) * np.linalg.norm(bb)
    return float(np.sum(cross * cross) / denominator) if denominator else float("nan")


def spatial_means(hidden, endpoints, n_states=81):
    if set(np.unique(endpoints)) != set(range(n_states)):
        raise ValueError("Spatial map needs every endpoint")
    return np.stack([hidden[endpoints == s, -1].mean(0) for s in range(n_states)])


def activity_fields(rate, next_state, fraction=0.5, minimum_cells=2):
    """Connected high-activity components, not a biological place-cell classifier."""
    rate = np.asarray(rate, float)
    if not np.isfinite(rate).all() or rate.min() < -1e-7:
        raise ValueError("Field assay requires finite nonnegative model activity")
    if np.ptp(rate) <= 1e-8 or rate.max() <= 1e-8:
        return []
    remaining = set(np.flatnonzero(rate >= fraction * rate.max()).tolist())
    fields = []
    while remaining:
        stack = [remaining.pop()]
        group = []
        while stack:
            state = stack.pop()
            group.append(state)
            neighbors = set(next_state[state, :4].tolist()) & remaining
            remaining.difference_update(neighbors)
            stack.extend(neighbors)
        if len(group) >= minimum_cells:
            fields.append(group)
    return fields


def confirmed_crossing(steps, values, criterion, consecutive, lower=True):
    """Time of confirmation on the recorded clock; None means right-censored."""
    if len(steps) != len(values) or np.any(np.diff(steps) <= 0) or consecutive < 1:
        raise ValueError("Invalid acquisition series")
    streak = 0
    for step, value in zip(steps, values):
        good = np.isfinite(value) and (
            value <= criterion if lower else value >= criterion
        )
        streak = streak + 1 if good else 0
        if streak >= consecutive:
            return int(step)
    return None


def fit_position(features, targets, penalty):
    mean = features.mean(0)
    scale = np.maximum(features.std(0), 0.01)
    x = (features - mean) / scale
    center = targets.mean(0)
    gram = np.einsum("ni,nj->ij", x, x) / len(x)
    cross = np.einsum("ni,nj->ij", x, targets - center) / len(x)
    return (
        mean,
        scale,
        np.linalg.solve(gram + penalty * np.eye(x.shape[1]), cross),
        center,
    )


def predict_position(fit, features):
    mean, scale, weights, center = fit
    return np.einsum("...i,ij->...j", (features - mean) / scale, weights) + center


def r2_score(truth, predicted):
    return 1.0 - float(
        np.sum((truth - predicted) ** 2) / np.sum((truth - truth.mean(0)) ** 2)
    )


def factor_partition(rows, key):
    """Descriptive balanced two-factor SS, not estimated random-effect variances."""
    seeds = sorted({r["seed"] for r in rows})
    streams = sorted({r["experience_seed"] for r in rows})
    matrix = np.array(
        [
            [
                next(
                    r[key] for r in rows if r["seed"] == s and r["experience_seed"] == e
                )
                for e in streams
            ]
            for s in seeds
        ]
    )
    grand = matrix.mean()
    row = matrix.mean(1, keepdims=True)
    col = matrix.mean(0, keepdims=True)
    terms = {
        "weight_seed": len(streams) * float(np.sum((row - grand) ** 2)),
        "experience_stream": len(seeds) * float(np.sum((col - grand) ** 2)),
        "interaction_unresolved": float(np.sum((matrix - row - col + grand) ** 2)),
    }
    total = sum(terms.values())
    return {k: v / total if total > 1e-20 else None for k, v in terms.items()}


def robustness(run, config, fit, testing, coordinates, natural):
    from project5_symmetry.experiments.local_world_training import Predictor, encode, mx

    model = Predictor("relu_rnn", config["hidden"], config["horizon"])
    model.load_weights(
        str(run / f"checkpoint_{config['updates']:04d}/model.safetensors")
    )
    rng = np.random.default_rng(74000)
    x = testing["inputs"]
    noise = rng.normal(0, config["sensor_noise_standard_deviation"], x[:, :, :8].shape)
    noisy = x.copy()
    noisy[:, :, :8] += noise.astype(np.float32)
    occluded = x.copy()
    start = config["occlusion_start_frame"]
    occluded[:, start:, :8] = 0
    hidden_clean = encode(model, x)
    hidden_noisy = encode(model, noisy)
    hidden_occluded = encode(model, occluded)
    truth = coordinates[testing["endpoints"]]
    summary = {
        "clean_r2": r2_score(truth, predict_position(fit, hidden_clean[:, -1])),
        "noisy_r2": r2_score(truth, predict_position(fit, hidden_noisy[:, -1])),
        "occluded_r2": r2_score(truth, predict_position(fit, hidden_occluded[:, -1])),
    }
    natural_h = [encode(model, bank["inputs"]) for bank in natural]
    natural_fit = fit_position(
        natural_h[0][:, -1].astype(float),
        coordinates[natural[0]["endpoints"]].astype(float),
        config["ridge"],
    )
    natural_target = coordinates[natural[1]["endpoints"]]
    summary["natural_history_fixed_readout_r2"] = r2_score(
        natural_target, predict_position(fit, natural_h[1][:, -1])
    )
    summary["natural_history_refitted_readout_r2"] = r2_score(
        natural_target, predict_position(natural_fit, natural_h[1][:, -1])
    )
    natural_maps = [
        spatial_means(h, b["endpoints"]) for h, b in zip(natural_h, natural)
    ]
    natural_r = column_correlation(*natural_maps)
    summary["natural_history_reliable_fraction"] = float(np.mean(natural_r >= 0.5))
    lag_rows = []
    for t in range(start - 1, x.shape[1]):
        target = coordinates[testing["states"][:, t]]
        a = predict_position(fit, hidden_clean[:, t])
        b = predict_position(fit, hidden_occluded[:, t])
        lag_rows.append(
            {
                "occluded_frames": t - start + 1,
                "clean_coordinate_mae": float(np.abs(a - target).mean()),
                "occluded_coordinate_mae": float(np.abs(b - target).mean()),
            }
        )
    with np.load(run / "validation.npz") as bank:
        vx, plan, target = (bank[k] for k in ("inputs", "plan", "targets"))
        altered = vx.copy()
        altered[:, :, :8] += rng.normal(
            0, config["sensor_noise_standard_deviation"], altered[:, :, :8].shape
        ).astype(np.float32)
        prediction = model(mx.array(vx), mx.array(plan))
        changed = model(mx.array(altered), mx.array(plan))
        mx.eval(prediction, changed)
        summary["recomputed_clean_prediction_mse"] = float(
            np.mean((np.asarray(prediction) - target) ** 2)
        )
        summary["noisy_prediction_mse"] = float(
            np.mean((np.asarray(changed) - target) ** 2)
        )
    if not np.isfinite(list(summary.values())).all():
        raise ValueError("Nonfinite robustness result")
    return summary, lag_rows


def analyze(campaign, out):
    campaign = Path(campaign)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    record = json.loads((campaign / "record.json").read_text())
    if record["status"] != "completed":
        raise ValueError(
            "Analysis requires a complete campaign; do not select completed arms"
        )
    protocol = json.loads((campaign / "protocol.json").read_text())
    if protocol["worlds"] != ["open"] or protocol["models"] != ["relu_rnn"]:
        raise ValueError(
            "This analysis is specific to the flat-arena ReLU-RNN protocol"
        )
    from project5_symmetry.experiments.local_world_training import (
        mx,
        psutil,
        resources,
        set_limits,
    )

    set_limits(protocol["mlx_memory_gib"])
    initial_swap = psutil.swap_memory().used
    source_hash = digest(__file__)
    snapshot_path = out / "source" / source_hash[:16] / Path(__file__).name
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    if snapshot_path.exists():
        assert digest(snapshot_path) == source_hash
    else:
        snapshot_path.write_bytes(Path(__file__).read_bytes())
    arms = json.loads((campaign / "arms.json").read_text())
    expected = (
        len(protocol["seeds"])
        * len(protocol["experience_seeds"])
        * len(protocol["initialization_structures"])
        * len(protocol["initialization_gains"])
    )
    assert len(arms) == expected and all(a["returncode"] == 0 for a in arms)
    # Post-hoc probe-support diagnostic: a second, independently fixed input process.
    # No weights or hyperparameters are selected using these evaluations.
    from project5_symmetry.environments.local_worlds import make_world, sample

    world = make_world("open")
    natural = []
    for seed in (81000, 82000):
        bank = sample(
            world,
            1024,
            protocol["frames"],
            protocol["horizon"],
            np.random.default_rng(seed),
            0.0,
        )
        bank["states"] = bank["states"][:, : protocol["frames"]]
        bank["endpoints"] = bank["states"][:, -1]
        assert len(np.unique(bank["endpoints"])) == 81
        natural.append(bank)
    for name, bank in zip(("fitting", "testing"), natural):
        np.savez_compressed(out / f"natural_{name}_probes.npz", **bank)
    assert not {s.tobytes() for s in natural[0]["states"]} & {
        s.tobytes() for s in natural[1]["states"]
    }
    curves, networks, units, lag_rows = [], [], [], []
    hashes = {
        str(path): digest(path)
        for path in (
            out / "natural_fitting_probes.npz",
            out / "natural_testing_probes.npz",
        )
    }
    other_weights = {}
    streams = {}
    common_bank_hashes = {}
    initial_weights = {}
    max_r2_error = 0.0
    max_loss_error = 0.0
    for arm in arms:
        resources(protocol, initial_swap)
        records = list(Path(arm["path"]).glob("local-world-*/record.json"))
        assert len(records) == 1
        rp = records[0]
        run = rp.parent
        rd = json.loads(rp.read_text())
        config = rd["config"]
        assert rd["status"] == "completed"
        init = json.loads((run / "initialization.json").read_text())
        tag = {
            k: config[k]
            for k in (
                "seed",
                "experience_seed",
                "initialization_structure",
                "initialization_gain",
            )
        }
        key = tag["seed"]
        others = init["other_parameter_hashes"]
        assert other_weights.setdefault(key, others) == others
        with np.load(run / "world.npz") as bank:
            coordinates = bank["coordinates"]
            next_state = bank["next_state"]
        probes = []
        for name in ("fitting", "testing"):
            path = run / f"{name}_probes.npz"
            hashes[str(path)] = digest(path)
            with np.load(path) as bank:
                probes.append({k: bank[k] for k in bank.files})
            for k, value in probes[-1].items():
                h = hashlib.sha256(value.tobytes()).hexdigest()
                assert common_bank_hashes.setdefault((name, k), h) == h
            assert np.all(
                np.bincount(probes[-1]["endpoints"]) == config["probe_repeats"]
            )
        with np.load(run / "validation.npz") as bank:
            for k in bank.files:
                h = hashlib.sha256(bank[k].tobytes()).hexdigest()
                assert common_bank_hashes.setdefault(("validation", k), h) == h
        fitting, testing = probes
        physical = lambda bank: {
            s.tobytes() + a.tobytes() for s, a in zip(bank["states"], bank["actions"])
        }
        assert not physical(fitting) & physical(testing)
        trace_path = run / "trace.json"
        trace = json.loads(trace_path.read_text())
        steps = np.array([r["step"] for r in trace])
        losses = np.array([r["validation_loss"] for r in trace])
        assert steps[0] == 0 and steps[-1] == protocol["updates"]
        average_loss = float(
            np.sum(0.5 * (losses[1:] + losses[:-1]) * np.diff(steps))
            / (steps[-1] - steps[0])
        )
        loss_crossing = confirmed_crossing(
            steps,
            losses,
            protocol["prediction_loss_criterion"],
            protocol["prediction_criterion_consecutive_logs"],
        )
        initial_map = None
        previous_map = None
        checkpoint_rows = []
        for step in protocol["checkpoints"]:
            cp = run / f"checkpoint_{step:04d}"
            for name in (
                "model.safetensors",
                "population.npz",
                "metrics.json",
                "state.json",
            ):
                hashes[str(cp / name)] = digest(cp / name)
            state = json.loads((cp / "state.json").read_text())["numpy_rng"]
            stream_key = (tag["experience_seed"], step)
            assert streams.setdefault(stream_key, state) == state
            if step == 0:
                init_key = (
                    tag["seed"],
                    tag["initialization_structure"],
                    tag["initialization_gain"],
                )
                assert (
                    initial_weights.setdefault(
                        init_key, hashes[str(cp / "model.safetensors")]
                    )
                    == hashes[str(cp / "model.safetensors")]
                )
            with np.load(cp / "population.npz") as bank:
                fit_h, test_h = bank["fit_hidden"], bank["test_hidden"]
            fit_map = spatial_means(fit_h, fitting["endpoints"])
            test_map = spatial_means(test_h, testing["endpoints"])
            assert fit_map.min() >= 0 and test_map.min() >= 0
            position_fit = fit_position(
                fit_h[:, -1].astype(float),
                coordinates[fitting["endpoints"]].astype(float),
                config["ridge"],
            )
            score = r2_score(
                coordinates[testing["endpoints"]],
                predict_position(position_fit, test_h[:, -1]),
            )
            stored = json.loads((cp / "metrics.json").read_text())["coordinate_r2"]
            max_r2_error = max(max_r2_error, abs(score - stored))
            assert abs(score - stored) < 1e-8
            reliability = column_correlation(fit_map, test_map)
            if initial_map is None:
                initial_map = test_map.copy()
                previous_map = test_map.copy()
            drift = column_correlation(initial_map, test_map)
            previous = column_correlation(previous_map, test_map)
            row = {
                **tag,
                "step": step,
                "input_frame_presentations": step * config["batch"] * config["frames"],
                "coordinate_r2": score,
                "mean_tuning_reliability": float(np.nanmean(reliability)),
                "inactive_or_flat_fraction": float(np.mean(~np.isfinite(reliability))),
                "mean_unit_map_correlation_to_initial": float(np.nanmean(drift)),
                "mean_unit_map_correlation_to_previous": float(np.nanmean(previous)),
                "cka_to_initial": linear_cka(initial_map, test_map),
            }
            for threshold in protocol["tuning_reliability_thresholds"]:
                row[f"reliable_fraction_r{threshold:g}"] = float(
                    np.mean(reliability >= threshold)
                )
            for fraction in protocol["field_peak_fractions"]:
                counts = []
                areas = []
                for unit in range(test_map.shape[1]):
                    groups = activity_fields(test_map[:, unit], next_state, fraction)
                    if reliability[unit] >= 0.5:
                        counts.append(len(groups))
                        areas.extend(len(g) for g in groups)
                    if fraction == 0.5:
                        units.append(
                            {
                                **tag,
                                "step": step,
                                "unit": unit,
                                "reliability": reliability[unit],
                                "correlation_to_initial": drift[unit],
                                "field_count_half_peak": len(groups),
                                "field_area_cells_half_peak": sum(map(len, groups)),
                            }
                        )
                row[f"mean_field_count_peak{fraction:g}"] = (
                    float(np.mean(counts)) if counts else float("nan")
                )
                row[f"mean_field_area_cells_peak{fraction:g}"] = (
                    float(np.mean(areas)) if areas else float("nan")
                )
            curves.append(row)
            checkpoint_rows.append(row)
            previous_map = test_map.copy()
        robust, lag = robustness(
            run, config, position_fit, testing, coordinates, natural
        )
        before = mx.load(str(run / "checkpoint_0000/model.safetensors"))
        after = mx.load(
            str(run / f"checkpoint_{config['updates']:04d}/model.safetensors")
        )
        w0, w1 = (
            np.asarray(weights["core.Whh"]).astype(float) for weights in (before, after)
        )
        assert np.isclose(
            np.linalg.norm(w0),
            config["initialization_gain"] * np.sqrt(config["hidden"]),
            rtol=1e-6,
        )
        relative_change = float(np.linalg.norm(w1 - w0) / np.linalg.norm(w0))
        error = abs(
            robust["recomputed_clean_prediction_mse"]
            - rd["result"]["final_validation_mse"]
        )
        max_loss_error = max(max_loss_error, error)
        assert error < 1e-7
        assert abs(robust["clean_r2"] - checkpoint_rows[-1]["coordinate_r2"]) < 1e-8
        for lr in lag:
            lag_rows.append({**tag, **lr})
        rep_crossing = confirmed_crossing(
            protocol["checkpoints"],
            [r["coordinate_r2"] for r in checkpoint_rows],
            protocol["coordinate_r2_criterion"],
            protocol["coordinate_criterion_consecutive_checkpoints"],
            lower=False,
        )
        networks.append(
            {
                **tag,
                "path": str(run),
                "validation_auc_per_update": average_loss,
                "prediction_criterion_confirmed_step": loss_crossing,
                "coordinate_criterion_confirmed_step": rep_crossing,
                "initial_coordinate_r2": checkpoint_rows[0]["coordinate_r2"],
                "final_coordinate_r2": checkpoint_rows[-1]["coordinate_r2"],
                "final_reliable_fraction": checkpoint_rows[-1][
                    "reliable_fraction_r0.5"
                ],
                "initial_reliable_fraction": checkpoint_rows[0][
                    "reliable_fraction_r0.5"
                ],
                "initial_spectral_radius": init["spectral_radius"],
                "initial_largest_singular_value": init["largest_singular_value"],
                "initial_frobenius_norm": init["frobenius_norm"],
                **robust,
            }
        )
        networks[-1]["relative_recurrent_weight_change"] = relative_change
        norms = [r["gradient_norm"] for r in trace if r["gradient_norm"] is not None]
        networks[-1]["logged_gradient_clip_fraction"] = float(
            np.mean(np.array(norms) > 1.0)
        )
        for path in (rp, run / "initialization.json", trace_path):
            hashes[str(path)] = digest(path)
    groups = []
    for structure in protocol["initialization_structures"]:
        for gain in protocol["initialization_gains"]:
            subset = [
                r
                for r in networks
                if r["initialization_structure"] == structure
                and r["initialization_gain"] == gain
            ]
            metrics = [
                "validation_auc_per_update",
                "initial_coordinate_r2",
                "final_coordinate_r2",
                "initial_reliable_fraction",
                "final_reliable_fraction",
                "clean_r2",
                "noisy_r2",
                "occluded_r2",
                "recomputed_clean_prediction_mse",
                "noisy_prediction_mse",
                "natural_history_fixed_readout_r2",
                "natural_history_refitted_readout_r2",
                "natural_history_reliable_fraction",
            ]
            groups.append(
                {
                    "structure": structure,
                    "gain": gain,
                    "trained_instances": len(subset),
                    "means": {
                        k: float(np.mean([r[k] for r in subset])) for k in metrics
                    },
                    "prediction_criterion_reached": sum(
                        r["prediction_criterion_confirmed_step"] is not None
                        for r in subset
                    ),
                    "coordinate_criterion_reached": sum(
                        r["coordinate_criterion_confirmed_step"] is not None
                        for r in subset
                    ),
                    "descriptive_ss_fractions": {
                        k: factor_partition(subset, k)
                        for k in ["validation_auc_per_update", "final_coordinate_r2"]
                    },
                }
            )
    for name, rows in [
        ("checkpoints", curves),
        ("networks", networks),
        ("units", units),
        ("occlusion", lag_rows),
    ]:
        save_rows(out / f"{name}.csv", rows)
    summary = {
        "scope": protocol["protocol"],
        "campaign": str(campaign.resolve()),
        "n_models": len(networks),
        "n_checkpoints": len(curves),
        "groups": groups,
        "source_hashes": hashes,
        "analysis_source_sha256": digest(__file__),
        "analysis_source_snapshot": str(snapshot_path),
        "analysis_resources": resources(protocol, initial_swap),
        "verification": {
            "other_initial_parameters_match": True,
            "experience_rng_states_match": True,
            "all_probe_banks_match": True,
            "all_validation_banks_match": True,
            "natural_probe_paths_disjoint": True,
            "recurrent_frobenius_norms_verified": True,
            "fit_test_physical_paths_disjoint": True,
            "initial_weights_match_across_experience_streams": True,
            "maximum_coordinate_recount_error": max_r2_error,
            "maximum_prediction_recount_error": max_loss_error,
        },
        "limits": [
            protocol["claim_limits"],
            protocol["replication_unit"],
            "Field components are thresholded activity descriptors, not validated biological place cells.",
            "No exact observer or optimal-control bound for the occlusion test.",
            "Unit correlations and population CKA describe different forms of stability.",
            "Original probes use a common movement backbone. Fresh uniform-action histories are a post-hoc support diagnostic; both frozen and refitted readouts are reported.",
            "The supplemental refit uses 1024 fitting histories rather than 324; it is not a matched-sample causal test of probe distribution.",
            "No post-learning interference or biological calendar-time forgetting measured.",
        ],
    }
    (out / "summary.json").write_text(json.dumps(clean(summary), indent=2) + "\n")
    print(
        json.dumps(
            clean(
                {
                    k: summary[k]
                    for k in ["n_models", "n_checkpoints", "groups", "verification"]
                }
            ),
            indent=2,
        )
    )


def plot(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    out = Path(out)
    curves = pd.read_csv(out / "checkpoints.csv")
    net = pd.read_csv(out / "networks.csv")
    summary = json.loads((out / "summary.json").read_text())
    campaign = Path(summary["campaign"])
    colors = {"iid": "#0072B2", "orthogonal": "#D55E00", "identity": "#009E73"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for structure, color in colors.items():
        for gain, style in [(0.5, "--"), (1.0, "-")]:
            label = f"{structure}, gain {gain:g}"
            subset = curves[
                (curves.initialization_structure == structure)
                & (curves.initialization_gain == gain)
            ]
            for field, ax in [
                ("coordinate_r2", axes[0, 0]),
                ("reliable_fraction_r0.5", axes[0, 1]),
            ]:
                means = subset.groupby("step")[field].mean()
                ax.plot(
                    means.index * 32 * 24,
                    means.values,
                    color=color,
                    ls=style,
                    label=label,
                )
            subset = net[
                (net.initialization_structure == structure)
                & (net.initialization_gain == gain)
            ]
            x = list(colors).index(structure) * 3 + (0 if gain == 0.5 else 1)
            for field, ax in [
                ("validation_auc_per_update", axes[1, 0]),
                ("final_coordinate_r2", axes[1, 1]),
            ]:
                for i, value in enumerate(subset[field]):
                    ax.scatter(
                        x + (i - 2.5) * 0.035, value, color=color, s=20, alpha=0.65
                    )
                ax.scatter(x, subset[field].mean(), marker="_", color=color, s=160)
    axes[0, 0].set(
        ylabel="Cross-history coordinate R²",
        xlabel="Training input-frame presentations",
        title="Spatial decoding during acquisition",
    )
    axes[0, 1].set(
        ylabel="Fraction of 48 units",
        xlabel="Training input-frame presentations",
        title="Tuning reliability r ≥ 0.5",
    )
    axes[1, 0].set(
        ylabel="Validation MSE averaged over learning",
        title="Prediction learning: lower is better",
    )
    axes[1, 1].set(
        ylabel="Cross-history coordinate R²",
        title="Final representation: six crossed instances",
    )
    for ax in axes[0]:
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    for ax in axes[1]:
        ax.set_xticks(
            [0, 1, 3, 4, 6, 7],
            [
                "iid\n0.5",
                "iid\n1",
                "orth\n0.5",
                "orth\n1",
                "identity\n0.5",
                "identity\n1",
            ],
        )
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3)
    fig.suptitle(
        "Initialization and experience in one flat arena\n3 weight seeds × 2 experience streams per condition; descriptive pilot"
    )
    for suffix in ("png", "pdf"):
        fig.savefig(
            out / f"learning.{suffix}", dpi=180, bbox_inches="tight", facecolor="white"
        )
    plt.close(fig)
    with plt.rc_context({"font.size": 11, "axes.titlesize": 13, "legend.fontsize": 9}):
        fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
        for structure, color in colors.items():
            for gain, style in [(0.5, "--"), (1.0, "-")]:
                selected = curves[
                    (curves.initialization_structure == structure)
                    & (curves.initialization_gain == gain)
                ]
                for _, seed_rows in selected.groupby("seed"):
                    values = seed_rows.groupby("step").coordinate_r2.mean()
                    ax.plot(
                        values.index * 32 * 24,
                        values.values,
                        color=color,
                        ls=style,
                        lw=0.6,
                        alpha=0.2,
                    )
                values = selected.groupby("step").coordinate_r2.mean()
                ax.plot(
                    values.index * 32 * 24,
                    values.values,
                    color=color,
                    ls=style,
                    lw=2,
                    marker="o",
                    ms=3,
                    label=f"{structure}, gain {gain:g}",
                )
        ax.set(
            xlabel="Training input-frame presentations",
            ylabel="Cross-history coordinate R²",
            title="An initial spatial-readout advantage need not survive learning",
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.15)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
        ax.legend(loc="lower right", ncol=2, frameon=False)
        fig.suptitle(
            "One flat arena; 3 weight seeds × 2 experience streams\nThick: condition means. Thin: weight-seed means across streams.",
            fontsize=10,
        )
        for suffix in ("png", "pdf"):
            fig.savefig(
                out / f"acquisition.{suffix}",
                dpi=180,
                bbox_inches="tight",
                facecolor="white",
            )
        plt.close(fig)
    arms = json.loads((campaign / "arms.json").read_text())
    fig, axes = plt.subplots(6, 3, figsize=(8, 12), constrained_layout=True)
    for row, (structure, gain) in enumerate((s, g) for s in colors for g in (0.5, 1.0)):
        arm = next(
            a
            for a in arms
            if a["seed"] == 0
            and a["experience_seed"] == 101
            and a["initialization_structure"] == structure
            and a["initialization_gain"] == gain
        )
        run = next(Path(arm["path"]).glob("local-world-*/record.json")).parent
        with np.load(run / "testing_probes.npz") as bank:
            endpoints = bank["endpoints"]
        maps = []
        for step in (0, 120, 600):
            with np.load(run / f"checkpoint_{step:04d}/population.npz") as bank:
                maps.append(
                    spatial_means(bank["test_hidden"], endpoints)[:, 0].reshape(9, 9)
                )
        vmax = max(float(m.max()) for m in maps)
        for col, (step, m) in enumerate(zip((0, 120, 600), maps)):
            image = axes[row, col].imshow(
                m, origin="lower", vmin=0, vmax=max(vmax, 1e-8), cmap="viridis"
            )
            axes[row, col].set_xticks([0, 4, 8])
            axes[row, col].set_yticks([0, 4, 8])
            if row == 0:
                axes[row, col].set_title(f"Update {step}")
            if col == 0:
                axes[row, col].set_ylabel(f"{structure}, {gain:g}\nrow")
            if row == 5:
                axes[row, col].set_xlabel("column")
        fig.colorbar(image, ax=axes[row, :], label="Model activity", shrink=0.85)
    fig.suptitle(
        "Spatial activity of unit 0 across experience\nWeight seed 0, experience stream 101; fixed unit index, no tuning-based selection\nOne color scale per row; these are activity fields, not spike-rate measurements",
        fontsize=11,
    )
    for suffix in ("png", "pdf"):
        fig.savefig(
            out / f"fields.{suffix}", dpi=180, bbox_inches="tight", facecolor="white"
        )
    plt.close(fig)
    lag = pd.read_csv(out / "occlusion.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for structure, color in colors.items():
        for gain, style in [(0.5, "--"), (1.0, "-")]:
            subset = lag[
                (lag.initialization_structure == structure)
                & (lag.initialization_gain == gain)
            ]
            for field, ax in [
                ("clean_coordinate_mae", axes[0]),
                ("occluded_coordinate_mae", axes[1]),
            ]:
                means = subset.groupby("occluded_frames")[field].mean()
                ax.plot(
                    means.index,
                    means.values,
                    color=color,
                    ls=style,
                    label=f"{structure}, {gain:g}",
                )
    axes[0].set(
        title="Continued sensory evidence",
        ylabel="Fixed-readout coordinate MAE (grid cells)",
    )
    axes[1].set(title="Sensory channels removed after frame 8")
    for ax in axes:
        ax.set_xlabel("Frames since sensory occlusion")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.15)
    axes[1].legend(ncol=2, fontsize=8)
    fig.suptitle(
        "A runtime evidence-loss test, not long-term forgetting\nActions and realized movement remain available; weights and readout are frozen"
    )
    for suffix in ("png", "pdf"):
        fig.savefig(
            out / f"occlusion.{suffix}", dpi=180, bbox_inches="tight", facecolor="white"
        )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--analyze", type=Path)
    modes.add_argument("--plot", action="store_true")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "outputs/local_worlds/initialization_analysis",
    )
    args = parser.parse_args()
    analyze(args.analyze, args.out) if args.analyze else plot(args.out)


if __name__ == "__main__":
    main()
