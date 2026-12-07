#!/usr/bin/env python3
"""Re-score sRSA and characterize saved initialization/dynamics without training.

Canonical sRSA uses <=1024 fixed samples: one FP32 pair matrix is 4 MiB.
Clamped populations contain <=72*129*48 float64 values (3.5 MiB).
One checkpoint is read at a time. Float64 cell dynamics must reproduce saved
MLX trajectories within the frozen parity tolerance before any intervention.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from project5_symmetry.analysis.initialization_development import (
    clean,
    digest,
    linear_cka,
    save_rows,
    spatial_means,
)
from project5_symmetry.evaluation.metrics import srsa

CONFIG = ROOT / "project5_symmetry/experiments/initialization_characterization.json"


def load_bank(path):
    with np.load(path) as bank:
        return {key: bank[key] for key in bank.files}


def criterion_crossing(steps, scores, threshold=0.6, consecutive=1):
    """Strict user criterion; return confirmation time, None for nonreachers."""
    if len(steps) != len(scores) or np.any(np.diff(steps) <= 0) or consecutive < 1:
        raise ValueError("Invalid map-emergence clock")
    count = 0
    for step, score in zip(steps, scores):
        count = count + 1 if np.isfinite(score) and score > threshold else 0
        if count >= consecutive:
            return int(step)
    return None


class FrozenRateRNN:
    """Mathematical cell corresponding to the saved MLX nonnegative-rate model."""

    def __init__(self, weights):
        self.w = {k: np.asarray(v, dtype=np.float64) for k, v in weights.items()}
        self.recurrent = self.w["core.Whh"]

    def drive(self, inputs):
        encoded = np.tanh(
            np.einsum("...i,ji->...j", inputs, self.w["encoder.weight"])
            + self.w["encoder.bias"]
        )
        return (
            np.einsum("...i,ji->...j", encoded, self.w["core.Wxh"])
            + self.w["core.bias"]
        )

    def step_drive(self, drive, state):
        return np.maximum(0, drive + np.einsum("ni,ji->nj", state, self.recurrent))

    def encode(self, inputs, state=None):
        drive = self.drive(inputs)
        if state is None:
            state = np.zeros((len(inputs), len(self.recurrent)))
        values = []
        for t in range(inputs.shape[1]):
            state = self.step_drive(drive[:, t], state)
            values.append(state)
        return np.stack(values, axis=1)


def matrix_fingerprint(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite recurrent matrix")
    singular = np.linalg.svd(matrix, compute_uv=False)
    eigenvalues = np.linalg.eigvals(matrix)
    energy = float(np.sum(singular**2))
    # Explicit contractions avoid spurious Accelerate matmul FP-status warnings
    # following LAPACK calls on some Mac NumPy builds. The quantity is unchanged.
    commutator = np.einsum("ki,kj->ij", matrix, matrix) - np.einsum(
        "ik,jk->ij", matrix, matrix
    )
    return {
        "frobenius_norm": np.sqrt(energy),
        "spectral_radius": float(np.abs(eigenvalues).max()),
        "operator_norm": float(singular[0]),
        "smallest_singular_value": float(singular[-1]),
        "singular_participation_ratio": energy**2 / float(np.sum(singular**4))
        if energy
        else 0.0,
        "normalized_nonnormality": float(np.linalg.norm(commutator) / energy)
        if energy
        else 0.0,
        "diagonal_energy_fraction": float(np.sum(np.diag(matrix) ** 2) / energy)
        if energy
        else 0.0,
        "positive_entry_fraction": float(np.mean(matrix > 0)),
        "negative_entry_fraction": float(np.mean(matrix < 0)),
        "zero_entry_fraction": float(np.mean(np.abs(matrix) < 1e-8)),
    }


def clamped_probe(model, fit_h, test_h, fitting, testing, observations, config):
    starts = []
    inputs = []
    labels = []
    for location in config["clamped_locations"]:
        for hidden, bank in [(fit_h, fitting), (test_h, testing)]:
            selected = hidden[bank["endpoints"] == location, -1]
            for h in selected:
                starts.append(h)
                labels.append(location)
                x = np.zeros(14)
                x[:8] = observations[location]
                x[12] = 1.0
                inputs.append(x)
    h = np.array(starts, dtype=float)
    initial = h.copy()
    drive = model.drive(np.array(inputs))
    alive = np.ones(len(h), dtype=bool)
    streak = np.zeros(len(h), int)
    first = np.full(len(h), -1, int)
    residual = np.full(len(h), np.nan)
    rows = []
    for step in range(1, config["clamped_steps"] + 1):
        ids = np.flatnonzero(alive)
        if not len(ids):
            break
        following = model.step_drive(drive[ids], h[ids])
        norms = np.linalg.norm(following, axis=1)
        good = np.isfinite(following).all(1) & (norms < config["divergence_state_norm"])
        alive[ids[~good]] = False
        valid = ids[good]
        following = following[good]
        residual[valid] = np.linalg.norm(following - h[valid], axis=1) / (
            1 + np.linalg.norm(h[valid], axis=1)
        )
        h[valid] = following
        small = residual[valid] < config["relative_fixed_point_residual_tolerance"]
        streak[valid] = np.where(small, streak[valid] + 1, 0)
        confirmed = valid[
            (streak[valid] >= config["confirmation_steps"]) & (first[valid] < 0)
        ]
        first[confirmed] = step
        rows.append(
            {
                "step": step,
                "mean_relative_step": float(np.nanmean(residual[alive]))
                if alive.any()
                else np.nan,
                "fraction_below_residual_tolerance": float(
                    np.mean(
                        alive
                        & (residual < config["relative_fixed_point_residual_tolerance"])
                    )
                ),
                "diverged_fraction": float(np.mean(~alive)),
            }
        )
    final_residual = np.full(len(h), np.nan)
    if alive.any():
        update = model.step_drive(drive[alive], h[alive])
        final_residual[alive] = np.linalg.norm(update - h[alive], axis=1) / (
            1 + np.linalg.norm(h[alive], axis=1)
        )
    spread = []
    labels = np.array(labels)
    for location in config["clamped_locations"]:
        mask = labels == location
        if not alive[mask].all():
            continue
        before = initial[mask] - initial[mask].mean(0)
        after = h[mask] - h[mask].mean(0)
        if np.linalg.norm(before) > 1e-12:
            spread.append(np.linalg.norm(after) / np.linalg.norm(before))
    metrics = {
        "clamped_confirmed_fraction": float(np.mean((first >= 0) & alive)),
        "clamped_final_near_fixed_fraction": float(
            np.mean(
                alive
                & (final_residual < config["relative_fixed_point_residual_tolerance"])
            )
        ),
        "clamped_diverged_fraction": float(np.mean(~alive)),
        "clamped_median_confirmation_step": float(
            np.median(first[(first >= 0) & alive])
        )
        if np.any((first >= 0) & alive)
        else np.nan,
        "clamped_mean_final_residual": float(np.nanmean(final_residual))
        if alive.any()
        else np.nan,
        "clamped_history_spread_ratio": float(np.mean(spread)) if spread else np.nan,
    }
    return metrics, rows


def driven_probe(model, inputs, hidden, config):
    start = config["perturbation_frame"]
    n = config["same_input_perturbation_rows"]
    state = hidden[:n, start - 1].astype(float).copy()
    rng = np.random.default_rng(94000)
    direction = rng.normal(size=state.shape)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    size = config["perturbation_relative_rms"] * np.maximum(
        np.linalg.norm(state, axis=1),
        np.sqrt(state.shape[1]) * config["perturbation_rms_floor"],
    )
    perturbed = state + direction * size[:, None]
    count = config["jacobian_trajectories"]
    product = np.broadcast_to(
        np.eye(state.shape[1]), (count, state.shape[1], state.shape[1])
    ).copy()
    drive = model.drive(inputs[:n])
    rows = []
    for t in range(start, inputs.shape[1]):
        pre = drive[:, t] + np.einsum("ni,ji->nj", state, model.recurrent)
        jacobian = (pre[:count] > 0)[:, :, None] * model.recurrent[None]
        product = np.einsum("nij,njk->nik", jacobian, product)
        state = np.maximum(pre, 0)
        perturbed = model.step_drive(drive[:, t], perturbed)
        delta = np.linalg.norm(perturbed - state, axis=1) / size
        gain = np.linalg.svd(product, compute_uv=False)[:, 0]
        rows.append(
            {
                "elapsed_frames": t - start + 1,
                "mean_finite_perturbation_ratio": float(delta.mean()),
                "mean_linear_operator_gain": float(gain.mean()),
                "maximum_linear_operator_gain": float(gain.max()),
            }
        )
    return {
        "driven_final_perturbation_ratio": rows[-1]["mean_finite_perturbation_ratio"],
        "driven_peak_perturbation_ratio": max(
            r["mean_finite_perturbation_ratio"] for r in rows
        ),
        "driven_final_operator_gain": rows[-1]["mean_linear_operator_gain"],
        "driven_peak_operator_gain": max(
            r["maximum_linear_operator_gain"] for r in rows
        ),
    }, rows


def sample_indices(testing, config):
    states = testing["states"]
    rng = np.random.default_rng(config["primary_timepoint_seed"])
    eligible = (
        np.arange(states.size)
        .reshape(states.shape)[:, config["burn_in_frames"] :]
        .reshape(-1)
    )
    primary = rng.choice(eligible, config["primary_timepoints"], replace=False)
    balanced = np.concatenate(
        [
            rng.choice(
                eligible[states.reshape(-1)[eligible] == s],
                config["balanced_timepoints_per_location"],
                replace=False,
            )
            for s in range(81)
        ]
    )
    return primary, balanced


def score_population(hidden, testing, coordinates, indices):
    primary, balanced = indices
    flat = hidden.reshape(-1, hidden.shape[-1])
    states = testing["states"].reshape(-1)

    def score(x, p):
        return float(srsa(x, p, max_n=len(x)))

    means = spatial_means(hidden, testing["endpoints"])
    return {
        "srsa": score(flat[primary], coordinates[states[primary]]),
        "srsa_balanced": score(flat[balanced], coordinates[states[balanced]]),
        "srsa_endpoints": score(hidden[:, -1], coordinates[testing["endpoints"]]),
        "srsa_position_means": score(means, coordinates),
        "position_kernel_alignment": linear_cka(means, coordinates),
        "zero_activity_sample_fraction": float(
            np.mean(np.linalg.norm(flat[primary], axis=1) == 0)
        ),
        "active_fraction": float(np.mean(flat[primary] > 0)),
    }


def calibration(testing, coordinates, observations, indices):
    index = indices[0]
    states = testing["states"].reshape(-1)[index]
    positions = coordinates[states]
    centers = coordinates
    ideal = np.exp(
        -np.sum((positions[:, None] - centers[None]) ** 2, axis=2) / (2 * 1.5**2)
    )
    rng = np.random.default_rng(95000)
    random = rng.normal(size=ideal.shape)
    controls = {
        "ideal_gaussian_place_code": float(srsa(ideal, positions, max_n=len(index))),
        "random_code": float(srsa(random, positions, max_n=len(index))),
        "current_observation": float(
            srsa(observations[states], positions, max_n=len(index))
        ),
        "full_current_input": float(
            srsa(testing["inputs"].reshape(-1, 14)[index], positions, max_n=len(index))
        ),
    }
    assert (
        controls["ideal_gaussian_place_code"] > 0.6
        and abs(controls["random_code"]) < 0.2
    )
    return controls


def analyze(config_path, out):
    config = json.loads(Path(config_path).read_text())
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(config["cpu_threads"])
    start = time.monotonic()
    campaign = ROOT / config["parent_campaign"]
    arms = json.loads((campaign / "arms.json").read_text())
    assert json.loads((campaign / "record.json").read_text())["status"] == "completed"
    assert len(arms) == config.get("expected_models", 36) and all(
        a["returncode"] == 0 for a in arms
    )
    source_hash = digest(__file__)
    source = out / "source" / source_hash[:16] / Path(__file__).name
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(Path(__file__).read_bytes())
    rows = []
    clamp_rows = []
    driven_rows = []
    network_rows = []
    hashes = {str(config_path): digest(config_path)}
    controls = None
    max_parity_error = 0.0
    reference_banks = None
    for arm in arms:
        if time.monotonic() - start > config["analysis_seconds"]:
            raise TimeoutError("Characterization deadline")
        if psutil.virtual_memory().available < config["minimum_available_mib"] * 2**20:
            raise MemoryError("Available-RAM guard")
        run = next(Path(arm["path"]).glob("local-world-*/record.json")).parent
        cfg = json.loads((run / "record.json").read_text())["config"]
        fitting, testing = (
            load_bank(run / "fitting_probes.npz"),
            load_bank(run / "testing_probes.npz"),
        )
        world = load_bank(run / "world.npz")
        coordinates = world["coordinates"]
        indices = sample_indices(testing, config)
        bank_hash = hashlib.sha256(testing["inputs"].tobytes()).hexdigest()
        assert reference_banks is None or reference_banks == bank_hash
        reference_banks = bank_hash
        if controls is None:
            controls = calibration(testing, coordinates, world["observations"], indices)
            np.savez_compressed(
                out / "probe_indices.npz", primary=indices[0], balanced=indices[1]
            )
        tag = {
            k: arm[k]
            for k in [
                "seed",
                "experience_seed",
                "initialization_structure",
                "initialization_gain",
            ]
        }
        if config.get("learning_rule_comparison"):
            tag["learning_rule"] = arm["learning_rule"]
        initial = None
        condition_rows = []
        for step in cfg["checkpoints"]:
            cp = run / f"checkpoint_{step:04d}"
            weights = load_file(str(cp / "model.safetensors"))
            model = FrozenRateRNN(weights)
            with np.load(cp / "population.npz") as pop:
                fit_h, test_h = pop["fit_hidden"], pop["test_hidden"]
            reproduced = model.encode(testing["inputs"][:4])
            expected = test_h[:4]
            error = float(np.max(np.abs(reproduced - expected)))
            max_parity_error = max(max_parity_error, error)
            assert np.allclose(
                reproduced,
                expected,
                rtol=config["forward_parity"]["relative_tolerance"],
                atol=config["forward_parity"]["absolute_tolerance"],
            ), error
            metrics = score_population(test_h, testing, coordinates, indices)
            fingerprint = matrix_fingerprint(model.recurrent)
            if initial is None:
                initial = model.recurrent.copy()
            delta = matrix_fingerprint(model.recurrent - initial)
            metrics.update({f"weight_{k}": v for k, v in fingerprint.items()})
            metrics["learned_change_participation_ratio"] = delta[
                "singular_participation_ratio"
            ]
            metrics["relative_recurrent_change"] = float(
                np.linalg.norm(model.recurrent - initial) / np.linalg.norm(initial)
            )
            metrics["recurrent_bias_norm"] = float(np.linalg.norm(model.w["core.bias"]))
            fixed, fixed_curve = clamped_probe(
                model,
                fit_h,
                test_h,
                fitting,
                testing,
                world["observations"],
                config["dynamics"],
            )
            driven, driven_curve = driven_probe(
                model, testing["inputs"], test_h, config["dynamics"]
            )
            row = {**tag, "step": step, **metrics, **fixed, **driven}
            rows.append(row)
            condition_rows.append(row)
            clamp_rows.extend({**tag, "checkpoint": step, **r} for r in fixed_curve)
            driven_rows.extend({**tag, "checkpoint": step, **r} for r in driven_curve)
            for path in [
                cp / "model.safetensors",
                cp / "population.npz",
                run / "testing_probes.npz",
                run / "world.npz",
            ]:
                hashes[str(path)] = digest(path)
        network_rows.append(
            {
                **tag,
                "initial_srsa": condition_rows[0]["srsa"],
                "final_srsa": condition_rows[-1]["srsa"],
                "first_recorded_map_step": criterion_crossing(
                    cfg["checkpoints"], [r["srsa"] for r in condition_rows]
                ),
                "map_confirmation_step": criterion_crossing(
                    cfg["checkpoints"],
                    [r["srsa"] for r in condition_rows],
                    consecutive=2,
                ),
                "final_map_criterion_pass": condition_rows[-1]["srsa"]
                > config["map_quality_criterion"]["threshold"],
            }
        )
    references = []
    index = json.loads((ROOT / "outputs/local_worlds/campaign_index.json").read_text())
    for campaign_entry in (
        index["campaigns"] if config.get("include_references", True) else []
    ):
        for arm in json.loads((Path(campaign_entry["path"]) / "arms.json").read_text()):
            if arm["world"] != "open":
                continue
            run = next(Path(arm["path"]).glob("local-world-*/record.json")).parent
            with np.load(run / "testing_probes.npz") as bank:
                testing = {k: bank[k] for k in bank.files}
            assert (
                hashlib.sha256(testing["inputs"].tobytes()).hexdigest()
                == reference_banks
            )
            for step in [0, 100, 300, 600]:
                path = run / f"checkpoint_{step:04d}/population.npz"
                with np.load(path) as bank:
                    hidden = bank["test_hidden"]
                references.append(
                    {
                        "model": arm["model"],
                        "seed": arm["seed"],
                        "step": step,
                        **score_population(hidden, testing, coordinates, indices),
                    }
                )
                hashes[str(path)] = digest(path)
    for name, data in [
        ("checkpoints", rows),
        ("networks", network_rows),
        ("clamped", clamp_rows),
        ("driven", driven_rows),
        ("reference_families", references),
    ]:
        if name == "reference_families" and not config.get("include_references", True):
            continue
        save_rows(out / f"{name}.csv", clean(data))
    summary = {
        "protocol": config,
        "n_models": len(network_rows),
        "n_checkpoints": len(rows),
        "controls": controls,
        "final_pass_count": sum(r["final_map_criterion_pass"] for r in network_rows),
        "ever_pass_count": sum(
            r["first_recorded_map_step"] is not None for r in network_rows
        ),
        "confirmed_pass_count": sum(
            r["map_confirmation_step"] is not None for r in network_rows
        ),
        "maximum_cell_forward_error": max_parity_error,
        "source_hashes": hashes,
        "analysis_source_sha256": source_hash,
        "analysis_source_snapshot": str(source),
        "elapsed_seconds": time.monotonic() - start,
        "limits": [
            config.get(
                "evaluation_scope",
                "Evaluation amendment after training, no new learning-rule intervention.",
            ),
            "Strict threshold applies to the declared primary sample. Secondary assays do not rescue failure.",
            "Float64 clamped dynamics approximate the mathematical map with saved FP32 weights; trajectory parity is checked.",
            "Finite clamped convergence is not proof of autonomous attractors or online memory.",
            "Map quality, training convergence, perturbation recovery and representational stability remain separate.",
        ],
    }
    (out / "summary.json").write_text(json.dumps(clean(summary), indent=2) + "\n")
    print(
        json.dumps(
            clean(
                {
                    k: summary[k]
                    for k in [
                        "n_models",
                        "n_checkpoints",
                        "controls",
                        "final_pass_count",
                        "ever_pass_count",
                        "confirmed_pass_count",
                        "maximum_cell_forward_error",
                        "elapsed_seconds",
                    ]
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
    rows = pd.read_csv(out / "checkpoints.csv")
    refs = pd.read_csv(out / "reference_families.csv")
    colors = {"iid": "#0072B2", "orthogonal": "#D55E00", "identity": "#009E73"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for structure, color in colors.items():
        for gain, style in [(0.5, "--"), (1.0, "-")]:
            selected = rows[
                (rows.initialization_structure == structure)
                & (rows.initialization_gain == gain)
            ]
            for key, ax in [
                ("srsa", axes[0, 0]),
                ("weight_normalized_nonnormality", axes[0, 1]),
                ("clamped_confirmed_fraction", axes[1, 0]),
                ("driven_final_perturbation_ratio", axes[1, 1]),
            ]:
                values = selected.groupby("step")[key].mean()
                ax.plot(
                    values.index,
                    values.values,
                    color=color,
                    ls=style,
                    marker="o",
                    ms=3,
                    label=f"{structure}, {gain:g}",
                )
    axes[0, 0].axhline(0.6, color="#555555", ls=":", label="Map criterion >0.6")
    for kind, color in [("gru", "#999999"), ("current_input", "#BBBBBB")]:
        values = refs[refs.model == kind].groupby("step").srsa.mean()
        axes[0, 0].plot(
            values.index, values.values, color=color, ls="-.", label=f"{kind} reference"
        )
    axes[0, 0].set(
        title="Map quality, not coordinate decoding",
        ylabel="sRSA: cosine vs Euclidean distance",
    )
    axes[0, 1].set(
        title="Recurrent structure changes during learning",
        ylabel="Normalized nonnormality",
    )
    axes[1, 0].set(
        title="Convergence under clamped valid input",
        ylabel="Fraction confirming near-fixed residual",
    )
    axes[1, 1].set(
        title="Same changing input after state perturbation",
        ylabel="Final / initial perturbation size",
    )
    for ax in axes.flat:
        ax.set_xlabel("Optimizer updates")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.15)
    axes[0, 0].legend(fontsize=8, ncol=2)
    fig.suptitle(
        "Three distinct questions: map emergence, circuit change, and dynamical settling\n36 models; three weight seeds crossed with two experience streams; descriptive means"
    )
    for ext in ["png", "pdf"]:
        fig.savefig(
            out / f"characterization.{ext}",
            dpi=180,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "outputs/local_worlds/initialization_characterization",
    )
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    plot(args.out) if args.plot else analyze(args.config, args.out)


if __name__ == "__main__":
    main()
