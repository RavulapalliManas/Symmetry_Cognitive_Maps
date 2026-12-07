"""Audit cue survival and native forecast use in the saved one-seed pilot.

Evaluate one checkpoint at a time with at most 32 paired paths per batch. One
float64 state stack takes 64 * 96 * 128 * 8 bytes (6 MiB). No optimizer or
confirmation paths are used. The stock pilot source bundle must be importable.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)


def pair_geometry(anchor_delta, reveal_delta, weights, predicted_delta, target_delta):
    """Measure how much the paired state difference affects the linear head."""
    anchor_norm = np.linalg.norm(anchor_delta, axis=-1)
    reveal_norm = np.linalg.norm(reveal_delta, axis=-1)
    target_norm = np.linalg.norm(target_delta, axis=-1)
    output_delta = reveal_delta @ weights.T
    output_norm = np.linalg.norm(output_delta, axis=-1)
    dot = np.einsum("nd,nd->n", output_delta, target_delta)
    signed = np.einsum("nd,nd->n", predicted_delta, target_delta)
    typical_gain = np.linalg.norm(weights) / np.sqrt(weights.shape[1])
    return dict(
        anchor_state_norm=anchor_norm,
        reveal_state_norm=reveal_norm,
        state_survival=divide(reveal_norm, anchor_norm),
        relative_head_gain=divide(output_norm, reveal_norm * typical_gain),
        output_to_reveal_norm=divide(output_norm, target_norm),
        output_target_cosine=divide(dot, output_norm * target_norm),
        contrast=divide(dot, target_norm**2),
        native_contrast=divide(signed, target_norm**2),
        swap_mse_increase=signed / target_delta.shape[1],
    )


def known_answers():
    weights = np.eye(3)
    target = np.broadcast_to([1., 0., 0.], (5, 3))
    reveal = np.array([[1., 0., 0.], [-1., 0., 0.], [0., 1., 0.],
                       [0., 0., 0.], [1e-10, 0., 0.]])
    anchor = np.broadcast_to([1., 0., 0.], reveal.shape)
    got = pair_geometry(anchor, reveal, weights, reveal, target)
    np.testing.assert_allclose(got["state_survival"], [1, 1, 1, 0, 1e-10], atol=0.)
    np.testing.assert_allclose(got["contrast"], [1, -1, 0, 0, 1e-10], atol=0.)
    np.testing.assert_allclose(got["output_target_cosine"], [1, -1, 0, 0, 1], atol=0.)
    np.testing.assert_allclose(got["swap_mse_increase"], got["contrast"] / 3)
    weak_head = np.diag([1e-6, 1., 1.])
    dim = pair_geometry(anchor[:1], reveal[:1], weak_head, reveal[:1] @ weak_head.T, target[:1])
    assert dim["state_survival"][0] == 1. and dim["relative_head_gain"][0] < 2e-6
    assert got["contrast"][:2].mean() == 0. and abs(got["contrast"][:2]).mean() == 1.
    print("Cue geometry fixtures passed.", flush=True)


def evaluate(pilot, out):
    import torch

    from project5_symmetry.analysis.fast_slow_retention.experiment import batches, load_model, torch_inputs
    from project5_symmetry.analysis.fast_slow_retention.model import ARMS, Predictor
    from project5_symmetry.analysis.fast_slow_retention.task import ANCHOR, TwinRooms, digest

    expected_arms = ("current", "uniform_0p25", "heterogeneous_0p25", "split_0p25")
    record = json.loads((pilot / "development" / "retention.json").read_text())
    assert set(record["scores"]) == set(expected_arms) and record["seeds"] == [16311]
    settings = record["settings"]
    assert settings["steps"] == 120 and settings["repeats"] == 8
    seed = 16311
    device = torch.device("cpu")
    torch.set_num_threads(2)
    rooms = TwinRooms()
    assert rooms.spec_hash == record["world"]
    out.mkdir(parents=True, exist_ok=False)
    summary = {}
    tapes = {}
    writer = None
    with (out / "pairs.csv").open("x", newline="") as handle, torch.inference_mode():
        for arm in expected_arms:
            for update, dtype in ((0, torch.float64), (120, torch.float32), (120, torch.float64)):
                if update:
                    model, checkpoint, _ = load_model(pilot, rooms, "development", arm, seed, settings, device)
                    assert checkpoint == record["scores"][arm][str(seed)]["checkpoint"]
                else:
                    torch.manual_seed(seed)
                    model = Predictor(ARMS[arm]).eval()
                    checkpoint = ""
                model = model.to(dtype=dtype)
                weight = model.head.weight.double().numpy()
                for texture in ("development", "train"):
                    series = []
                    for paired in batches(rooms, texture, "assessment", settings["repeats"]):
                        count = len(paired.cell)
                        path_index = len(series)
                        tape = digest(paired.trajectory, paired.cell)
                        assert tapes.setdefault(path_index, tape) == tape
                        np.testing.assert_array_equal(paired.x[:, 0, 1:], paired.x[:, 1, 1:])
                        last = int(paired.query.max()) + 1
                        x = torch_inputs(paired, device)[:, :last].to(dtype=dtype)
                        state = model.states(x).reshape(count, 2, last, -1)
                        step = torch.from_numpy(paired.query)
                        reveal = state[torch.arange(count), :, step]
                        predicted = model.head(reveal).double().numpy()
                        target = paired.target[np.arange(count), :, paired.query].astype("float64")
                        anchor = state[:, :, ANCHOR]
                        swapped = anchor.flip(1).reshape(count * 2, -1)
                        continuation = model.states(x[:, ANCHOR+1:], initial=swapped)
                        continuation = continuation.reshape(count, 2, last - ANCHOR - 1, -1)
                        swap_reveal = continuation[torch.arange(count), :, step - ANCHOR - 1]
                        torch.testing.assert_close(swap_reveal, reveal.flip(1), atol=2e-6, rtol=2e-5)
                        explicit_swap = ((predicted[:, ::-1] - target)**2 - (predicted - target)**2).mean((1, 2))
                        np.testing.assert_allclose(explicit_swap, np.mean(
                            (predicted[:, 0] - predicted[:, 1]) * (target[:, 0] - target[:, 1]), axis=1), atol=1e-13)
                        anchor64, reveal64 = anchor.double().numpy(), reveal.double().numpy()
                        metrics = pair_geometry(anchor64[:, 0] - anchor64[:, 1], reveal64[:, 0] - reveal64[:, 1],
                                                weight, predicted[:, 0] - predicted[:, 1], target[:, 0] - target[:, 1])
                        for i, cell in enumerate(paired.cell):
                            row = dict(arm=arm, seed=seed, update=update, dtype=str(dtype), texture=texture,
                                       cell=int(cell), pair_index=path_index+i, query=int(paired.query[i]),
                                       checkpoint=checkpoint, **{k: float(v[i]) for k, v in metrics.items()})
                            if writer is None:
                                writer = csv.DictWriter(handle, fieldnames=list(row))
                                writer.writeheader()
                            writer.writerow(row)
                            series.append(row)
                    key = f"{arm}/{update}/{dtype}/{texture}"
                    paired_contrast = np.array([r["contrast"] for r in series])
                    summary[key] = {
                        "pairs": len(series),
                        "mean_contrast": float(paired_contrast.mean()),
                        "mean_absolute_contrast": float(abs(paired_contrast).mean()),
                        "mean_swap_mse_increase": float(np.mean([r["swap_mse_increase"] for r in series])),
                        **{f"median_{metric}": float(np.median([r[metric] for r in series])) for metric in
                           ("anchor_state_norm", "reveal_state_norm", "state_survival", "relative_head_gain", "output_to_reveal_norm")},
                    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    known_answers()
    if not args.check:
        if args.pilot is None or args.out is None:
            parser.error("provide --pilot and --out for saved-checkpoint evaluation")
        evaluate(args.pilot, args.out)
