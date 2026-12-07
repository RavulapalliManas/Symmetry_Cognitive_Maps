"""Fresh-lineage reference-frame test in the quarter-turn arena.

One train batch contains 24 * 24 * 156 float32 inputs (0.35 MiB); CUDA's
allocator is capped at 2 GiB on the single rented GPU. Evaluation keeps
12 * 96 * 128 * 156 float32 inputs (88 MiB) and processes one model and
one 96 * 128 * 128 state bank at a time (6 MiB). Source and evaluation
fields are only generated after every training lineage is complete.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from reference_frame_transfer import check_instrument, checksum, fresh_fields, readouts, score_banks

SEEDS = tuple(range(164011, 164023))
STEPS = (1000,)
SMOKE_SEED = 164001
GOAL_KEY = 164683293
FOLD_KEY = 164683297
TAPE_KEY = 164133000
VALIDATION_KEY = 164244890
BANK_KEYS = (164701837, 164701851, 164701877)
TREATMENTS = {
    "conflict_view": ("conflict", 1, False, 1),
    "conflict_now": ("conflict", 1, True, 0),
    "conflict_joint": ("conflict", 1, True, 1),
}
ARMS = (*TREATMENTS, "reservoir_conflict")


def check_losses(losses, burn, stop):
    class PerfectNext(torch.nn.Module):
        def states(self, x):
            return x

        def head(self, x):
            return sensed[burn + 1:stop + 1, :, :][:, :, [*range(147), *range(152, 156)]]

    sensed = torch.zeros(stop + 1, 1, 156)
    sensed[:, :, 0] = torch.arange(stop + 1)[:, None]
    sensed[:, :, 152] = torch.arange(stop + 1)[:, None] % 2
    next_view, next_odor = losses(PerfectNext(), sensed, 1, cue_lag=1)
    reconstructed_view, reconstructed_odor = losses(PerfectNext(), sensed, 1, cue_lag=0)
    assert (next_view.item(), next_odor.item()) == (0., 0.)
    assert (reconstructed_view.item(), reconstructed_odor.item()) == (0., .25)


def fresh_spec(repo, correspondence):
    ids, xy, mirror, _ = correspondence("s4")
    roots = repo / "outputs" / "environment_memory"
    prior = [
        roots / "correspondence_objective" / name / "s4_design.npz"
        for name in ("scores", "replication")
    ] + [
        roots / "sensory_correspondence" / "scoring" / "s4_design.npz",
        roots / "reference_frame_transfer" / "archived_s4_63517399" / "design.npz",
    ]
    exclusions = set()
    for path in prior:
        with np.load(path, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["ids"], ids)
            exclusions.update(tuple(sorted(pair)) for pair in archive["pairs"].tolist())
    goal, pairs = fresh_fields(xy, mirror, exclusions, GOAL_KEY)
    splits, cuts = [], []
    rng = np.random.default_rng(FOLD_KEY)
    for _ in range(2):
        blocks = np.array_split(rng.permutation(len(ids)), 5)
        for i in range(5):
            cal, held = blocks[i], blocks[(i+1) % 5]
            train = np.concatenate([part for j, part in enumerate(blocks) if j not in (i, (i+1) % 5)])
            split = np.concatenate((train, cal, held))
            np.testing.assert_array_equal(np.sort(split), np.arange(len(ids)))
            splits.append(split)
            cuts.append((len(train), len(train) + len(cal)))
    spec = dict(ids=ids, xy=xy, mirror=mirror, goal=goal, pairs=pairs,
                splits=np.array(splits), cuts=np.array(cuts))
    return spec, {str(p.relative_to(repo)): checksum(p) for p in prior}


def certify_training(checkpoints, seeds, train_stop):
    for seed in seeds:
        records = {arm: json.loads((checkpoints / f"s4_{seed}_{arm}.json").read_text())
                   for arm in TREATMENTS}
        assert len({r["init"] for r in records.values()}) == 1
        tapes = set()
        for arm, row in records.items():
            mode, lag, joint, cue_lag = TREATMENTS[arm]
            assert (row["seed"], row["arm"], row["mode"], row["lag"], row["joint"],
                    row["cue_lag"], row["tape_base"]) == (seed, arm, mode, lag, joint, cue_lag, TAPE_KEY)
            assert row["log"][-1]["step"] == train_stop
            tapes.add(tuple((r["step"], r["base_path"], r["observed_path"]) for r in row["log"]))
            assert (checkpoints / f"s4_{seed}_{arm}_{train_stop}.pt").is_file()
        assert len(tapes) == 1, f"Unpaired input paths for lineage {seed}"


def main(args):
    fit, transfer = readouts(args.repository)
    assert check_instrument(fit, transfer)
    from sensory_train import (BURN, END, SensoryPredictor, correspondence, input_audit,
                               losses, model_hash, observations, paths, sensors, train)
    from sensory_score import model_features, run_reservoir, weights
    from goal_transfer_checkpoint import PARAMS, audit_renderer, bank, exact_inputs

    check_losses(losses, BURN, END)
    if args.check:
        print("Readout and separate odor-lag known answers passed.", flush=True)
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("This job requires one approved CUDA GPU")
    torch.cuda.set_per_process_memory_fraction(min(1., (2 * 2**30) / torch.cuda.get_device_properties(0).total_memory))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    checkpoints = args.out / "checkpoints"
    checkpoints.mkdir()
    views, renderer = exact_inputs("s4")
    audit_renderer(views, renderer, None)
    cue = sensors("s4")
    (args.out / "input_audit.json").write_text(json.dumps(input_audit("s4", views, cue), indent=2))
    validation = paths(views, np.random.default_rng(VALIDATION_KEY), batch=128)
    seeds, train_stop = ((SMOKE_SEED,), 2) if args.smoke else (SEEDS, STEPS[0])
    for seed in seeds:
        for arm, treatment in TREATMENTS.items():
            train("s4", seed, arm, views, cue, validation, checkpoints,
                  treatment=treatment, device="cuda", stop=train_stop, tape_base=TAPE_KEY)
    certify_training(checkpoints, seeds, train_stop)
    resources = dict(gpu_peak_bytes=torch.cuda.max_memory_allocated(), torch=torch.__version__,
                     cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), seeds=seeds, stop=train_stop)
    (args.out / "execution.json").write_text(json.dumps(resources, indent=2) + "\n")
    assert resources["gpu_peak_bytes"] <= 2 * 2**30
    if args.smoke:
        print("Three paired smoke arms passed on an excluded seed. Confirmation data were untouched.")
        return

    spec, source_hashes = fresh_spec(args.repository, correspondence)
    banks = []
    for key in BANK_KEYS:
        subset = []
        for i in range(4):
            x, labels = bank(views, key + 997 * i)
            subset.append((observations(x, labels, cue["conflict"]), labels))
        banks.append(subset)

    reservoir_dev = []
    for draw in (164101, 164102):
        factors = weights(draw)
        for recipe in PARAMS:
            b, c = run_reservoir(factors, banks, recipe, (0, 1))
            dev_spec = {**spec, "goal": spec["goal"][:, :24]}
            result = fit((b, c, c), dev_spec)
            sq, cross, null = result["loss"].mean(axis=(0, 2))
            reservoir_dev.append(dict(draw=draw, recipe=recipe, calibration=float(sq-2*cross+null)))
    recipe = min(PARAMS, key=lambda key: np.mean(
        [r["calibration"] for r in reservoir_dev if r["recipe"] == key]))
    (args.out / "reservoir_tuning.json").write_text(json.dumps(
        dict(selected=recipe, dev=reservoir_dev), indent=2) + "\n")

    def load_state(seed, step, arm):
        if arm == "reservoir_conflict":
            return np.stack(run_reservoir(weights(seed+2000), banks, recipe, range(3)))
        path = checkpoints / f"s4_{seed}_{arm}_{step}.pt"
        source_hashes[path.name] = checksum(path)
        row = torch.load(path, weights_only=True, map_location="cpu")
        assert (row["world"], row["seed"], row["arm"], row["step"]) == ("s4", seed, arm, step)
        model = SensoryPredictor().eval()
        model.load_state_dict(row["model"])
        assert model_hash(model) == row["model_hash"]
        return np.stack([np.mean([model_features(model, p) for p in subset], axis=0) for subset in banks])

    score_banks(args.out / "scoring", spec, load_state, fit, transfer, seeds=SEEDS,
                steps=STEPS, arms=ARMS, goal_key=GOAL_KEY, source_hashes=source_hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--confirmation", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not args.check and args.out is None:
        parser.error("--out is required")
    main(args)
