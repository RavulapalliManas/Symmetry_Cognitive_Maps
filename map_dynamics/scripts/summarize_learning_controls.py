"""Recompute CPU control endpoints and frozen cue interventions without training.

Peak: 512 MiB reserve + 96*25*(147+10+32)*4 bytes; use MemoryMax=2G.
Read one model/recording at a time. Refuse an existing analysis directory.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from map_dynamics.diagnostics import decode
from map_dynamics.learning import ActiveModel
from map_dynamics.legacy import LegacyModules
from map_dynamics.replay import write_json


def accuracy(prediction, target):
    return float(np.mean(prediction == target))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    labels = np.tile([0, 1], 16)
    controls = {"correct": accuracy(labels, labels), "reversed": accuracy(1-labels, labels),
                "constant": accuracy(np.zeros_like(labels), labels)}
    if controls != {"correct": 1., "reversed": 0., "constant": .5}:
        raise ValueError("Known-answer accuracy controls failed")
    source = json.loads((args.calibration/"summary.json").read_text())
    legacy = LegacyModules(args.root/"legacy_reference")
    rows = []
    for run in source["rows"]:
        if run["status"] != "complete":
            rows.append({"arm": run["arm"], "status": run["status"]})
            continue
        path = args.calibration/run["arm"]
        if run["arm"] == "navigation":
            for endpoint, report in [("initial", run["initial"]), *run["final"].items()]:
                successes, episodes = 0, report["episodes"]
                for episode in episodes:
                    with np.load(path/endpoint/f"episode_{episode['episode']:03d}.npz") as data:
                        successes += int(np.any(data["rewards"] > 0))
                rows.append({"arm": "navigation", "endpoint": endpoint, "successes": successes,
                             "episodes": len(episodes), "success_fraction": successes/len(episodes)})
            continue
        for endpoint in ("initial", "final"):
            checkpoint = torch.load(path/f"checkpoint_{endpoint}.pt", map_location="cpu", weights_only=True)
            contract = checkpoint["contract"]
            model = ActiveModel(legacy, contract["hidden_size"], contract["prediction_horizon"])
            model.load_state_dict(checkpoint["model"])
            model.eval()
            for report in run[endpoint]:
                age = report["cue_age"]
                with np.load(path/f"bank_age_{age}.npz") as data:
                    bank = {key: data[key] for key in data.files}
                with np.load(path/f"{report['checkpoint']}_age_{age}_population.npz") as data:
                    population = {key: data[key] for key in data.files}
                testing = bank["roles"] == "testing"
                with torch.no_grad():
                    activity = torch.from_numpy(population["activity"])
                    choices = model.actor(activity[:, -1]).argmax(-1).numpy()
                measured = accuracy(choices[testing], bank["target"][testing])
                if measured != report["policy_accuracy"]:
                    raise ValueError("Saved activity/weights disagree with recorded endpoint")
                row = {"arm": run["arm"], "endpoint": endpoint, "cue_age": age,
                    "accuracy": measured, "testing_trials": int(testing.sum()),
                    "testing_families": len(np.unique(bank["family"][testing])),
                    "refitted_response_accuracy": decode(population["activity"][:, -1], bank["target"], bank["roles"])["accuracy"]}
                if run["arm"] == "curriculum" and endpoint == "final":
                    motion = torch.from_numpy(bank["signals"])
                    initial, noise = torch.from_numpy(population["initial"]), torch.from_numpy(population["noise"])
                    obs = torch.from_numpy(bank["obs"].copy())
                    cue_frame = source["config"]["horizon"]-age
                    with torch.no_grad():
                        original = model.actor(model.activity(obs, motion, initial, noise)[:, -1]).argmax(-1).numpy()
                        if not np.array_equal(original, choices):
                            raise ValueError("Frozen CPU replay changed saved choices")
                        for intervention in ("reversed_cue", "zero_contrast_cue"):
                            changed = obs.clone()
                            changed[:, cue_frame, :2] = (changed[:, cue_frame, [1, 0]]
                                                       if intervention == "reversed_cue" else .5)
                            prediction = model.actor(model.activity(changed, motion, initial, noise)[:, -1]).argmax(-1).numpy()
                            row[intervention+"_accuracy"] = accuracy(prediction[testing], bank["target"][testing])
                    row["replay_matches_saved"] = True
                rows.append(row)
            del model, checkpoint
    # Verify paired initialization directly from the saved weights.
    first = torch.load(args.calibration/"visible/checkpoint_initial.pt", map_location="cpu", weights_only=True)["model"]
    paired = {}
    for name in ("direct_delay", "curriculum"):
        second = torch.load(args.calibration/name/"checkpoint_initial.pt", map_location="cpu", weights_only=True)["model"]
        paired[name] = all(torch.equal(first[key], second[key]) for key in first)
        if not paired[name]:
            raise ValueError("Forced controls did not start from identical model weights")
        del second
    result = {"status": "recomputed_frozen_controls", "controls": controls, "paired_initial_weights": paired,
        "rows": rows, "source_status": source["status"], "training_wall_seconds": source["wall_seconds"],
        "boundary": "One initialized network per arm; post hoc cue interventions; no architecture-wide or biological claim."}
    write_json(args.output/"summary.json", result)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
