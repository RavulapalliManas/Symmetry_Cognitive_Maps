"""Fresh-route inference test of one post hoc selected frozen readout.

Peak: 512 MiB reserve + 96*25*(157+32)*4 bytes per recording plus
six 96*32*4-byte fitting arrays, below 2 GiB. No optimizer updates.
"""
import argparse
import json
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch


SELECTED = "moving_fixed_horizon__supervised_response__mixed__seed12"
AGES = [0, 2, 4, 8, 16, 24]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "training", "analysis", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--max-wall-seconds", type=int, default=60)
    args = parser.parse_args()
    if not 0 < args.max_wall_seconds <= 60:
        parser.error("Wall limit must be in (0, 60] seconds")
    started = time.monotonic()

    def stop(signum, frame):
        raise TimeoutError("Frozen head intervention time limit reached")

    signal.signal(signal.SIGALRM, stop)
    signal.alarm(args.max_wall_seconds)
    sys.path.insert(0, str(args.root/"scripts"))
    sys.path.insert(0, str(args.root/"src"))
    from analyze_memory_diagnostics import fit_decoder, validate_banks
    from map_dynamics.diagnostics import C2World, family_split
    from map_dynamics.learning import ForcedRouteLearner
    from map_dynamics.legacy import LegacyModules
    from map_dynamics.preparation import file_hash
    from map_dynamics.series import bank_file
    from map_dynamics.series_tasks import FixedHorizonCueTask

    source = json.loads((args.training/"summary.json").read_text())
    analysis = json.loads(args.analysis.read_text())
    completed = {row["output"] for row in source["rows"] if row["status"] == "complete"}
    assessed, eligible = set(), []
    for row in analysis["new_training_readouts"]["rows"]:
        if row["targetkind"] != "response":
            continue
        name = f"{row['condition']}__{row['objective']}__{row['schedule']}__seed{row['seed']}"
        if name in assessed:
            raise ValueError("Duplicate candidate assessment")
        assessed.add(name)
        pooled = [group for group in row["rows"] if group["kind"] == "pooled"]
        if sorted(group["testage"] for group in pooled) != AGES:
            raise ValueError("Candidate assessment lacks a cue age")
        if all(group["accuracy"] >= .9 for group in pooled):
            eligible.append(name)
    if assessed != completed or eligible != [SELECTED]:
        raise ValueError("Eligibility differs from the single predeclared post hoc candidate")
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.training/SELECTED
    banks, features = {}, []
    for age in AGES:
        with np.load(path/f"bank_age_{age}.npz", allow_pickle=False) as data:
            banks[age] = {key: data[key] for key in ("roles", "family", "target", "context")}
        with np.load(path/f"final_age_{age}_population.npz", allow_pickle=False) as data:
            features.append(data["activity"][:, -1].copy())
    validate_banks(banks)
    pooled = np.concatenate(features)
    readout = fit_decoder(pooled, np.concatenate([banks[age]["target"] for age in AGES]),
                          np.concatenate([banks[age]["roles"] for age in AGES]))
    scaler, classifier = readout.steps[0][1], readout.steps[1][1]
    if not np.array_equal(classifier.classes_, [0, 1]):
        raise ValueError("Readout class mapping differs from binary actor actions")
    torch.set_num_threads(1)
    checkpoint_path = path/"checkpoint_final.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    contract = checkpoint["contract"]
    if contract["noise_std"] != .03 or contract["hidden_size"] != 32:
        raise ValueError("Selected checkpoint differs from the frozen intervention protocol")
    legacy = LegacyModules(args.root/"legacy_reference")
    task = FixedHorizonCueTask(C2World(legacy), horizon=24, cue_reliability=1.)
    learner = ForcedRouteLearner(legacy, task, mode=contract["mode"], hidden_size=32,
        prediction_horizon=contract["prediction_horizon"], seed=12, noise_std=.03,
        hidden_init_sigma=contract["hidden_init_sigma"])
    learner.model.load_state_dict(checkpoint["model"])
    learner.model.eval()
    original = torch.nn.Linear(32, 2)
    original.load_state_dict(learner.model.actor.state_dict())
    with torch.no_grad():
        learner.model.actor.weight.zero_()
        learner.model.actor.bias.zero_()
        folded_weight = classifier.coef_[0]/scaler.scale_
        learner.model.actor.weight[1].copy_(torch.as_tensor(folded_weight, dtype=torch.float32))
        learner.model.actor.bias[1] = float(classifier.intercept_[0]-np.dot(folded_weight, scaler.mean_))
        folded = learner.model.actor(torch.from_numpy(pooled)).argmax(-1).numpy()
    if not np.array_equal(folded, readout.predict(pooled)):
        raise ValueError("Folded actor differs from sklearn on the original bank")
    metadata = {"selected": SELECTED, "eligible_candidates": eligible, "completed_candidates": len(completed),
        "evaluation_seed": 20261020, "state_noise_seed": 1701, "cue_ages": AGES,
        "evaluation_families": 24, "criterion": .9, "noise_std": .03,
        "source_checkpoint_sha256": file_hash(checkpoint_path), "source_analysis_sha256": file_hash(args.analysis),
        "recipe_sha256": file_hash(Path(__file__)), "folded_predictions_match_sklearn": True,
        "readout": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                    "coef": classifier.coef_.tolist(), "intercept": classifier.intercept_.tolist()},
        "fitting_families": sorted(np.unique(banks[0]["family"][banks[0]["roles"] == "fitting"]).tolist()),
        "boundary": "One post hoc selected network. Labels fit the head on old fitting routes and never enter agent inputs. Fresh routes evaluate the unchanged recurrent core. Inference-only intervention; not a continuation checkpoint or a general biological fix."}
    rows, raw_count = [], 0
    with (args.output/"predictions.jsonl").open("x") as stream, torch.no_grad():
        for age in AGES:
            batch = task.batch(24, age, 20261020)
            roles = family_split(batch.analyst.family, 20261020)
            bank_file(args.output/f"fresh_bank_age_{age}.npz", batch, roles)
            initial, noise = learner.states(batch, torch.Generator().manual_seed(1701))
            obs, motion = torch.from_numpy(batch.agent.obs), torch.from_numpy(batch.agent.motion)
            activity = learner.model.activity(obs, motion, initial, noise)
            null_obs = obs.clone()
            null_obs[:, task.cue_step, :2] = .5
            null_activity = learner.model.activity(null_obs, motion, initial, noise)
            np.savez_compressed(args.output/f"fresh_age_{age}_population.npz", activity=activity.numpy(),
                null_activity=null_activity.numpy(), initial=initial.numpy(), noise=noise.numpy(), cue_frame=task.cue_step)
            variants = {"original_actor": original(activity[:, -1]).argmax(-1).numpy(),
                "folded_actor": learner.model.actor(activity[:, -1]).argmax(-1).numpy(),
                "null_cue_folded_actor": learner.model.actor(null_activity[:, -1]).argmax(-1).numpy()}
            testing = np.flatnonzero(roles == "testing")
            for variant, prediction in variants.items():
                correct = 0
                for index in testing:
                    record = {"age": age, "variant": variant, "trial": int(index),
                        "family": int(batch.analyst.family[index]), "target": int(batch.analyst.target[index]),
                        "prediction": int(prediction[index])}
                    correct += int(record["prediction"] == record["target"])
                    stream.write(json.dumps(record)+"\n")
                    raw_count += 1
                rows.append({"age": age, "variant": variant, "correct": correct, "n": len(testing),
                    "families": len(np.unique(batch.analyst.family[testing])), "accuracy": correct/len(testing)})
            stream.flush()
    unchanged = all(torch.equal(value.contiguous().reshape(-1).view(torch.uint8),
                     checkpoint["model"][key].contiguous().reshape(-1).view(torch.uint8))
                    for key, value in learner.model.state_dict().items() if not key.startswith("actor."))
    if not unchanged:
        raise ValueError("Frozen recurrent core or critic changed during the head intervention")
    metadata.update(non_actor_tensors_byte_equal=True, artifact_kind="inference_only_frozen_head_intervention")
    torch.save({"model": learner.model.state_dict(), "contract": contract, "metadata": metadata},
               args.output/"frozen_head_intervention.pt")
    result = {"status": "complete", "metadata": metadata, "rows": rows, "prediction_rows": raw_count,
        "all_age_criterion": all(row["accuracy"] >= .9 for row in rows if row["variant"] == "folded_actor"),
        "original_actor_all_age_criterion": all(row["accuracy"] >= .9 for row in rows if row["variant"] == "original_actor"),
        "null_cue_chance_each_age": all(row["accuracy"] == .5 for row in rows if row["variant"] == "null_cue_folded_actor"),
        "wall_seconds": time.monotonic()-started}
    (args.output/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    signal.alarm(0)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
