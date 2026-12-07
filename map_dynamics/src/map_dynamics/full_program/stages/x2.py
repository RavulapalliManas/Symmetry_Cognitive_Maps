"""X2 stage: local response, temporal transfer, and population topology."""

from __future__ import annotations

import json
import time
import traceback

import numpy as np
import torch

from map_dynamics import objective_comparison as objective
from map_dynamics.preparation import file_hash
from map_dynamics.replay import write_json

from ..support import _load_parent, _new_learner, _seed, _write_line


def _x2(legacy, world, config, case, output, all_output, device):
    from map_dynamics.population_dynamics import local_response
    learner = _new_learner(legacy, world, config, case["arm"], case["seed"], device)
    parent = all_output/case["dependencies"][0]
    checkpoints = sorted(parent.glob("checkpoint_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
    if not checkpoints:
        raise FileNotFoundError("No saved parent checkpoint for X2")
    selected = checkpoints[-1]
    state = _load_parent(learner, selected)
    learner.updates = state["updates"]
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    temporal, response_count, calibration, heldout, models = [], 0, [], [], {}

    def reduced_features(row, kind):
        if kind == "population_dynamics":
            return [np.log(max(row["linear_displacement_norm"]/(row["dose"]*row["initial_norm"]), 1e-12))]
        values = [row["step"]+1]
        if kind == "cue_age_interference":
            values.append(max(0, row["step"]-row["interference_step"]+1) if row["interference"] else 0)
        return values

    with (output/"responses.jsonl").open("x") as stream:
        for role, destination in (("fitting", calibration), ("testing", heldout)):
            if role == "testing":
                fitted = [row for row in calibration if row["dose"] > 0]
                if fitted:
                    targets = [np.log(max(row["finite_displacement_norm"]/(row["dose"]*row["initial_norm"]), 1e-12)) for row in fitted]
                    for name in config["X2"]["reduced_models"]:
                        model = make_pipeline(StandardScaler(), Ridge(alpha=1.))
                        model.fit([reduced_features(row, name) for row in fitted], targets)
                        models[name] = model
                    torch.save(models, output/"frozen_reduced_models.pt")
                    write_json(output/"reduced_model_freeze.json", {"frozen_epoch": time.time(),
                        "testing_responses_opened": False, "models": {name: {
                            "scaler_mean": model[0].mean_.tolist(), "scaler_scale": model[0].scale_.tolist(),
                            "coef": model[1].coef_.tolist(), "intercept": float(model[1].intercept_)}
                            for name, model in models.items()}})
            for age in config["task"]["cue_age_steps"]:
                batch, roles, initial, noise, seeds = objective.diagnostic_inputs(learner, config, case["seed"], age, final=True)
                obs = torch.as_tensor(batch.agent.obs, device=device)
                signals = torch.as_tensor(batch.agent.motion, device=device)
                with torch.no_grad():
                    activity = learner.model.activity(obs, signals, initial, noise)
                cue_step = config["task"]["horizon_transitions"] - age
                fitting, testing = roles == "fitting", roles == "testing"
                features = activity[:, cue_step].cpu().numpy()
                direction = features[fitting & (batch.analyst.context == 1)].mean(0) - features[fitting & (batch.analyst.context == 0)].mean(0)
                rng = np.random.default_rng(_seed(config, "X2_direction", case["seed"], age))
                random = rng.standard_normal(len(direction)).astype(np.float32)
                if role == "testing":
                    decoder = objective._classifier(features, batch.analyst.context, roles)
                    for step in range(cue_step, activity.shape[1]):
                        temporal.append({"age": age, "train_frame": cue_step, "test_frame": step,
                            "correct": int(np.sum(decoder.predict(activity[testing, step].cpu().numpy()) == batch.analyst.context[testing])),
                            "n": int(testing.sum())})
                selection = fitting if role == "fitting" else testing
                for index in np.flatnonzero(selection & (batch.analyst.query == 0))[:config["X2"]["test_trajectories_per_age"]]:
                    for name, axis in (("context", direction), ("random", random)):
                        if np.linalg.norm(axis) == 0:
                            _write_line(stream, {"age": age, "index": int(index), "axis": name, "status": "zero_fitted_direction"})
                            continue
                        for interference in (False, True):
                            future_obs = obs[index, cue_step+1:].clone()
                            interference_step = len(future_obs)//2
                            if interference:
                                future_obs[interference_step, 6:9] = .5
                            result = local_response(learner.model, future_obs, signals[index, cue_step+1:],
                                activity[index, cue_step], noise[index, cue_step+1:], torch.as_tensor(axis, device=device),
                                relative_doses=tuple(config["X2"]["doses"]))
                            for row in result["rows"]:
                                record = {"age": age, "index": int(index), "family": int(batch.analyst.family[index]),
                                          "role": role, "axis": name, "interference": interference,
                                          "interference_step": interference_step, "initial_norm": result["initial_state_norm"], **row}
                                _write_line(stream, record)
                                destination.append(record)
                                response_count += 1
                del activity, obs, signals, initial, noise
    write_json(output/"temporal_transfer.json", temporal)
    tested = [row for row in heldout if row["dose"] > 0]
    scores = {}
    with (output/"reduced_predictions.jsonl").open("x") as stream:
        for name, model in models.items():
            errors = []
            for row in tested:
                truth = float(np.log(max(row["finite_displacement_norm"]/(row["dose"]*row["initial_norm"]), 1e-12)))
                prediction = float(model.predict([reduced_features(row, name)])[0])
                errors.append((prediction-truth)**2)
                _write_line(stream, {"model": name, "age": row["age"], "family": row["family"],
                                    "step": row["step"], "axis": row["axis"], "dose": row["dose"],
                                    "interference": row["interference"], "target_log_gain": truth,
                                    "prediction_log_gain": prediction})
            if errors:
                scores[name] = {"status": "complete", "heldout_log_gain_MSE": float(np.mean(errors)), "n": len(errors)}
    topology = _x2_topology(learner, config, case, parent, selected, output)
    result = {"parent_checkpoint": str(selected), "parent_checkpoint_sha256": file_hash(selected),
              "parent_checkpoint_update": learner.updates,
              "parent_execution_status": json.loads((parent/"status.json").read_text())["status"],
              "response_rows": response_count, "local_response": "complete", "temporal_transfer": "cue_time_to_later_frames",
              "population_topology": topology,
              "reduced_models": scores or {name: {"status": "notstarted", "reason": "No nonzero fitted/tested displacement support"}
                                             for name in config["X2"]["reduced_models"]},
              "full_X2_criteria": "local_response_and_temporal_tests_not_complete_mechanism_identification",
              "reduced_target": "finite_perturbation_log_gain_not_information_or_decision_accuracy",
              "boundary": "Local sensitivity and decoder accessibility do not establish memory use or attractors"}
    write_json(output/"results.json", result)
    return result


def _x2_topology(learner, config, case, parent, final_checkpoint, output):
    from map_dynamics.population_topology import analyze_population
    age = config["X2"]["topology_age"]
    batch, roles, initial, noise, seeds = objective.diagnostic_inputs(learner, config, case["seed"], age, final=True)
    kept = roles != "validation"
    states = batch.analyst.state_ids[kept]
    labels = batch.analyst.context[kept]
    coordinates = learner.task.world.states[states, :2].copy()
    coordinates[labels == 1] = 19-coordinates[labels == 1]
    metadata = {"room": np.broadcast_to(labels[:, None], states.shape), "local_rc": coordinates,
                "heading": learner.task.world.states[states, 2], "path_id": batch.analyst.family[kept],
                "split": np.where(roles[kept] == "fitting", "train", "test")}
    bank_path = output/"topology_bank.npz"
    np.savez_compressed(bank_path, obs=batch.agent.obs[kept], signals=batch.agent.motion[kept],
                        states=states, context=labels, family=metadata["path_id"], roles=roles[kept])
    obs = torch.as_tensor(batch.agent.obs[kept], device=learner.device)
    signals = torch.as_tensor(batch.agent.motion[kept], device=learner.device)
    initial, noise = initial[kept], noise[kept]
    results = {}
    latest_label = "final" if learner.updates == config["learning"]["rollout_updates"] else "latest_available"
    parent_status = json.loads((parent/"status.json").read_text())["status"]
    for label, path, zero in (("initial", parent/"checkpoint_0.pt", False),
                              (latest_label, final_checkpoint, False),
                              ("zero_input_recurrence", final_checkpoint, True)):
        destination = output/f"topology_{label}"
        try:
            checkpoint = _load_parent(learner, path)
            with torch.no_grad():
                hidden = learner.model.activity(torch.zeros_like(obs) if zero else obs,
                    torch.zeros_like(signals) if zero else signals, initial, noise).cpu().numpy()
            result = analyze_population(hidden, metadata, {
                "max_points": 128, "max_fit_points": 1024, "max_map_points": 2048,
                "n_shuffles": 5, "maxdim": 1, "start_t": config["task"]["horizon_transitions"]-age+1,
                "sample_seed": _seed(config, "population_topology"), "max_memory_bytes": 2*2**30,
                "output_dir": str(destination)})
            write_json(destination/"source.json", {"checkpoint": str(path), "checkpoint_sha256": file_hash(path),
                "bank_sha256": file_hash(bank_path), "age": age, "random_seeds": seeds,
                "checkpoint_update": checkpoint["updates"], "parent_execution_status": parent_status,
                "condition": label, "boundary": "Persistence does not establish attractors, grid cells, or behavioral memory use"})
            results[label] = {"status": "complete", "artifact": str(destination/"population_topology.json")}
            del hidden, result
        except TimeoutError:
            raise
        except Exception as error:
            destination.mkdir(exist_ok=True)
            write_json(destination/"failure.json", {"error": repr(error), "traceback": traceback.format_exc()})
            results[label] = {"status": "failed", "error": repr(error)}
    return results
