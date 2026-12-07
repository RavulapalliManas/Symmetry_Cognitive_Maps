"""X5 stage: physical transfer, adaptation, and prospective prediction."""

from __future__ import annotations

import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from map_dynamics.diagnostics import family_split
from map_dynamics.preparation import file_hash
from map_dynamics.replay import write_json

from ..support import _arm, _load_parent, _model_hash, _new_learner, _seed, _write_line


def _physical_world(config, case):
    from map_dynamics.physical_rooms import PhysicalRooms
    scale = case["scale"]
    layout_seed = (config["X5"]["scale_layout_seed"] if case["phase"] == "scale" else
                   config["X5"]["layout_seed_base"] + case["layout_family"])
    return PhysicalRooms(room_length=scale["extent"], rooms=scale["rooms"], cell_size=scale["cell_size"], layout_seed=layout_seed)


def _physical_inputs(model, bank, config, seed, role):
    device = next(model.parameters()).device
    obs, signals = (torch.as_tensor(bank[key], device=device) for key in ("obs", "signals"))
    generator = torch.Generator().manual_seed(_seed(config, "physical_noise", seed, role))
    families, inverse = np.unique(bank["family"], return_inverse=True)
    width = config["model"]["hidden_size"]
    initial = torch.rand(len(families), width, generator=generator)*config["model"]["hidden_init_sigma"]
    noise = torch.randn(len(families), obs.shape[1], width, generator=generator)*config["model"]["noise_std"]
    return obs, signals, initial[inverse].to(device), noise[inverse].to(device)


def _physical_bank(world, config, seed, role, families):
    role_name = ("training" if isinstance(role, list) and role[0] == "adaptation_training"
                 else "fitting" if role == "descriptor_fitting" else "testing")
    return world.generate(nfamilies=families, steps=config["task"]["horizon_transitions"],
        seed=_seed(config, "physical_bank", role), role=role_name)


@torch.no_grad()
def _descriptor(model, world, config, seed):
    bank = _physical_bank(world, config, seed, "descriptor_fitting", 6)
    obs, signals, initial, noise = _physical_inputs(model, bank, config, seed, "descriptor_fitting")
    activity = model.activity(obs, signals, initial, noise)
    features = activity[:, -2].cpu().numpy()
    roles = family_split(bank["family"], _seed(config, "descriptor_split"))
    from map_dynamics.diagnostics import decode
    labels = bank["context"][:, -2]
    context = decode(features, labels, roles)["accuracy"]
    current = decode(np.concatenate([bank["obs"][:, -2], bank["signals"][:, -2]], -1), labels, roles)["accuracy"]
    fitting = roles == "fitting"
    classes = np.unique(labels)
    means = [features[fitting & (labels == label)].mean(0) for label in classes]
    separation = float(np.mean(np.linalg.norm(np.stack(means)-np.mean(means, 0), axis=1)))
    path_length = float(bank["signals"][:, :, 0].sum(1).mean())
    cue_age = config["task"]["horizon_transitions"]-1
    return np.asarray([world.room_length, path_length, cue_age, context, current,
                       separation, float(features.std())], dtype=float)


def _physical_evaluate(model, world, config, seed, output, update):
    bank = _physical_bank(world, config, seed, "adaptation_evaluation", config["X5"]["evaluation_families"])
    obs, signals, initial, noise = _physical_inputs(model, bank, config, seed, "adaptation_evaluation")
    with torch.no_grad():
        activity = model.activity(obs, signals, initial, noise)
        logits = model.actor(activity[:, -1])
    predictions = logits.argmax(-1).cpu().numpy()
    posterior = world.context_beliefs(bank["obs"], bank["signals"])
    odd_probability = posterior[:, -1, 1::2].sum(-1)
    target_one = np.where(bank["query"] == 0, odd_probability, 1-odd_probability)
    bayes_choices = (target_one >= .5).astype(int)
    from map_dynamics.diagnostics import decode
    roles = family_split(bank["family"], _seed(config, "physical_decode_split"))
    hidden_room = decode(activity[:, -2].cpu().numpy(), bank["context"][:, -2], roles)
    current_inputs = np.concatenate([bank["obs"][:, -2], bank["signals"][:, -2]], -1)
    input_room = decode(current_inputs, bank["context"][:, -2], roles)
    np.savez_compressed(output/f"evaluation_{update}.npz", prediction=predictions, target=bank["target"],
        room=bank["context"], family=bank["family"], logits=logits.cpu().numpy(),
        activity=activity[:, -2].cpu().numpy(), current_input=current_inputs, posterior=posterior,
        Bayes_prediction=bayes_choices, roles=roles)
    return {"update": update, "accuracy": float(np.mean(predictions == bank["target"])),
            "history_Bayes_accuracy": float(np.mean(bayes_choices == bank["target"])),
            "refitted_room_accuracy": hidden_room["accuracy"], "current_input_room_accuracy": input_room["accuracy"],
            "n": len(predictions), "families": len(np.unique(bank["family"]))}


def _x5(legacy, world, config, case, output, all_output, device):
    if case["phase"] == "prospective":
        return _prospective(legacy, world, config, case, output, all_output, device)
    physical = _physical_world(config, case)
    write_json(output/"world.json", physical.describe())
    arm = _arm(config, case["parent"])
    learner = _new_learner(legacy, world, config, arm, case["seed"], device)
    parent_path = all_output/case["dependencies"][0]/f"checkpoint_{config['learning']['rollout_updates']}.pt"
    if case["mode"] != "scratch":
        _load_parent(learner, parent_path)
    if case["mode"] == "head":
        learner.model.backbone.requires_grad_(False)
    parameters = [p for p in learner.model.parameters() if p.requires_grad]
    learner.optimizer = torch.optim.Adam(parameters, lr=config["learning"]["learning_rate"])
    descriptor = _descriptor(learner.model, physical, config, case["seed"])
    initial_hash = _model_hash(learner.model)
    if case["phase"] == "untouched":
        frozen = json.loads((all_output/case["dependencies"][1]/"untouched_predictions.json").read_text())
        expected = next(row for row in frozen["predictions"]
                        if row["layout_family"] == case["layout_family"] and row["mode"] == case["mode"])
        if (expected["initial_model_sha256"] != initial_hash
                or not np.array_equal(expected["descriptor"], descriptor)):
            raise ValueError("Untouched descriptor or initialization differs from the frozen prediction")
    write_json(output/"descriptor.json", {"values": descriptor.tolist(), "source": "separate_fitting_routes_before_adaptation",
        "initial_model_sha256": initial_hash,
        "layout_family": case["layout_family"], "boundary": "Linear accessibility descriptors, not information absence"})
    learner.save(output/"checkpoint_0.pt")
    curve = [_physical_evaluate(learner.model, physical, config, case["seed"], output, 0)]
    updates = config["X5"]["adaptation_updates"]
    with (output/"training.jsonl").open("x") as stream:
        for index in range(updates):
            tick = time.perf_counter()
            bank = _physical_bank(physical, config, case["seed"], ["adaptation_training", index], config["X5"]["train_families"])
            if index == 0:
                np.savez_compressed(output/"training_bank_0.npz", **bank)
            obs, signals, initial, noise = _physical_inputs(learner.model, bank, config, case["seed"], ["training", index])
            learner.optimizer.zero_grad(set_to_none=True)
            activity = learner.model.activity(obs, signals, initial, noise)
            loss = F.cross_entropy(learner.model.actor(activity[:, -1]), torch.as_tensor(bank["target"], device=device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite physical adaptation loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            learner.optimizer.step()
            learner.updates = index+1
            _write_line(stream, {"update": learner.updates, "loss": float(loss.detach()), "gradient_norm": float(norm)},
                        duration=time.perf_counter()-tick, transitions=int(obs.shape[0]*obs.shape[1]))
            if learner.updates in config["X5"]["checkpoints_at_updates"]:
                if learner.updates == updates:
                    learner.save(output/f"checkpoint_{learner.updates}.pt")
                curve.append(_physical_evaluate(learner.model, physical, config, case["seed"], output, learner.updates))
    x, y = np.asarray([r["update"] for r in curve]), np.asarray([r["accuracy"] for r in curve])
    result = {"curve": curve, "fixed_budget_AUC": float(np.trapezoid(y, x)/updates),
              "fixed_budget_error_AUC": float(np.trapezoid(1-y, x)/updates),
              "task_learning": "criterion_passed" if curve[-1]["accuracy"] >= config["X5"]["criterion"] else "criterion_failed",
              "layout_family": case["layout_family"], "mode": case["mode"],
              "parent_checkpoint_sha256": file_hash(parent_path),
              "boundary": "Response uses room parity; performance does not establish decoding of every room identity"}
    write_json(output/"results.json", result)
    return result


def _prospective(legacy, world, config, case, output, all_output, device):
    from map_dynamics.prospective_transfer import fit_predictor, fit_baselines, predict_untouched
    features, outcomes, groups = [], [], []
    modes = config["X5"]["modes"]
    for identity in case["dependencies"]:
        directory = all_output/identity
        descriptor = json.loads((directory/"descriptor.json").read_text())
        result = json.loads((directory/"results.json").read_text())
        features.append(descriptor["values"] + [float(result["mode"] == mode) for mode in modes])
        outcomes.append(result["fixed_budget_error_AUC"])
        groups.append(str(result["layout_family"]))
    predictor, cv = fit_predictor(np.asarray(features), np.asarray(outcomes), np.asarray(groups))
    write_json(output/"development_CV.json", cv)
    baselines = fit_baselines(np.asarray(features), np.asarray(outcomes), np.asarray(groups),
                             columns={"size": 0, "pathlength": 1, "cueage": 2})
    for name, (_, rows) in baselines.items():
        write_json(output/f"development_CV_{name}.json", rows)
    parent = all_output/f"X1_{case['parent']}_s{case['seed']}"/f"checkpoint_{config['learning']['rollout_updates']}.pt"
    new_features, new_groups, keys = [], [], []
    for family in range(config["X5"]["development_layout_families"],
                        config["X5"]["development_layout_families"] + config["X5"]["heldout_layout_families"]):
        physical = _physical_world(config, {"phase": "untouched", "layout_family": family, "scale": config["X5"]["baseline"]})
        for mode in modes:
            learner = _new_learner(legacy, world, config, _arm(config, case["parent"]), case["seed"], device)
            if mode != "scratch":
                _load_parent(learner, parent)
            descriptor = _descriptor(learner.model, physical, config, case["seed"]).tolist()
            new_features.append(descriptor + [float(mode == value) for value in modes])
            new_groups.append(str(family))
            keys.append({"layout_family": family, "mode": mode, "descriptor": descriptor,
                         "initial_model_sha256": _model_hash(learner.model)})
    predictions = predict_untouched(predictor, np.asarray(new_features), np.asarray(new_groups))
    baseline_predictions = {name: predict_untouched(model, np.asarray(new_features), np.asarray(new_groups)).tolist()
                            for name, (model, _) in baselines.items()}
    torch.save(predictor, output/"frozen_predictor.pt")
    result = {"predictions": [{**key, "predicted_error_AUC": float(value),
                              "baselines": {name: values[index] for name, values in baseline_predictions.items()}}
                             for index, (key, value) in enumerate(zip(keys, predictions))],
              "descriptor_columns": ["physical_size", "fitting_pathlength", "cueage", "context_decode", "input_decode", "mean_separation", "activity_std", *modes],
              "predictions_saved_epoch": time.time(), "untouched_adaptation_outcomes_opened": False,
              "replicate_unit": "Layout family is held out; network seeds remain paired replicates"}
    write_json(output/"untouched_predictions.json", result)
    write_json(output/"results.json", result)
    return result
