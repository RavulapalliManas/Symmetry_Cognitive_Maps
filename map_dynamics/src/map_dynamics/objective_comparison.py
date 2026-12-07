"""Matched X1 objectives and a bounded, one-network-at-a-time runner.

CPU profile peak plan: 512MiB reserve + 64*32*65*(500+157)*4 graph bytes
+ 32*P bytes for parameters/Adam. P is counted before training. Recordings
stream one bank (384*65*500*4 bytes) at a time. The managed profile enforces
MemoryMax=2G and 120 seconds. Campaign limits come from the frozen protocol.
"""
from __future__ import annotations

from dataclasses import fields
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import signal
import tarfile
import time

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch.nn import functional as F

from map_dynamics.diagnostics import AgentInputs, C2World, family_split
from map_dynamics.learning import ForcedRouteLearner
from map_dynamics.legacy import LegacyModules
from map_dynamics.preparation import file_hash
from map_dynamics.replay import write_json
from map_dynamics.series import bank_file
from map_dynamics.series_tasks import FixedHorizonCueTask
from map_dynamics.s3_archive import archive_directory
from map_dynamics.transient import TrialBatch, TrialMetadata


def seed_value(config, stream, pair_seed=0, index=0, role=0):
    r = config["randomness_and_splits"]
    common = {"training_route", "diagnostic_route", "family_split", "delay_order"}
    pair_seed = 0 if stream in common else pair_seed
    return int(np.random.SeedSequence([r["root_seed"], r["stream_ids"][stream],
                                      pair_seed, index, role]).generate_state(1)[0])


def training_seeds(config, pair_seed, update):
    return {"route": seed_value(config, "training_route", index=update),
            "noise": seed_value(config, "training_noise", pair_seed, update),
            "action": seed_value(config, "action", pair_seed, update)}


def training_age(config, update):
    ages = config["task"]["cue_age_steps"]
    rng = np.random.default_rng(seed_value(config, "delay_order", index=update//len(ages)))
    return int(rng.permutation(ages)[update % len(ages)])


def make_learner(legacy, world, config, arm, pair_seed, device):
    task = FixedHorizonCueTask(world, horizon=config["task"]["horizon_transitions"],
        cue_reliability=config["task"]["cue_reliability"],
        cue_contrast=config["task"]["cue_contrast"], heading=config["task"]["heading"],
        rule=arm.get("rule", "context_specific_rule"))
    model, learning = config["model"], config["learning"]
    mode = "task_only" if arm["mode"] in {"context_supervision_only", "response_supervision_only"} else arm["mode"]
    learner = ForcedRouteLearner(legacy, task, mode=mode, device=device,
        hidden_size=model["hidden_size"], prediction_horizon=model["prediction_horizon"],
        seed=seed_value(config, "model", pair_seed), noise_std=model["noise_std"],
        hidden_init_sigma=model["hidden_init_sigma"], visual_encoder=model["visual_encoder"],
        learning_rate=learning["learning_rate"], prediction_weight=arm.get("prediction_weight", learning["prediction_weight"]),
        value_weight=arm.get("value_weight", learning["value_weight"]), entropy_weight=arm.get("entropy_weight", learning["entropy_weight"]),
        ppo_clip=learning["ppo_clip"], ppo_epochs=learning["epochs_per_rollout"],
        gradient_clip=learning["gradient_clip"])
    learner.protocol = {"config": config, "arm": arm, "pair_seed": pair_seed}
    return learner


def collect_matched(learner, config, pair_seed):
    seeds = training_seeds(config, pair_seed, learner.updates)
    rollout = learner.collect(config["learning"]["batch_families"],
        training_age(config, learner.updates), data_seed=seeds["route"],
        state_generator=torch.Generator().manual_seed(seeds["noise"]),
        action_generator=torch.Generator(device=learner.device).manual_seed(seeds["action"]))
    rollout["random_seeds"] = seeds
    return rollout


def step(learner, config, arm, pair_seed):
    age = training_age(config, learner.updates)
    rollout = collect_matched(learner, config, pair_seed)
    if arm["mode"] in {"context_supervision_only", "response_supervision_only"}:
        metadata = learner.task.batch(config["learning"]["batch_families"], age, rollout["data_seed"]).analyst
        targets = torch.as_tensor(metadata.context if arm["mode"] == "context_supervision_only"
                                  else metadata.target, device=learner.device)
    learner.model.train()
    for _ in range(config["learning"]["epochs_per_rollout"]):
        learner.optimizer.zero_grad(set_to_none=True)
        if arm["mode"] in {"context_supervision_only", "response_supervision_only"}:
            population = learner.model.activity(rollout["obs"], rollout["signals"],
                rollout["initial"], rollout["noise"])[:, -1]
            total = F.cross_entropy(learner.model.actor(population), targets)
            zero = total.new_zeros(())
            losses = dict(total=total, actor=total, prediction=zero, critic=zero, entropy=zero)
        else:
            losses = learner.losses(rollout)
        if not all(torch.isfinite(value) for value in losses.values()):
            raise FloatingPointError("Nonfinite objective-comparison loss")
        losses["total"].backward()
        norm = torch.nn.utils.clip_grad_norm_(learner.model.parameters(),
            config["learning"]["gradient_clip"], error_if_nonfinite=True)
        learner.optimizer.step()
        learner.optimizer_steps += 1
    learner.updates += 1
    learner.environment_transitions += int(rollout["obs"].shape[0]*rollout["obs"].shape[1])
    return {"update": learner.updates, "cue_age": age, "random_seeds": rollout["random_seeds"],
        "gradient_norm": float(norm), "optimizer_steps": learner.optimizer_steps,
        "environment_transitions": learner.environment_transitions,
        **{name: float(value.detach()) for name, value in losses.items()}}


def diagnostic_inputs(learner, config, pair_seed, age, *, final):
    r = config["randomness_and_splits"]
    batch = learner.task.batch(r["diagnostic_families_per_age"], age,
                              seed_value(config, "diagnostic_route"))
    roles = family_split(batch.analyst.family, seed_value(config, "family_split"))
    kept = np.ones(len(roles), dtype=bool) if final else roles != "testing"
    batch = TrialBatch(AgentInputs(batch.agent.obs[kept], batch.agent.motion[kept]),
        TrialMetadata(**{field.name: getattr(batch.analyst, field.name)[kept] for field in fields(TrialMetadata)}))
    roles = roles[kept]
    initial = torch.empty(len(roles), config["model"]["hidden_size"], device=learner.device)
    noise = torch.empty(len(roles), batch.agent.obs.shape[1], config["model"]["hidden_size"], device=learner.device)
    seeds = {"route": seed_value(config, "diagnostic_route"), "noise": {}}
    for role in np.unique(roles):
        indices = np.flatnonzero(roles == role)
        subset = TrialBatch(AgentInputs(batch.agent.obs[indices], batch.agent.motion[indices]),
            TrialMetadata(**{field.name: getattr(batch.analyst, field.name)[indices] for field in fields(TrialMetadata)}))
        value = seed_value(config, "diagnostic_noise", pair_seed, age, r["role_ids"][str(role)])
        seeds["noise"][str(role)] = value
        initial[indices], noise[indices] = learner.states(subset, torch.Generator().manual_seed(value))
    return batch, roles, initial, noise, seeds


def spatial_transfer(features, positions, context, roles, evaluation_role):
    """Fixed cross-context coordinate readouts; no test-set centering or alignment."""
    features = np.asarray(features, dtype=np.float64)
    positions, context, roles = np.asarray(positions), np.asarray(context), np.asarray(roles)
    fit, test = roles == "fitting", roles == evaluation_role
    means = {c: features[fit & (context == c)].mean(0) for c in (0, 1)}
    centered = features-np.stack([means[int(c)] for c in context])
    readouts, raw = [], []
    for source in (0, 1):
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.))
        model.fit(centered[fit & (context == source)], positions[fit & (context == source)])
        scale, ridge = model.steps[0][1], model.steps[1][1]
        readouts.append({"source_context": source, "context_means": {str(k): v.tolist() for k, v in means.items()},
            "mean": scale.mean_.tolist(), "scale": scale.scale_.tolist(),
            "coef": ridge.coef_.tolist(), "intercept": ridge.intercept_.tolist()})
        for index in np.flatnonzero(test):
            prediction = model.predict(centered[index:index+1])[0]
            raw.append({"index": int(index), "source_context": source,
                "kind": "within" if context[index] == source else "cross",
                "target": positions[index].tolist(), "prediction": prediction.tolist(),
                "squared_error": float(np.square(prediction-positions[index]).mean())})
    errors = {kind: float(np.mean([row["squared_error"] for row in raw if row["kind"] == kind]))
              for kind in ("within", "cross")}
    return {"within_context_coordinate_MSE": errors["within"],
        "cross_context_coordinate_MSE": errors["cross"],
        "cross_minus_within_MSE": errors["cross"]-errors["within"], "readouts": readouts, "predictions": raw}


def _classifier(features, target, roles, kind="linear"):
    estimator = (LogisticRegression(C=1., max_iter=1000, random_state=0) if kind == "linear"
                 else KNeighborsClassifier(n_neighbors=5, weights="distance"))
    model = make_pipeline(StandardScaler(), estimator)
    model.fit(features[roles == "fitting"], target[roles == "fitting"])
    return model


@torch.no_grad()
def probe(learner, config, arm, pair_seed, output, *, final, ages=None, recording="full"):
    """Stream complete activity banks; retain pooled endpoint features, not trajectories."""
    if recording not in {"full", "endpoints"}:
        raise ValueError("Unknown population recording mode")
    output.mkdir(parents=True, exist_ok=False)
    if recording == "endpoints":
        write_json(output/"recording_contract.json", {
            "schema_version": 2, "noise_storage": "reconstruct_from_role_seeds",
            "complete_trajectory_recorded": False, "pair_seed": pair_seed,
            "config": config, "learner_contract": learner.contract, "final": final,
            "recipe": "objective_comparison.diagnostic_inputs(learner,config,pair_seed,age,final=final)",
            "source_sha256": file_hash(Path(__file__)),
            "recorded_frames": "sorted unique reset,cue,prequery,response frames",
        })
    evaluation_role = "testing" if final else "validation"
    pooled, rows = [], []
    learner.model.eval()
    for age in (config["task"]["cue_age_steps"] if ages is None else ages):
        batch, roles, initial, noise, seeds = diagnostic_inputs(learner, config, pair_seed, age, final=final)
        bank_file(output/f"bank_age_{age}.npz", batch, roles)
        obs = torch.as_tensor(batch.agent.obs, device=learner.device)
        motion = torch.as_tensor(batch.agent.motion, device=learner.device)
        activity = learner.model.activity(obs, motion, initial, noise)
        logits = learner.model.actor(activity[:, -1])
        predicted, target = learner.model.predict(activity, obs, motion)
        error = (predicted-target).square()
        baseline = (obs[:, None, :target.shape[2]].expand_as(target)-target).square()
        prediction_errors = {"raw_RGB_MSE": error.mean((1, 2, 3)).cpu().numpy(),
            "arena_RGB_MSE": error[..., 6:].mean((1, 2, 3)).cpu().numpy(),
            "repeat_raw_RGB_MSE": baseline.mean((1, 2, 3)).cpu().numpy(),
            "repeat_arena_RGB_MSE": baseline[..., 6:].mean((1, 2, 3)).cpu().numpy()}
        if recording == "full":
            recorded = {"activity": activity.cpu().numpy(), "noise": noise.cpu().numpy()}
        else:
            frames = sorted({0, config["task"]["horizon_transitions"]-age,
                             activity.shape[1]-2, activity.shape[1]-1})
            recorded = {"activity": activity[:, frames].cpu().numpy(),
                        "recorded_frames": np.asarray(frames), "recording_schema": np.asarray(2)}
        np.savez_compressed(output/f"population_age_{age}.npz", **recorded,
            initial=initial.cpu().numpy(), logits=logits.cpu().numpy(), **prediction_errors)
        coordinate = learner.task.world.states[batch.analyst.state_ids[:, -2], :2].copy()
        coordinate[batch.analyst.context == 1] = 19-coordinate[batch.analyst.context == 1]
        pooled.append({"age": np.full(len(roles), age), "roles": roles,
            "family": batch.analyst.family, "context": batch.analyst.context,
            "query": batch.analyst.query, "target": batch.analyst.target,
            "features": activity[:, -2].cpu().numpy(), "final_features": activity[:, -1].cpu().numpy(),
            "current_inputs": np.concatenate([batch.agent.obs[:, -2], batch.agent.motion[:, -2]], -1),
            "coordinate": coordinate, "choices": logits.argmax(-1).cpu().numpy()})
        testing = roles == evaluation_role
        rows.append({"cue_age_at_response": age, "cue_age_at_context_probe": age-1,
            "n_trials": int(testing.sum()), "n_families": int(len(np.unique(batch.analyst.family[testing]))),
            "random_seeds": seeds, **{name: float(value[testing].mean()) for name, value in prediction_errors.items()}})
        del activity, predicted, target, error, baseline, obs, motion, initial, noise
    data = {key: np.concatenate([p[key] for p in pooled]) for key in pooled[0]}
    if max(int((data["roles"] == role).sum()) for role in np.unique(data["roles"])) > config["proposed_resources"]["max_spatial_states_per_split"]:
        raise MemoryError("Endpoint analysis exceeds the protocol state cap")
    readout = _classifier(data["features"], data["context"], data["roles"])
    memoryless = _classifier(data["current_inputs"], data["context"], data["roles"])
    response_decoders = {}
    if arm["mode"] == "predictive_only":
        for rule, labels in (("shared_rule", data["query"]), ("context_specific_rule", data["query"] ^ data["context"])):
            response_decoders[rule] = _classifier(data["final_features"], labels, data["roles"])
    with (output/"predictions.jsonl").open("x") as stream:
        for row in rows:
            age = row["cue_age_at_response"]
            selected = (data["age"] == age) & (data["roles"] == evaluation_role)
            indices = np.flatnonzero(selected)
            variants = {"pooled_context": (readout.predict(data["features"][selected]), data["context"][selected]),
                "memoryless_context": (memoryless.predict(data["current_inputs"][selected]), data["context"][selected])}
            same_age = data["age"] == age
            for kind in ("linear", "knn"):
                decoder = _classifier(data["features"][same_age], data["context"][same_age], data["roles"][same_age], kind)
                variants["age_context_"+kind] = (decoder.predict(data["features"][selected]), data["context"][selected])
            if arm["mode"] == "context_supervision_only":
                variants["supervised_context_actor"] = (data["choices"][selected], data["context"][selected])
            elif arm["mode"] != "predictive_only":
                variants["original_actor"] = (data["choices"][selected], data["target"][selected])
            for rule, decoder in response_decoders.items():
                labels = data["query"][selected] if rule == "shared_rule" else data["query"][selected] ^ data["context"][selected]
                variants["diagnostic_response_"+rule] = (decoder.predict(data["final_features"][selected]), labels)
            for name, (choices, labels) in variants.items():
                row[name] = float(np.mean(choices == labels))
                for index, choice, label in zip(indices, choices, labels):
                    stream.write(json.dumps({"age": age, "variant": name, "family": int(data["family"][index]),
                        "query": int(data["query"][index]), "context": int(data["context"][index]),
                        "target": int(label), "prediction": int(choice)})+"\n")
    spatial = spatial_transfer(data["features"], data["coordinate"], data["context"], data["roles"], evaluation_role)
    write_json(output/"spatial.json", spatial)
    current = spatial_transfer(data["current_inputs"], data["coordinate"], data["context"], data["roles"], evaluation_role)
    write_json(output/"current_input_spatial.json", current)
    fit, test = data["roles"] == "fitting", data["roles"] == evaluation_role
    result = {"evaluation_role": evaluation_role, "final_testing_opened": final,
        "checkpoint_update": learner.updates, "rows": rows,
        "mean_context_retention_accuracy": float(np.mean([r["pooled_context"] for r in rows])),
        "spatial": {key: value for key, value in spatial.items() if key not in {"readouts", "predictions"}},
        "current_input_spatial": {key: value for key, value in current.items() if key not in {"readouts", "predictions"}},
        "mean_coordinate_MSE": float(np.square(data["coordinate"][test]-data["coordinate"][fit].mean(0)).mean())}
    write_json(output/"summary.json", result)
    return result


def run(root, config, output, *, profile=False, device="cpu", max_wall_seconds=120,
        archive_root=None, allocation_deadline=None):
    """Execute bounded blocks. Profile is engineering work, never a scientific run."""
    if not profile and not config.get("execution_authorized", False):
        raise ValueError("New compute authorization is required before campaign execution")
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.is_relative_to(root):
        raise ValueError("Recordings must live outside the source checkout")
    resources = config["proposed_resources"]
    if not profile:
        if device != "cuda" or not torch.cuda.is_available():
            raise ValueError("Campaign requires CUDA; CPU fallback is not permitted")
        if not archive_root or not archive_root.startswith("s3://"):
            raise ValueError("Campaign requires an incremental AWS S3 archive")
        if allocation_deadline is None or not 0 < allocation_deadline-time.time() <= resources["total_GPU_wall_seconds"]:
            raise ValueError("A bounded absolute allocation deadline is required")
        max_wall_seconds = min(max_wall_seconds, allocation_deadline-time.time())
        torch.cuda.set_per_process_memory_fraction(
            resources["cuda_memory_GiB"]*2**30/torch.cuda.get_device_properties(0).total_memory)
    elif device != "cpu" or not 0 < max_wall_seconds <= 120:
        raise ValueError("Engineering profile is CPU-only and capped at120 seconds")
    if config["experiment_id"] != "X1-objective-comparison":
        raise ValueError("Wrong objective-comparison protocol")
    if (config["model"]["hidden_size"] != 500 or config["model"]["prediction_horizon"] != 5
            or config["task"]["horizon_transitions"] != 64 or config["task"]["frames"] != 65
            or config["learning"]["batch_families"] != 8
            or config["randomness_and_splits"]["diagnostic_families_per_age"] != 96
            or config["learning"]["rollout_updates"] != 1200
            or config["task"]["cue_age_steps"] != [4, 8, 16, 32, 64]
            or not 0 < resources["total_GPU_wall_seconds"] <= 7200
            or not 0 < resources["per_network_training_seconds"] <= 240
            or not 0 < resources["max_spatial_states_per_split"] <= 4096):
        raise ValueError("The fixed objective-comparison dimensions or resource bounds changed")
    torch.set_num_threads(1 if profile else resources["CPU_threads"])
    started = time.monotonic()
    absolute_stop = started+max_wall_seconds
    training_stop = (absolute_stop if profile else
        min(started+resources["training_phase_seconds"], absolute_stop-resources["analysis_archive_shutdown_reserve_seconds"]))
    output.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "engineering_only": profile, "config": config,
        "device": device, "allocation_deadline_UTC": allocation_deadline,
        "started_UTC": datetime.now(timezone.utc).isoformat(), "rows": [],
        "final_testing_opened": False, "scientific_hypotheses_supported": False}
    write_json(output/"summary.json", report)
    write_json(output/"config.json", config)
    with tarfile.open(output/"source.tar.gz", "w:gz") as bundle:
        for name in ("src", "scripts", "configs", "registries", "legacy_reference", "pyproject.toml", "uv.lock"):
            for path in sorted((root/name).rglob("*")) if (root/name).is_dir() else [root/name]:
                if path.is_file() and "__pycache__" not in path.parts:
                    bundle.add(path, arcname=str(path.relative_to(root)))
    hashes = {str(p.relative_to(root)): file_hash(p) for directory in ("src", "scripts")
              for p in sorted((root/directory).rglob("*.py"))}
    write_json(output/"source_manifest.json", {"source_hashes": hashes,
        "archive_sha256": file_hash(output/"source.tar.gz"), "torch": str(torch.__version__),
        "lock_sha256": file_hash(root/"uv.lock")})

    def archive():
        if archive_root:
            remaining = absolute_stop-time.monotonic()
            if remaining <= 0:
                raise TimeoutError("No allocation time remains for archival")
            archive_directory(output, archive_root, timeout=min(120, remaining))

    def deadline(signum, frame):
        raise TimeoutError("Objective-comparison hard wall limit reached")

    previous = signal.signal(signal.SIGALRM, deadline)
    signal.setitimer(signal.ITIMER_REAL, max(.001, absolute_stop-time.monotonic()))
    try:
        legacy = LegacyModules(root/"legacy_reference")
        world = C2World(legacy)
        arms = config["design"]["main_arms"]+config["design"]["positive_controls"]
        if profile:
            arms = [a for a in arms if a["id"] in {"predictive", "joint_context", "task_context", "context_supervised"}]
        seeds = config["design"]["initialization_seeds"][:1] if profile else config["design"]["initialization_seeds"]
        endpoints = [1] if profile else config["learning"]["checkpoints_at_updates"][1:]
        for pair_seed in seeds:
            for arm in arms:
                name = f"{arm['id']}__seed{pair_seed}"
                directory = output/name
                directory.mkdir()
                row = {"name": name, "pair_seed": pair_seed, "arm": arm, "status": "not_started",
                       "updates": 0, "training_seconds": 0., "latest_checkpoint": None}
                report["rows"].append(row)
                learner = make_learner(legacy, world, config, arm, pair_seed, device)
                parameters = sum(p.numel() for p in learner.model.parameters())
                estimate = 512*2**20+64*(4*config["learning"]["batch_families"])*config["task"]["frames"]*(config["model"]["hidden_size"]+157)*4+32*parameters
                if estimate > (2 if profile else resources["host_memory_GiB"])*2**30:
                    raise MemoryError("Training graph plan exceeds the declared memory cap")
                row.update(parameter_count=parameters, graph_planning_bytes=estimate)
                learner.save(directory/"checkpoint_000000.pt")
                row["latest_checkpoint"] = "checkpoint_000000.pt"
                del learner
                gc.collect()
        write_json(output/"summary.json", report)
        archive()
        for endpoint in endpoints:
            for row in report["rows"]:
                if time.monotonic() >= training_stop:
                    report["training_stop"] = "fixed_time_limit"
                    break
                if row["status"] == "training_time_limit":
                    continue
                learner = make_learner(legacy, world, config, row["arm"], row["pair_seed"], device)
                directory = output/row["name"]
                learner.load(directory/row["latest_checkpoint"])
                row["status"] = "running"
                write_json(output/"summary.json", report)
                with (directory/"metrics.jsonl").open("a") as stream:
                    while learner.updates < endpoint:
                        if time.monotonic() >= training_stop or row["training_seconds"] >= resources["per_network_training_seconds"]:
                            row["status"] = "training_time_limit"
                            break
                        before = time.monotonic()
                        metrics = step(learner, config, row["arm"], row["pair_seed"])
                        if device == "cuda":
                            torch.cuda.synchronize()
                        row["training_seconds"] += time.monotonic()-before
                        stream.write(json.dumps(metrics, allow_nan=False)+"\n")
                        stream.flush()
                if learner.updates > row["updates"]:
                    path = f"checkpoint_{learner.updates:06d}.pt"
                    learner.save(directory/path)
                    row.update(updates=learner.updates, latest_checkpoint=path)
                if row["status"] == "running":
                    row["status"] = "profile_update_complete" if profile else ("complete" if learner.updates == config["learning"]["rollout_updates"] else "checkpointed")
                write_json(output/"summary.json", report)
                del learner
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()
                archive()
            if time.monotonic() >= training_stop:
                break
        # No final-testing trajectory enters the learner or intermediate diagnostics.
        # Open it only after all fixed training work stops, including a resource stop.
        report["final_testing_opened"] = not profile
        write_json(output/"summary.json", report)
        profile_ages = [config["task"]["cue_age_steps"][len(config["task"]["cue_age_steps"])//2]] if profile else None
        for row in report["rows"]:
            learner = make_learner(legacy, world, config, row["arm"], row["pair_seed"], device)
            directory = output/row["name"]
            learner.load(directory/row["latest_checkpoint"])
            row["evaluation"] = probe(learner, config, row["arm"], row["pair_seed"],
                directory/("profile_validation" if profile else "final_testing"), final=not profile, ages=profile_ages)
            del learner
            gc.collect()
            write_json(output/"summary.json", report)
            archive()
        # All arms share initial weights within a seed. Record that baseline once.
        for pair_seed in seeds:
            first = next(r for r in report["rows"] if r["pair_seed"] == pair_seed)
            learner = make_learner(legacy, world, config, first["arm"], pair_seed, device)
            learner.load(output/first["name"]/"checkpoint_000000.pt")
            probe(learner, config, first["arm"], pair_seed, output/f"initial_baseline_seed{pair_seed}",
                  final=not profile, ages=profile_ages)
            del learner
            gc.collect()
            archive()
        complete = all(r["status"] in {"complete", "profile_update_complete"} for r in report["rows"])
        report["status"] = "profile_complete" if profile and complete else ("complete" if complete else "training_censored")
        report["wall_seconds"] = time.monotonic()-started
        write_json(output/"summary.json", report)
        archive()
    except Exception as error:
        report.update(status="interrupted" if isinstance(error, TimeoutError) else "failed",
                      error=f"{type(error).__name__}: {error}", wall_seconds=time.monotonic()-started)
        write_json(output/"summary.json", report)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    return report
