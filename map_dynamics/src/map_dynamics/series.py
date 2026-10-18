"""Sequential implementation/pilot runner for the approved experiment series.

One network and output owner at a time. Graph memory bound before allocation:
512 MiB reserve + 64*max(4*evaluation_families, active_episodes)*65*(H+161)*4
+ 32*H*(H+320) bytes. Sparse world tables add less than 4 MiB per layout.
CPU smoke is capped at 2 GiB and two updates; the GPU pilot is separately capped
at 8 GiB host, 4 GiB CUDA, 4200 process seconds, and 100 seconds per arm.
No hypothesis changes status when this runner completes.
"""
from __future__ import annotations

import copy
import gc
import json
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from map_dynamics.active_learning import ActiveLearner
from map_dynamics.diagnostics import AgentInputs, C2World, decode, family_split
from map_dynamics.learning import ForcedRouteLearner, evaluate
from map_dynamics.legacy import LegacyModules
from map_dynamics.preparation import file_hash
from map_dynamics.replay import write_json
from map_dynamics.series_tasks import ActiveArena, RouteTask


def make_task(world, arm, *, reliability=None):
    values = {"cue_reliability": 1., "cue_contrast": 1., "rule": "context_specific_rule"}
    values.update(arm.get("task", {}))
    if reliability is not None:
        values["cue_reliability"] = reliability
    return RouteTask(world, **values)


def bank_file(path, batch, roles):
    np.savez_compressed(path, obs=batch.agent.obs, signals=batch.agent.motion,
        states=batch.analyst.state_ids, context=batch.analyst.context, query=batch.analyst.query,
        target=batch.analyst.target, family=batch.analyst.family, roles=roles,
        cue_symbol=batch.analyst.cue_symbol)


@torch.no_grad()
def forced_probe(learner, batch, roles, path, cue_frame):
    result = evaluate(learner, batch, roles, path)
    with np.load(path) as recording:
        activity = recording["activity"]
        result["cue_frame"] = int(recording["cue_frame"])
    if result["cue_frame"] != cue_frame:
        raise ValueError("Recorded cue timing differs from the route protocol")
    result["context_trajectory"] = [decode(activity[:, t], batch.analyst.context, roles)["accuracy"]
                                    for t in range(activity.shape[1])]
    result["positions_recorded_in_bank"] = True
    return result


@torch.no_grad()
def memory_probes(learner, world, config, output):
    rows = []
    for condition in ("none", "distractor", "conflict"):
        task = RouteTask(world, interference=condition)
        batch = task.batch(config["evaluation_families"], config["delay"], 1701)
        roles = family_split(batch.analyst.family, 1701)
        original = learner.task
        learner.task = task
        bank_file(output/f"{condition}_bank.npz", batch, roles)
        report = forced_probe(learner, batch, roles, output/f"{condition}_states.npz", 0)
        initial, noise = learner.states(batch, torch.Generator().manual_seed(1701))
        obs = torch.from_numpy(batch.agent.obs).to(learner.device)
        motion = torch.from_numpy(batch.agent.motion).to(learner.device)
        activity = learner.model.activity(obs, motion, initial, noise)
        features = activity.cpu().numpy()
        # A time-transferred decoder can recover a recoded signal missed by a fixed decoder.
        report["cue_readout_across_time"] = [decode(features[:, 0], batch.analyst.context, roles,
                                                   evaluation_features=features[:, t])["accuracy"]
                                            for t in range(features.shape[1])]
        fitted = decode(features[:, 0], batch.analyst.context, roles)["readout"]
        axis = torch.tensor(np.asarray(fitted["coef"])[0]/np.asarray(fitted["scale"]),
                            dtype=activity.dtype, device=learner.device)
        norm = axis.norm()
        report["perturbations"] = {"status": "no_nonzero_fitted_axis"}
        if norm > 0:
            axis /= norm
            random = torch.randn(len(axis), generator=torch.Generator().manual_seed(1701)).to(learner.device)
            random /= random.norm()
            center = torch.tensor(features[roles == "fitting", 0].mean(0), device=learner.device)
            original_state = activity[:, 0]
            component = ((original_state-center)*axis).sum(-1, keepdim=True)
            alternatives = {"unperturbed": original_state,
                            "context_axis_removed": original_state-component*axis,
                            "matched_norm_random": original_state-component*random}
            perturbations = {}
            for name, state in alternatives.items():
                for t in range(1, activity.shape[1]):
                    _, complete = learner.model.backbone.rnn.cell(
                        torch.cat([obs[:, t], motion[:, t]], -1), noise[:, t], (state, 0))
                    state = complete[0]
                choices = learner.model.actor(state).argmax(-1).cpu().numpy()
                testing = roles == "testing"
                perturbations[name] = float(np.mean(choices[testing] == batch.analyst.target[testing]))
            report["perturbations"] = perturbations
        report["condition"] = condition
        report["interpretation"] = "exploratory_probe; conflict is a known anti-reliable cue, not missing evidence"
        rows.append(report)
        learner.task = original
    write_json(output/"memory_probes.json", rows)
    return rows


@torch.no_grad()
def active_common_probe(learner, world, config, output):
    task = RouteTask(world)
    batch = task.batch(config["evaluation_families"], config["delay"], 1701)
    roles = family_split(batch.analyst.family, 1701)
    signals = np.zeros((*batch.agent.motion.shape[:2], 14), dtype=np.float32)
    signals[:, :, :9] = batch.agent.motion[:, :, :9]
    signals[:, :, -2] = batch.agent.motion[:, :, -1]
    signals[:, :, -1] = .5  # Common body state, independent of training group.
    obs = batch.agent.obs.copy()
    obs[:, :, 6:9] = 0  # Active contract reserves a third pixel for goal encounters.
    generator = torch.Generator().manual_seed(1701)
    width = config["hidden_size"]
    initial = (torch.rand(config["evaluation_families"], width, generator=generator)*.1).repeat_interleave(4, 0).to(learner.device)
    noise = (torch.randn(config["evaluation_families"], obs.shape[1], width, generator=generator)*config["noise_std"]).repeat_interleave(4, 0).to(learner.device)
    activity = learner.model.activity(torch.from_numpy(obs).to(learner.device),
        torch.from_numpy(signals).to(learner.device), initial, noise).cpu().numpy()
    np.savez_compressed(output/"common_population.npz", obs=obs, signals=signals, activity=activity,
                        initial=initial.cpu().numpy(), noise=noise.cpu().numpy(),
                        context=batch.analyst.context, family=batch.analyst.family, roles=roles)
    return {"standardized_energy": .5,
        "post_cue_context": decode(activity[:, 0], batch.analyst.context, roles),
        "delayed_context": decode(activity[:, -1], batch.analyst.context, roles),
        "context_trajectory": [decode(activity[:, t], batch.analyst.context, roles)["accuracy"]
                               for t in range(activity.shape[1])]}


def validate_config(config, archive_root):
    smoke = config["purpose"] == "series_software_smoke"
    if (config["purpose"] not in {"series_software_smoke", "series_exploratory_GPU_pilot"}
            or config["status"] != "frozen_pilot" or config["device"] != ("cpu" if smoke else "cuda")
            or not 0 < config["approved_gpu_hours"] <= 2
            or not 1 <= config["forced_updates"] <= (2 if smoke else 200)
            or not 1 <= config["active_updates"] <= (2 if smoke else 32)
            or not 1 <= config["batch_families"] <= 8 or not 6 <= config["evaluation_families"] <= 24
            or not 1 <= config["active_episodes"] <= 8 or not 1 <= config["evaluation_episodes"] <= 16
            or not 1 <= config["active_max_steps"] <= 64 or not 2 <= config["hidden_size"] <= 64
            or not 1 <= config["threads"] <= 2 or not 1 <= config["delay"] <= 48
            or config["prediction_horizon"] != 2 or config["delay"] < config["prediction_horizon"]
            or not 1 <= config["max_wall_seconds"] <= (120 if smoke else 4200)
            or not 1 <= config["max_wall_seconds_per_arm"] <= 100
            or not 1 <= config["checkpoint_every"] <= config["forced_updates"]
            or not 0 < config["max_host_mem_gib"] <= 8 or not 0 < config["max_gpu_mem_gib"] <= 4
            or not 0 < config["learning_rate"] <= .1 or not 0 <= config["noise_std"] <= 1
            or not config["seed_order"] or len(config["seed_order"]) > 2
            or len(set(config["seed_order"])) != len(config["seed_order"])
            or len({arm["id"] for arm in config["arms"]}) != len(config["arms"])
            or any(arm["kind"] not in {"forced", "active", "probes"} for arm in config["arms"])
            or (not smoke and (archive_root is None or not archive_root.startswith("gs://")))):
        raise ValueError("Series configuration exceeds an explicit protocol/resource limit")
    seen = set()
    for arm in config["arms"]:
        if arm.get("parent") and arm["parent"] not in seen:
            raise ValueError("Series parent must precede its dependent arm")
        seen.add(arm["id"])
    return smoke


def run(root, config, output, archive_root=None):
    root, output = Path(root), Path(output)
    smoke = validate_config(config, archive_root)
    if output.exists():
        raise FileExistsError(output)
    if not smoke and not torch.cuda.is_available():
        raise RuntimeError("Series pilot requires CUDA; no CPU fallback")
    batch = max(4*config["evaluation_families"], config["active_episodes"])
    width = config["hidden_size"]
    peak = 512*2**20 + 64*batch*65*(width+161)*4 + 32*width*(width+320)
    ceiling = min(2, config["max_host_mem_gib"]) if smoke else config["max_host_mem_gib"]
    if peak > ceiling*2**30:
        raise MemoryError("Series graph bound exceeds host memory limit")
    torch.set_num_threads(config["threads"])
    if not smoke:
        torch.cuda.set_per_process_memory_fraction(config["max_gpu_mem_gib"]*2**30/torch.cuda.get_device_properties(0).total_memory)
    output.mkdir(parents=True)
    legacy_path = Path(config["legacy_root"]).expanduser()
    legacy = LegacyModules(legacy_path if legacy_path.is_absolute() else root/legacy_path)
    world = C2World(legacy)
    transfer = None
    rows = [{"arm_id": f"{arm['id']}_seed{seed}", "seed": seed, "arm": arm,
             "experiment": arm["experiment"], "status": "not_started"}
            for seed in config["seed_order"] for arm in config["arms"]]
    write_json(output/"manifest.json", {"config": config, "estimated_peak_bytes": peak,
        "started_UTC": datetime.now(timezone.utc).isoformat(), "torch": str(torch.__version__),
        "GPU": None if smoke else torch.cuda.get_device_name(0), "lock_sha256": file_hash(root/"uv.lock"),
        "source_hashes": {str(p.relative_to(root)): file_hash(p) for p in sorted((root/"src/map_dynamics").glob("*.py"))},
        "scientific_hypotheses_supported": False})
    archive_log = (output/"archive.log").open("a")

    def archive():
        if archive_root is not None:
            subprocess.run(["gcloud", "storage", "rsync", "--recursive", "--exclude=archive\\.log$", str(output), archive_root],
                           check=True, stdout=archive_log, stderr=subprocess.STDOUT, timeout=120)

    def summary(status):
        report = {"status": status, "runs": rows, "scientific_hypotheses_supported": False}
        write_json(output/"summary.json", report)
        return report

    def deadline(signum, frame):
        raise TimeoutError("Series pilot reached its fixed wall-time limit")

    previous_handler = signal.signal(signal.SIGALRM, deadline)
    started = time.monotonic()
    summary("running")
    archive()
    try:
        for row in rows:
            remaining = config["max_wall_seconds"]-(time.monotonic()-started)
            if remaining <= 0:
                break
            arm, seed = row["arm"], row["seed"]
            destination = output/row["arm_id"]
            destination.mkdir()
            row.update(status="running", output=str(destination), updates=0)
            learner = None
            signal.setitimer(signal.ITIMER_REAL, min(config["max_wall_seconds_per_arm"], remaining))
            try:
                parent = None
                if arm.get("parent"):
                    parent_row = next(r for r in rows if r["arm_id"] == f"{arm['parent']}_seed{seed}")
                    if parent_row["status"] != "complete":
                        row["status"] = "parent_unavailable"
                        continue
                    parent = output/parent_row["arm_id"]/"checkpoint_final.pt"
                    row["parent_checkpoint"] = str(parent)
                    row["parent_sha256"] = file_hash(parent)
                if arm["kind"] == "active":
                    env = ActiveArena(world, max_steps=config["active_max_steps"], **arm.get("environment", {}))
                    learner = ActiveLearner(legacy, env, hidden_size=width, seed=seed, device=config["device"],
                        mode=arm["mode"], learning_rate=config["learning_rate"], noise_std=config["noise_std"])
                    learner.protocol = {"series": config, "arm": arm}
                    initial_dir = destination/"initial"
                    initial_dir.mkdir()
                    row["initial_behavior"] = learner.evaluate(config["evaluation_episodes"], initial_dir)
                    learner.save(destination/"checkpoint_initial.pt")
                    archive()
                    with (destination/"metrics.jsonl").open("x") as stream:
                        for _ in range(config["active_updates"]):
                            metrics = learner.update(config["active_episodes"])
                            stream.write(json.dumps(metrics, allow_nan=False)+"\n")
                            stream.flush()
                            row["updates"] = learner.updates
                            if learner.updates % 8 == 0:
                                learner.save(destination/f"checkpoint_{learner.updates:06d}.pt")
                                summary("running")
                                archive()
                    for policy in ("greedy", "sampled"):
                        directory = destination/policy
                        directory.mkdir()
                        row[f"final_{policy}"] = learner.evaluate(config["evaluation_episodes"], directory, greedy=policy == "greedy")
                    row["common_map_probe"] = active_common_probe(learner, world, config, destination)
                    if arm["experiment"] == "needs":
                        original_env = learner.env
                        row["acute_fixed_weight_energy_probes"] = []
                        for energy in (.25, 1.):
                            directory = destination/f"energy_{energy}"
                            directory.mkdir()
                            learner.env = ActiveArena(world, max_steps=config["active_max_steps"],
                                **{**arm.get("environment", {}), "energy": energy})
                            row["acute_fixed_weight_energy_probes"].append({"energy": energy,
                                "behavior": learner.evaluate(config["evaluation_episodes"], directory)})
                        learner.env = original_env
                else:
                    selected_world = world
                    if arm.get("layout") == "barriers":
                        if transfer is None:
                            barriers = [(8, r) for r in range(3, 9)]+[(11, r) for r in range(11, 17)]
                            transfer = C2World(legacy, barriers=barriers)
                        selected_world = transfer
                    initial_reliability = arm.get("early_reliability")
                    task = make_task(selected_world, arm, reliability=initial_reliability)
                    learner = ForcedRouteLearner(legacy, task, hidden_size=width, seed=seed, mode="task_only",
                        prediction_horizon=config["prediction_horizon"], device=config["device"],
                        noise_std=config["noise_std"], learning_rate=config["learning_rate"])
                    learner.protocol = {"series": config, "arm": arm, "phase_policy": "continue_optimizer_except_transfer"}
                    learner.contract["series_implementation"] = {
                        name: file_hash(Path(__file__).with_name(name))
                        for name in ("series_tasks.py", "diagnostics.py", "series.py")}
                    if parent is not None:
                        checkpoint = torch.load(parent, map_location="cpu", weights_only=True)
                        learner.model.load_state_dict(checkpoint["model"])
                        row["initialization"] = "parent_weights_fresh_optimizer"
                        row["parent_training_updates"] = checkpoint["updates"]
                        if arm["kind"] == "probes":
                            learner.updates = checkpoint["updates"]
                            row["initialization"] = "frozen_parent_weights_no_training"
                        del checkpoint
                    diagnostic_task = make_task(selected_world, arm, reliability=arm.get("common_reliability"))
                    batch_data = diagnostic_task.batch(config["evaluation_families"], config["delay"], 1701)
                    roles = family_split(batch_data.analyst.family, 1701)
                    bank_file(destination/"bank.npz", batch_data, roles)

                    def probe(label):
                        original = learner.task
                        learner.task = diagnostic_task
                        result = forced_probe(learner, batch_data, roles, destination/f"{label}_population.npz", diagnostic_task.cue_step)
                        learner.task = original
                        write_json(destination/f"{label}_diagnostics.json", result)
                        row[f"{label}_diagnostics"] = result

                    probe("initial")
                    learner.save(destination/"checkpoint_initial.pt")
                    archive()
                    if arm["kind"] == "probes":
                        row["memory_probes"] = memory_probes(learner, selected_world, config, destination)
                        row["independent_network"] = False
                    else:
                        with (destination/"metrics.jsonl").open("x") as stream:
                            for update in range(config["forced_updates"]):
                                phase = "common"
                                if "early_reliability" in arm:
                                    early = update < config["forced_updates"]//2
                                    phase = "early" if early else "common"
                                    reliability = arm["early_reliability"] if early else arm["common_reliability"]
                                    if learner.task.cue_reliability != reliability:
                                        learner.task = make_task(selected_world, arm, reliability=reliability)
                                        learner.contract["task"] = learner.task.contract()
                                metrics = learner.update(config["batch_families"], config["delay"])
                                metrics["phase"] = phase
                                stream.write(json.dumps(metrics, allow_nan=False)+"\n")
                                stream.flush()
                                row["updates"] = learner.updates
                                if learner.updates % config["checkpoint_every"] == 0:
                                    probe(f"update_{learner.updates:06d}")
                                    learner.save(destination/f"checkpoint_{learner.updates:06d}.pt")
                                    summary("running")
                                    archive()
                    probe("final")
                learner.save(destination/"checkpoint_final.pt")
                write_json(destination/"contract.json", learner.contract)
                row["status"] = "complete"
            except TimeoutError as error:
                row.update(status="wall_time_limit", error=str(error))
            except Exception as error:
                row.update(status="implementation_failure", error=f"{type(error).__name__}: {error}")
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                write_json(destination/"run.json", row)
                summary("running")
                archive()
                print(json.dumps({key: row[key] for key in ("arm_id", "experiment", "status", "updates")}), flush=True)
                del learner
                gc.collect()
                if not smoke:
                    torch.cuda.empty_cache()
            if row["status"] == "implementation_failure":
                break
        complete = all(row["status"] == "complete" for row in rows)
        status = ("complete_software_smoke" if smoke else "complete_exploratory_pilot") if complete else "incomplete_series"
        report = summary(status)
        archive()
        return report
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        archive_log.close()
