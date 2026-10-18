"""Frozen, sequential CUDA learning pilot with incremental cloud archives.

Peak plan: 2 GiB runtime reserve + 64*B*T*(H+157)*4 + 32*P bytes.
B=4*max(training,evaluation families), T=1+maximum delay; P is counted.
Host memory is externally capped at 8 GiB; the CUDA allocator is capped at 4 GiB.
One learner and one arm output are active at a time. Arrays never span networks.
"""
from __future__ import annotations

import gc
import json
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from map_dynamics.diagnostics import C2World, family_split
from map_dynamics.learning import ForcedRouteLearner, evaluate
from map_dynamics.legacy import LegacyModules
from map_dynamics.preparation import file_hash
from map_dynamics.replay import write_json
from map_dynamics.transient import TransientTask


def run(root, config, output, archive_root):
    """Run all declared arms without performance-based selection or retries."""
    root, output = Path(root), Path(output)
    if (config["purpose"] != "exploratory_GPU_learning_pilot" or config["status"] != "frozen_pilot"
            or config["device"] != "cuda" or not 0 < config["approved_gpu_hours"] <= 2
            or not 0 < config["max_wall_seconds"] <= 4200
            or not 0 < config["max_wall_seconds_per_arm"] <= 180
            or not 0 < config["max_gpu_mem_gib"] <= 4 or not 0 < config["max_host_mem_gib"] <= 8
            or not 0 < config["updates"] <= 1000 or not 0 < config["batch_families"] <= 32
            or not 6 <= config["evaluation_families"] <= 96 or not 2 <= config["hidden_size"] <= 128
            or not 1 <= config["threads"] <= 2 or not 1 <= config["checkpoint_every"] <= config["updates"]
            or not config["seed_order"] or not config["arms"]
            or len(config["seed_order"]) != len(set(config["seed_order"]))
            or len({arm["id"] for arm in config["arms"]}) != len(config["arms"])
            or any(type(arm["delay"]) is not int or not 0 <= arm["delay"] <= 64 for arm in config["arms"])
            or not archive_root.startswith("gs://")):
        raise ValueError("Invalid frozen L4 pilot or hard resource limit")
    if not torch.cuda.is_available():
        raise RuntimeError("The pilot requires a CUDA GPU; CPU fallback is prohibited")
    torch.set_num_threads(config["threads"])
    torch.cuda.set_per_process_memory_fraction(config["max_gpu_mem_gib"]*2**30 / torch.cuda.get_device_properties(0).total_memory)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    legacy = LegacyModules(root / config["legacy_root"])
    world = C2World(legacy)
    batch = 4*max(config["batch_families"], config["evaluation_families"])
    frames = max(arm["delay"] for arm in config["arms"]) + max(1, config["cue_duration"])
    width = config["hidden_size"]
    parameters_bound = width*(157+width+152)+150
    peak = 2*2**30 + 64*batch*frames*(width+157)*4 + 32*parameters_bound
    if peak > config["max_host_mem_gib"]*2**30:
        raise MemoryError("Pilot arrays exceed the declared host memory bound")
    write_json(output / "manifest.json", {
        "config": config, "source_hashes": {str(p.relative_to(root)): file_hash(p)
            for p in sorted((root / "src/map_dynamics").glob("*.py"))},
        "lock_sha256": file_hash(root / "uv.lock"), "GPU": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "estimated_peak_bytes": peak,
        "started_UTC": datetime.now(timezone.utc).isoformat(), "scientific_hypotheses_supported": False})
    archive_log = (output / "archive.log").open("a")

    def archive(path):
        destination = archive_root.rstrip("/")
        if path != output:
            destination += "/" + path.name
        subprocess.run(["gcloud", "storage", "rsync", "--recursive", "--exclude=archive\\.log$", str(path), destination],
                       stdout=archive_log, stderr=subprocess.STDOUT, check=True, timeout=120)

    rows = []
    for seed in config["seed_order"]:
        for arm in config["arms"]:
            rows.append({"arm_id": f"{arm['id']}_seed{seed}", "seed": seed,
                         "arm": arm, "status": "not_started"})
    write_json(output / "summary.json", {"status": "running", "runs": rows})
    archive(output)
    learner_keys = ("hidden_size", "prediction_horizon", "visual_encoder", "noise_std", "hidden_init_sigma",
                    "learning_rate", "prediction_weight", "value_weight", "entropy_weight", "ppo_clip", "ppo_epochs", "gradient_clip")

    def deadline(signum, frame):
        raise TimeoutError("Frozen pilot wall-time limit reached")

    previous_handler = signal.signal(signal.SIGALRM, deadline)
    try:
        for row in rows:
            remaining = config["max_wall_seconds"] - (time.monotonic()-started)
            if remaining <= 0:
                break
            arm, seed = row["arm"], row["seed"]
            destination = output / row["arm_id"]
            destination.mkdir()
            (destination / "population").mkdir()
            task_config = {key: arm.get(key, config.get(key)) for key in (
                "cue_duration", "cue_reliability", "cue_contrast", "cue_field", "start_state", "heading", "rule")}
            task = TransientTask(world, **task_config)
            learner = ForcedRouteLearner(legacy, task, mode=arm["mode"], seed=seed, device="cuda",
                                        **{key: config[key] for key in learner_keys})
            learner.protocol = {"pilot": config, "arm": arm, "seed": seed}
            row.update(status="running", started_UTC=datetime.now(timezone.utc).isoformat(),
                       effective_cue_reliability=task.effective_cue_reliability,
                       output=str(destination), updates=0)
            write_json(destination / "contract.json", learner.contract)
            np.savez_compressed(destination / "cue_field.npz", states=world.states,
                                reliability=task.cue_reliability_by_state)
            diagnostic_batch = task.batch(config["evaluation_families"], arm["delay"],
                                         np.random.SeedSequence([seed, arm["delay"], 20261017]))
            roles = family_split(diagnostic_batch.analyst.family, 1701)
            np.savez_compressed(destination / "bank.npz", obs=diagnostic_batch.agent.obs,
                signals=diagnostic_batch.agent.motion, context=diagnostic_batch.analyst.context,
                target=diagnostic_batch.analyst.target, family=diagnostic_batch.analyst.family, roles=roles)

            def checkpoint():
                learner.save(destination / f"checkpoint_{learner.updates:06d}.pt")
                result = evaluate(learner, diagnostic_batch, roles,
                                  destination / "population" / f"update_{learner.updates:06d}.npz")
                result["delay"] = arm["delay"]
                with (destination / "diagnostics.jsonl").open("a") as stream:
                    stream.write(json.dumps(result, allow_nan=False) + "\n")
                row["final_diagnostics"] = result
                row["updates"] = learner.updates
                write_json(destination / "run.json", row)
                archive(destination)

            arm_started = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            try:
                signal.setitimer(signal.ITIMER_REAL, min(config["max_wall_seconds_per_arm"], remaining))
                checkpoint()
                with (destination / "metrics.jsonl").open("x") as stream:
                    for _ in range(config["updates"]):
                        metrics = learner.update(config["batch_families"], arm["delay"])
                        stream.write(json.dumps(metrics, allow_nan=False) + "\n")
                        stream.flush()
                        row["updates"] = learner.updates
                        if learner.updates % config["checkpoint_every"] == 0:
                            checkpoint()
                row["status"] = "complete_pilot_arm"
            except TimeoutError as error:
                row.update(status="wall_time_limit", error=str(error))
            except Exception as error:
                row.update(status="failed_pilot_arm", error=f"{type(error).__name__}: {error}")
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                torch.cuda.synchronize()
                row.update(wall_seconds=time.monotonic()-arm_started,
                           GPU_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                           finished_UTC=datetime.now(timezone.utc).isoformat())
                write_json(destination / "run.json", row)
                write_json(output / "summary.json", {"status": "running", "runs": rows})
                archive(destination)
                print(json.dumps({key: row[key] for key in ("arm_id", "status", "updates", "wall_seconds")}), flush=True)
                del learner, diagnostic_batch
                gc.collect()
                torch.cuda.empty_cache()
            if row["status"] == "failed_pilot_arm":
                break
        status = "complete_pilot" if all(row["status"] == "complete_pilot_arm" for row in rows) else "incomplete_pilot"
        report = {"status": status, "runs": rows, "wall_seconds": time.monotonic()-started,
                  "scientific_hypotheses_supported": False}
        write_json(output / "summary.json", report)
        archive(output)
        return report
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        archive_log.close()
