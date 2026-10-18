"""Small CPU learning controls using the existing on-policy learners.

Peak plan: 512 MiB reserve + 64*96*65*(147+14+32)*4 bytes < 2 GiB.
One learner and output writer at a time. Fixed budgets, no tuning or retries.
Historical pilots and their source snapshots remain immutable.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import signal
import time

import numpy as np
import torch
import yaml

import map_dynamics.series_tasks as series_tasks
from map_dynamics.active_learning import ActiveLearner
from map_dynamics.diagnostics import C2World, family_split
from map_dynamics.learning import ForcedRouteLearner, evaluate
from map_dynamics.legacy import LegacyModules
from map_dynamics.preparation import file_hash
from map_dynamics.replay import write_json
from map_dynamics.series import bank_file
from map_dynamics.series_tasks import ActiveArena, FixedHorizonCueTask


def forced_control(legacy, world, config, name, output):
    continuous = name == "visible"
    task = FixedHorizonCueTask(world, horizon=config["horizon"],
        visibility="continuous" if continuous else "brief", cue_reliability=1.)
    learner = ForcedRouteLearner(legacy, task, mode=config["forced_mode"],
        hidden_size=config["hidden_size"], seed=config["seed"], prediction_horizon=2,
        learning_rate=config["learning_rate"], noise_std=config["noise_std"])
    learner.protocol = {"config": config, "arm": name}
    learner.contract["control_sources"] = {"series_tasks.py": file_hash(Path(series_tasks.__file__)),
                                          "runner": file_hash(Path(__file__))}
    results = []

    def probe(label):
        for age in ([0] if continuous else config["cue_ages"]):
            # One route seed across ages and arms: cue age never changes the route.
            batch = task.batch(config["evaluation_families"], age, config["evaluation_seed"])
            roles = family_split(batch.analyst.family, config["evaluation_seed"])
            bank = output/f"bank_age_{age}.npz"
            if not bank.exists():
                bank_file(bank, batch, roles)
            row = evaluate(learner, batch, roles, output/f"{label}_age_{age}_population.npz")
            row.update(cue_age=age, checkpoint=label, arm=name)
            results.append(row)
        write_json(output/"diagnostics.json", results)

    learner.save(output/"checkpoint_initial.pt")
    probe("initial")
    stages = config["cue_ages"] if name == "curriculum" else [config["horizon"]]*len(config["cue_ages"])
    with (output/"metrics.jsonl").open("x") as stream:
        for stage, age in enumerate(stages):
            for _ in range(config["updates_per_stage"]):
                row = learner.update(config["batch_families"], age)
                row.update(stage=stage, cue_age=0 if continuous else age)
                stream.write(json.dumps(row, allow_nan=False)+"\n")
                stream.flush()
            label = f"update_{learner.updates:06d}"
            learner.save(output/f"checkpoint_{label}.pt")
            probe(label)
            print(json.dumps({"arm": name, "stage": stage, "updates": learner.updates}), flush=True)
    learner.save(output/"checkpoint_final.pt")
    final = [r for r in results if r["checkpoint"] == label]
    return {"status": "complete", "updates": learner.updates,
            "optimizer_steps": learner.optimizer_steps, "environment_transitions": learner.environment_transitions,
            "initial": [r for r in results if r["checkpoint"] == "initial"], "final": final,
            "criterion_met": all(r["policy_accuracy"] >= config["success_criterion"] for r in final)}


def navigation_control(legacy, world, config, output):
    env = ActiveArena(world, **config["navigation_environment"])
    learner = ActiveLearner(legacy, env, mode="task_only", hidden_size=config["hidden_size"],
        seed=config["seed"], learning_rate=config["learning_rate"], noise_std=config["noise_std"])
    learner.protocol = {"config": config, "arm": "navigation"}
    learner.contract["control_runner"] = file_hash(Path(__file__))
    (output/"initial").mkdir()
    initial = learner.evaluate(config["evaluation_episodes"], output/"initial", seed=config["evaluation_seed"])
    learner.save(output/"checkpoint_initial.pt")
    with (output/"metrics.jsonl").open("x") as stream:
        for _ in range(config["active_updates"]):
            row = learner.update(config["active_episodes"])
            stream.write(json.dumps(row, allow_nan=False)+"\n")
            stream.flush()
            if learner.updates % 64 == 0:
                learner.save(output/f"checkpoint_{learner.updates:06d}.pt")
                print(json.dumps({"arm": "navigation", "updates": learner.updates}), flush=True)
    final = {}
    for policy in ("greedy", "sampled"):
        (output/policy).mkdir()
        final[policy] = learner.evaluate(config["evaluation_episodes"], output/policy,
            seed=config["evaluation_seed"], greedy=policy == "greedy")
        final[policy]["positive_return_episodes"] = sum(r["return"] > 0 for r in final[policy]["episodes"])
    learner.save(output/"checkpoint_final.pt")
    return {"status": "complete", "updates": learner.updates, "environment_transitions": learner.environment_transitions,
        "initial": initial, "final": final,
        "criterion_met": final["greedy"]["positive_return_episodes"]/len(final["greedy"]["episodes"]) >= config["success_criterion"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if (config["purpose"] != "bounded_CPU_learning_calibration" or config["device"] != "cpu"
            or not 0 < config["max_wall_seconds"] <= 600 or not 0 < config["max_wall_seconds_per_arm"] <= 180
            or not 0 < config["max_mem_gib"] <= 2 or config["threads"] != 1
            or config["cue_ages"] != [0, 2, 4, 8, 16, 24] or config["horizon"] != 24
            or not 1 <= config["updates_per_stage"] <= 200 or not 1 <= config["active_updates"] <= 256
            or config["batch_families"] > 8 or config["evaluation_families"] > 24
            or config["active_episodes"] > 4 or config["evaluation_episodes"] > 16
            or config["hidden_size"] != 32 or config["forced_mode"] != "task_only"):
        raise ValueError("Control config exceeds the declared calibration bounds")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(config["threads"])
    started = time.monotonic()
    legacy = LegacyModules(args.root/config["legacy_root"])
    world = C2World(legacy)
    report = {"status": "running", "config": config, "rows": [{"arm": name, "status": "not_started"}
        for name in ("visible", "navigation", "direct_delay", "curriculum")],
        "scientific_hypotheses_supported": False}
    write_json(args.output/"manifest.json", {"config": config, "runner_sha256": file_hash(Path(__file__)),
        "config_sha256": file_hash(args.config), "source_hashes": {str(p.relative_to(args.root)): file_hash(p)
        for p in sorted((args.root/"src/map_dynamics").glob("*.py"))}, "legacy": legacy.fingerprint(),
        "lock_sha256": file_hash(args.root/"uv.lock"), "torch": str(torch.__version__)})

    def deadline(signum, frame):
        raise TimeoutError("Fixed CPU calibration limit reached")

    previous = signal.signal(signal.SIGALRM, deadline)
    try:
        for row in report["rows"]:
            if row["arm"] in {"direct_delay", "curriculum"} and not report["rows"][0].get("criterion_met", False):
                row["status"] = "blocked_visible_control"
                write_json(args.output/"summary.json", report)
                continue
            remaining = config["max_wall_seconds"]-(time.monotonic()-started)
            if remaining <= 0:
                row["status"] = "global_time_limit"
                continue
            destination = args.output/row["arm"]
            destination.mkdir()
            row["status"] = "running"
            write_json(args.output/"summary.json", report)
            signal.setitimer(signal.ITIMER_REAL, min(remaining, config["max_wall_seconds_per_arm"]))
            try:
                result = (navigation_control(legacy, world, config, destination) if row["arm"] == "navigation"
                          else forced_control(legacy, world, config, row["arm"], destination))
                row.update(result)
            except TimeoutError as error:
                row.update(status="wall_time_limit", error=str(error))
            except Exception as error:
                row.update(status="implementation_failure", error=f"{type(error).__name__}: {error}")
                raise
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                write_json(destination/"run.json", row)
                write_json(args.output/"summary.json", report)
                print(json.dumps({key: row[key] for key in ("arm", "status")}), flush=True)
                gc.collect()
        report["status"] = "complete_bounded_calibration"
        report["wall_seconds"] = time.monotonic()-started
        write_json(args.output/"summary.json", report)
        print(json.dumps({"status": report["status"], "rows": [{key: row.get(key) for key in
            ("arm", "status", "criterion_met")} for row in report["rows"]]}), flush=True)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


if __name__ == "__main__":
    main()
