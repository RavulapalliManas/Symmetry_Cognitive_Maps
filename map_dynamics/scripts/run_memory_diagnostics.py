"""Bounded CPU diagnosis of memory learning, with immutable per-arm outputs.

Peak plan: 512 MiB reserve + 64*96*25*(147+10+32)*4 bytes for graphs,
plus six 96*25*32*4-byte recordings, below 2 GiB. One learner at a time.
The process must use MemoryMax=2G, CPUQuota=200%, and RuntimeMaxSec=1200.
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
from torch.nn import functional as F
from torch.distributions import Categorical
import yaml

from map_dynamics.diagnostics import AgentInputs, C2World, family_split
from map_dynamics.learning import ForcedRouteLearner, evaluate
from map_dynamics.legacy import LegacyModules
from map_dynamics.memory_gradients import capture_gradients
from map_dynamics.preparation import file_hash
from map_dynamics.replay import write_json
from map_dynamics.series import bank_file
from map_dynamics.series_tasks import FixedHorizonCueTask
from map_dynamics.transient import TrialBatch, TrialMetadata


class StationaryCueTask(FixedHorizonCueTask):
    """Cue at reset, a stationary view during the wait, and a final query."""
    def batch(self, families, delay, seed):
        if type(delay) is not int or not 0 <= delay <= self.horizon:
            raise ValueError("Invalid stationary delay")
        base = super().batch(families, self.horizon, seed)
        frames = delay+1
        obs = np.repeat(base.agent.obs[:, :1], frames, axis=1)
        obs[:, :, :6] = 0
        symbols = base.analyst.cue_symbol
        obs[:, 0, 0] = self.cue_levels[symbols]
        obs[:, 0, 1] = self.cue_levels[1-symbols]
        obs[:, 0, 2] = 1
        if delay:
            obs[:, -1, :3] = 1
        obs[:, -1, 3:6] = np.stack([base.analyst.query, 1-base.analyst.query,
                                              np.ones(len(symbols))], axis=-1)
        motion = np.repeat(base.agent.motion[:, :1], frames, axis=1)
        motion[:, :, 0] = 0
        motion[:, :, 5:] = 0
        motion[:, 1:, 8] = 1  # Previous action is stay; reset has no previous action.
        a = base.analyst
        metadata = TrialMetadata(np.repeat(a.state_ids[:, :1], frames, axis=1),
                                a.family, a.context, a.query, a.target, a.cue_symbol)
        self.cue_step = 0
        return TrialBatch(AgentInputs(obs, motion), metadata)

    def contract(self):
        return {**super().contract(), "input_version": "stationary_cue_first_v1",
                "cue_timing": "reset", "delay_unit": "stationary_transitions_since_cue"}


def training_ages(schedule, ages, updates_per_age):
    if schedule == "direct":
        return [max(ages)]*(len(ages)*updates_per_age)
    result = np.repeat(ages, updates_per_age)
    if schedule == "mixed":
        np.random.default_rng(901).shuffle(result)
    elif schedule != "sequential":
        raise ValueError("Unknown schedule")
    return result.tolist()


@torch.no_grad()
def probe(learner, config, output, label, predictions, interventions=False):
    rows = []
    for age in config["cue_ages"]:
        batch = learner.task.batch(config["evaluation_families"], age, config["evaluation_seed"])
        roles = family_split(batch.analyst.family, config["evaluation_seed"])
        bank = output/f"bank_age_{age}.npz"
        if not bank.exists():
            bank_file(bank, batch, roles)
        row = evaluate(learner, batch, roles, output/f"{label}_age_{age}_population.npz")
        row.update(cue_age=age, checkpoint=label)
        rows.append(row)
        with np.load(output/f"{label}_age_{age}_population.npz") as data:
            state, noise = torch.from_numpy(data["initial"]), torch.from_numpy(data["noise"])
            activity = torch.from_numpy(data["activity"])
        obs, motion = torch.from_numpy(batch.agent.obs), torch.from_numpy(batch.agent.motion)
        variants = {"original": learner.model.actor(activity[:, -1]).argmax(-1)}
        if interventions:
            cue = learner.task.cue_step
            for name in ("reversed_cue", "null_cue", "no_noise", "no_query"):
                changed = obs.clone()
                if name == "reversed_cue":
                    changed[:, cue, :2] = changed[:, cue, [1, 0]]
                if name == "null_cue":
                    changed[:, cue, :2] = .5
                if name == "no_query":
                    changed[:, -1, 3:5] = .5
                used_noise = torch.zeros_like(noise) if name == "no_noise" else noise
                variants[name] = learner.model.actor(
                    learner.model.activity(changed, motion, state, used_noise)[:, -1]).argmax(-1)
        for name, choices in variants.items():
            for index in np.flatnonzero(roles == "testing"):
                predictions.write(json.dumps({"endpoint": label, "age": age, "intervention": name,
                    "family": int(batch.analyst.family[index]), "trial": int(index),
                    "target": int(batch.analyst.target[index]), "prediction": int(choices[index])})+"\n")
        predictions.flush()
    return rows


def arm(legacy, world, config, condition, objective, schedule, seed, output):
    task_type = FixedHorizonCueTask if condition == "moving_fixed_horizon" else StationaryCueTask
    task = task_type(world, horizon=config["horizon"], cue_reliability=1.)
    learner = ForcedRouteLearner(legacy, task, mode="task_only", hidden_size=config["hidden_size"],
        seed=seed, prediction_horizon=2, noise_std=config["noise_std"], learning_rate=config["learning_rate"])
    learner.protocol = {"config": config, "condition": condition, "objective": objective,
                        "schedule": schedule, "seed": seed}
    learner.contract["diagnostic_runner"] = file_hash(Path(__file__))
    learner.contract["gradient_recipe"] = file_hash(Path(__file__).parents[1]/"src/map_dynamics/memory_gradients.py")
    ages = training_ages(schedule, config["cue_ages"], config["updates_per_age"])
    history = []
    started = time.monotonic()
    learner.save(output/"checkpoint_initial.pt")
    with (output/"predictions.jsonl").open("x") as predictions, (output/"metrics.jsonl").open("x") as metrics, \
            (output/"gradients.jsonl").open("x") as gradients:
        initial = probe(learner, config, output, "initial", predictions)
        for update, age in enumerate(ages):
            rollout = learner.collect(config["batch_families"], age)
            if objective == "ppo" and update % config["updates_per_age"] == 0:
                profile = capture_gradients(learner, rollout)
                profile.update(update=update, cue_age=age, cue_frame=task.cue_step)
                gradients.write(json.dumps(profile, allow_nan=False)+"\n")
                gradients.flush()
                # Record the exact rollout and pre-update optimizer/RNG state.
                torch.save(rollout, output/f"gradient_rollout_{update:06d}.pt")
                learner.save(output/f"checkpoint_before_{update:06d}.pt")
            targets = torch.from_numpy(task.batch(config["batch_families"], age, rollout["data_seed"]).analyst.target)
            for _ in range(learner.contract["ppo_epochs"]):
                learner.optimizer.zero_grad(set_to_none=True)
                if objective == "ppo":
                    total = learner.losses(rollout)["total"]
                else:
                    activity = learner.model.activity(rollout["obs"], rollout["signals"], rollout["initial"], rollout["noise"])
                    population = activity[:, -1]
                    logits = learner.model.actor(population)
                    supervised = F.cross_entropy(logits, targets)
                    critic = F.mse_loss(learner.model.critic(population).squeeze(-1), rollout["rewards"])
                    total = (supervised+learner.contract["value_weight"]*critic
                             -learner.contract["entropy_weight"]*Categorical(logits=logits).entropy().mean())
                if not torch.isfinite(total):
                    raise FloatingPointError("Nonfinite diagnostic training loss")
                total.backward()
                norm = torch.nn.utils.clip_grad_norm_(learner.model.parameters(),
                    learner.contract["gradient_clip"], error_if_nonfinite=True)
                learner.optimizer.step()
                learner.optimizer_steps += 1
            learner.updates += 1
            learner.environment_transitions += len(targets)*rollout["obs"].shape[1]
            metrics.write(json.dumps({"update": learner.updates, "age": age, "data_seed": rollout["data_seed"],
                "objective": objective, "loss": float(total.detach()), "gradient_norm": float(norm),
                "sampled_response_accuracy": float(rollout["rewards"].mean())})+"\n")
            metrics.flush()
            if learner.updates % config["updates_per_age"] == 0:
                # Save the full diagnostic trajectory, including failed earlier ages.
                label = f"update_{learner.updates:06d}"
                history.append({"update": learner.updates,
                    "ages": probe(learner, config, output, label, predictions)})
                write_json(output/"trajectory.json", history)
        learner.save(output/"checkpoint_final.pt")
        final = probe(learner, config, output, "final", predictions, interventions=True)
    return {"status": "complete", "initial": initial, "final": final,
            "history": history, "updates": learner.updates, "optimizer_steps": learner.optimizer_steps,
            "environment_transitions": learner.environment_transitions,
            "parameter_count": sum(p.numel() for p in learner.model.parameters()),
            "criterion_met": all(row["policy_accuracy"] >= config["criterion"] for row in final),
            "wall_seconds": time.monotonic()-started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.root = args.root.resolve()
    args.config = args.config.resolve()
    config = yaml.safe_load(args.config.read_text())
    if (config["purpose"] != "bounded_exploratory_memory_diagnosis" or config["device"] != "cpu"
            or config["threads"] != 1 or config["max_mem_gib"] > 2
            or not 0 < config["max_wall_seconds"] <= 1200 or not 0 < config["per_arm_seconds"] <= 60
            or config["initialization_seeds"] != [11, 12, 13] or config["updates_per_age"] != 200
            or config["cue_ages"] != [0, 2, 4, 8, 16, 24] or config["horizon"] != 24
            or config["batch_families"] != 8 or config["evaluation_families"] != 24):
        raise ValueError("Frozen diagnostic bounds changed")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    legacy = LegacyModules(args.root/"legacy_reference")
    world = C2World(legacy)
    report = {"status": "running", "config": config, "rows": []}
    for condition in config["sensory_conditions"]:
        for objective in config["objectives"]:
            for schedule in config["schedules"]:
                for seed in config["initialization_seeds"]:
                    report["rows"].append({"condition": condition, "objective": objective,
                        "schedule": schedule, "seed": seed, "status": "not_started"})
    write_json(args.output/"manifest.json", {"config": config, "legacy": legacy.fingerprint(),
        "source_hashes": {str(p.relative_to(args.root)): file_hash(p) for p in
            [*sorted((args.root/"src/map_dynamics").glob("*.py")), Path(__file__), args.config]},
        "torch": str(torch.__version__)})
    started = time.monotonic()

    def deadline(signum, frame):
        raise TimeoutError("Frozen diagnostic time limit reached")

    previous = signal.signal(signal.SIGALRM, deadline)
    try:
        for row in report["rows"]:
            remaining = config["max_wall_seconds"]-(time.monotonic()-started)
            if remaining <= 0:
                row["status"] = "global_time_limit"
                continue
            name = f"{row['condition']}__{row['objective']}__{row['schedule']}__seed{row['seed']}"
            destination = args.output/name
            destination.mkdir()
            row.update(status="running", output=name)
            write_json(args.output/"summary.json", report)
            signal.setitimer(signal.ITIMER_REAL, min(remaining, config["per_arm_seconds"]))
            try:
                row.update(arm(legacy, world, config, row["condition"], row["objective"],
                               row["schedule"], row["seed"], destination))
            except TimeoutError as error:
                row.update(status="wall_time_limit", error=str(error))
            except Exception as error:
                row.update(status="implementation_failure", error=f"{type(error).__name__}: {error}")
                raise
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                write_json(destination/"run.json", row)
                write_json(args.output/"summary.json", report)
                print(json.dumps({k: row.get(k) for k in ("output", "status", "criterion_met", "wall_seconds")}), flush=True)
                gc.collect()
        report.update(status="complete_bounded_diagnosis", wall_seconds=time.monotonic()-started)
        write_json(args.output/"summary.json", report)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


if __name__ == "__main__":
    main()
