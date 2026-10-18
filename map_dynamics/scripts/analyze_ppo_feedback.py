"""Posthoc binary feedback and actor-logit gradients from saved PPO rollouts.

Peak plan: 512 MiB reserve + one checkpoint (at most 32*P bytes) +
32*25*(147+10+32)*4-byte rollout/activity arrays + 32*2*2*8-byte
gradient vectors, below 2 GiB. One checkpoint at a time, CPU threads=1.
The fleet caller must enforce MemoryMax=2G. No optimizer or sampling runs.

Derivatives are per trial, before batch averaging, at PPO epoch zero.
They exclude entropy, critic loss, gradient clipping, and later PPO epochs.
Conditional sampling variance is not a causal explanation of failed learning.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import signal
import sys
import time

import torch
from torch.distributions import Categorical
from torch.nn import functional as F


def components(probabilities, labels, baselines, actions):
    """Enumerate both actions rather than estimate variance from samples."""
    p = probabilities.double()
    p = p / p.sum(-1, keepdim=True)
    y = F.one_hot(labels, 2).double()
    possible = torch.eye(2, dtype=torch.float64)[None] - p[:, None]
    gradients = -(y - baselines.double()[:, None])[:, :, None] * possible
    expected = (p[:, :, None] * gradients).sum(1)
    expected_reward = -(y-p) * p.gather(1, labels[:, None])
    torch.testing.assert_close(expected, expected_reward, rtol=1e-12, atol=1e-12)
    variance = (p * (gradients-expected[:, None]).square().sum(-1)).sum(-1)
    sampled = gradients[torch.arange(len(p)), actions]
    return {"expected": expected, "variance": variance, "sampled": sampled,
            "ce": p-y, "probabilities": p}


def controls():
    """Finite differences validate both objectives, including a variance null."""
    rows = []
    for probabilities in ([.2, .8], [.5, .5]):
        for label in (0, 1):
            logits = torch.tensor(probabilities, dtype=torch.float64).log()
            y = torch.tensor([label])
            epsilon = 1e-5
            expected_fd, ce_fd = [], []
            for coordinate in range(2):
                offset = torch.zeros(2, dtype=torch.float64)
                offset[coordinate] = epsilon
                plus, minus = (logits+offset).softmax(-1), (logits-offset).softmax(-1)
                expected_fd.append(float((-plus[label]+minus[label])/(2*epsilon)))
                ce_fd.append(float((-plus[label].log()+minus[label].log())/(2*epsilon)))
            for baseline in (-1., .5, 2.):
                result = components(torch.tensor([probabilities], dtype=torch.float64), y,
                                    torch.tensor([baseline]), torch.tensor([0]))
                torch.testing.assert_close(result["expected"][0], torch.tensor(expected_fd,
                    dtype=torch.float64), rtol=1e-8, atol=1e-10)
                torch.testing.assert_close(result["ce"][0], torch.tensor(ce_fd,
                    dtype=torch.float64), rtol=1e-8, atol=1e-10)
                if probabilities == [.5, .5] and baseline == .5:
                    assert float(result["variance"][0]) == 0.
                rows.append({"probabilities": probabilities, "label": label,
                    "baseline": baseline, "sampling_variance": float(result["variance"][0]),
                    "expected_gradient": result["expected"][0].tolist(),
                    "ce_gradient": result["ce"][0].tolist()})
    return {"status": "passed", "cases": rows,
            "checks": ["expected_gradient_baseline_cancels", "expected_reward_finite_difference",
                       "cross_entropy_finite_difference", "balanced_policy_variance_null"]}


@torch.no_grad()
def analyze_checkpoint(path, profile, arm, root, runner, legacy, world):
    from map_dynamics.learning import ActiveModel

    update = int(profile["update"])
    checkpoint_path = path.with_name(f"checkpoint_before_{update:06d}.pt")
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    rollout = torch.load(path, map_location="cpu", weights_only=True)
    protocol, contract = saved["protocol"], saved["contract"]
    for name in ("condition", "objective", "schedule", "seed"):
        assert protocol[name] == arm[name], f"Arm identity mismatch: {name}"
    assert saved["updates"] == rollout["policy_version"] == update
    assert contract["mode"] == "task_only" and protocol["objective"] == "ppo"
    assert contract["task"]["correct_reward"] == 1. and contract["task"]["incorrect_reward"] == 0.
    assert rollout["terminated"].all() and rollout["decision_mask"][:, -1].all()
    batch, frames = rollout["obs"].shape[:2]
    assert 0 < batch <= 32 and 0 < frames <= 25 and contract["hidden_size"] <= 32
    task_type = runner.FixedHorizonCueTask if arm["condition"] == "moving_fixed_horizon" else runner.StationaryCueTask
    task = task_type(world, horizon=protocol["config"]["horizon"], cue_reliability=1.)
    bank = task.batch(protocol["config"]["batch_families"], profile["cue_age"], rollout["data_seed"])
    labels = torch.from_numpy(bank.analyst.target)
    actions, rewards = rollout["actions"], rollout["rewards"]
    assert torch.all((actions == 0) | (actions == 1))
    assert torch.all((rewards == 0) | (rewards == 1))
    reconstructed = torch.where(rewards == 1, actions, 1-actions)
    assert torch.equal(labels, reconstructed), "Feedback does not reconstruct the true binary label"
    assert torch.equal(torch.from_numpy(bank.agent.obs), rollout["obs"])
    assert torch.equal(torch.from_numpy(bank.agent.motion), rollout["signals"])
    model = ActiveModel(legacy, contract["hidden_size"], contract["prediction_horizon"],
                        contract["visual_encoder"])
    model.load_state_dict(saved["model"])
    model.eval()
    activity = model.activity(rollout["obs"], rollout["signals"], rollout["initial"], rollout["noise"])
    logits = model.actor(activity[:, -1])
    distribution = Categorical(logits=logits)
    values = model.critic(activity[:, -1]).squeeze(-1)
    log_probs = distribution.log_prob(actions)
    # Same CPU float32 implementation; tolerate its last-bit arithmetic only.
    torch.testing.assert_close(log_probs, rollout["old_log_probs"], rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(values, rollout["old_values"], rtol=1e-6, atol=1e-7)
    ratio = (log_probs-rollout["old_log_probs"]).exp()
    assert torch.all((ratio > 1-contract["ppo_clip"]) & (ratio < 1+contract["ppo_clip"]))
    result = components(distribution.probs, labels, rollout["old_values"], actions)
    rows = []
    for trial in range(batch):
        rows.append({"arm": path.parent.name, **{key: arm[key] for key in
            ("condition", "objective", "schedule", "seed")}, "update": update,
            "cue_age": int(profile["cue_age"]), "trial": trial, "label": int(labels[trial]),
            "action": int(actions[trial]), "reward": float(rewards[trial]),
            "p_correct": float(result["probabilities"][trial, labels[trial]]),
            "baseline": float(rollout["old_values"][trial]),
            "expected_grad_norm": float(result["expected"][trial].norm()),
            "sampling_variance": float(result["variance"][trial]),
            "sampled_grad_norm": float(result["sampled"][trial].norm()),
            "CE_grad_norm": float(result["ce"][trial].norm())})
    summary = {"arm": path.parent.name, "update": update, "cue_age": int(profile["cue_age"]),
        "n_trials": batch, "n_label_reconstructions_correct": int((labels == reconstructed).sum()),
        "max_log_prob_replay_error": float((log_probs-rollout["old_log_probs"]).abs().max()),
        "max_value_replay_error": float((values-rollout["old_values"]).abs().max()),
        "max_ratio_deviation": float((ratio-1).abs().max()),
        "rollout": str(path), "checkpoint": str(checkpoint_path),
        "means": {key: sum(row[key] for row in rows)/len(rows) for key in
            ("p_correct", "baseline", "expected_grad_norm", "sampling_variance", "sampled_grad_norm", "CE_grad_norm")}}
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-wall-seconds", type=int, default=60)
    args = parser.parse_args()
    if not 0 < args.max_wall_seconds <= 60:
        parser.error("Wall limit must be in (0, 60] seconds")
    root, training = args.root.resolve(), args.training.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    started = time.monotonic()
    report = {"status": "running", "root": str(root), "training": str(training),
              "checkpoints": [], "arms": [], "unavailable_rollouts": [], "n_trial_rows": 0,
              "boundary": "Epoch-zero actor-logit derivatives, unaveraged; no causal memory or optimizer claim."}

    def stop(signum, frame):
        raise TimeoutError("Feedback analysis reached its frozen wall limit")

    previous = signal.signal(signal.SIGALRM, stop)
    signal.alarm(args.max_wall_seconds)
    exit_code = 0
    try:
        (args.output/"controls.json").write_text(json.dumps(controls(), indent=2, allow_nan=False)+"\n")
        sys.path.insert(0, str(root/"src"))
        from map_dynamics.diagnostics import C2World
        from map_dynamics.legacy import LegacyModules
        import map_dynamics.learning as learning
        assert Path(learning.__file__).resolve().is_relative_to(root), "Wrong package source imported"
        spec = importlib.util.spec_from_file_location("feedback_source_runner", root/"scripts/run_memory_diagnostics.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        legacy = LegacyModules(root/"legacy_reference")
        world = C2World(legacy)
        source = json.loads((training/"summary.json").read_text())
        for arm in source["rows"]:
            report["arms"].append({key: arm.get(key) for key in
                ("condition", "objective", "schedule", "seed", "status", "output", "error")})
        with (args.output/"trials.jsonl").open("x") as stream:
            for arm, status in zip(source["rows"], report["arms"]):
                if arm["objective"] != "ppo":
                    status["analysis_status"] = "not_applicable_supervised_arm"
                    continue
                directory = training/arm.get("output", "missing")
                profiles = {int(row["update"]): row for row in
                    (json.loads(line) for line in (directory/"gradients.jsonl").read_text().splitlines())} if (directory/"gradients.jsonl").exists() else {}
                rollouts = sorted(directory.glob("gradient_rollout_*.pt"))
                status.update(analysis_status="running", n_saved_rollouts=len(rollouts), n_analyzed=0)
                for path in rollouts:
                    update = int(path.stem.rsplit("_", 1)[1])
                    paired = path.with_name(f"checkpoint_before_{update:06d}.pt")
                    if update not in profiles or not paired.exists():
                        report["unavailable_rollouts"].append({"arm": path.parent.name,
                            "update": update, "rollout": str(path),
                            "reason": "missing_gradient_profile_or_preupdate_checkpoint"})
                        continue
                    rows, summary = analyze_checkpoint(path, profiles[update], arm, root, runner, legacy, world)
                    for row in rows:
                        stream.write(json.dumps(row, allow_nan=False)+"\n")
                    stream.flush()
                    report["n_trial_rows"] += len(rows)
                    report["checkpoints"].append(summary)
                    status["n_analyzed"] += 1
                    (args.output/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
                status["analysis_status"] = ("unavailable_pairs" if status["n_analyzed"] < len(rollouts)
                    else "complete_saved_rollouts" if rollouts else "no_saved_rollouts")
        report["status"] = "complete"
    except TimeoutError as error:
        report.update(status="wall_time_limit", error=str(error))
        exit_code = 124
    except Exception as error:
        report.update(status="analysis_failure", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
        report["wall_seconds"] = time.monotonic()-started
        (args.output/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps({key: report[key] for key in ("status", "n_trial_rows", "wall_seconds")}))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
