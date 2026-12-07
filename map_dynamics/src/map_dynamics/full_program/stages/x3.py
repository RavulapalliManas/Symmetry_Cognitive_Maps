"""X3 stage: active checking, matched axis fitting, and prediction feedback."""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch.nn import functional as F

from map_dynamics.diagnostics import family_split
from map_dynamics.preparation import file_hash
from map_dynamics.replay import write_json

from ..support import _seed, _write_line


def _x3(legacy, world, config, case, output, device):
    from map_dynamics.active_learning import ActiveLearner
    from map_dynamics.series_tasks import ActiveArena
    values = config["X3"]
    mode = "joint" if case["mode"] == "joint_shared" else case["mode"]
    env = ActiveArena(world, start_state=values["start_state"], decision_position=values["decision_position"],
        cue_position=values["cue_positions"][case["distance"]], cue_reliability=values["reliabilities"][case["evidence"]],
        max_steps=values["max_steps"], step_cost=values["step_cost"], checking_cost=values["checking_cost"],
        rule="shared_rule" if case["mode"] == "joint_shared" else "context_specific_rule")
    learner = ActiveLearner(legacy, env, hidden_size=values["hidden_size"], seed=_seed(config, "active", case["seed"]),
                            mode=mode, device=device)
    learner.save(output/"checkpoint_0.pt")
    with (output/"training.jsonl").open("x") as stream:
        for _ in range(values["rollout_updates"]):
            tick, previous_transitions = time.perf_counter(), learner.environment_transitions
            row = learner.update(values["episodes_per_update"])
            _write_line(stream, row, duration=time.perf_counter()-tick,
                        transitions=learner.environment_transitions-previous_transitions)
    learner.save(output/f"checkpoint_{learner.updates}.pt")
    evaluation = output/"evaluation"
    evaluation.mkdir()
    result = learner.evaluate(values["evaluation_episodes"], evaluation, seed=_seed(config, "active_evaluation", case["seed"]))
    before, _ = _active_probe(learner, world, config, case["seed"], output/"common_before")
    parent_model, parent_optimizer = copy.deepcopy(learner.model.state_dict()), copy.deepcopy(learner.optimizer.state_dict())
    prefix = [2, 2] if case["distance"] == "near" else [1, 2, 2, 0, 2, 0, 2]
    direction, fitting_proof = _matched_active_axis(learner, prefix, config, case["seed"], output)
    controlled = ([1, 1, 2, 1, 1, 2, 2] if case["distance"] == "near" else
                  [1, 1, 2, 1, 1, 2, 2, 1, 2, 2]) + [3]*values["max_steps"]
    rng = np.random.default_rng(_seed(config, "active_direction", case["seed"]))
    random = rng.standard_normal(len(direction))
    branches, feedback = [], []
    for name, axis in (("context", direction), ("random", random)):
        if np.linalg.norm(axis) == 0:
            branches.append({"axis": name, "status": "zero_fitted_direction"})
            continue
        shift = axis/np.linalg.norm(axis)*values["intervention_relative_norm"]*max(np.linalg.norm(direction), .1)
        for continuation in ("free", "controlled"):
            learner.model.load_state_dict(parent_model)
            learner.optimizer.load_state_dict(parent_optimizer)
            result_branches = learner.evaluate_branches(prefix, seed=_seed(config, "active_branch", case["seed"]),
                perturbation=shift.astype(np.float32)[None],
                continuation_actions=None if continuation == "free" else controlled)
            destination = output/f"branches_{name}_{continuation}.pt"
            torch.save(result_branches, destination)
            branches.append({"axis": name, "continuation": continuation, "artifact": destination.name,
                             "prefix": prefix, "snapshot_timing": result_branches["snapshot"]["state_timing"]})
            for branch_name, branch in result_branches["branches"].items():
                learner.model.load_state_dict(parent_model)
                learner.optimizer.load_state_dict(parent_optimizer)
                branch_output = output/f"feedback_{name}_{continuation}_{branch_name}"
                branch_output.mkdir()
                obs = torch.as_tensor(branch["obs"], device=device)[None]
                signals = torch.as_tensor(branch["signals"], device=device)[None]
                initial = torch.as_tensor(branch["initial_hidden"], device=device)
                noise = torch.as_tensor(np.concatenate([branch["noise"], np.zeros((1, values["hidden_size"]), dtype=np.float32)]), device=device)[None]
                with (branch_output/"training.jsonl").open("x") as stream:
                    for update in range(values["prediction_feedback_updates"]):
                        tick = time.perf_counter()
                        learner.optimizer.zero_grad(set_to_none=True)
                        activity = learner.model.activity(obs, signals, initial, noise)
                        anchors = torch.arange(activity.shape[1]-1, device=device)
                        prediction = learner.model.backbone._rollout_from_anchors(activity, signals, anchors)
                        targets = torch.stack([obs[:, :-1], obs[:, 1:]], dim=1)
                        loss = F.mse_loss(prediction, targets)
                        if not torch.isfinite(loss):
                            raise FloatingPointError("Nonfinite prediction-only feedback loss")
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(learner.model.parameters(), 1., error_if_nonfinite=True)
                        learner.optimizer.step()
                        _write_line(stream, {"update": update+1, "prediction_loss": float(loss.detach()),
                            "actor_loss": "absent_frozen_policy", "replayed_observations": int(obs.shape[1]),
                            "prediction_targets": int(targets.numel())}, duration=time.perf_counter()-tick)
                after, _ = _active_probe(learner, world, config, case["seed"], branch_output/"common_after")
                torch.save({"model": learner.model.state_dict(), "optimizer": learner.optimizer.state_dict(),
                            "parent_checkpoint": str(output/f"checkpoint_{learner.updates}.pt"),
                            "experience": str(destination), "branch": branch_name}, branch_output/"checkpoint.pt")
                feedback.append({"axis": name, "continuation": continuation, "branch": branch_name,
                                 "before": before, "after": after,
                                 "change": after["context_accuracy"]-before["context_accuracy"]})
    learner.model.load_state_dict(parent_model)
    learner.optimizer.load_state_dict(parent_optimizer)
    result["branches"] = branches
    result["axis_fitting"] = fitting_proof
    result["feedback"] = feedback
    interactions = []
    for axis in ("context", "random"):
        for continuation in ("free", "controlled"):
            cells = {row["branch"]: row["change"] for row in feedback
                     if row["axis"] == axis and row["continuation"] == continuation}
            if len(cells) == 4:
                interactions.append({"axis": axis, "continuation": continuation,
                    "perturbation_by_evidence": (cells["perturbed_available"]-cells["sham_available"])
                        -(cells["perturbed_absent"]-cells["sham_absent"])})
    result["feedback_interactions"] = interactions
    for row in result["episodes"]:
        with np.load(evaluation/f"episode_{row['episode']:03d}.npz") as raw:
            row["correct_response"] = bool(len(raw["rewards"]) and raw["rewards"][-1] > .5)
    result["completion_rate"] = float(np.mean([r["terminated"] for r in result["episodes"]]))
    result["correct_response_rate"] = float(np.mean([r["correct_response"] for r in result["episodes"]]))
    result["task_learning"] = ("criterion_passed" if result["correct_response_rate"] >= values["competence_criterion"]
                               else "criterion_failed")
    result["boundary"] = "Prediction-only updates on frozen-policy experience test an experience channel, not full joint policy development"
    write_json(output/"results.json", result)
    return result


@torch.no_grad()
def _matched_active_axis(learner, prefix, config, seed, output):
    """Fit on paired analyst-controlled contexts, never on free policy visits."""
    width = learner.contract["hidden_size"]
    states, observations, signals, initials, noises, informative = [], [], [], [], [], []
    for family in range(3):
        for query in (0, 1):
            common_seed = _seed(config, "active_axis_fitting", seed, family, query)
            generator = torch.Generator().manual_seed(common_seed)
            initial = (torch.rand(1, width, generator=generator)*.1).to(learner.device)
            noise = (torch.randn(len(prefix), 1, width, generator=generator)*learner.contract["noise_std"]).to(learner.device)
            pair_states, pair_obs, pair_signals = [], [], []
            for context in (0, 1):
                env = copy.copy(learner.env)
                observation, info = env.reset(seed=common_seed, context=context, query=query)
                state, recorded_obs, recorded_signals, flags = initial.clone(), [], [], []
                for step, action in enumerate(prefix):
                    recorded_obs.append(observation.obs.copy())
                    recorded_signals.append(observation.motion.copy())
                    flags.append(info["cue_informative"])
                    value = torch.as_tensor(np.concatenate([observation.obs, observation.motion]), device=learner.device)[None]
                    _, complete = learner.model.backbone.rnn.cell(value, noise[step], (state, 0))
                    if complete[1] != 0:
                        raise ValueError("Incomplete active fitting recurrent state")
                    state = complete[0]
                    observation, _, terminal, truncated, info = env.step(action)
                    if terminal or truncated:
                        raise ValueError("Fitting prefix terminates before the intervention state")
                pair_states.append(state[0].cpu().numpy())
                pair_obs.append(np.stack(recorded_obs))
                pair_signals.append(np.stack(recorded_signals))
                informative.append(bool(any(flags)))
            if (not np.array_equal(pair_obs[0][:, 3:], pair_obs[1][:, 3:])
                    or not np.array_equal(pair_signals[0], pair_signals[1])):
                raise ValueError("Matched fitting histories differ outside the cue channel")
            states.append(pair_states)
            observations.append(pair_obs)
            signals.append(pair_signals)
            initials.append(initial.cpu().numpy())
            noises.append(noise.cpu().numpy())
    path = output/"matched_axis_fitting.npz"
    np.savez_compressed(path, hidden=np.asarray(states), obs=np.asarray(observations),
                        signals=np.asarray(signals), initial=np.asarray(initials), noise=np.asarray(noises),
                        contexts=np.tile([0, 1], len(states)), prefix=np.asarray(prefix))
    direction = np.mean(np.asarray(states)[:, 1]-np.asarray(states)[:, 0], axis=0)
    identified = bool(all(informative) and np.linalg.norm(direction) > 0)
    proof = {"status": "identified_fitting_axis" if identified else "assay_unidentifiable",
             "class_counts": {"0": len(states), "1": len(states)}, "prefix": prefix,
             "all_processed_prefixes_informative": bool(all(informative)),
             "outside_cue_inputs_identical": True, "reset_noise_identical": True,
             "fitting_history_sha256": file_hash(path), "uses_policy_visitation": False}
    write_json(output/"axis_fitting.json", proof)
    return direction if identified else np.zeros(width), proof


@torch.no_grad()
def _active_probe(learner, world, config, seed, output):
    from map_dynamics.series_tasks import FixedHorizonCueTask
    from map_dynamics.diagnostics import decode
    output.mkdir()
    horizon = config["task"]["horizon_transitions"]
    task = FixedHorizonCueTask(world, horizon=horizon, cue_reliability=.95)
    batch = task.batch(6, horizon, _seed(config, "active_common_routes"))
    roles = family_split(batch.analyst.family, _seed(config, "active_common_split"))
    signals = np.zeros((*batch.agent.motion.shape[:2], 14), dtype=np.float32)
    signals[:, :, :9], signals[:, :, -1] = batch.agent.motion[:, :, :9], .5
    obs = batch.agent.obs.copy()
    obs[:, :, 6:9] = 0
    generator = torch.Generator().manual_seed(_seed(config, "active_common_noise", seed))
    width = learner.contract["hidden_size"]
    initial = (torch.rand(6, width, generator=generator)*.1).repeat_interleave(4, 0).to(learner.device)
    noise = (torch.randn(6, horizon+1, width, generator=generator)*learner.contract["noise_std"]).repeat_interleave(4, 0).to(learner.device)
    activity = learner.model.activity(torch.as_tensor(obs, device=learner.device),
                                     torch.as_tensor(signals, device=learner.device), initial, noise).cpu().numpy()
    labels = batch.analyst.context
    fitting = roles == "fitting"
    direction = activity[fitting & (labels == 1), 0].mean(0)-activity[fitting & (labels == 0), 0].mean(0)
    result = {"context_accuracy": decode(activity[:, -2], labels, roles)["accuracy"],
              "n_testing": int(np.sum(roles == "testing"))}
    np.savez_compressed(output/"population.npz", activity=activity, obs=obs, signals=signals,
                        initial=initial.cpu().numpy(), noise=noise.cpu().numpy(), context=labels,
                        family=batch.analyst.family, roles=roles)
    write_json(output/"summary.json", result)
    return result, direction
