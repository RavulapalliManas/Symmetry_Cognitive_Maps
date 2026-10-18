"""Interpret frozen pilot recordings; never update network weights.

Peak plan: 512 MiB runtime reserve + 64*96*65*(147+14+32)*4 bytes,
below a 2 GiB managed-process cap. Read one checkpoint/bank at a time.
Keep the original family split. Exact equality means float32 equality on the
recorded trajectories, not absence of information in every possible state.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from map_dynamics.diagnostics import C2World, decode, family_split
from map_dynamics.learning import ActiveModel
from map_dynamics.legacy import LegacyModules
from map_dynamics.series_tasks import ActiveArena


def paired_distance(activity):
    """Compare opposite contexts with the same query, route, and noise."""
    shaped = activity.reshape(-1, 4, *activity.shape[1:])
    difference = (shaped[:, :2]-shaped[:, 2:]).reshape(-1, *activity.shape[1:])
    return {"mean_l2": np.linalg.norm(difference.astype(np.float64), axis=-1).mean(0).tolist(),
            "exact_equal_pairs": np.all(difference == 0, axis=-1).sum(0).tolist(),
            "pairs": len(difference)}


def calibration():
    families = np.repeat(np.arange(24), 4)
    context = np.tile([0, 0, 1, 1], 24)
    roles = family_split(families, 1701)
    positive = decode(np.stack([context, 1-context], -1), context, roles)["accuracy"]
    negative = decode(np.zeros((len(context), 2)), context, roles)["accuracy"]
    planted = np.zeros((len(context), 3, 2), dtype=np.float32)
    planted[:, 0, 0] = context
    distances = paired_distance(planted)
    if positive != 1 or negative != .5 or distances["mean_l2"] != [1., 0., 0.]:
        raise ValueError("Known positive/null decoder or paired-distance control failed")
    return {"positive_accuracy": positive, "null_accuracy": negative,
            "planted_pair_distance": distances, "test_trials": int(sum(roles == "testing"))}


def frozen_probe(legacy, source, bank, endpoint, cue_frame):
    checkpoint = torch.load(source/f"checkpoint_{endpoint}.pt", map_location="cpu", weights_only=True)
    contract = checkpoint["contract"]
    model = ActiveModel(legacy, contract["hidden_size"], contract["prediction_horizon"],
                        contract["visual_encoder"])
    model.load_state_dict(checkpoint["model"])
    model.eval()
    with np.load(source/f"{endpoint}_population.npz") as recorded:
        initial = torch.from_numpy(recorded["initial"])
        noise = torch.from_numpy(recorded["noise"])
        saved_activity = torch.from_numpy(recorded["activity"][:, -1])
    obs = torch.from_numpy(bank["obs"].copy()).requires_grad_(True)
    signals = torch.from_numpy(bank["signals"])
    testing = torch.from_numpy(bank["roles"] == "testing")
    target = torch.from_numpy(bank["target"])
    activity = model.activity(obs, signals, initial, noise)
    logits = model.actor(activity[:, -1])
    saved_logits = model.actor(saved_activity)
    if not torch.equal(logits.argmax(-1), saved_logits.argmax(-1)):
        raise ValueError(f"CPU replay changed a saved policy decision: {source.name} {endpoint}")
    # Diagnostic supervised gradient, not the stochastic PPO training gradient.
    loss = F.cross_entropy(logits[testing], target[testing])
    gradient, = torch.autograd.grad(loss, obs)
    cue_gradient = float(gradient[testing, cue_frame, :2].norm())
    query_gradient = float(gradient[testing, -1, 3:5].norm())
    with torch.no_grad():
        flipped = obs.detach().clone()
        flipped[:, cue_frame, :2] = flipped[:, cue_frame, [1, 0]]
        flipped_logits = model.actor(model.activity(flipped, signals, initial, noise)[:, -1])
        change = (flipped_logits.softmax(-1)-logits.detach().softmax(-1)).abs().max(-1).values
    return {"n_testing": int(testing.sum()), "replay_argmax_matches_saved": True,
            "policy_accuracy": float((logits[testing].argmax(-1) == target[testing]).float().mean()),
            "cue_flip_changed_decisions": int((flipped_logits[testing].argmax(-1) != logits[testing].argmax(-1)).sum()),
            "cue_flip_max_probability_change": float(change[testing].max()),
            "diagnostic_CE_cue_gradient_norm": cue_gradient,
            "diagnostic_CE_query_gradient_norm": query_gradient,
            "cue_to_query_gradient_ratio": cue_gradient/query_gradient if query_gradient else None,
            "boundary": "Frozen CPU replay with matched noise; CE is a diagnostic, not the realized training gradient."}


def forced_row(legacy, source, run):
    with np.load(source/"bank.npz") as data:
        bank = {key: data[key] for key in data.files}
    contract = json.loads((source/"contract.json").read_text())
    cue_frame = contract["task"]["cue_step"]
    testing = bank["roles"] == "testing"
    # The half-turn twins must differ only in the earlier cue.
    for key in ("signals",):
        x = bank[key].reshape(-1, 4, *bank[key].shape[1:])
        np.testing.assert_array_equal(x[:, :2], x[:, 2:])
    obs = bank["obs"].reshape(-1, 4, *bank["obs"].shape[1:])
    np.testing.assert_array_equal(obs[:, :2, cue_frame+1:], obs[:, 2:, cue_frame+1:])
    result = {"arm_id": run["arm_id"], "kind": "forced", "n_testing": int(testing.sum()),
              "test_families": len(np.unique(bank["family"][testing])), "cue_frame": cue_frame,
              "mode": contract["mode"], "endpoints": {}}
    for endpoint in ("initial", "final"):
        with np.load(source/f"{endpoint}_population.npz") as data:
            activity, noise = data["activity"], data["noise"]
        shaped = noise.reshape(-1, 4, *noise.shape[1:])
        np.testing.assert_array_equal(shaped[:, :2], shaped[:, 2:])
        result["endpoints"][endpoint] = {
            "context_accuracy_by_frame": [decode(activity[:, t], bank["context"], bank["roles"])["accuracy"]
                                          for t in range(activity.shape[1])],
            "paired_distance": paired_distance(activity[testing]),
            "query_readout_accuracy": decode(activity[:, -1], bank["query"], bank["roles"])["accuracy"],
            "context_knn_accuracy": decode(activity[:, -1], bank["context"], bank["roles"], kind="knn")["accuracy"],
            "response_readout_accuracy": decode(activity[:, -1], bank["target"], bank["roles"])["accuracy"]}
        if run["arm_id"].startswith(("relevance_", "spatial_reference")):
            result["endpoints"][endpoint]["frozen_probe"] = frozen_probe(legacy, source, bank, endpoint, cue_frame)
    return result


def active_row(source, run, episodes_per_update):
    metrics = [json.loads(line) for line in (source/"metrics.jsonl").read_text().splitlines()]
    checks = sum(m["mean_checks"]*episodes_per_update for m in metrics)
    result = {"arm_id": run["arm_id"], "kind": "active", "updates": len(metrics),
        "training_episodes": len(metrics)*episodes_per_update, "training_cue_entries": checks,
        "training_terminated": sum(m["terminated_episodes"] for m in metrics),
        "training_transitions": metrics[-1]["environment_transitions"], "evaluation": {}}
    if run["experiment"] == "checking":
        contract = json.loads((source/"contract.json").read_text())["environment"]
        rewards = sum(m["mean_return"]*episodes_per_update for m in metrics)
        successes = rewards+contract["step_cost"]*result["training_transitions"]+contract["checking_cost"]*checks
        if abs(successes-round(successes)) > 1e-7:
            raise ValueError("Checking reward decomposition does not give an integer success count")
        result["training_correct_responses"] = round(successes)
    for policy in ("initial", "greedy", "sampled"):
        actions, unique_states, positive, cue_entries = Counter(), [], 0, 0
        episode_rows = run["initial_behavior" if policy == "initial" else f"final_{policy}"]["episodes"]
        for row in episode_rows:
            with np.load(source/policy/f"episode_{row['episode']:03d}.npz") as data:
                actions.update(map(int, data["actions"]))
                unique_states.append(len(np.unique(data["states"])))
                positive += int(np.any(data["rewards"] > 0))
                cue_entries += int(np.sum(data["obs"][0, :, 2] == 1))
        result["evaluation"][policy] = {"episodes": len(episode_rows),
            "action_counts": dict(sorted(actions.items())), "unique_state_counts": unique_states,
            "positive_reward_episodes": positive, "cue_entries": cue_entries,
            "terminated": sum(r["terminated"] for r in episode_rows)}
    return result


def reachability(world):
    env = ActiveArena(world)
    distance = {env.start: 0}
    queue = deque([env.start])
    while queue:
        state = queue.popleft()
        for destination in world.next[state, :4]:
            destination = int(destination)
            if destination not in distance:
                distance[destination] = distance[state]+1
                queue.append(destination)
    sites = {}
    for name in ("cue_position", "decision_position", "food_position", "other_position"):
        sites[name] = min(d for state, d in distance.items() if env.at(state, getattr(env, name)))
    return {"shortest_movement_actions_from_reset": sites, "episode_deadline": env.max_steps,
            "boundary": "Privileged graph reachability, not a learned or observation-only policy."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--legacy-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    controls = calibration()
    legacy = LegacyModules(args.legacy_root)
    source = json.loads((args.pilot/"summary.json").read_text())
    config = json.loads((args.pilot/"manifest.json").read_text())["config"]
    rows = []
    with (args.output/"rows.jsonl").open("x") as stream:
        for run in source["runs"]:
            if run["status"] != "complete" or run["arm"]["kind"] == "probes":
                continue  # Frozen-parent probes are not extra initialized networks.
            root = args.pilot/run["arm_id"]
            row = (active_row(root, run, config["active_episodes"]) if run["arm"]["kind"] == "active"
                   else forced_row(legacy, root, run))
            rows.append(row)
            stream.write(json.dumps(row, allow_nan=False)+"\n")
            stream.flush()
            print(json.dumps({"arm_id": row["arm_id"], "status": "analyzed"}), flush=True)
    equality = []
    for seed in config["seed_order"]:
        names = [f"checking_{arm}_seed{seed}" for arm in ("cheap", "costly", "null")]
        states = [torch.load(args.pilot/name/"checkpoint_final.pt", map_location="cpu", weights_only=True)["model"]
                  for name in names]
        equality.append({"seed": seed, "arms": names,
                         "all_final_parameters_equal": all(torch.equal(states[0][key], state[key])
                             for state in states[1:] for key in states[0])})
        del states
    report = {"status": "complete_exploratory_frozen_analysis", "controls": controls,
        "rows": rows, "n_declared_source_rows": len(source["runs"]), "n_analyzed_network_rows": len(rows),
        "checkpoint_equality": equality, "reachability": reachability(C2World(legacy)),
        "sources": ["https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad.html",
                    "https://scikit-learn.org/stable/modules/cross_validation.html"],
        "boundaries": ["Post hoc exploratory analysis on the existing testing families.",
            "No parameter updates or new training; paired families are not independent network replicates.",
            "Chance decoding is not proof of absent information; exact equality is limited to saved float32 states.",
            "Cue interventions test current use, not why learning produced these weights.",
            "No attractor, architecture-wide incapacity, or biological mechanism is established."]}
    (args.output/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"status": report["status"], "analyzed_rows": len(rows), "controls": controls}), flush=True)


if __name__ == "__main__":
    main()
