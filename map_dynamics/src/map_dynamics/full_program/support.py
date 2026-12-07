"""Shared training utilities for the X0--X5 campaign stages.

The per-network peak memory plan is enforced in _new_learner.
"""

from __future__ import annotations

import copy
import hashlib
import json
import resource
import time

import torch

from map_dynamics import objective_comparison as objective


def _seed(config, *parts):
    encoded = json.dumps([config["randomness_and_splits"]["root_seed"], *parts]).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:4], "little")


def _write_line(stream, row, *, duration=None, transitions=None):
    if "update" in row:
        row.update(recorded_epoch=time.time(), process_RSS_highwater_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        if duration is not None:
            row.update(training_seconds=duration, updates_per_second=1/max(duration, 1e-12))
            if transitions is not None:
                row.update(processed_transitions=transitions, transitions_per_second=transitions/max(duration, 1e-12))
        if torch.cuda.is_available():
            row.update(CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                       CUDA_peak_reserved_bytes=torch.cuda.max_memory_reserved())
    stream.write(json.dumps(row, allow_nan=False) + "\n")
    stream.flush()


def _model_hash(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _arm(config, identity):
    return next(arm for arm in config["design"]["arms"] if arm["id"] == identity)


def _new_learner(legacy, world, config, arm, seed, device):
    learner = objective.make_learner(legacy, world, config, arm, seed, device)
    n = 4 * config["learning"]["batch_families"]
    estimate = (512 * 2**20 + 64*n*config["task"]["frames"]*(config["model"]["hidden_size"]+157)*4
                + 32*sum(p.numel()*p.element_size() for p in learner.model.parameters()))
    limit = (2 if config.get("engineering_only") else config["campaign"]["host_memory_GiB"]) * 2**30
    if estimate > limit:
        raise MemoryError("Training graph estimate exceeds the campaign bound")
    return learner


def _load_parent(learner, path, *, optimizer=False):
    state = torch.load(path, map_location="cpu", weights_only=False)
    learner.model.load_state_dict(state["model"])
    if optimizer:
        learner.optimizer.load_state_dict(state["optimizer"])
    return state


def _profile_config(config):
    config = copy.deepcopy(config)
    config["engineering_only"] = True
    config["randomness_and_splits"]["root_seed"] = _seed(config, "engineering_profile")
    config["model"].update(hidden_size=8, prediction_horizon=2)
    config["task"].update(horizon_transitions=8, frames=9, cue_age_steps=[2, 4, 8])
    config["learning"].update(rollout_updates=1, epochs_per_rollout=1, batch_families=2, checkpoints_at_updates=[0, 1])
    config["randomness_and_splits"]["diagnostic_families_per_age"] = 6
    config["X2"]["test_trajectories_per_age"] = 1
    config["X2"]["topology_age"] = 4
    config["X3"].update(hidden_size=8, rollout_updates=1, episodes_per_update=1, evaluation_episodes=2, max_steps=8)
    config["X4"].update(pretrain_updates_per_regime=1, common_updates=1)
    config["X5"].update(adaptation_updates=1, checkpoints_at_updates=[0, 1], train_families=2, evaluation_families=6)
    return config
