"""X0 stage: reference replay of the pinned historical protocol."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import yaml

from map_dynamics.legacy import LegacyAdapter

from ..support import _new_learner, _seed


def _x0(root, config, output, legacy, world):
    if config.get("engineering_only"):
        learner = _new_learner(legacy, world, config, config["design"]["arms"][0], 61, "cpu")
        batch = learner.task.batch(2, config["task"]["cue_age_steps"][0], _seed(config, "X0"))
        initial, noise = learner.states(batch, torch.Generator().manual_seed(_seed(config, "X0_noise")))
        adapter = LegacyAdapter(learner.model.backbone)
        activity = adapter.record(torch.from_numpy(batch.agent.obs), torch.from_numpy(batch.agent.motion), initial, noise)
        beliefs = learner.task.context_beliefs(batch.agent)
        np.savez_compressed(output/"engineering_reference.npz", activity=activity.numpy(), beliefs=beliefs)
        return {"engineering_only": True, "historical_replay": "not_executed_in_profile"}
    from map_dynamics.replay import run
    reference = yaml.safe_load((root/config["X0"]["reference_config"]).read_text())
    reference["legacy_root"] = str(root/"legacy_reference")
    overrides = config["X0"]["checkpoint_paths"]
    if overrides:
        if len(overrides) != len(reference["checkpoints"]):
            raise ValueError("X0 checkpoint mapping changes the selected denominator")
        for row, path in zip(reference["checkpoints"], overrides):
            row["path"] = path
    missing = [row["path"] for row in reference["checkpoints"] if not Path(row["path"]).expanduser().is_file()]
    if missing:
        raise FileNotFoundError("Original X0 checkpoints unavailable: " + repr(missing))
    return run(reference, output/"replay")
