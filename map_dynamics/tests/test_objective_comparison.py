"""Matched objectives, isolated controls, and held-out spatial transfer."""
import importlib
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml


def api():
    assert importlib.util.find_spec("map_dynamics.objective_comparison") is not None, "Objective comparison integration is missing"
    return importlib.import_module("map_dynamics.objective_comparison")


@pytest.fixture(scope="module")
def world():
    from map_dynamics.diagnostics import C2World
    from map_dynamics.legacy import LegacyModules
    return C2World(LegacyModules(Path(os.environ["MAP_DYNAMICS_LEGACY_ROOT"])))


def config():
    path = Path(__file__).resolve().parents[1]/"configs/protocols/X1_objective_comparison.yaml"
    c = yaml.safe_load(path.read_text())
    c["model"].update(hidden_size=8, prediction_horizon=2)
    c["task"].update(horizon_transitions=8, frames=9, cue_age_steps=[4, 8])
    c["learning"].update(batch_families=2)
    c["randomness_and_splits"].update(diagnostic_families_per_age=9)
    return c


def test_objective_updates_keep_external_histories_and_noise_matched(world):
    m, c = api(), config()
    seeds = m.training_seeds(c, 21, 0)
    other = m.training_seeds(c, 22, 0)
    assert seeds["route"] == other["route"] and seeds["noise"] != other["noise"]
    arms = c["design"]["main_arms"][:3]
    models = [m.make_learner(world.legacy, world, c, arm, 21, "cpu") for arm in arms]
    for name, value in models[0].model.state_dict().items():
        assert all(torch.equal(value, model.model.state_dict()[name]) for model in models[1:])
    rollouts = [m.collect_matched(model, c, 21) for model in models]
    for key in ("obs", "signals", "initial", "noise"):
        assert all(torch.equal(rollouts[0][key], row[key]) for row in rollouts[1:])
    for model, arm in zip(models, arms):
        m.step(model, c, arm, 21)
    after = [m.collect_matched(model, c, 21) for model in models]
    for key in ("obs", "signals", "initial", "noise"):
        assert all(torch.equal(after[0][key], row[key]) for row in after[1:])


def test_context_control_has_no_critic_or_prediction_gradient_and_resumes(world, tmp_path):
    m, c = api(), config()
    arm = c["design"]["positive_controls"][0]
    learner = m.make_learner(world.legacy, world, c, arm, 21, "cpu")
    critic = {k: v.clone() for k, v in learner.model.critic.state_dict().items()}
    m.step(learner, c, arm, 21)
    assert all(torch.equal(v, learner.model.critic.state_dict()[k]) for k, v in critic.items())
    assert all(p.grad is None for p in learner.model.critic.parameters())
    path = tmp_path/"checkpoint.pt"
    learner.save(path)
    expected = m.step(learner, c, arm, 21)
    restored = m.make_learner(world.legacy, world, c, arm, 21, "cpu")
    restored.load(path)
    actual = m.step(restored, c, arm, 21)
    assert expected == actual
    assert all(torch.equal(v, restored.model.state_dict()[k]) for k, v in learner.model.state_dict().items())


def test_diagnostic_roles_seal_testing_and_use_new_noise(world):
    m, c = api(), config()
    learner = m.make_learner(world.legacy, world, c, c["design"]["main_arms"][0], 21, "cpu")
    development = m.diagnostic_inputs(learner, c, 21, 4, final=False)
    final = m.diagnostic_inputs(learner, c, 21, 4, final=True)
    assert "testing" not in development[1]
    assert set(final[1]) == {"fitting", "validation", "testing"}
    kept = final[1] != "testing"
    assert torch.equal(development[2], final[2][kept])
    assert torch.equal(development[3], final[3][kept])
    seeds = final[4]
    assert len(set(seeds["noise"].values())) == 3
    assert not set(seeds["noise"].values()) & set(m.training_seeds(c, 21, 0).values())
    assert all(len(set(final[1][final[0].analyst.family == fam])) == 1 for fam in np.unique(final[0].analyst.family))


def test_spatial_transfer_recovers_shared_code_and_rejects_remapping():
    m = api()
    rng = np.random.default_rng(47)
    coords = rng.normal(size=(90, 2))
    roles = np.repeat(["fitting", "validation", "testing"], 30)
    positions = np.repeat(coords, 2, axis=0)
    context = np.tile([0, 1], len(coords))
    roles = np.repeat(roles, 2)
    shared = positions + context[:, None]*np.array([13., -9.])
    good = m.spatial_transfer(shared, positions, context, roles, "testing")
    remapped = shared.copy()
    remapped[context == 1] = -positions[context == 1]+[13., -9.]
    bad = m.spatial_transfer(remapped, positions, context, roles, "testing")
    assert good["cross_context_coordinate_MSE"] < .01
    assert bad["cross_context_coordinate_MSE"] > bad["within_context_coordinate_MSE"]+.5
    changed = shared.copy()
    changed[roles == "testing"] += 1000
    second = m.spatial_transfer(changed, positions, context, roles, "testing")
    assert second["readouts"] == good["readouts"], "Testing data changed fitted preprocessing or readout"


def test_campaign_refuses_unapproved_compute_before_creating_outputs(tmp_path):
    m, c = api(), config()
    c["execution_authorized"] = False
    with pytest.raises(ValueError, match="authoriz"):
        m.run(Path(__file__).resolve().parents[1], c, tmp_path/"campaign", profile=False)
    assert not (tmp_path/"campaign").exists()
