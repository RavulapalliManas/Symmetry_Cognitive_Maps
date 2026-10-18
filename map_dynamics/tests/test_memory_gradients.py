"""Known gradients and the live PPO graph validate the temporal diagnostic."""
import importlib
import os
from pathlib import Path

import pytest
import torch


def api():
    return importlib.import_module("map_dynamics.memory_gradients")


@pytest.mark.parametrize("factor", [1., .5])
def test_temporal_gradient_recovers_identity_and_contraction(factor):
    states = [torch.ones(2, 3, requires_grad=True)]
    for _ in range(4):
        states.append(states[-1] * factor)
    profile = api().summarize_chain_gradients(states[-1].sum(), states)
    assert [row["rms"] for row in profile] == pytest.approx(
        [factor ** (4 - time) for time in range(5)])
    assert all(row["connected"] and row["active_fraction"] == 1 for row in profile)
    assert all(state.grad is None for state in states)


def test_disconnected_chain_differs_from_connected_zero_gradient():
    first = torch.ones(2, 3, requires_grad=True)
    last = first.detach().requires_grad_()
    profile = api().summarize_chain_gradients((last * 0).sum(), [first, last])
    assert [row["rms"] for row in profile] == [0., 0.]
    assert [row["connected"] for row in profile] == [False, True]
    assert [row["active_fraction"] for row in profile] == [0., 0.]
    detached = api().summarize_chain_gradients(torch.tensor(0.), [first, last])
    assert not any(row["connected"] for row in detached)


@pytest.mark.parametrize("mode", ["task_only", "frozen_population"])
def test_ppo_capture_preserves_model_rng_and_existing_gradients(mode):
    from map_dynamics.diagnostics import C2World
    from map_dynamics.learning import ForcedRouteLearner
    from map_dynamics.legacy import LegacyModules
    from map_dynamics.transient import TransientTask

    world = C2World(LegacyModules(Path(os.environ["MAP_DYNAMICS_LEGACY_ROOT"])))
    learner = ForcedRouteLearner(world.legacy, TransientTask(world), mode=mode,
                                 hidden_size=8, prediction_horizon=2)
    rollout = learner.collect(2, 4)
    parameters = dict(learner.model.named_parameters())
    before = {name: parameter.detach().clone() for name, parameter in parameters.items()}
    learner.model.actor.bias.grad = torch.ones_like(learner.model.actor.bias)
    gradients = {name: None if parameter.grad is None else parameter.grad.clone()
                 for name, parameter in parameters.items()}
    rng = torch.get_rng_state().clone()
    expected_losses = learner.losses(rollout)
    expected_grads = torch.autograd.grad(expected_losses["total"],
                                         tuple(p for p in parameters.values() if p.requires_grad),
                                         allow_unused=True)
    expected_norm = sum(float(value.square().sum()) for value in expected_grads
                        if value is not None) ** .5
    result = api().capture_gradients(learner, rollout)
    assert result["objective"] == "PPO_before_update"
    assert result["policy_version"] == learner.updates
    assert result["parameter_total_gradient"]["l2_norm"] == pytest.approx(expected_norm)
    assert result["losses"] == pytest.approx(
        {name: float(value.detach()) for name, value in expected_losses.items()})
    for name in ("actor", "critic", "total"):
        assert len(result["hidden_gradients"][name]) == rollout["obs"].shape[1]
        assert all(row["connected"] == (mode == "task_only")
                   for row in result["hidden_gradients"][name])
    assert torch.equal(torch.get_rng_state(), rng)
    assert not learner.model.backbone.rnn.cell._forward_hooks
    for name, parameter in parameters.items():
        assert torch.equal(parameter, before[name])
        if gradients[name] is None:
            assert parameter.grad is None
        else:
            assert torch.equal(parameter.grad, gradients[name])
