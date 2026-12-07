"""Local responses use the complete eager legacy update and unchanged noise."""
import importlib
import os
from pathlib import Path

import pytest
import torch


def api():
    name = "map_dynamics.population_dynamics"
    assert importlib.util.find_spec(name) is not None, "Population dynamics implementation is missing"
    return importlib.import_module(name)


def example(encoder="identity"):
    from map_dynamics.legacy import LegacyModules
    from map_dynamics.learning import ActiveModel

    legacy = LegacyModules(Path(os.environ["MAP_DYNAMICS_LEGACY_ROOT"]))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(45)
        model = ActiveModel(legacy, 8, 2, visual_encoder=encoder).double()
    observations = torch.linspace(.02, .98, 5 * 147, dtype=torch.float64).reshape(5, 147)
    signals = torch.linspace(-.2, .2, 5 * 10, dtype=torch.float64).reshape(5, 10)
    initial = torch.linspace(.05, .3, 8, dtype=torch.float64)
    noise = torch.linspace(-.01, .01, 5 * 8, dtype=torch.float64).reshape(5, 8)
    direction = torch.tensor([1., -.3, .2, -.1, .4, .1, -.2, .3], dtype=torch.float64)
    return model, observations, signals, initial, noise, direction


@pytest.mark.parametrize("encoder", ["identity", "frozen_cnn"])
def test_zero_dose_matches_actual_eager_trajectory_with_framewise_encoder(encoder):
    model, obs, signals, initial, noise, direction = example(encoder)
    result = api().local_response(model, obs, signals, initial, noise, direction,
                                  relative_doses=(0.,))
    with torch.no_grad():
        states = model.activity(obs[None], signals[None], initial[None], noise[None])[0]
        logits = model.actor(states)
    assert len(result["rows"]) == len(obs)
    assert result["estimated_peak_bytes"] < 2 * 2**30
    for step, row in enumerate(result["rows"]):
        assert row["step"] == step and row["dose"] == 0.
        assert row["state_norm"] == pytest.approx(float(states[step].norm()))
        assert row["intact_logits"] == pytest.approx(logits[step].tolist())
        assert row["perturbed_logits"] == row["intact_logits"]
        assert row["finite_displacement_norm"] == 0.
        assert row["linear_displacement_norm"] == 0.
        assert row["linear_residual_norm"] == 0.
        assert row["logit_change_norm"] == 0.
        assert row["direction_cosine"] is None


def test_jvp_predicts_small_finite_response_of_actual_cell():
    values = example()
    rows = api().local_response(*values, relative_doses=(1e-5,))["rows"]
    assert any(row["finite_displacement_norm"] > 0 for row in rows)
    for row in rows:
        assert row["relative_linear_residual"] < .001
        assert row["direction_cosine"] > .999
    model, obs, signals, initial, noise, direction = values
    displaced = initial + 1e-5 * initial.norm() * direction / direction.norm()
    with torch.no_grad():
        states = model.activity(obs[None], signals[None], displaced[None], noise[None])[0]
        logits = model.actor(states)
    for step, row in enumerate(rows):
        assert row["perturbed_logits"] == pytest.approx(logits[step].tolist())


def test_local_response_preserves_model_rng_inputs_and_existing_gradients():
    values = example()
    model = values[0]
    model.train()
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.grad = torch.full_like(parameter, .25)
    parameters = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    gradients = {name: None if p.grad is None else p.grad.clone()
                 for name, p in model.named_parameters()}
    inputs = [tensor.clone() for tensor in values[1:]]
    rng = torch.get_rng_state().clone()
    api().local_response(*values)
    assert model.training
    assert torch.equal(torch.get_rng_state(), rng)
    assert all(torch.equal(before, after) for before, after in zip(inputs, values[1:]))
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, parameters[name])
    for name, parameter in model.named_parameters():
        if gradients[name] is None:
            assert parameter.grad is None
        else:
            assert torch.equal(parameter.grad, gradients[name])


@pytest.mark.parametrize("bad", ["shape", "nonfinite", "steps", "dose", "zero_direction"])
def test_invalid_arrays_or_limits_are_rejected(bad):
    model, obs, signals, initial, noise, direction = example()
    options = {}
    if bad == "shape":
        signals = signals[:, :-1]
    elif bad == "nonfinite":
        noise[0, 0] = float("nan")
    elif bad == "steps":
        options["max_steps"] = 65
    elif bad == "dose":
        options["relative_doses"] = (float("nan"),)
    else:
        direction.zero_()
    with pytest.raises(ValueError):
        api().local_response(model, obs, signals, initial, noise, direction, **options)


def test_unchecked_recurrent_cell_is_rejected():
    values = example()
    values[0].backbone.rnn.cell = torch.nn.GRUCell(157, 8).double()
    with pytest.raises(ValueError, match="complete|eager|cell"):
        api().local_response(*values)
