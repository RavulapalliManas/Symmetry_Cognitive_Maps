"""Causal neural interfaces for the multisensory symmetry campaign."""
import importlib

import pytest
import torch


def api():
    return importlib.import_module("map_dynamics.symmetry_models")


@pytest.mark.parametrize("family", ["rnn", "gru", "transformer"])
def test_shapes_causality_prefix_and_episode_reset(family):
    model = api().build_model({"family": family, "width": 8, "layers": 2,
                               "heads": 2}, 5, 3, 2, seed=17).double().eval()
    x = torch.randn(2, 9, 5, dtype=torch.float64)
    original = model(x)
    changed = x.clone()
    changed[:, 5:] += 10
    future = model(changed)
    prefix = model(x[:, :5])
    for value, altered, shortened, size in zip(original, future, prefix, [3, 2, 8]):
        assert value.shape == (2, 9, size)
        torch.testing.assert_close(value[:, :5], altered[:, :5], rtol=0, atol=0)
        torch.testing.assert_close(value[:, :5], shortened, rtol=1e-12, atol=1e-12)
    model(torch.randn_like(x))
    for before, after in zip(original, model(x)):
        torch.testing.assert_close(before, after, rtol=0, atol=0)


@pytest.mark.parametrize("family", ["rnn", "gru", "transformer"])
def test_seed_isolation_and_noise_contract(family):
    config = {"family": family, "width": 8, "heads": 2, "noise_std": .3}
    rng = torch.get_rng_state().clone()
    first = api().build_model(config, 5, 3, 2, seed=13).eval()
    assert torch.equal(rng, torch.get_rng_state())
    second = api().build_model(config, 5, 3, 2, seed=13).eval()
    assert all(torch.equal(value, second.state_dict()[key])
               for key, value in first.state_dict().items())
    x = torch.randn(2, 7, 5)
    noise = torch.randn(2, 7, 8) * .3
    assert not torch.equal(first(x)[2], first(x, noise=noise)[2])
    torch.testing.assert_close(first(x, noise=noise)[2], second(x, noise=noise)[2])
    torch.testing.assert_close(first(x)[2], first(x, noise=torch.zeros_like(noise))[2])
    with pytest.raises(ValueError, match="noise"):
        first(x, noise=torch.zeros(2, 7, 5))


def test_loss_terms_known_values_and_task_gradient_routing():
    prediction = torch.ones(2, 3, 4, requires_grad=True)
    task = torch.full((2, 3, 2), 2., requires_grad=True)
    hidden = torch.full((2, 3, 8), 3., requires_grad=True)
    terms = api().loss_terms((prediction, task, hidden), torch.zeros_like(prediction),
                             torch.zeros_like(task), task_weight=.5, activity_weight=.25)
    assert set(terms) == {"prediction", "task", "activity", "total"}
    assert float(terms["prediction"].detach()) == 1
    assert float(terms["task"].detach()) == 4
    assert float(terms["activity"].detach()) == 9
    assert float(terms["total"].detach()) == 5.25
    terms["total"].backward()
    assert task.grad.abs().sum() > 0
    task.grad = None
    api().loss_terms((prediction, task, hidden), torch.zeros_like(prediction),
                     torch.zeros_like(task), task_weight=0., activity_weight=0.)["total"].backward()
    assert task.grad is None or task.grad.abs().sum() == 0
    with pytest.raises(ValueError, match="shape"):
        api().loss_terms((prediction, task, hidden), torch.zeros(2, 1, 4),
                         torch.zeros_like(task), 1., 0.)


@pytest.mark.parametrize("family", ["rnn", "gru", "transformer"])
def test_metadata_reports_actual_parameters_and_complete_memory(family):
    model = api().build_model({"family": family, "width": 8, "layers": 2,
                               "heads": 2}, 5, 3, 2, seed=2)
    meta = model.architecture_spec(sequence_length=9)
    assert meta["parameter_count"] == sum(p.numel() for p in model.parameters())
    assert meta["population_width"] == 8
    assert meta["state_scalars_per_episode"] == (2 * 2 * 9 * 8 if family == "transformer" else 2 * 8)
    assert meta["parameter_matched"] is False
    outputs = model(torch.randn(2, 9, 5))
    api().loss_terms(outputs, torch.zeros(2, 9, 3), torch.zeros(2, 9, 2),
                     1., .01)["total"].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
