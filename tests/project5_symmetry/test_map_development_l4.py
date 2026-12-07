"""Independent numerical and experimental controls before a paid L4 launch."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from project5_symmetry.environments.local_worlds import make_world, sample
from project5_symmetry.experiments.map_development_l4.core import (
    encode,
    load_state,
    make_step,
    policy_kernel,
    predict,
    sample_policy,
    validate,
)

torch.set_num_threads(1)


def example(n=3, t=7):
    rng = np.random.default_rng(77)
    shapes = {
        "encoder.weight": (4, 14),
        "encoder.bias": (4,),
        "core.Wxh": (4, 4),
        "core.Whh": (4, 4),
        "core.bias": (4,),
        "forecast.weight": (7, 19),
        "forecast.bias": (7,),
        "output.weight": (24, 7),
        "output.bias": (24,),
    }
    p = {
        k: torch.tensor(rng.normal(0, 0.2, (n, *s)).astype(np.float32))
        for k, s in shapes.items()
    }
    p["core.bias"] += 2
    m = {k: torch.zeros_like(v) for k, v in p.items()}
    v = {k: x.clone() for k, x in m.items()}
    batch = [
        torch.tensor(rng.normal(size=s).astype(np.float32))
        for s in [(n, 2, t, 14), (n, 2, t, 15), (n, 2, t, 24)]
    ]
    return (p, m, v, torch.ones(n, dtype=torch.bool), torch.full((n,), -1)), batch


def independent_prediction(p, x, plan):
    encoded = torch.tanh(F.linear(x, p["encoder.weight"], p["encoder.bias"]))
    states = []
    h = None
    for t in range(x.shape[1]):
        h = F.linear(encoded[:, t], p["core.Wxh"], p["core.bias"]) + (
            0 if h is None else F.linear(h, p["core.Whh"])
        )
        h = torch.relu(h)
        states.append(h)
    h = torch.stack(states, dim=1)
    return F.linear(
        torch.tanh(
            F.linear(
                torch.cat((h, plan), dim=-1), p["forecast.weight"], p["forecast.bias"]
            )
        ),
        p["output.weight"],
        p["output.bias"],
    )


def test_batched_gradients_clipping_and_adam_match_independent_networks():
    state, batch = example()
    batch[-1] *= 100
    result = make_step("bptt")(*state, torch.tensor(1), *batch)
    assert bool((result[-1] > 1).any())
    for i in range(3):
        p = {k: v[i].clone().requires_grad_(True) for k, v in state[0].items()}
        output = independent_prediction(p, batch[0][i], batch[1][i])
        assert torch.allclose(
            output, predict(state[0], *batch[:2])[i], atol=2e-6, rtol=2e-6
        )
        loss = (output - batch[2][i]).square().mean()
        grads = torch.autograd.grad(loss, list(p.values()))
        norm = torch.sqrt(sum(g.square().sum() for g in grads))
        scale = torch.minimum(1 / (norm + 1e-6), torch.ones_like(norm))
        for (name, value), gradient in zip(p.items(), grads):
            g = gradient * scale
            m = 0.1 * g
            v = 0.001 * g.square()
            expected = value - 0.002 * m / (torch.sqrt(v) + 1e-8)
            assert torch.allclose(result[0][name][i], expected, atol=2e-6, rtol=2e-6)


def test_temporal_credit_and_state_resets_are_distinct():
    state, batch = example(n=1, t=48)
    p = state[0]
    x = batch[0].requires_grad_(True)
    p["core.Whh"] = torch.eye(4)[None] * 0.9
    full = encode(p, x)
    detached = encode(p, x, "detach24")
    one = encode(p, x, "one_step")
    assert torch.equal(full, detached) and torch.equal(full, one)
    for rule, earliest in [("bptt", 0), ("detach24", 24), ("one_step", 47)]:
        gradient = torch.autograd.grad(encode(p, x, rule)[:, :, -1].sum(), x)[0]
        assert torch.count_nonzero(gradient[:, :, :earliest]) == 0
        assert torch.linalg.norm(gradient[:, :, earliest]) > 0
    reset = encode(p, x, "reset24")
    assert torch.equal(full[:, :, :24], reset[:, :, :24])
    assert not torch.equal(full[:, :, 24:], reset[:, :, 24:])
    assert torch.equal(encode(p, x, "reset1")[:, :, 24:25], encode(p, x[:, :, 24:25]))


def test_frozen_representation_preserves_nonzero_optimizer_moments():
    state, batch = example()
    state[1]["core.Whh"].fill_(0.2)
    result = make_step("head_only")(*state, torch.tensor(1), *batch)
    for j in range(3):
        for name, value in state[j].items():
            if name.startswith(("core.", "encoder.")):
                assert torch.equal(value, result[j][name])
    assert not torch.equal(state[0]["output.weight"], result[0]["output.weight"])


def test_failed_slice_does_not_contaminate_other_models():
    state, batch = example()
    reference = make_step("bptt")(*state, torch.tensor(1), *batch)
    state[0]["core.Whh"][0, 0, 0] = float("nan")
    result = make_step("bptt")(*state, torch.tensor(1), *batch)
    assert result[3].tolist() == [False, True, True] and result[4].tolist() == [
        1,
        -1,
        -1,
    ]
    for name, value in result[0].items():
        assert torch.isfinite(value).all()
        assert torch.equal(value[1:], reference[0][name][1:])


def test_persistent_motion_control_has_exact_stationarity_and_marginal():
    world = make_world("open")
    joint, marginal = policy_kernel(world)
    assert np.allclose(joint.sum(0), 1) and np.allclose(joint.sum(1), 1)
    iid = np.zeros((81, 81))
    for state in range(81):
        for action, prob in enumerate([0.225, 0.225, 0.225, 0.225, 0.1]):
            iid[state, world.next_state[state, action]] += prob
    assert np.allclose(iid, marginal)
    assert np.allclose(iid.sum(0), 1)


def test_original_sampler_is_unchanged_and_motion_rng_is_matched():
    world = make_world("open")
    a = sample(world, 4, 24, 3, np.random.default_rng(10), 0.15)
    b = sample_policy(world, 4, 24, 3, np.random.default_rng(10), 0.15, "uniform")
    assert all(np.array_equal(a[k], b[k]) for k in a)
    left = np.random.default_rng(10)
    right = np.random.default_rng(10)
    a = sample_policy(world, 4, 192, 3, left, 0.15, "persistent")
    b = sample_policy(world, 4, 192, 3, right, 0.15, "motion_matched")
    assert left.bit_generator.state == right.bit_generator.state
    assert not np.array_equal(a["states"], b["states"])


def test_stay_does_not_rotate_latent_heading():
    class Fixed:
        calls = 0

        def integers(self, high, size):
            self.calls += 1
            return np.full(size, 40 if self.calls == 1 else 0)

        def random(self, size):
            return np.array([[0.95, 0.2, 0.2]]) if size == (1, 3) else np.zeros(size)

    draw = sample_policy(make_world("open"), 1, 3, 1, Fixed(), 0, "persistent")
    assert draw["states"].tolist() == [[40, 40, 41]]


def test_tensor_and_rng_resume_reproduce_next_update(tmp_path):
    state, batch = example()
    step = make_step("bptt")
    state = step(*state, torch.tensor(1), *batch)[:5]
    values = {
        prefix + "/" + k: v.numpy()
        for prefix, group in zip(["p", "m", "v"], state[:3])
        for k, v in group.items()
    }
    values.update(active=state[3].numpy(), failed_at=state[4].numpy())
    np.savez_compressed(tmp_path / "state.npz", **values)
    restored = load_state(tmp_path / "state.npz")
    a = step(*state, torch.tensor(2), *batch)
    b = step(*restored, torch.tensor(2), *batch)
    for x, y in zip(a[:3], b[:3]):
        assert all(torch.equal(x[k], y[k]) for k in x)
    rng = np.random.default_rng(8)
    rng.random(30)
    clone = np.random.default_rng()
    clone.bit_generator.state = json.loads(json.dumps(rng.bit_generator.state))
    assert np.array_equal(rng.random(100), clone.random(100))


def test_protocol_rejects_unbounded_dimensions_and_preserves_frame_budget():
    p = (
        Path(__file__).resolve().parents[2]
        / "project5_symmetry/experiments/map_development_l4/protocol.json"
    )
    protocol = json.loads(p.read_text())
    validate(protocol)
    assert len(protocol["cohorts"]) * protocol["models_per_cohort"] == 324
    with pytest.raises(AssertionError):
        validate({**protocol, "models_per_cohort": 360})


@pytest.mark.skipif(
    not os.environ.get("NEUROAI_L4_PACKAGE"),
    reason="Requires prepared original MLX fixtures",
)
def test_all_archived_mlx_forward_and_adam_fixtures():
    from project5_symmetry.experiments.map_development_l4.worker import compare_fixture

    package = Path(os.environ["NEUROAI_L4_PACKAGE"])
    protocol = json.loads(
        (
            package
            / "source/project5_symmetry/experiments/map_development_l4/protocol.json"
        ).read_text()
    )
    result = compare_fixture(package, protocol, "cpu")
    assert set(result) == {"initial", "trained"}
