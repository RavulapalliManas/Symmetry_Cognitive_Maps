"""Credit-assignment and exact continuation controls for the local rate RNN."""

import importlib.util
import json

import numpy as np
import pytest

if importlib.util.find_spec("mlx") is None:
    pytest.skip("Use the existing MLX lab environment", allow_module_level=True)

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten

from project5_symmetry.experiments.local_world_training import (
    CONFIG,
    Predictor,
    memory_optimizer,
    restore_parent,
    validate_config,
)


def arrays(model):
    return {k: np.asarray(v).copy() for k, v in tree_flatten(model.parameters())}


def example():
    rng = np.random.default_rng(7)
    return [
        mx.array(rng.normal(size=s).astype(np.float32))
        for s in [(2, 5, 14), (2, 5, 15), (2, 5, 24)]
    ]


def update(model, opt, data):
    def loss(net, x, plan, target):
        return mx.mean((net(x, plan) - target) ** 2)

    value, grad = nn.value_and_grad(model, loss)(model, *data)
    opt.update(model, grad)
    mx.eval(model.parameters(), opt.state, value)


def test_one_step_preserves_forward_but_removes_temporal_credit():
    mx.random.seed(4)
    full = Predictor("relu_rnn", 8, 3)
    one = Predictor("relu_rnn", 8, 3, "one_step")
    one.update(full.parameters())
    # Positive recurrent paths prevent accidental zero-gradient success.
    full.core.Whh = mx.eye(8) * 0.7
    full.core.bias = mx.ones(8) * 2
    one.update(full.parameters())
    x, plan, _ = example()
    assert np.array_equal(np.asarray(full(x, plan)), np.asarray(one(x, plan)))
    grad_full = mx.grad(lambda a: mx.sum(full.encode(a)[:, -1]))(x)
    grad_one = mx.grad(lambda a: mx.sum(one.encode(a)[:, -1]))(x)
    assert np.linalg.norm(np.asarray(grad_full)[:, 0]) > 0
    assert np.array_equal(np.asarray(grad_one)[:, :-1], np.zeros((2, 4, 14)))
    assert np.linalg.norm(np.asarray(grad_one)[:, -1]) > 0


def test_parent_restores_moments_rng_and_the_exact_next_update(tmp_path):
    cfg = json.loads(CONFIG.with_name("initialization_development.json").read_text())
    cfg.update(
        world="open",
        model="relu_rnn",
        seed=0,
        experience_seed=101,
        hidden=8,
        start_step=1,
        updates=2,
        checkpoints=[1, 2],
        resume_checkpoint=str(tmp_path),
    )
    mx.random.seed(3)
    rng = np.random.default_rng(8)
    parent = Predictor("relu_rnn", 8, 3)
    opt = memory_optimizer("adamw", 0.002, weight_decay=0.0)
    update(parent, opt, example())
    parent.save_weights(str(tmp_path / "model.safetensors"))
    flat = dict(tree_flatten(opt.state))
    flat["mlx_random_state"] = mx.random.state[0]
    mx.save_safetensors(str(tmp_path / "optimizer_and_rng.safetensors"), flat)
    (tmp_path / "state.json").write_text(
        json.dumps({"step": 1, "config": cfg, "numpy_rng": rng.bit_generator.state})
    )
    clone = Predictor("relu_rnn", 8, 3)
    restored = memory_optimizer("adamw", 0.002, weight_decay=0.0)
    other_rng = np.random.default_rng(123)
    restore_parent(clone, restored, other_rng, cfg)
    assert np.array_equal(rng.integers(100, size=20), other_rng.integers(100, size=20))
    assert int(restored.step.item()) == 1
    update(parent, opt, example())
    update(clone, restored, example())
    for k, v in arrays(parent).items():
        assert np.array_equal(v, arrays(clone)[k])
    # Freeze after restoring: keep head moments and clock, freeze all recurrent inputs.
    clone.encoder.freeze()
    clone.core.freeze()
    before = arrays(clone)
    before_h = np.asarray(clone.encode(example()[0])).copy()
    update(clone, restored, example())
    after = arrays(clone)
    for k in before:
        if k.startswith(("encoder.", "core.")):
            assert np.array_equal(before[k], after[k])
    assert np.array_equal(before_h, np.asarray(clone.encode(example()[0])))
    assert any(
        not np.array_equal(before[k], after[k])
        for k in before
        if k.startswith("output.")
    )
    assert int(restored.step.item()) == 3


def test_continuation_protocol_retains_absolute_clock():
    cfg = json.loads(CONFIG.with_name("late_learning_rules.json").read_text())
    validate_config(cfg)
    with pytest.raises(ValueError):
        validate_config({**cfg, "checkpoints": [0, 800, 2000]})
    with pytest.raises(ValueError):
        validate_config({**cfg, "learning_rules": ["hebbian"]})
