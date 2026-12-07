import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
import pytest
from mlx.utils import tree_flatten

from maclab.comfort import setup
from maclab.optimizers import BF16Muon, MetalAdamW, memory_optimizer


def test_mixed_precision_master_and_optimizer_stay_float32():
    config = {
        "arch": "transformer",
        "preset": "tiny",
        "width": 16,
        "layers": 2,
        "heads": 4,
        "vocab": 32,
        "seq": 8,
        "batch": 2,
        "precision": "mixed",
        "lr": 1e-4,
        "clip": 1,
        "checkpoint": True,
        "memory_gb": 4,
        "seed": 31,
    }
    outcomes = []
    for compiled in [False, True]:
        update, parameters, opt, data, _count = setup({**config, "compiled": compiled})
        initial = {k: np.array(v) for k, v in tree_flatten(parameters())}
        for i in range(3):
            loss, norm = update(*data[i % len(data)])
            assert np.isfinite(loss) and np.isfinite(norm)
        assert all(v.dtype == mx.float32 for _, v in tree_flatten(parameters()))
        assert all(
            v.dtype == mx.float32
            for k, v in tree_flatten(opt.state)
            if k.endswith((".m", ".v"))
        )
        final = {k: np.array(v) for k, v in tree_flatten(parameters())}
        assert any(np.any(final[k] != initial[k]) for k in initial)
        outcomes.append(final)
    for key in outcomes[0]:
        np.testing.assert_allclose(
            outcomes[0][key], outcomes[1][key], rtol=1e-4, atol=2e-6
        )


def test_metal_adam_matches_stock_multiple_updates():
    mx.random.seed(19)
    initial = {"w": mx.random.normal((17, 31)), "b": mx.zeros((31,))}
    outcomes = []
    for cls in [optim.AdamW, MetalAdamW]:
        opt = cls(learning_rate=1e-4)
        p = dict(initial)
        for i in range(20):
            g = {k: mx.sin(v + i) for k, v in p.items()}
            p = opt.apply_gradients(g, p)
            mx.eval(p, opt.state)
        outcomes.append((p, opt.state))
    a, b = [dict(tree_flatten(x)) for x in outcomes]
    for k in a:
        np.testing.assert_allclose(np.array(a[k]), np.array(b[k]), rtol=2e-5, atol=2e-6)
    with pytest.raises(ValueError, match="FP32"):
        MetalAdamW(1e-4).apply_gradients(
            {"w": initial["w"].astype(mx.bfloat16)},
            {"w": initial["w"].astype(mx.bfloat16)},
        )


@pytest.mark.parametrize(
    "name", ["metal-adamw", "adafactor", "bf16-muon", "lion", "sgd", "nesterov"]
)
def test_efficient_optimizers_compiled_updates(name):
    config = {
        "preset": "tiny",
        "width": 16,
        "layers": 1,
        "heads": 4,
        "vocab": 32,
        "seq": 8,
        "batch": 2,
        "precision": "mixed",
        "lr": 1e-3,
        "clip": 1,
        "checkpoint": True,
        "seed": 31,
        "optimizer": name,
    }
    outcomes = []
    for compiled in [False, True]:
        update, params, opt, data, _ = setup({**config, "compiled": compiled})
        initial = {k: np.array(p) for k, p in tree_flatten(params())}
        for x, y in data:
            loss, norm = update(x, y)
            assert np.isfinite(loss) and np.isfinite(norm)
        final = {k: np.array(p) for k, p in tree_flatten(params())}
        assert initial.keys() == final.keys()
        assert any(np.any(initial[k] != final[k]) for k in initial)
        assert all(p.dtype == mx.float32 for _, p in tree_flatten(params()))
        assert all(
            p.dtype == mx.float32
            for _, p in tree_flatten(opt.state)
            if isinstance(p, mx.array) and p.ndim > 0
        )
        outcomes.append(final)
    for key in outcomes[0]:
        np.testing.assert_allclose(
            outcomes[0][key], outcomes[1][key], rtol=2e-4, atol=2e-6
        )


def test_bf16_muon_orthogonalization_matches_explicit_bf16_reference():
    x = mx.random.normal((16, 32))
    actual = BF16Muon(1e-3)._zeropower_via_newtonschulz5(x, 5)
    expected = optim.Muon(1e-3)._zeropower_via_newtonschulz5(x.astype(mx.bfloat16), 5)
    np.testing.assert_array_equal(
        np.array(actual), np.array(expected.astype(mx.float32))
    )


@pytest.mark.parametrize("lr", [0, -1e-3, float("nan"), float("inf")])
def test_invalid_optimizer_learning_rate_rejected(lr):
    with pytest.raises(ValueError, match="finite and positive"):
        memory_optimizer("adafactor", lr)
    with pytest.raises(ValueError, match="fallback_lr"):
        memory_optimizer("bf16-muon", 0.01, lr)


def test_efficient_training_rejects_missing_fp32_master_policy():
    with pytest.raises(ValueError, match="mixed precision"):
        setup({"precision": "pure-bf16", "optimizer": "adafactor", "lr": 0.001})


def test_muon_only_has_one_momentum_buffer_and_no_adam_state():
    opt = memory_optimizer("muon-only", 0.01)
    assert isinstance(opt, BF16Muon)
    assert not isinstance(opt, optim.MultiOptimizer)
    parameters = {"weight": mx.ones((4, 8)), "bias": mx.ones((4,))}
    gradients = {k: mx.full_like(p, 0.2) for k, p in parameters.items()}
    opt.init(parameters)
    initial = {k: np.array(p) for k, p in parameters.items()}
    updated = opt.apply_gradients(gradients, parameters)
    mx.eval(updated, opt.state)
    for k in parameters:
        assert set(opt.state[k]) == {"v"}
        assert opt.state[k]["v"].dtype == mx.float32
        assert np.any(np.array(updated[k]) != initial[k])
    # Vector update is stock Muon's momentum rule, with no orthogonalization
    # or Adam second moment; include its coupled decay in the reference.
    g = 0.2 + 0.01 * 1.0
    v = 0.05 * g
    expected_bias = 1.0 - 0.01 * (0.05 * g + 0.95 * v)
    np.testing.assert_allclose(np.array(updated["bias"]), expected_bias, rtol=1e-6)


@pytest.mark.parametrize("name", ["lion", "sgd", "nesterov"])
def test_lightweight_optimizer_rule_and_single_buffer(name):
    opt = memory_optimizer(name, 0.01)
    p = mx.array([[1.0, -2.0], [3.0, -4.0]])
    g = mx.array([[0.2, -0.3], [0.4, -0.5]])
    updated = opt.apply_gradients({"weight": g}, {"weight": p})["weight"]
    mx.eval(updated, opt.state)
    if name == "lion":
        expected = p * (1 - 0.01 * 0.1) - 0.01 * mx.sign(0.1 * g)
        expected_state, key = 0.01 * g, "m"
    else:
        decayed = g + 0.01 * p
        expected = p - 0.01 * decayed * (1.9 if name == "nesterov" else 1.0)
        expected_state, key = decayed, "v"
    assert set(opt.state["weight"]) == {key}
    np.testing.assert_allclose(np.array(updated), np.array(expected), rtol=1e-6)
    np.testing.assert_allclose(
        np.array(opt.state["weight"][key]), np.array(expected_state), rtol=1e-6
    )


def test_weight_decay_override_and_validation():
    opt = memory_optimizer("sgd", 0.1, weight_decay=0.0)
    value = opt.apply_gradients({"w": mx.ones((2,))}, {"w": mx.ones((2,))})["w"]
    np.testing.assert_allclose(np.array(value), 0.9, rtol=1e-6)
    for decay in [-1.0, float("nan")]:
        with pytest.raises(ValueError, match="weight_decay"):
            memory_optimizer("lion", 0.001, weight_decay=decay)
    with pytest.raises(ValueError, match="only supports"):
        memory_optimizer("metal-adamw", 0.001, weight_decay=0.0)


def test_chunked_tied_head_loss_and_gradients():
    from mlx import nn

    from maclab.comfort import chunked_loss
    from maclab.models import build

    model = build(
        {"preset": "tiny", "width": 16, "layers": 1, "heads": 4, "vocab": 32, "seq": 7}
    )
    x = mx.random.randint(0, 32, (2, 7))
    y = mx.random.randint(0, 32, (2, 7))
    loss, grads = nn.value_and_grad(model, lambda m: chunked_loss(m, x, y))(model)
    other_loss, other_grads = nn.value_and_grad(
        model, lambda m: chunked_loss(m, x, y, 3)
    )(model)
    np.testing.assert_allclose(loss.item(), other_loss.item(), rtol=1e-6)
    for (_, a), (_, b) in zip(tree_flatten(grads), tree_flatten(other_grads)):
        np.testing.assert_allclose(np.array(a), np.array(b), rtol=2e-4, atol=2e-6)
