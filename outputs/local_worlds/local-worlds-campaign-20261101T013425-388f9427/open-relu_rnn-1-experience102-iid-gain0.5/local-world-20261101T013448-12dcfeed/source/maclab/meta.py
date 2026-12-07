"""Differentiable inner SGD and learned per-tensor step sizes on sine tasks.

This is a capability/throughput test, not a proposed credit assignment method.
"""

import math
import statistics
import time
from itertools import pairwise

import mlx.core as mx
import numpy as np
from mlx import nn

from .runtime import set_limits


def make_problem(width=32, tasks=4, samples=16, seed=17, problem="sine"):
    rng = np.random.default_rng(seed)
    if problem == "classification":
        dimensions = [128, width, width, 16]
        arrays = []
        for inputs, outputs in pairwise(dimensions):
            arrays.extend(
                [
                    rng.normal(0, inputs**-0.5, (inputs, outputs)).astype("float32"),
                    np.zeros(outputs, "float32"),
                ]
            )
        sx = rng.normal(size=(tasks, samples, 128)).astype("float32")
        qx = rng.normal(size=(tasks, samples, 128)).astype("float32")
        teachers = rng.normal(size=(tasks, 128, 16)).astype("float32")
        sy = np.eye(16, dtype="float32")[np.argmax(sx @ teachers, axis=-1)]
        qy = np.eye(16, dtype="float32")[np.argmax(qx @ teachers, axis=-1)]
        return (
            [mx.array(a) for a in arrays],
            mx.full((len(arrays),), -3.0),
            [mx.array(a) for a in [sx, sy, qx, qy]],
        )
    arrays = [
        rng.normal(0, 0.2, (1, width)).astype("float32"),
        np.zeros(width, "float32"),
        rng.normal(0, 0.2, (width, 1)).astype("float32"),
        np.zeros(1, "float32"),
    ]
    sx = rng.uniform(-3, 3, (tasks, samples, 1)).astype("float32")
    qx = rng.uniform(-3, 3, (tasks, samples, 1)).astype("float32")
    amplitude = rng.uniform(0.3, 2, (tasks, 1, 1)).astype("float32")
    phase = rng.uniform(-1, 1, (tasks, 1, 1)).astype("float32")
    sy = amplitude * np.sin(sx + phase)
    qy = amplitude * np.sin(qx + phase)
    return (
        [mx.array(a) for a in arrays],
        mx.full((4,), -3.0),
        [mx.array(a) for a in [sx, sy, qx, qy]],
    )


def predict(p, x):
    for i in range(0, len(p), 2):
        x = x @ p[i] + p[i + 1]
        if i + 2 < len(p):
            x = mx.tanh(x)
    return x


def inner_loss(p, x, y):
    return mx.mean((predict(p, x) - y) ** 2)


def classification_loss(p, x, y):
    return -mx.mean(
        mx.sum(mx.stop_gradient(y) * nn.log_softmax(predict(p, x)), axis=-1)
    )


def make_objective(inner_steps=5, vectorized=True, checkpoint=False, problem="sine"):
    loss_function = classification_loss if problem == "classification" else inner_loss
    grad = mx.grad(loss_function)

    def update(p, log_lr, x, y):
        g = grad(p, x, y)
        return [w - mx.exp(log_lr[i]) * g[i] for i, w in enumerate(p)]

    update_fn = mx.checkpoint(update) if checkpoint else update

    def one_task(p, log_lr, sx, sy, qx, qy):
        for _ in range(inner_steps):
            p = update_fn(p, log_lr, sx, sy)
        return loss_function(p, qx, qy)

    mapped = mx.vmap(one_task, in_axes=(None, None, 0, 0, 0, 0))

    def objective(p, log_lr, sx, sy, qx, qy):
        if vectorized:
            return mapped(p, log_lr, sx, sy, qx, qy).mean()
        return mx.stack(
            [
                one_task(p, log_lr, sx[i], sy[i], qx[i], qy[i])
                for i in range(sx.shape[0])
            ]
        ).mean()

    return objective


def validate(problem="sine"):
    import torch

    p, lr, data = make_problem(width=4, tasks=2, samples=6, problem=problem)
    objective = make_objective(inner_steps=3, problem=problem)
    value, gradient = mx.value_and_grad(objective, argnums=1)(p, lr, *data)
    mx.eval(value, gradient)
    tp = [torch.tensor(np.array(a), dtype=torch.float64, requires_grad=True) for a in p]
    tlr = torch.tensor(np.array(lr), dtype=torch.float64, requires_grad=True)
    td = [
        torch.tensor(
            np.array(a),
            dtype=torch.int64
            if np.issubdtype(np.array(a).dtype, np.integer)
            else torch.float64,
        )
        for a in data
    ]
    losses = []
    for j in range(td[0].shape[0]):
        params = tp

        def loss_fn(parameters, x, y):
            for i in range(0, len(parameters), 2):
                x = x @ parameters[i] + parameters[i + 1]
                if i + 2 < len(parameters):
                    x = torch.tanh(x)
            if problem == "classification":
                return torch.nn.functional.cross_entropy(x, y)
            return ((x - y) ** 2).mean()

        for _ in range(3):
            loss = loss_fn(params, td[0][j], td[1][j])
            grads = torch.autograd.grad(loss, params, create_graph=True)
            params = [
                w - tlr[i].exp() * g for i, (w, g) in enumerate(zip(params, grads))
            ]
        losses.append(loss_fn(params, td[2][j], td[3][j]))
    reference = torch.stack(losses).mean()
    refgrad = torch.autograd.grad(reference, tlr)[0].detach().numpy()
    actual = np.array(gradient)
    np.testing.assert_allclose(
        float(value.item()), reference.item(), rtol=2e-5, atol=2e-6
    )
    np.testing.assert_allclose(actual, refgrad, rtol=2e-4, atol=2e-6)
    fd = []
    for i in range(lr.size):
        delta = np.zeros(lr.size, "float32")
        delta[i] = 0.01
        plus = objective(p, lr + mx.array(delta), *data).item()
        minus = objective(p, lr - mx.array(delta), *data).item()
        fd.append((plus - minus) / 0.02)
    np.testing.assert_allclose(actual, fd, rtol=0.02, atol=3e-5)
    for compiled, vectorized, checkpoint in [
        (True, True, False),
        (False, False, False),
        (True, True, True),
    ]:
        fn = mx.value_and_grad(
            make_objective(3, vectorized, checkpoint, problem), argnums=1
        )
        if compiled:
            fn = mx.compile(fn)
        loss, g = fn(p, lr, *data)
        mx.eval(loss, g)
        np.testing.assert_allclose(np.array(g), actual, rtol=2e-4, atol=2e-6)
    return {
        "passed": True,
        "problem": problem,
        "pytorch_float64_max_gradient_error": float(np.max(np.abs(actual - refgrad))),
        "finite_difference_max_error": float(np.max(np.abs(actual - np.array(fd)))),
        "paths": [
            "eager vmap",
            "compiled vmap",
            "eager task loop",
            "compiled vmap + checkpoint",
        ],
        "note": "Exact differentiation through three inner updates; tanh/matmul and this problem's loss only.",
    }


def benchmark(config):
    set_limits(config.get("memory_gb", 4))
    p, lr, data = make_problem(
        config.get("width") or 32,
        config.get("tasks", 4),
        config.get("samples", 16),
        config.get("seed", 17),
        config.get("problem", "sine"),
    )
    objective = make_objective(
        config.get("inner_steps", 5),
        not config.get("task_loop", False),
        config.get("checkpoint", False),
        config.get("problem", "sine"),
    )
    gradient_fn = mx.value_and_grad(objective, argnums=1)
    if config.get("compiled", True):
        gradient_fn = mx.compile(gradient_fn)
    mx.eval(p, lr, data)

    def step():
        nonlocal lr
        loss, g = gradient_fn(p, lr, *data)
        # Learn per-tensor learning rates; clip log rates to avoid explosive smoke tests.
        lr = mx.clip(lr - config.get("outer_lr", 0.01) * g, -8, 0)
        mx.eval(lr, loss, g)
        return float(loss.item())

    mx.reset_peak_memory()
    t = time.perf_counter()
    for _ in range(config.get("warmup", 3)):
        step()
    warm = time.perf_counter() - t
    mx.reset_peak_memory()
    timings, losses = [], []
    for _ in range(config.get("repeats", 3)):
        t = time.perf_counter()
        for _ in range(config.get("steps", 8)):
            loss = step()
        timings.append((time.perf_counter() - t) / config.get("steps", 8))
        losses.append(loss)
    if not all(math.isfinite(v) for v in losses):
        raise ValueError("Non-finite outer loss")
    median = statistics.median(timings)
    return {
        "base_parameters": sum(a.size for a in p),
        "meta_parameters": lr.size,
        "median_outer_update_ms": median * 1000,
        "tasks_per_s": config.get("tasks", 4) / median,
        "seconds_per_outer_update": timings,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "warmup_s": warm,
        "outer_losses": losses,
        "learned_step_sizes": np.array(mx.exp(lr)).tolist(),
        "problem": config.get("problem", "sine"),
        "protocol": "Synthetic support/query tasks; fixed task batch; learned per-tensor step sizes; exact unrolled gradients. No generalization claim.",
    }
