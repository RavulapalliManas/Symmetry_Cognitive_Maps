"""Synchronized training measurements, accumulation, and optional profiling."""

import cProfile
import math
import statistics
import time

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten, tree_map

from .models import build, data_batches, optimizer_for, parameter_count
from .runtime import set_limits


def loss_fn(model, x, y):
    return nn.losses.cross_entropy(model(x).astype(mx.float32), y, reduction="mean")


def train(config, artifact_dir=None):
    set_limits(config.get("memory_gb", 4))
    mx.random.seed(config.get("seed", 17))
    model = build(config)
    optimizer = optimizer_for(
        model,
        config.get("optimizer", "adamw"),
        config.get("lr", 0.001),
        config.get("ns_steps", 5),
    )
    state = [model.state, optimizer.state]
    data = data_batches(config)
    mx.eval(state)
    accumulation = config.get("accumulation", 1)
    # Prestack device inputs outside timing. One optimizer update consumes accumulation microbatches.
    groups = [
        (
            mx.stack([data[(i + j) % len(data)][0] for j in range(accumulation)]),
            mx.stack([data[(i + j) % len(data)][1] for j in range(accumulation)]),
        )
        for i in range(len(data))
    ]
    mx.eval(groups)
    vg = nn.value_and_grad(model, loss_fn)

    def step(xs, ys):
        total_loss, total_grad = vg(model, xs[0], ys[0])
        for i in range(1, accumulation):
            loss, grad = vg(model, xs[i], ys[i])
            total_loss = total_loss + loss
            total_grad = tree_map(lambda a, b: a + b, total_grad, grad)
        if accumulation > 1:
            total_grad = tree_map(lambda a: a / accumulation, total_grad)
        optimizer.update(model, total_grad)
        return total_loss / accumulation

    if config.get("compiled", True):
        step = mx.compile(step, inputs=state, outputs=state)
    mx.reset_peak_memory()
    t = time.perf_counter()
    loss = None
    for i in range(config.get("warmup", 3)):
        loss = step(*groups[i % len(groups)])
        mx.eval(state, loss)
    warmup_s = time.perf_counter() - t
    warmup_peak = mx.get_peak_memory()
    breakdown = None
    if config.get("breakdown"):
        # Isolated diagnostics force extra synchronization; not additive throughput attribution.
        t = time.perf_counter()
        l = loss_fn(model, *data[0])
        mx.eval(l)
        forward = time.perf_counter() - t
        t = time.perf_counter()
        l, g = vg(model, *data[0])
        mx.eval(l, g)
        backward = time.perf_counter() - t
        t = time.perf_counter()
        optimizer.update(model, g)
        mx.eval(state)
        update = time.perf_counter() - t
        breakdown = {
            "eager_forward_ms": forward * 1000,
            "eager_forward_backward_ms": backward * 1000,
            "eager_update_ms": update * 1000,
            "note": "Single diagnostic microbatch, explicit synchronization, different execution from compiled throughput.",
        }
    if config.get("capture"):
        if artifact_dir is None:
            raise ValueError("capture requires an artifact directory")
        path = artifact_dir / "training.gputrace"
        mx.metal.start_capture(str(path))
        try:
            l = step(*groups[0])
            mx.eval(state, l)
        finally:
            mx.metal.stop_capture()
    profile = cProfile.Profile() if config.get("profile") else None
    mx.reset_peak_memory()
    times, losses = [], []
    if profile:
        profile.enable()
    try:
        for repeat in range(config.get("repeats", 3)):
            t = time.perf_counter()
            for i in range(config.get("steps", 16)):
                loss = step(*groups[i % len(groups)])
                if (i + 1) % config.get("sync", 1) == 0 or i + 1 == config.get(
                    "steps", 16
                ):
                    mx.eval(state, loss)
            elapsed = time.perf_counter() - t
            value = float(loss.item())
            if not math.isfinite(value):
                raise ValueError("Training produced non-finite loss")
            times.append(elapsed / config.get("steps", 16))
            losses.append(value)
    finally:
        if profile:
            profile.disable()
            profile.dump_stats(str(artifact_dir / "python.prof"))
    median = statistics.median(times)
    batch = config.get("batch", 4)
    return {
        "parameters": parameter_count(model),
        "median_update_ms": median * 1000,
        "examples_per_s": batch * accumulation / median,
        "tokens_per_s": batch * accumulation * config.get("seq", 64) / median
        if config["arch"] == "transformer"
        else None,
        "effective_batch": batch * accumulation,
        "seconds_per_update": times,
        "losses": losses,
        "warmup_s": warmup_s,
        "warmup_peak_bytes": warmup_peak,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "optimizer_state_bytes": sum(
            v.nbytes
            for _, v in tree_flatten(optimizer.state)
            if isinstance(v, mx.array)
        ),
        "optimizer_state_dtypes": sorted(
            {
                str(v.dtype)
                for _, v in tree_flatten(optimizer.state)
                if isinstance(v, mx.array)
            }
        ),
        "breakdown": breakdown,
        "validation": "finite loss only; no convergence claim",
        "data": "four reused synthetic batches; generation and input packing excluded from timing",
        "precision": "BF16 stores model in BF16; optimizer state dtypes reported; this is not FP32-master-weight mixed precision."
        if config.get("dtype") == "bf16"
        else "FP32",
    }
