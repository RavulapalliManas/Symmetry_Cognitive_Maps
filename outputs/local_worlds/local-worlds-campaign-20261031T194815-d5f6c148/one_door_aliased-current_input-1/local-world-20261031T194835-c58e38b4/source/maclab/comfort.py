"""Finite-gradient, memory, and sustained-throughput probes for BF16 training."""

import argparse
import json
import math
import statistics
import time

import mlx.core as mx
import psutil
from mlx import nn
from mlx.utils import tree_flatten, tree_map

from .models import build, data_batches, parameter_count
from .optimizers import memory_optimizer
from .runtime import Run, command, set_limits
from .training import loss_fn


def chunked_loss(model, x, y, chunk=0):
    if not chunk:
        return loss_fn(model, x, y)
    h = model.hidden(x).reshape(-1, model.embed.weight.shape[1])
    targets = y.reshape(-1)

    total = mx.array(0.0)
    for i in range(0, h.shape[0], chunk):
        # Integer targets are a captured constant, never a differentiation input.
        def part(hidden, weight, labels=targets[i : i + chunk]):
            return nn.losses.cross_entropy(
                (hidden @ weight.T).astype(mx.float32), labels, reduction="sum"
            )

        # Explicit weight argument preserves tied output/embedding gradients.
        total = total + mx.checkpoint(part)(h[i : i + chunk], model.embed.weight)
    return total / targets.size


def setup(config, include_evaluator=False):
    set_limits(config.get("memory_gb", 6))
    mx.random.seed(config.get("seed", 17))
    mixed = config.get("precision", "mixed") == "mixed"
    if not mixed and (
        config.get("optimizer", "adamw") != "adamw" or config.get("loss_chunk", 0)
    ):
        raise ValueError("Optimizer and chunking experiments require mixed precision")
    model = build(
        {**config, "arch": "transformer", "dtype": "fp32" if mixed else "bf16"}
    )
    count = parameter_count(model)
    optimizer = memory_optimizer(
        config.get("optimizer", "adamw"),
        config["lr"],
        config.get("fallback_lr"),
        weight_decay=config.get("weight_decay"),
    )
    if mixed:
        parameters = model.trainable_parameters()
        optimizer.init(parameters)

        def functional_loss(master, x, y):
            model.update(tree_map(lambda p: p.astype(mx.bfloat16), master))
            return chunked_loss(model, x, y, config.get("loss_chunk", 0))

        vg = mx.value_and_grad(functional_loss)

        def step(master, x, y):
            loss, grads = vg(master, x, y)
            norm = mx.sqrt(
                sum(
                    mx.sum(mx.square(g.astype(mx.float32)))
                    for _, g in tree_flatten(grads)
                )
            )
            if config.get("clip", 1) > 0:
                scale = mx.minimum(1.0, config["clip"] / (norm + 1e-6))
                grads = tree_map(lambda g: g * scale, grads)
            updated = optimizer.apply_gradients(grads, master)
            return updated, loss, norm

        state = [optimizer.state]
        fn = (
            mx.compile(step, inputs=state, outputs=state)
            if config.get("compiled", True)
            else step
        )

        def update(x, y):
            nonlocal parameters
            parameters, loss, norm = fn(parameters, x, y)
            mx.eval(parameters, optimizer.state, loss, norm)
            return float(loss.item()), float(norm.item())

        def current_parameters():
            return parameters
    else:
        optimizer.init(model.trainable_parameters())
        vg = nn.value_and_grad(model, loss_fn)

        def step(x, y):
            loss, grads = vg(model, x, y)
            norm = mx.sqrt(
                sum(
                    mx.sum(mx.square(g.astype(mx.float32)))
                    for _, g in tree_flatten(grads)
                )
            )
            optimizer.update(model, grads)
            return loss, norm

        state = [model.state, optimizer.state]
        fn = (
            mx.compile(step, inputs=state, outputs=state)
            if config.get("compiled", True)
            else step
        )

        def update(x, y):
            loss, norm = fn(x, y)
            mx.eval(state, loss, norm)
            return float(loss.item()), float(norm.item())

        def current_parameters():
            return model.trainable_parameters()

    data = data_batches({**config, "arch": "transformer", "dtype": "bf16"})
    mx.eval(current_parameters(), optimizer.state, data)
    if include_evaluator:

        def evaluate(x, y):
            model.update(
                tree_map(lambda p: p.astype(mx.bfloat16), current_parameters())
            )
            return float(chunked_loss(model, x, y, config.get("loss_chunk", 0)).item())

        return update, current_parameters, optimizer, data, count, evaluate
    return update, current_parameters, optimizer, data, count


def parameters_finite(parameters):
    flag = mx.all(
        mx.stack([mx.all(mx.isfinite(p)) for _, p in tree_flatten(parameters)])
    )
    return bool(flag.item())


def probe(config, artifact_dir):
    before = {
        "available": psutil.virtual_memory().available,
        "swap_used": psutil.swap_memory().used,
        "swap_out": psutil.swap_memory().sout,
    }
    update, parameters, optimizer, data, count = setup(config)
    rows = []
    step_index = 0
    mx.reset_peak_memory()

    def one():
        nonlocal step_index
        t = time.perf_counter()
        loss, norm = update(*data[step_index % len(data)])
        elapsed = time.perf_counter() - t
        step_index += 1
        if not math.isfinite(loss) or not math.isfinite(norm):
            return {
                "step": step_index,
                "loss": loss if math.isfinite(loss) else None,
                "loss_repr": str(loss),
                "gradient_norm": norm if math.isfinite(norm) else None,
                "gradient_repr": str(norm),
                "finite": False,
                "seconds": elapsed,
            }
        return {
            "step": step_index,
            "loss": loss,
            "gradient_norm": norm,
            "finite": True,
            "seconds": elapsed,
        }

    def save():
        (artifact_dir / "observations.json").write_text(json.dumps(rows, indent=2))

    startup = time.perf_counter()
    for _ in range(config.get("warmup", 10)):
        row = one()
        rows.append({**row, "phase": "warmup"})
        save()
        if not row["finite"]:
            return {
                "status": "numerical_failure",
                "parameters": count,
                "observations": rows,
                "peak_mlx_bytes": mx.get_peak_memory(),
            }
    startup = time.perf_counter() - startup
    blocks = []
    mx.reset_peak_memory()
    for block in range(config.get("blocks", 3)):
        times = []
        start = time.perf_counter()
        while True:
            row = one()
            times.append(row["seconds"])
            rows.append({**row, "phase": "timed", "block": block})
            if not row["finite"]:
                save()
                return {
                    "status": "numerical_failure",
                    "parameters": count,
                    "observations": rows,
                    "peak_mlx_bytes": mx.get_peak_memory(),
                }
            if config.get("block_seconds", 0) > 0:
                done = time.perf_counter() - start >= config["block_seconds"]
            else:
                done = len(times) >= config.get("steps", 20)
            if done:
                break
        physical = psutil.virtual_memory()
        swap = psutil.swap_memory()
        entry = {
            "block": block,
            "steps": len(times),
            "seconds_per_update": statistics.mean(times),
            "update_min_s": min(times),
            "update_max_s": max(times),
            "last_loss": row["loss"],
            "last_gradient_norm": row["gradient_norm"],
            "available_bytes": physical.available,
            "swap_used_bytes": swap.used,
            "rss_bytes": psutil.Process().memory_info().rss,
            "peak_mlx_bytes": mx.get_peak_memory(),
            "parameters_finite": parameters_finite(parameters()),
        }
        blocks.append(entry)
        rows.append({**entry, "phase": "timed_block"})
        save()
        if not entry["parameters_finite"]:
            return {
                "status": "numerical_failure",
                "parameters": count,
                "observations": rows,
                "peak_mlx_bytes": mx.get_peak_memory(),
            }
    median = statistics.median(b["seconds_per_update"] for b in blocks)
    swap_growth = max(
        0, max(b["swap_used_bytes"] for b in blocks) - before["swap_used"]
    )
    minimum_available = min(b["available_bytes"] for b in blocks)
    drift = blocks[-1]["seconds_per_update"] / blocks[0]["seconds_per_update"]
    dtypes = sorted({str(p.dtype) for _, p in tree_flatten(parameters())})
    optimizer_dtypes = sorted(
        {
            str(p.dtype)
            for _, p in tree_flatten(optimizer.state)
            if isinstance(p, mx.array)
        }
    )
    passed = (
        minimum_available >= 1024**3 and swap_growth <= 256 * 1024**2 and drift <= 1.25
    )
    return {
        "status": "comfortable" if passed else "not_comfortable",
        "parameters": count,
        "precision": config["precision"],
        "master_parameter_dtypes": dtypes,
        "optimizer_state_dtypes": optimizer_dtypes,
        "optimizer_state_bytes": sum(
            p.nbytes
            for _, p in tree_flatten(optimizer.state)
            if isinstance(p, mx.array)
        ),
        "median_update_ms": median * 1000,
        "tokens_per_s": config["batch"] * config["seq"] / median,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "minimum_available_bytes": minimum_available,
        "swap_growth_bytes": swap_growth,
        "latency_last_over_first": drift,
        "startup_s": startup,
        "timed_seconds": sum(b["steps"] * b["seconds_per_update"] for b in blocks),
        "blocks": blocks,
        "initial_system": before,
        "observations": rows,
        "thermal_end": command(["pmset", "-g", "therm"]),
        "caveat": "Short synthetic training under current background workload; not a universal capacity or convergence result.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default="large")
    parser.add_argument("--width", type=int)
    parser.add_argument("--layers", type=int)
    parser.add_argument("--heads", type=int)
    parser.add_argument("--vocab", type=int)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seq", type=int, default=128)
    parser.add_argument("--precision", choices=["mixed", "pure-bf16"], default="mixed")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--optimizer",
        choices=[
            "adamw",
            "metal-adamw",
            "adafactor",
            "muon",
            "bf16-muon",
            "muon-only",
            "lion",
            "sgd",
            "nesterov",
        ],
        default="adamw",
    )
    parser.add_argument("--fallback-lr", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--loss-chunk", type=int, default=0)
    parser.add_argument("--clip", type=float, default=1)
    parser.add_argument("--checkpoint", action="store_true")
    parser.add_argument("--explicit-attention", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--block-seconds", type=float, default=0)
    parser.add_argument("--memory-gb", type=float, default=6)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output-root")
    args = parser.parse_args()
    config = vars(args)
    if args.precision != "mixed" and (args.optimizer != "adamw" or args.loss_chunk):
        parser.error("Optimizer and chunking experiments require mixed precision")
    if args.loss_chunk < 0:
        parser.error("loss-chunk must be nonnegative")
    if (
        min(args.batch, args.seq, args.warmup, args.blocks, args.steps) <= 0
        or args.block_seconds < 0
    ):
        parser.error("Counts must be positive and block-seconds nonnegative")
    run = Run("comfort-probe", config, args.output_root)
    try:
        result = probe(config, run.path)
        run.finish(result)
        return 0 if result["status"] == "comfortable" else 2
    except Exception as exc:
        run.fail(exc)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
