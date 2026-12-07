"""Command line entrypoint; every execution writes its resolved configuration."""

import argparse
import sys

from .runtime import Run


def positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def memory_limit(value):
    n = float(value)
    if not 0 < n <= 8:
        raise argparse.ArgumentTypeError("must be in (0, 8] GiB")
    return n


def parser():
    p = argparse.ArgumentParser(
        description="Local Apple Silicon training and meta-learning lab"
    )
    sub = p.add_subparsers(dest="command", required=True)
    for name in [
        "doctor",
        "check",
        "bench",
        "meta",
        "kernel",
        "muon-kernel",
        "capacity",
        "cuda",
    ]:
        s = sub.add_parser(name)
        s.add_argument("--output-root", help="default: this project/runs")
        s.add_argument(
            "--memory-gb",
            type=memory_limit,
            default=4,
            help="MLX allocation limit, at most 8 GiB",
        )
        if name in ["bench", "meta", "kernel", "muon-kernel", "capacity"]:
            s.add_argument("--seed", type=int, default=17)
            s.add_argument(
                "--steps",
                type=positive,
                default={"capacity": 4, "meta": 8, "muon-kernel": 8}.get(name, 16),
            )
            s.add_argument(
                "--repeats", type=positive, default=2 if name == "capacity" else 3
            )
            s.add_argument(
                "--warmup", type=positive, default=2 if name == "capacity" else 3
            )
        if name in ["bench", "meta"]:
            s.add_argument(
                "--no-compile", dest="compiled", action="store_false", default=True
            )
        if name in ["bench", "capacity"]:
            from .models import PRESETS

            s.add_argument(
                "--arch",
                choices=["transformer"]
                if name == "capacity"
                else ["mlp", "cnn", "transformer"],
                default="transformer",
            )
            s.add_argument("--preset", choices=list(PRESETS), default="tiny")
            s.add_argument(
                "--batch", type=positive, default=1 if name == "capacity" else 4
            )
            s.add_argument("--seq", type=positive, default=64)
            for key in ["width", "layers", "heads", "vocab"]:
                s.add_argument("--" + key, type=positive)
            s.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
            s.add_argument(
                "--optimizer", choices=["adamw", "sgd", "muon"], default="adamw"
            )
            s.add_argument("--checkpoint", action="store_true")
        if name == "bench":
            s.add_argument("--lr", type=float, default=0.001)
            s.add_argument("--ns-steps", type=positive, default=5)
            s.add_argument(
                "--sync",
                type=positive,
                default=1,
                help="evaluate every N optimizer updates; does not accumulate gradients",
            )
            s.add_argument(
                "--accumulation",
                type=positive,
                default=1,
                help="microbatches per optimizer update",
            )
            s.add_argument("--image-size", type=positive, default=32)
            s.add_argument("--explicit-attention", action="store_true")
            s.add_argument(
                "--profile",
                action="store_true",
                help="save Python cProfile data; adds measurement overhead",
            )
            s.add_argument(
                "--breakdown", action="store_true", help="extra eager stage diagnostics"
            )
            s.add_argument(
                "--capture",
                action="store_true",
                help="save Metal trace; launch with MTL_CAPTURE_ENABLED=1",
            )
        if name == "capacity":
            s.add_argument(
                "--presets",
                nargs="+",
                choices=list(PRESETS),
                default=["small", "medium", "large"],
            )
            s.add_argument(
                "--timeout", type=positive, default=120, help="seconds per child probe"
            )
            s.add_argument("--total-timeout", type=positive, default=360)
        if name == "meta":
            s.add_argument(
                "--problem", choices=["sine", "classification"], default="sine"
            )
            s.add_argument("--width", type=positive, default=32)
            s.add_argument("--tasks", type=positive, default=4)
            s.add_argument("--samples", type=positive, default=16)
            s.add_argument("--inner-steps", type=positive, default=5)
            s.add_argument("--outer-lr", type=float, default=0.01)
            s.add_argument(
                "--task-loop",
                action="store_true",
                help="use a Python task loop instead of vmap",
            )
            s.add_argument("--checkpoint", action="store_true")
        if name == "cuda":
            s.add_argument(
                "--backend", choices=["cumetal", "cudapple"], default="cumetal"
            )
        if name == "kernel":
            s.add_argument("--elements", type=positive, default=262144)
        if name == "muon-kernel":
            s.add_argument("--width", type=positive, default=128)
            s.add_argument("--matrices", type=positive, default=4)
            s.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
            s.add_argument("--ns-steps", type=positive, default=5)
    return p


def main():
    args = parser().parse_args()
    config = vars(args)
    run = Run(args.command, config, args.output_root)
    try:
        if args.command == "doctor":
            from .runtime import doctor

            result = doctor()
        elif args.command == "check":
            from .kernels import validate as kernel_validate
            from .meta import validate as meta_validate
            from .verification import training_checks

            result = {
                "meta": meta_validate(),
                "meta_classification": meta_validate("classification"),
                "metal_kernel": kernel_validate(),
                "training": training_checks(),
            }
        elif args.command == "bench":
            from .training import train

            result = train(config, run.path)
        elif args.command == "meta":
            from .meta import benchmark

            result = benchmark(config)
        elif args.command == "kernel":
            from .kernels import benchmark

            result = benchmark(config)
        elif args.command == "muon-kernel":
            from .kernels import muon_benchmark

            result = muon_benchmark(config)
        elif args.command == "capacity":
            from .capacity import sweep

            result = sweep(config, run.path)
        else:
            from .cuda import smoke

            result = smoke(run.path, args.backend)
        run.finish(result)
        if args.command == "cuda" and result.get("status") != "passed":
            return 2
        return 0
    except Exception as exc:
        run.fail(exc)
        print(
            f"{type(exc).__name__}: {exc}\nEvidence: {run.path / 'record.json'}",
            file=sys.stderr,
        )
        raise
