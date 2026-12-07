"""Sequential throughput experiment with isolated workers and preserved outcomes."""

import argparse
import csv
import json
import os
import random
import subprocess
import sys

import psutil

from maclab.capacity import parameter_estimate
from maclab.runtime import Run


def cases():
    rows = []

    def add(name, command, flags, **metadata):
        rows.append(
            {"name": name, "command": command, "flags": flags, "metadata": metadata}
        )

    mlp = ["--arch", "mlp", "--width", "256", "--layers", "2", "--batch", "32"]
    for label, extra in [
        ("eager", ["--no-compile"]),
        ("compiled", []),
        ("sync8", ["--sync", "8"]),
        ("bf16", ["--sync", "8", "--dtype", "bf16"]),
        ("muon", ["--sync", "8", "--optimizer", "muon"]),
    ]:
        add("mlp_" + label, "bench", mlp + extra, group="mlp")
    cnn = [
        "--arch",
        "cnn",
        "--width",
        "64",
        "--layers",
        "4",
        "--image-size",
        "32",
        "--batch",
        "32",
    ]
    for label, extra in [
        ("eager", ["--no-compile"]),
        ("compiled", []),
        ("bf16", ["--dtype", "bf16"]),
        ("muon", ["--optimizer", "muon"]),
    ]:
        add("cnn_" + label, "bench", cnn + extra, group="cnn")
    add(
        "cnn_batch128",
        "bench",
        [
            "--arch",
            "cnn",
            "--width",
            "64",
            "--layers",
            "4",
            "--image-size",
            "32",
            "--batch",
            "128",
        ],
        group="cnn",
    )
    for preset in ["small", "medium"]:
        base = ["--arch", "transformer", "--preset", preset, "--seq", "128"]
        for batch in [1, 4]:
            add(
                f"{preset}_b{batch}_fp32",
                "bench",
                base + ["--batch", str(batch)],
                group=preset,
                capacity={
                    "preset": preset,
                    "seq": 128,
                    "batch": batch,
                    "dtype": "fp32",
                },
            )
        add(
            f"{preset}_b4_bf16",
            "bench",
            base + ["--batch", "4", "--dtype", "bf16"],
            group=preset,
            capacity={"preset": preset, "seq": 128, "batch": 4, "dtype": "bf16"},
        )
        add(
            f"{preset}_b4_muon",
            "bench",
            base + ["--batch", "4", "--optimizer", "muon"],
            group=preset,
            capacity={"preset": preset, "seq": 128, "batch": 4, "dtype": "fp32"},
        )
    small = ["--arch", "transformer", "--preset", "small", "--seq", "128"]
    add(
        "small_b1_eager",
        "bench",
        small + ["--batch", "1", "--no-compile"],
        group="small",
    )
    add(
        "small_b8_fp32",
        "bench",
        small + ["--batch", "8"],
        group="small",
        capacity={"preset": "small", "seq": 128, "batch": 8, "dtype": "fp32"},
    )
    add(
        "small_b8_bf16",
        "bench",
        small + ["--batch", "8", "--dtype", "bf16"],
        group="small",
        capacity={"preset": "small", "seq": 128, "batch": 8, "dtype": "bf16"},
    )
    add(
        "small_b4_accel_fp32",
        "bench",
        small + ["--batch", "4"],
        group="small",
        tf32="1",
    )
    add(
        "large_b1_bf16",
        "bench",
        [
            "--arch",
            "transformer",
            "--preset",
            "large",
            "--seq",
            "128",
            "--batch",
            "1",
            "--dtype",
            "bf16",
            "--checkpoint",
        ],
        group="large",
        capacity={"preset": "large", "seq": 128, "batch": 1, "dtype": "bf16"},
    )
    for inner in [5, 20]:
        for tasks in [1, 4, 16]:
            add(
                f"meta_t{tasks}_k{inner}",
                "meta",
                ["--width", "64", "--tasks", str(tasks), "--inner-steps", str(inner)],
                group="meta",
            )
    add(
        "meta_loop_t4_k20",
        "meta",
        ["--width", "64", "--tasks", "4", "--inner-steps", "20", "--task-loop"],
        group="meta",
    )
    add(
        "meta_eager_t4_k5",
        "meta",
        ["--width", "64", "--tasks", "4", "--inner-steps", "5", "--no-compile"],
        group="meta",
    )
    add(
        "meta_checkpoint_t16_k20",
        "meta",
        ["--width", "64", "--tasks", "16", "--inner-steps", "20", "--checkpoint"],
        group="meta",
    )
    add("silu_1m", "kernel", ["--elements", "1048576"], group="kernel")
    for dtype in ["fp32", "bf16"]:
        add(
            "muon_matrices_" + dtype,
            "muon-kernel",
            ["--width", "256", "--matrices", "4", "--dtype", dtype],
            group="kernel",
        )
    random.Random(83).shuffle(rows)
    return rows


def run_case(case, run, args):
    meta = case["metadata"]
    capacity = meta.get("capacity")
    if capacity:
        count = parameter_estimate(capacity)
        estimated = count * (8 if capacity["dtype"] == "bf16" else 16) + 512 * 1024**2
        available = psutil.virtual_memory().available
        if estimated + 1024**3 > available:
            return {
                **case,
                "status": "skipped_headroom",
                "parameters": count,
                "estimated_bytes": estimated,
                "available_bytes": available,
            }
    if case["command"] == "bench":
        steps = args.steps
    elif case["command"] == "meta":
        steps = 32
    else:
        steps = 16
    argv = [
        sys.executable,
        "-m",
        "maclab",
        case["command"],
        *case["flags"],
        "--steps",
        str(steps),
        "--repeats",
        "5",
        "--warmup",
        "12",
        "--memory-gb",
        str(args.memory_gb),
        "--output-root",
        str(run.path / "children"),
    ]
    env = {**os.environ, "MLX_ENABLE_TF32": meta.get("tf32", "0")}
    try:
        p = subprocess.run(
            argv,
            check=False,
            capture_output=True,
            text=True,
            env=env,
            timeout=args.timeout,
        )
        stdout, stderr = p.stdout, p.stderr
        result = {
            **case,
            "status": "completed" if p.returncode == 0 else "failed",
            "returncode": p.returncode,
            "resolved_command": argv,
        }
        if p.returncode == 0:
            payload = json.loads(stdout)
            result.update(record=payload["record"], measurement=payload["result"])
    except subprocess.TimeoutExpired as exc:
        stdout, stderr = exc.stdout or b"", exc.stderr or b""
        stdout = (
            stdout.decode(errors="replace") if isinstance(stdout, bytes) else stdout
        )
        stderr = (
            stderr.decode(errors="replace") if isinstance(stderr, bytes) else stderr
        )
        result = {**case, "status": "timeout", "resolved_command": argv}
    (run.path / (case["name"] + ".stdout.log")).write_text(stdout)
    (run.path / (case["name"] + ".stderr.log")).write_text(stderr)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--memory-gb", type=float, default=4)
    args = parser.parse_args()
    if args.steps <= 0 or args.timeout <= 0 or not 0 < args.memory_gb <= 8:
        parser.error("steps and timeout must be positive; memory-gb must be in (0,8]")
    protocol = {
        **vars(args),
        "question": "What warm training/meta-learning throughput is achievable with batching, compilation, precision and Muon on this M5?",
        "owner": os.environ.get("USER"),
        "comparison": "Matched eager/compiled, precision, batch-size, optimizer and task-vectorization arms",
        "baseline": "Full FP32, MLX_ENABLE_TF32=0; AdamW for ordinary training; exact inner SGD for meta-learning",
        "primary_metrics": "Median synchronized update time, examples or tokens per second, peak MLX allocation",
        "selection": "Report every outcome; compare matched shapes, precision and semantics; no convergence winner selection",
        "data": "Four reused synthetic batches; meta uses fixed sine support/query tasks, 193 base parameters and four learned step sizes",
        "resource_limits": "Sequential isolated children, 4 GiB default MLX limit, 180 s default timeout per case, headroom skips for larger Transformers",
        "timing": "12 warmup updates for training/meta; three warmup calls for kernels; 5 timed blocks; 64 updates/block for training, 32 for meta, 16 for kernels",
        "limitations": "Excludes input generation and cold start. BF16 is pure BF16 model/state, not master-FP32 training. No real-data accuracy or time-to-quality claim.",
    }
    run = Run("throughput", protocol)
    results = []
    try:
        gate = [
            sys.executable,
            "-m",
            "maclab",
            "check",
            "--output-root",
            str(run.path / "children"),
        ]
        p = subprocess.run(
            gate, check=False, capture_output=True, text=True, timeout=args.timeout
        )
        (run.path / "gate.stdout.log").write_text(p.stdout)
        (run.path / "gate.stderr.log").write_text(p.stderr)
        if p.returncode:
            raise RuntimeError(
                "Numerical correctness gate failed; speed experiment not launched"
            )
        run.record["validation_record"] = json.loads(p.stdout)["record"]
        run.save()
        # Repeat the matched MLP baseline at the end to reveal gross throughput drift.
        ordered = [
            {
                "name": "mlp_bookend_start",
                "command": "bench",
                "flags": [
                    "--arch",
                    "mlp",
                    "--width",
                    "256",
                    "--layers",
                    "2",
                    "--batch",
                    "32",
                ],
                "metadata": {"group": "bookend"},
            },
            *cases(),
            {
                "name": "mlp_bookend_end",
                "command": "bench",
                "flags": [
                    "--arch",
                    "mlp",
                    "--width",
                    "256",
                    "--layers",
                    "2",
                    "--batch",
                    "32",
                ],
                "metadata": {"group": "bookend"},
            },
        ]
        for i, case in enumerate(ordered, 1):
            row = run_case(case, run, args)
            results.append(row)
            run.record["progress"] = results
            run.save()
            m = row.get("measurement", {})
            ms = m.get("median_update_ms", m.get("median_outer_update_ms"))
            print(
                f"{i}/{len(ordered)} {case['name']} {row['status']}"
                + (f" {ms:.3f} ms" if ms is not None else ""),
                file=sys.stderr,
                flush=True,
            )
        with (run.path / "measurements.csv").open("w") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "case",
                    "status",
                    "parameters",
                    "median_ms",
                    "examples_per_s",
                    "tokens_per_s",
                    "tasks_per_s",
                    "peak_mlx_bytes",
                    "record",
                ],
            )
            writer.writeheader()
            for row in results:
                m = row.get("measurement", {})
                writer.writerow(
                    {
                        "case": row["name"],
                        "status": row["status"],
                        "parameters": m.get("parameters", m.get("base_parameters")),
                        "median_ms": m.get(
                            "median_update_ms", m.get("median_outer_update_ms")
                        ),
                        "examples_per_s": m.get("examples_per_s"),
                        "tokens_per_s": m.get("tokens_per_s"),
                        "tasks_per_s": m.get("tasks_per_s"),
                        "peak_mlx_bytes": m.get("peak_mlx_bytes"),
                        "record": row.get("record"),
                    }
                )
        counts = {
            s: sum(r["status"] == s for r in results)
            for s in ["completed", "failed", "timeout", "skipped_headroom"]
        }
        run.finish(
            {
                "counts": counts,
                "cases": results,
                "csv": str(run.path / "measurements.csv"),
            }
        )
        return 1 if counts["failed"] + counts["timeout"] else 0
    except Exception as exc:
        run.fail(exc)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
