"""Isolated capacity probes with timeouts, memory limits, and preserved failures."""

import json
import subprocess
import sys
import time

import psutil

from .models import dimensions


def parameter_estimate(config):
    d = dimensions(config)
    w = d["width"]
    return (
        d["vocab"] * w
        + config.get("seq", 64) * w
        + d["layers"] * (12 * w * w + 9 * w)
        + 2 * w
    )


def sweep(config, artifact_dir):
    rows = []
    total_start = time.monotonic()
    for preset in config.get("presets", ["small", "medium", "large"]):
        if time.monotonic() - total_start > config.get("total_timeout", 360):
            rows.append(
                {
                    "preset": preset,
                    "status": "not_run",
                    "reason": "total sweep time limit reached",
                }
            )
            continue
        c = {**config, "preset": preset, "arch": "transformer"}
        count = parameter_estimate(c)
        # Conservative planning estimate, not an allocator prediction or a hardware ceiling.
        estimated = (
            count * (16 if config.get("dtype", "fp32") == "fp32" else 8) + 512 * 1024**2
        )
        available = psutil.virtual_memory().available
        if estimated + 1024**3 > available:
            rows.append(
                {
                    "preset": preset,
                    "parameters": count,
                    "status": "skipped_headroom",
                    "estimated_bytes": estimated,
                    "available_bytes": available,
                    "reason": "Estimated model state plus 512 MiB scratch and 1 GiB system reserve exceeds currently available RAM.",
                }
            )
            continue
        if estimated > config.get("memory_gb", 4) * 1024**3:
            rows.append(
                {
                    "preset": preset,
                    "parameters": count,
                    "status": "skipped_limit",
                    "estimated_bytes": estimated,
                    "reason": "Planning estimate exceeds configured MLX allocation limit.",
                }
            )
            continue
        argv = [
            sys.executable,
            "-m",
            "maclab",
            "bench",
            "--arch",
            "transformer",
            "--preset",
            preset,
            "--batch",
            str(config.get("batch", 1)),
            "--seq",
            str(config.get("seq", 64)),
            "--optimizer",
            config.get("optimizer", "adamw"),
            "--dtype",
            config.get("dtype", "fp32"),
            "--steps",
            str(config.get("steps", 4)),
            "--warmup",
            str(config.get("warmup", 2)),
            "--repeats",
            str(config.get("repeats", 2)),
            "--sync",
            "1",
            "--seed",
            str(config.get("seed", 17)),
            "--memory-gb",
            str(config.get("memory_gb", 4)),
            "--output-root",
            str(artifact_dir / "children"),
        ]
        if config.get("checkpoint"):
            argv.append("--checkpoint")
        for key in ["width", "layers", "heads", "vocab"]:
            if config.get(key) is not None:
                argv.extend(["--" + key, str(config[key])])
        try:
            p = subprocess.run(
                check=False,
                args=argv,
                capture_output=True,
                text=True,
                timeout=max(
                    1,
                    min(
                        config.get("timeout", 120),
                        config.get("total_timeout", 360)
                        - (time.monotonic() - total_start),
                    ),
                ),
            )
            row = {
                "preset": preset,
                "parameters": count,
                "returncode": p.returncode,
                "status": "completed" if p.returncode == 0 else "failed",
                "command": argv,
            }
            stdout, stderr = p.stdout, p.stderr
            if p.returncode == 0:
                row["measurement"] = json.loads(stdout)["result"]
        except subprocess.TimeoutExpired as exc:
            row = {
                "preset": preset,
                "parameters": count,
                "status": "timeout",
                "command": argv,
            }
            stdout, stderr = exc.stdout or b"", exc.stderr or b""
            stdout = (
                stdout.decode(errors="replace") if isinstance(stdout, bytes) else stdout
            )
            stderr = (
                stderr.decode(errors="replace") if isinstance(stderr, bytes) else stderr
            )
        (artifact_dir / f"{preset}.stdout.log").write_text(stdout)
        (artifact_dir / f"{preset}.stderr.log").write_text(stderr)
        rows.append(row)
        (artifact_dir / "progress.json").write_text(json.dumps(rows, indent=2))
    complete = [x for x in rows if x["status"] == "completed"]
    return {
        "probes": rows,
        "largest_completed_parameters": max(
            (x["parameters"] for x in complete), default=None
        ),
        "note": "Largest completed probe is a lower bound for this configuration, not the maximum hardware capacity. Skips are resource limits, not OOM evidence.",
    }
