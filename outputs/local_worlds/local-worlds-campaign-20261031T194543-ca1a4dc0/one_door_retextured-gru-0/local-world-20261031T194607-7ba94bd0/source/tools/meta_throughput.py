"""Throughput extension for a 102,928-parameter differentiable base learner."""

import argparse
import json
import random
import subprocess
import sys

from maclab.runtime import Run
from tools.throughput import run_case


def main():
    args = argparse.Namespace(steps=64, timeout=180, memory_gb=4)
    run = Run(
        "meta-throughput",
        {
            "question": "How do task batching and checkpointing affect exact meta-gradient throughput for a roughly 100k-parameter base learner?",
            "baseline": "Compiled full-FP32 inner SGD and outer gradient of six log step sizes; tasks share an initialization and have independent inner updates",
            "data": "Synthetic task-specific linear-teacher labels, one-hot support/query targets; 16 support and 16 query examples per task",
            "architecture": "128 -> 256 -> 256 -> 16, tanh, 102928 base parameters; no real-data generalization claim",
            "timing": "12 warmup updates; five blocks of 32 complete outer updates; compilation excluded from timed blocks",
            "selection": "Report all arms, failures and timing blocks; no accuracy-based selection",
            "limits": "Sequential children, 4 GiB MLX allocation cap, 180 seconds per child",
            "relationship": "Extension to the earlier throughput run, whose sine learner had only 193 base parameters",
        },
    )
    try:
        p = subprocess.run(
            [
                sys.executable,
                "-m",
                "maclab",
                "check",
                "--output-root",
                str(run.path / "children"),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
        )
        (run.path / "gate.stdout.log").write_text(p.stdout)
        (run.path / "gate.stderr.log").write_text(p.stderr)
        if p.returncode:
            raise RuntimeError("Exact meta-gradient reference checks failed")
        run.record["validation_record"] = json.loads(p.stdout)["record"]
        run.save()
        cases = []
        for inner in [5, 20]:
            for tasks in [1, 4, 8]:
                cases.append((f"mlp_meta_t{tasks}_k{inner}", tasks, inner, []))
        cases.extend(
            [
                ("mlp_meta_loop_t4_k5", 4, 5, ["--task-loop"]),
                ("mlp_meta_checkpoint_t8_k20", 8, 20, ["--checkpoint"]),
            ]
        )
        random.Random(91).shuffle(cases)
        rows = []
        for name, tasks, inner, extra in cases:
            case = {
                "name": name,
                "command": "meta",
                "flags": [
                    "--problem",
                    "classification",
                    "--width",
                    "256",
                    "--tasks",
                    str(tasks),
                    "--inner-steps",
                    str(inner),
                    "--samples",
                    "16",
                    *extra,
                ],
                "metadata": {"group": "meta_mlp", "tasks": tasks, "inner_steps": inner},
            }
            row = run_case(case, run, args)
            rows.append(row)
            run.record["progress"] = rows
            run.save()
            print(
                name,
                row["status"],
                row.get("measurement", {}).get("median_outer_update_ms"),
                file=sys.stderr,
                flush=True,
            )
        counts = {
            s: sum(r["status"] == s for r in rows)
            for s in ["completed", "failed", "timeout", "skipped_headroom"]
        }
        run.finish({"counts": counts, "cases": rows})
        return 1 if counts["failed"] + counts["timeout"] else 0
    except Exception as exc:
        run.fail(exc)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
