"""Run bounded checks and smoke experiments sequentially; retain every outcome."""

import argparse
import json
import subprocess
import sys

from maclab.runtime import Run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout", type=int, default=120, help="seconds per child")
    args = parser.parse_args()
    run = Run("preliminary", vars(args))
    cases = [
        ("doctor", ["doctor"]),
        ("numerical_checks", ["check"]),
        (
            "mlp_adamw",
            ["bench", "--arch", "mlp", "--batch", "32", "--sync", "4", "--steps", "4"],
        ),
        (
            "mlp_muon",
            [
                "bench",
                "--arch",
                "mlp",
                "--batch",
                "32",
                "--optimizer",
                "muon",
                "--sync",
                "4",
                "--steps",
                "4",
            ],
        ),
        (
            "cnn_muon",
            [
                "bench",
                "--arch",
                "cnn",
                "--batch",
                "4",
                "--optimizer",
                "muon",
                "--steps",
                "4",
            ],
        ),
        (
            "transformer_muon",
            [
                "bench",
                "--arch",
                "transformer",
                "--preset",
                "tiny",
                "--batch",
                "2",
                "--seq",
                "32",
                "--optimizer",
                "muon",
                "--checkpoint",
                "--steps",
                "4",
            ],
        ),
        (
            "meta",
            [
                "meta",
                "--tasks",
                "4",
                "--inner-steps",
                "5",
                "--checkpoint",
                "--steps",
                "4",
            ],
        ),
        ("custom_metal", ["kernel", "--steps", "8"]),
        (
            "muon_matrices",
            ["muon-kernel", "--width", "64", "--matrices", "4", "--steps", "4"],
        ),
        ("cuda_translation", ["cuda"]),
        ("cudapple_translation", ["cuda", "--backend", "cudapple"]),
    ]
    rows = []
    try:
        for name, command in cases:
            argv = [
                sys.executable,
                "-m",
                "maclab",
                *command,
                "--output-root",
                str(run.path / "children"),
            ]
            try:
                p = subprocess.run(
                    check=False,
                    args=argv,
                    capture_output=True,
                    text=True,
                    timeout=args.timeout,
                )
                stdout, stderr = p.stdout, p.stderr
                payload = (
                    json.loads(stdout)
                    if p.returncode in [0, 2] and stdout.strip().startswith("{")
                    else None
                )
                blocked = (
                    name == "cuda_translation"
                    and payload
                    and payload["result"].get("status") == "prerequisite_missing"
                )
                status = (
                    "blocked"
                    if blocked
                    else "passed"
                    if p.returncode == 0
                    else "failed"
                )
                row = {
                    "name": name,
                    "status": status,
                    "returncode": p.returncode,
                    "command": argv,
                    "record": payload.get("record") if payload else None,
                }
            except subprocess.TimeoutExpired as exc:
                stdout, stderr = exc.stdout or b"", exc.stderr or b""
                stdout = (
                    stdout.decode(errors="replace")
                    if isinstance(stdout, bytes)
                    else stdout
                )
                stderr = (
                    stderr.decode(errors="replace")
                    if isinstance(stderr, bytes)
                    else stderr
                )
                row = {"name": name, "status": "timeout", "command": argv}
            (run.path / f"{name}.stdout.log").write_text(stdout)
            (run.path / f"{name}.stderr.log").write_text(stderr)
            rows.append(row)
            run.record["progress"] = rows
            run.save()
            print(name, row["status"], file=sys.stderr, flush=True)
        result = {
            "outcomes": rows,
            "passed": sum(x["status"] == "passed" for x in rows),
            "blocked": sum(x["status"] == "blocked" for x in rows),
            "failed": sum(x["status"] in ["failed", "timeout"] for x in rows),
            "note": "Synthetic capability checks and warm throughput; not real-data training or a hardware maximum.",
        }
        run.finish(result)
        return 1 if result["failed"] else 0
    except Exception as exc:
        run.fail(exc)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
