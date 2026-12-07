"""Find a conditional BF16 comfort boundary with fixed resource/stability criteria."""

import json
import subprocess
import sys
import time

import psutil

from maclab.capacity import parameter_estimate
from maclab.runtime import Run

GIB = 1024**3
MIB = 1024**2


def launch(
    run,
    label,
    shape,
    batch=1,
    seconds=0,
    seed=17,
    optimizer="adamw",
    lr=1e-4,
    fallback_lr=None,
    loss_chunk=0,
    weight_decay=None,
):
    config = {
        **shape,
        "batch": batch,
        "seq": 128,
        "precision": "mixed",
        "lr": lr,
        "optimizer": optimizer,
        "fallback_lr": fallback_lr,
        "loss_chunk": loss_chunk,
        "weight_decay": weight_decay,
        "clip": 1,
        "memory_gb": 6,
        "seed": seed,
        "checkpoint": True,
    }
    estimate = parameter_estimate(config)
    argv = [
        sys.executable,
        "-m",
        "maclab.comfort",
        "--precision",
        "mixed",
        "--preset",
        shape["preset"],
        "--batch",
        str(batch),
        "--seq",
        "128",
        "--lr",
        str(lr),
        "--optimizer",
        optimizer,
        "--loss-chunk",
        str(loss_chunk),
        "--clip",
        "1",
        "--checkpoint",
        "--memory-gb",
        "6",
        "--seed",
        str(seed),
        "--warmup",
        "10",
        "--output-root",
        str(run.path / "children"),
    ]
    if fallback_lr is not None:
        argv.extend(["--fallback-lr", str(fallback_lr)])
    if weight_decay is not None:
        argv.extend(["--weight-decay", str(weight_decay)])
    for key in ["width", "layers", "heads", "vocab"]:
        if key in shape:
            argv.extend(["--" + key, str(shape[key])])
    argv += (
        ["--blocks", "6", "--block-seconds", str(seconds), "--steps", "20"]
        if seconds
        else ["--blocks", "3", "--steps", "20"]
    )
    existing_records = set((run.path / "children").glob("comfort-probe-*/record.json"))
    before = psutil.swap_memory().used
    monitor = []
    stop_reason = None
    low_samples = 0
    stdout_path = run.path / (label + ".stdout.log")
    stderr_path = run.path / (label + ".stderr.log")
    print("START", label, estimate, "parameters", flush=True, file=sys.stderr)
    start = time.monotonic()
    with stdout_path.open("w") as out, stderr_path.open("w") as err:
        p = subprocess.Popen(argv, stdout=out, stderr=err)
        while p.poll() is None:
            vm = psutil.virtual_memory()
            swap = psutil.swap_memory()
            sample = {
                "elapsed_s": time.monotonic() - start,
                "available_bytes": vm.available,
                "swap_used_bytes": swap.used,
            }
            monitor.append(sample)
            low_samples = low_samples + 1 if vm.available < 512 * MIB else 0
            if low_samples >= 2:
                stop_reason = "Available RAM below 512 MiB for two consecutive samples"
            elif swap.used - before > 512 * MIB:
                stop_reason = (
                    "Additional system swap exceeded the fixed 512 MiB hard stop"
                )
            elif time.monotonic() - start > (200 if seconds else 120):
                stop_reason = "Fixed child wall-clock limit exceeded"
            if stop_reason:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=10)
                break
            time.sleep(0.5)
        p.wait(timeout=10)
    (run.path / (label + ".monitor.json")).write_text(json.dumps(monitor, indent=2))
    result = {
        "label": label,
        "config": config,
        "parameters": estimate,
        "command": argv,
        "returncode": p.returncode,
        "monitor": str(run.path / (label + ".monitor.json")),
        "status": "stopped" if stop_reason else "worker_failed",
        "stop_reason": stop_reason,
        "duration_s": time.monotonic() - start,
    }
    text = stdout_path.read_text()
    if text.strip().startswith("{"):
        payload = json.loads(text)
        result.update(record=payload["record"], measurement=payload["result"])
        if not stop_reason:
            result["status"] = payload["result"]["status"]
    if "record" not in result:
        new_records = (
            set((run.path / "children").glob("comfort-probe-*/record.json"))
            - existing_records
        )
        if len(new_records) == 1:
            child_record = new_records.pop()
            result["record"] = str(child_record)
            if stop_reason:
                child = json.loads(child_record.read_text())
                child["status"] = "stopped"
                child["parent_termination"] = {
                    "reason": stop_reason,
                    "returncode": p.returncode,
                    "parent_record": str(run.path / "record.json"),
                }
                child_record.write_text(json.dumps(child, indent=2))
    # Include parent observations throughout compilation, warmup, and execution.
    if monitor:
        result["minimum_available_bytes"] = min(s["available_bytes"] for s in monitor)
        result["swap_growth_bytes"] = max(
            0, max(s["swap_used_bytes"] for s in monitor) - before
        )
        if result["status"] == "comfortable" and (
            result["minimum_available_bytes"] < GIB
            or result["swap_growth_bytes"] > 256 * MIB
        ):
            result["status"] = "not_comfortable"
            result["parent_resource_check"] = (
                "Parent samples failed the same 1 GiB / 256 MiB comfort criteria"
            )
    print("END", label, result["status"], flush=True, file=sys.stderr)
    run.record.setdefault("progress", []).append(result)
    run.save()
    return result


def main():
    protocol = {
        "question": "Largest comfortable ordinary BF16 Transformer training configuration on this currently loaded M5",
        "precision": "BF16 forward/backward computation with FP32 master parameters, gradients, and AdamW moments",
        "optimizer": "AdamW lr=1e-4, weight_decay=0.01, global gradient clipping at norm 1; fixed for every scale",
        "model": "Stock maclab pre-norm causal Transformer, tied token embedding/head, checkpointed blocks; sequence 128",
        "data": "Four fixed synthetic resident batches, seed 17; confirmations also use seed 29",
        "screen": "10 warmup updates + three blocks of 20 complete updates at batch 1",
        "confirm": "Six blocks of at least 20 seconds each (120 timed seconds), plus warmup; then batch 4 stress check",
        "comfortable": "Finite loss, gradient norm and parameters; at least 1 GiB available system RAM; at most 256 MiB additional system swap; last/first block latency <=1.25",
        "hard_stops": "6 GiB MLX allocation limit; <512 MiB available RAM at two 0.5 s samples; >512 MiB new swap; 120 s screen or 200 s confirm worker deadline",
        "search": "Ascending preset screens until first non-comfortable result; up to three depth refinements inside parameter bracket; confirm descending screened successes until one passes",
        "interpretation": "Conditional comfort boundary, not hardware maximum; global memory/swap can be affected by background apps; no dataset-quality or meta-learning capacity claim",
    }
    run = Run("comfort-sweep", protocol)
    grid = [
        {"preset": "small"},
        {"preset": "medium"},
        {"preset": "large", "layers": 6},
        {"preset": "large"},
        {"preset": "large", "layers": 18},
        {"preset": "large", "layers": 24},
        {"preset": "xl"},
        {"preset": "stretch"},
    ]
    rows = []
    comfortable = []
    upper = None
    try:
        for i, shape in enumerate(grid):
            row = launch(run, f"screen-{i}", shape)
            rows.append(row)
            if row["status"] == "comfortable":
                comfortable.append(row)
            else:
                upper = row
                break
        # Refine using 768-wide models, preserving all tested failures and fixed settings.
        for i in range(3):
            if not comfortable or upper is None:
                break
            lower = max(comfortable, key=lambda r: r["parameters"])
            target = (lower["parameters"] + upper["parameters"]) // 2
            base = 32768 * 768 + 128 * 768 + 2 * 768
            depth = round((target - base) / (12 * 768 * 768 + 9 * 768))
            shape = {"preset": "large", "layers": max(1, depth)}
            count = parameter_estimate({**shape, "seq": 128})
            if not lower["parameters"] < count < upper["parameters"]:
                break
            row = launch(run, f"refine-{i}", shape)
            rows.append(row)
            if row["status"] == "comfortable":
                comfortable.append(row)
            else:
                upper = row
        confirmations = []
        winner = None
        validation = None
        batch4 = None
        for i, row in enumerate(
            sorted(comfortable, key=lambda r: r["parameters"], reverse=True)
        ):
            shape = {
                k: row["config"][k]
                for k in ["preset", "width", "layers", "heads", "vocab"]
                if k in row["config"]
            }
            confirmed = launch(run, f"confirm-{i}", shape, seconds=20)
            confirmations.append(confirmed)
            if confirmed["status"] != "comfortable":
                continue
            second = launch(run, f"confirm-{i}-second-seed", shape, seconds=20, seed=29)
            confirmations.append(second)
            if second["status"] == "comfortable":
                winner = confirmed
                validation = second
                batch4 = launch(run, "batch4", shape, batch=4)
                break
        result = {
            "screens": rows,
            "confirmations": confirmations,
            "largest_confirmed": winner,
            "second_seed": validation,
            "batch4": batch4,
            "next_boundary": upper,
            "qualification": "Use the largest confirmed result only if the second-seed confirmation also passes. Screens are not sustained confirmations.",
        }
        run.finish(result)
        return 0
    except Exception as exc:
        run.fail(exc)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
