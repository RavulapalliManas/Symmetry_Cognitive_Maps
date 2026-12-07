"""Three-seed MNIST optimizer comparison; select on validation, then score test."""

import argparse
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import psutil

from maclab.mnist import prepare
from maclab.runtime import ROOT, Run, artifact_path


def launch(run, label, argv, kind):
    stdout = run.path / f"{label}.stdout.log"
    stderr = run.path / f"{label}.stderr.log"
    records_dir = run.path / "children"
    previous = set(records_dir.glob(f"{kind}-*/record.json"))
    argv += ["--output-root", str(records_dir)]
    before = psutil.swap_memory().used
    samples, stop, low = [], None, 0
    start = time.monotonic()
    print("START", label, flush=True)
    with stdout.open("w") as out, stderr.open("w") as err:
        child = subprocess.Popen(argv, stdout=out, stderr=err)
        while child.poll() is None:
            available, swap = (
                psutil.virtual_memory().available,
                psutil.swap_memory().used,
            )
            samples.append(
                {
                    "elapsed_s": time.monotonic() - start,
                    "available_bytes": available,
                    "swap_bytes": swap,
                }
            )
            low = low + 1 if available < 512 * 1024**2 else 0
            if low >= 2:
                stop = "Available RAM below512MiB for two samples"
            elif swap - before > 512 * 1024**2:
                stop = "Additional swap exceeded512MiB"
            elif time.monotonic() - start > 180:
                stop = "Fixed180second worker timeout"
            if stop:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=10)
                break
            time.sleep(0.5)
        child.wait(timeout=10)
    (run.path / f"{label}.monitor.json").write_text(json.dumps(samples, indent=2))
    row = {
        "label": label,
        "command": argv,
        "returncode": child.returncode,
        "status": "stopped" if stop else "failed",
        "stop_reason": stop,
        "duration_s": time.monotonic() - start,
        "minimum_available_bytes": min(x["available_bytes"] for x in samples)
        if samples
        else None,
        "swap_growth_bytes": max(0, max(x["swap_bytes"] for x in samples) - before)
        if samples
        else None,
    }
    new = set(records_dir.glob(f"{kind}-*/record.json")) - previous
    if len(new) == 1:
        record_path = new.pop()
        row["record"] = str(record_path)
        record = json.loads(record_path.read_text())
        if stop:
            record.update(
                status="stopped",
                parent_termination={
                    "reason": stop,
                    "parent_record": str(run.path / "record.json"),
                },
            )
            record_path.write_text(json.dumps(record, indent=2))
        elif record["status"] == "completed" and child.returncode == 0:
            row.update(
                status="completed", result=record["result"], config=record["config"]
            )
    run.record.setdefault("progress", []).append(row)
    run.save()
    print(
        "END",
        label,
        row["status"],
        row.get("result", {}).get("validation", row.get("result", {}).get("test")),
        flush=True,
    )
    return row


def precision_audit(parent_path):
    parent = json.loads(artifact_path(parent_path).read_text())
    if parent["status"] != "completed":
        raise ValueError("MNIST comparison must finish before the precision audit")
    reference = next(
        x
        for x in parent["result"]["selected_test_results"]
        if x["optimizer"] == "adamw" and x["precision"] == "fp32"
    )
    lr = reference["lr"]
    training = [
        x
        for x in parent["progress"]
        if x["label"].startswith("train-")
        and x["status"] == "completed"
        and x["config"]["optimizer"] == "adamw"
        and x["config"]["precision"] == "mixed"
        and x["config"]["lr"] == lr
    ]
    run = Run(
        "mnist-precision",
        {
            "question": "Does BF16 compute retain MNIST test accuracy with the same LR as the FP32 reference?",
            "parent_record": str(Path(parent_path).resolve()),
            "reason": "The selected BF16 LR may differ from the fixed FP32 reference. Match LR rather than attributing tuning differences to precision.",
            "selection": f"Fixed AdamW LR{lr} to match FP32, same seeds17/29/43, architecture, data order,3epochs,batch128,FP32masters/state; no additional training/tuning. Score the existing BF16 checkpoints once each; FP32 scores reused.",
            "scope": "Supplementary precision check, independent of which method won the main test comparison; do not change original selection or outcomes.",
            "reference_test_records": reference["test_records"],
            "training_records": [x["record"] for x in training],
        },
    )
    try:
        if len(training) != 3 or reference["test_completed"] != 3:
            raise ValueError("Need all three matched training and reference test seeds")
        scores, reused, attempts = [], [], 0
        for row in training:
            config = {
                **row["config"],
                "checkpoint": row["result"]["checkpoint"],
                "checkpoint_sha256": row["result"]["checkpoint_sha256"],
            }
            path = run.path / f"matched-s{config['seed']}.json"
            path.write_text(json.dumps(config, indent=2))
            existing = next(
                (
                    x
                    for x in parent["progress"]
                    if x["label"].startswith("test-")
                    and x["status"] == "completed"
                    and x["config"]["optimizer"] == "adamw"
                    and x["config"]["precision"] == "mixed"
                    and x["config"]["lr"] == lr
                    and x["config"]["seed"] == config["seed"]
                ),
                None,
            )
            if existing:
                outcome = existing
                reused.append(existing["record"])
            else:
                attempts += 1
                outcome = launch(
                    run,
                    f"matched-bf16-s{config['seed']}",
                    [
                        sys.executable,
                        "-m",
                        "maclab.mnist",
                        "--data-dir",
                        config["data_dir"],
                        "--test-config",
                        str(path),
                    ],
                    "mnist-test",
                )
            if outcome["status"] != "completed":
                raise RuntimeError("Matched precision test worker failed")
            scores.append(outcome["result"]["test"]["accuracy"])
        mean = statistics.mean(scores)
        run.finish(
            {
                "bf16_test_accuracies": scores,
                "mean_bf16_accuracy": mean,
                "mean_fp32_accuracy": reference["mean_test_accuracy"],
                "difference_percentage_points": (mean - reference["mean_test_accuracy"])
                * 100,
                "matched_bf16_update_ms": statistics.mean(
                    x["result"]["steady_update_ms"] for x in training
                ),
                "matched_fp32_update_ms": reference["mean_update_ms"],
                "test_attempts": attempts,
                "reused_test_records": reused,
                "scope": "Three seeds on the same10k test images, not proof of precision equivalence for other tasks.",
            }
        )
    except Exception as exc:
        run.fail(exc)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--precision-parent")
    parser.add_argument("--muon-only-study", action="store_true")
    args = parser.parse_args()
    if args.precision_parent:
        return precision_audit(args.precision_parent)
    protocol = {
        "question": "Do the memory-efficient BF16 optimizers learn real MNIST digits on this M5, and what is the speed/memory/accuracy trade-off?",
        "model": "105866 parameter CNN: padded3x3 conv1->16, maxpool2, conv16->32, maxpool2, flatten1568->64 ReLU,64->10; NHWC; no dropout or augmentation",
        "data": "Canonical MNIST files from CVDF mirror; MD5 checked, SHA256 recorded; official60000 train split into55000train/5000validation, stratified500validation per digit using fixed seed20261025; official10000test scored only after LR selection",
        "training": "3complete epochs (165000examples), batch128 with masked padding on last batch, identical per-seed initialization/order across arms; FP32 master/optimizer states, BF16 compute except FP32 reference; global gradient clipping1, weight_decay.01; stock MLX AdamW has bias_correction=False",
        "arms": [
            {"optimizer": "adamw", "precision": "mixed", "lrs": [0.001, 0.003]},
            {"optimizer": "adafactor", "precision": "mixed", "lrs": [0.001, 0.003]},
            {"optimizer": "bf16-muon", "precision": "mixed", "lrs": [0.01, 0.03]},
            {"optimizer": "adamw", "precision": "fp32", "lrs": [0.001]},
        ],
        "muon": "Convolutional weights and hidden dense weight use stock MLX Muon with BF16 Newton-Schulz; output head/biases use AdamW at fixed.001. Keep stock MLX convolution flattening/scale/decay conventions.",
        "seeds": [17, 29, 43],
        "selection": "Select each optimizer/precision LR by mean final validation accuracy over all3seeds; ties lower mean validation CE then lower LR. Only complete finite3seed groups are eligible. Save every checkpoint, then score selected3checkpoints once each on officialtest. No epoch/checkpoint selection; finalepoch only.",
        "metrics": "Final test correct/10000 and mean/sampleSD/range across seeds; validation curves; device-synchronized median update latency excluding first10 actual updates (no extra warmup training), nominalbatch images/s; actualepoch walltime includes gather and training compilation, excludes validation; total MLX peak and optimizerstate bytes",
        "acceptance": "Finite loss/norm throughout and FP32 masters/states; declining final validation loss vs initial in allseeds. Practical comparison margin0.3percentagepoints vs selectedBF16AdamW mean testaccuracy is descriptive, not a statistical noninferiority claim.",
        "resources": "One GPU worker at a time;4GiB MLX allocation limit/cache128MiB; parent0.5second samples; stop ifavailable<512MiB twice, new swap>512MiB, orworker180seconds. No closing user applications.",
    }
    if args.muon_only_study:
        protocol.update(
            question="Does a single Muon optimizer with no Adam improve MNIST experiment speed, memory or learning?",
            arms=[
                {
                    "optimizer": "muon-only",
                    "precision": "mixed",
                    "lrs": [0.003, 0.01, 0.03],
                },
                {"optimizer": "adamw", "precision": "mixed", "lrs": [0.003]},
                {"optimizer": "bf16-muon", "precision": "mixed", "lrs": [0.01]},
            ],
            muon="muon-only: one BF16Muon instance, all matrices including classifier orthogonalized with5Newton-Schulz steps, all1D biases use stock Muon momentum update. Every tensor has one FP32 momentum buffer; no Adam. Retain MLX coupled decay and convolution scaling. This extends Muon beyond its recommended parameter subset and is experimental.",
            baselines="Fresh BF16 AdamW .003 and prior broad CNN hybrid .01/fallbackAdam.001, rates frozen from previous validation selection. Hybrid remains our variant, not the original author's narrower recommended ConvNet recipe.",
            prior_record=str(
                ROOT / "runs/mnist-experiment-20261025T002107-643b5b06/record.json"
            ),
            budget="Estimate30serial training runs (10same-size configurations x3seeds,oneLR each) using selected Muon-only mean monitored worker duration, including process/setup/validation/checkpoint overhead; exclude test scoring and additional tuning, not a meta-gradient benchmark.",
        )
    run = Run(
        "mnist-muon-only" if args.muon_only_study else "mnist-experiment", protocol
    )
    try:
        data_dir = ROOT / "runs/mnist-data"
        manifest = prepare(data_dir)
        run.record["data_manifest"] = manifest
        run.save()
        arms = [
            (arm["optimizer"], arm["precision"], lr)
            for arm in protocol["arms"]
            for lr in arm["lrs"]
        ]
        groups = {}
        for seed in protocol["seeds"]:
            order = list(arms)
            random.Random(seed).shuffle(order)
            for name, precision, lr in order:
                label = f"train-{name}-{precision}-{lr}-s{seed}"
                argv = [
                    sys.executable,
                    "-m",
                    "maclab.mnist",
                    "--data-dir",
                    str(data_dir),
                    "--optimizer",
                    name,
                    "--precision",
                    precision,
                    "--lr",
                    str(lr),
                    "--fallback-lr",
                    ".001",
                    "--seed",
                    str(seed),
                    "--epochs",
                    "3",
                    "--batch",
                    "128",
                ]
                row = launch(run, label, argv, "mnist-train")
                groups.setdefault((name, precision, lr), []).append(row)
        summaries = []
        for (name, precision, lr), rows in groups.items():
            complete = [x for x in rows if x["status"] == "completed"]
            eligible = len(complete) == 3 and all(
                x["result"]["finite"]
                and x["result"]["validation"]["loss"]
                < x["result"]["initial_validation"]["loss"]
                for x in complete
            )
            summaries.append(
                {
                    "optimizer": name,
                    "precision": precision,
                    "lr": lr,
                    "attempted": len(rows),
                    "completed": len(complete),
                    "eligible": eligible,
                    "mean_validation_accuracy": statistics.mean(
                        x["result"]["validation"]["accuracy"] for x in complete
                    )
                    if complete
                    else None,
                    "mean_validation_loss": statistics.mean(
                        x["result"]["validation"]["loss"] for x in complete
                    )
                    if complete
                    else None,
                    "mean_update_ms": statistics.mean(
                        x["result"]["steady_update_ms"] for x in complete
                    )
                    if complete
                    else None,
                    "mean_training_wall_s": statistics.mean(
                        x["result"]["total_training_wall_s"] for x in complete
                    )
                    if complete
                    else None,
                    "mean_peak_bytes": statistics.mean(
                        x["result"]["peak_mlx_bytes"] for x in complete
                    )
                    if complete
                    else None,
                    "mean_optimizer_bytes": statistics.mean(
                        x["result"]["optimizer_state_bytes"] for x in complete
                    )
                    if complete
                    else None,
                    "records": [x.get("record") for x in rows],
                }
            )
        selected = []
        for arm in protocol["arms"]:
            choices = [
                x
                for x in summaries
                if x["optimizer"] == arm["optimizer"]
                and x["precision"] == arm["precision"]
                and x["eligible"]
            ]
            if choices:
                selected.append(
                    min(
                        choices,
                        key=lambda x: (
                            -x["mean_validation_accuracy"],
                            x["mean_validation_loss"],
                            x["lr"],
                        ),
                    )
                )
        # Persist the frozen selection before any official test accuracy is computed.
        run.record.update(validation_groups=summaries, selection_before_test=selected)
        run.save()
        (run.path / "selection-before-test.json").write_text(
            json.dumps(selected, indent=2)
        )
        tests = []
        for choice in selected:
            outcomes = []
            for row in groups[(choice["optimizer"], choice["precision"], choice["lr"])]:
                label = f"test-{choice['optimizer']}-{choice['precision']}-s{row['config']['seed']}"
                config = {
                    **row["config"],
                    "checkpoint": row["result"]["checkpoint"],
                    "checkpoint_sha256": row["result"]["checkpoint_sha256"],
                    "selected_training_record": row["record"],
                }
                path = run.path / f"{label}.config.json"
                path.write_text(json.dumps(config, indent=2))
                outcome = launch(
                    run,
                    label,
                    [
                        sys.executable,
                        "-m",
                        "maclab.mnist",
                        "--data-dir",
                        str(data_dir),
                        "--test-config",
                        str(path),
                    ],
                    "mnist-test",
                )
                outcomes.append(outcome)
            accuracies = [
                x["result"]["test"]["accuracy"]
                for x in outcomes
                if x["status"] == "completed"
            ]
            tests.append(
                {
                    **choice,
                    "test_completed": len(accuracies),
                    "mean_test_accuracy": statistics.mean(accuracies)
                    if accuracies
                    else None,
                    "test_accuracy_sample_sd": statistics.stdev(accuracies)
                    if len(accuracies) > 1
                    else None,
                    "test_accuracy_range": [min(accuracies), max(accuracies)]
                    if accuracies
                    else None,
                    "test_records": [x.get("record") for x in outcomes],
                }
            )
        baseline = next(
            (
                x["mean_test_accuracy"]
                for x in tests
                if x["optimizer"] == "adamw" and x["precision"] == "mixed"
            ),
            None,
        )
        for row in tests:
            row["difference_from_bf16_adamw_percentage_points"] = (
                (row["mean_test_accuracy"] - baseline) * 100
                if row["mean_test_accuracy"] is not None and baseline is not None
                else None
            )
        result = {
            "training_attempts": sum(len(x) for x in groups.values()),
            "training_completed": sum(
                x["status"] == "completed" for rows in groups.values() for x in rows
            ),
            "test_attempts": sum(
                x["label"].startswith("test-") for x in run.record["progress"]
            ),
            "selected_test_results": tests,
            "all_validation_groups": summaries,
            "limitations": "Small three-epoch MNISTCNN study,3seeds; no statistical proof, no large-model/frontier or exact meta-gradient claim; optimizerLR grid limited, different algorithms need independent tuning.",
        }
        if args.muon_only_study:
            choice = next((x for x in tests if x["optimizer"] == "muon-only"), None)
            if choice:
                rows = groups[("muon-only", "mixed", choice["lr"])]
                no_adam = all(
                    x["status"] == "completed"
                    and x["result"]["optimizer_class"] == "BF16Muon"
                    and not x["result"]["optimizer_children"]
                    for x in rows
                )
                worker_s = statistics.mean(x["duration_s"] for x in rows)
                result["muon_only_audit"] = {
                    "one_optimizer_no_adam": no_adam,
                    "rule_parameters": rows[0]["result"]["muon_only_rule_parameters"],
                    "mean_monitored_worker_s": worker_s,
                    "estimated_30_training_runs_minutes": worker_s * 30 / 60,
                    "estimate_scope": protocol["budget"],
                }
                if not no_adam:
                    raise AssertionError(
                        "Muon-only run contained an unexpected optimizer"
                    )
        (run.path / "analysis.json").write_text(json.dumps(result, indent=2))
        run.finish(result)
        expected_training = len(protocol["seeds"]) * sum(
            len(x["lrs"]) for x in protocol["arms"]
        )
        expected_tests = len(protocol["seeds"]) * len(protocol["arms"])
        if (
            result["training_completed"] != expected_training
            or sum(x["test_completed"] for x in tests) != expected_tests
        ):
            raise SystemExit(
                "Incomplete experiment; inspect all failures in the record"
            )
    except Exception as exc:
        run.fail(exc)
        raise


if __name__ == "__main__":
    main()
