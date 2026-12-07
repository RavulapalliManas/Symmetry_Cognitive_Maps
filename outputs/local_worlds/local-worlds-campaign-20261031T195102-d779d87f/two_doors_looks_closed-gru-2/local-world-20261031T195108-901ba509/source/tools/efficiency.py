"""Sequential, isolated optimizer learning and capacity experiment."""

import argparse
import json
import random
import statistics
import subprocess
import sys
from pathlib import Path

from maclab.learning import retokenize
from maclab.runtime import ROOT, Run, artifact_path
from tools.comfort_sweep import launch
from tools.mnist_experiment import launch as launch_worker


def summarize(record_path):
    record_path = artifact_path(record_path)
    record = json.loads(record_path.read_text())
    groups = {}
    for arm in record.get("quality", []):
        key = (arm["optimizer"], arm["lr"], arm["loss_chunk"])
        groups.setdefault(key, []).append(arm)
    rows = []
    for (name, lr, chunk), arms in groups.items():
        results = [x["result"] for x in arms if "result" in x]
        if not results:
            continue
        rows.append(
            {
                "optimizer": name,
                "lr": lr,
                "loss_chunk": chunk,
                "attempted": len(arms),
                "completed": len(results),
                "all_learning_gates": len(results) == 3
                and all(x["learning_gate"] for x in results),
                "mean_validation": statistics.mean(
                    x["validation_final"] for x in results
                ),
                "validation_range": [
                    min(x["validation_final"] for x in results),
                    max(x["validation_final"] for x in results),
                ],
                "mean_update_ms": statistics.mean(
                    x["timed_update_ms"] for x in results
                ),
                "mean_peak_bytes": statistics.mean(
                    x["peak_mlx_bytes"] for x in results
                ),
                "seeds": [x["seed"] for x in arms],
            }
        )
    if rows:
        baseline = min(
            x["mean_validation"]
            for x in rows
            if x["optimizer"] == "adamw" and x["loss_chunk"] == 0
        )
        for row in rows:
            row["difference_from_best_adamw_nats"] = row["mean_validation"] - baseline
            row["short_gate_eligible"] = (
                row["all_learning_gates"]
                and row["difference_from_best_adamw_nats"] <= 0.05
            )
    output = {
        "source_record": str(record_path.resolve()),
        "quality": rows,
        "capacity": record.get("progress", []),
        "quality_caveat": "928256-parameter surrogate,300updates/76800tokens per arm,4096 validation tokens; train-only4096-word vocabulary includes ~19% validation unknowns; validation used for LR choice, test untouched. No large-model quality guarantee.",
    }
    traces = []
    for arm in record.get("progress", []):
        observed = arm.get("measurement", {}).get("observations", [])
        timed = [x for x in observed if x.get("phase") == "timed" and x.get("finite")]
        if timed:
            traces.append(
                {
                    "label": arm["label"],
                    "timed_updates_recorded": len(timed),
                    "loss_first40_mean": statistics.mean(x["loss"] for x in timed[:40]),
                    "loss_last40_mean": statistics.mean(x["loss"] for x in timed[-40:]),
                    "max_preclip_gradient_norm": max(x["gradient_norm"] for x in timed),
                    "last40_max_preclip_gradient_norm": max(
                        x["gradient_norm"] for x in timed[-40:]
                    ),
                    "scope": "Descriptive check on four repeated synthetic batches; low loss is memorization, not generalization.",
                }
            )
    output["numerical_traces"] = traces
    destination = record_path.parent / "analysis.json"
    destination.write_text(json.dumps(output, indent=2))
    print(destination)


def capacity_extension(parent_path):
    parent = json.loads(artifact_path(parent_path).read_text())
    if parent["status"] != "completed":
        raise ValueError("The preceding experiment must finish before extending it")
    confirmations = parent["result"]["capacity_confirmations"]
    if len(confirmations) < 2 or not all(
        x["status"] == "comfortable" for x in confirmations[-2:]
    ):
        raise ValueError("No confirmed starting operating point")
    start = confirmations[-1]["config"]["layers"]
    run = Run(
        "efficiency-capacity",
        {
            "question": "Does the measured Adafactor memory saving permit still larger comfortable full-parameter training?",
            "parent_record": str(Path(parent_path).resolve()),
            "baseline": "FP32-master AdamW at the same final selected model, with a53.6M bookend",
            "selection": "Ascending depth screens36,48,60, stopping at first non-comfortable; confirm largest passing screen in descending order,120timedseconds each seeds17and29; same fixed thresholds as parent. Starting depth already confirmed by parent.",
            "precision": "BF16 compute, FP32 masters and factored optimizer states; no quantization",
            "data": "Four fixed synthetic batches, sequence128 batch1; held-out quality gate remains parent's small surrogate, no large-model generalization claim",
            "resource_limits": parent["config"]["resource_limits"],
            "optimizer": "Adafactor lr.001, no first moment, no parameter scale/relative step, decay.01, global clip1, checkpointed blocks",
        },
    )
    try:
        candidates = [{"preset": "large", "layers": start}]
        for depth in [36, 48, 60]:
            if depth <= start:
                continue
            shape = {"preset": "large", "layers": depth}
            row = launch(
                run,
                f"adafactor-screen-L{depth}",
                shape,
                optimizer="adafactor",
                lr=0.001,
            )
            if row["status"] != "comfortable":
                break
            candidates.append(shape)
        selected, pair = None, []
        for shape in reversed(candidates):
            pair = [
                launch(
                    run,
                    f"adafactor-confirm-L{shape['layers']}-s{seed}",
                    shape,
                    optimizer="adafactor",
                    lr=0.001,
                    seconds=20,
                    seed=seed,
                )
                for seed in [17, 29]
            ]
            if all(x["status"] == "comfortable" for x in pair):
                selected = shape
                break
        baseline = (
            launch(run, "adamw-selected-model", selected, optimizer="adamw")
            if selected
            else None
        )
        bookend = launch(run, "adamw-53M-bookend", {"preset": "large", "layers": 4})
        run.finish(
            {
                "selected": selected,
                "confirmations": pair,
                "contemporary_adamw": baseline,
                "bookend": bookend,
            }
        )
    except Exception as exc:
        run.fail(exc)
        raise


def batching(parent_path):
    parent = json.loads(artifact_path(parent_path).read_text())
    shape = parent.get("result", {}).get("selected")
    if parent["status"] != "completed" or not shape:
        raise ValueError("Batching requires a completed capacity selection")
    run = Run(
        "efficiency-batching",
        {
            "question": "Can a larger microbatch improve throughput at the confirmed model size?",
            "parent_record": str(Path(parent_path).resolve()),
            "shape": shape,
            "optimizer": "Adafactor lr.0003, FP32 master/factors, BF16 compute, checkpoint, global clip1",
            "selection": "First repeat batch1 at the lower LR with120timedsec seeds17and29. Then ascending batch2,4,8, stopping at first non-comfortable short screen; all batch screens are10warmup+3blocks20updates. No120s confirmation or learning-quality claim for the changed batch.",
            "amendment_reason": "Higher-LR large-model confirmations had late loss/pre-clipping-gradient excursions; lower LR receives an additional numerical stress check. Preserve original capacity criteria and all prior outcomes; log every timed update in new probes.",
            "resource_limits": parent["config"]["resource_limits"],
            "data": "Four fixed synthetic batches, sequence128; no padding",
        },
    )
    try:
        confirmations = [
            launch(
                run,
                f"lower-lr-confirm-s{seed}",
                shape,
                optimizer="adafactor",
                lr=0.0003,
                seconds=20,
                seed=seed,
            )
            for seed in [17, 29]
        ]
        if not all(x["status"] == "comfortable" for x in confirmations):
            run.finish(
                {
                    "lower_lr_confirmations": confirmations,
                    "screens": [],
                    "scope": "Batch screens skipped because the lower-LR base recipe did not pass both fixed resource/numerical checks.",
                }
            )
            return
        rows = []
        for batch in [2, 4, 8]:
            row = launch(
                run,
                f"adafactor-batch{batch}",
                shape,
                batch=batch,
                optimizer="adafactor",
                lr=0.0003,
            )
            rows.append(row)
            if row["status"] != "comfortable":
                break
        run.finish(
            {
                "screens": rows,
                "lower_lr_confirmations": confirmations,
                "scope": "Short batching screens only; do not label a new sustained operating point.",
            }
        )
    except Exception as exc:
        run.fail(exc)
        raise


def transformer_optimizer_study():
    grid = {
        "adamw": [0.0001, 0.0003, 0.001],
        "lion": [0.00003, 0.0001, 0.0003],
        "adafactor": [0.0003, 0.001, 0.003],
        "sgd": [0.03, 0.1, 0.3],
        "nesterov": [0.03, 0.1, 0.3],
        "bf16-muon": [0.003, 0.01, 0.03],
    }
    protocol = {
        "question": "Which native lightweight optimizers improve Transformer update speed, learning per second, batch packing and comfortable local capacity?",
        "model": "Width256,4blocks,4heads,vocabulary32768,tied embedding/head,seq128,batch4,checkpointed blocks; approximately11.6M parameters",
        "data": "Pinned cached WikiText2 raw train/valid, retokenized with train-only32768word vocabulary, explicit EOS and no padding;32fixed validation batches=16384tokens; officialtest not used; hashes verified",
        "precision": "BF16 forward/backward, FP32 master weights, gradients and optimizer states; global gradient clip1, compiled complete updates",
        "optimizer_grid": grid,
        "conventions": "AdamW decay.01/no bias correction; Lion decay.1,beta.9/.99; SGD/Nesterov momentum.9,coupleddecay.01; Adafactor no firstmoment, fixedLR/no parameter scaling,decay.01; BF16Muon hidden matrices only/AdamW fallback.0003; stock MLX conventions otherwise",
        "lr_selection": "18screens at seed17,300updates each (153600tokens); choose lowest final validation loss per optimizer among finite improving arms; freeze before confirmation. Not an independent test-set selection.",
        "confirmation": "Each chosen rate reruns fresh for1000updates (512000tokens) at seeds17,29,43; validation every100updates. Report final mean/range and time to first observed validationloss<=6.5nats/token; no interpolation. Walltime includes periodic evaluation, excludes initial setup/eval.",
        "quality_gate": "All3confirmations finite and improving; mean final validation no more than.05nats/token above tunedAdamW. Short-study practical gate, not statistical equivalence or long-run convergence guarantee.",
        "speed": "Identical53.6M model,seq128,B1,10warmup+3blocks20updates for all6optimizers; opening/closingAdamW baseline. Then AdamW/Lion/Adafactor batch4,8,16 screens,stop each at first failure. Changing batch changes training dynamics; packing screens are synthetic,not learning equivalence.",
        "capacity": "Lion depths12/24/36/48 and Adafactor depths24/36/48/60,allwidth768,V32768,seq128,B1; stop ascending at first noncomfortable. Confirm highest passing descending with120timedsec per seed17and29; LionLR=min(selected,.0001),AdaLR=.0003. Then contemporaryAdamW screen at Lion selected size. Capacity is finite/resource evidence only,not large-model held-out quality.",
        "comfort": "Unchanged >=1GiB available,<=256MiB addedswap, finite loss/norm/parameters, last/first blocktime<=1.25. Parent checks startup too. Hardstop<512MiB available twice or>512MiB newswap;6GiB MLX cap,120s screen/200s confirmation deadlines.",
        "learning_resources": "Sequential isolatedGPUworkers,4GiB MLX cap,180s per learning worker, same512MiB parent hardstops; no closing apps. No cloud resources.",
        "scope": "Native MLX options only; GaLore/quantized optimizer states and Shampoo are not implemented or benchmarked by this study. No exact meta-gradient claim.",
    }
    run = Run("transformer-optimizers", protocol)
    try:
        data_dir = ROOT / "runs/wikitext2-32k"
        run.record["data_manifest"] = retokenize(
            ROOT / "runs/wikitext2-packed", data_dir
        )
        run.save()

        def learning_arm(name, lr, seed, updates, phase):
            label = f"{phase}-{name}-{lr}-s{seed}"
            argv = [
                __import__("sys").executable,
                "-m",
                "maclab.learning",
                "--data-dir",
                str(data_dir),
                "--optimizer",
                name,
                "--lr",
                str(lr),
                "--fallback-lr",
                ".0003",
                "--seed",
                str(seed),
                "--updates",
                str(updates),
                "--width",
                "256",
                "--layers",
                "4",
                "--heads",
                "4",
                "--vocab",
                "32768",
                "--seq",
                "128",
                "--batch",
                "4",
                "--validation-batches",
                "32",
                "--eval-every",
                "100",
            ]
            row = launch_worker(run, label, argv, "learning-gate")
            row.update(optimizer=name, lr=lr, seed=seed, phase=phase)
            run.save()
            return row

        screens = []
        order = [(name, lr) for name, lrs in grid.items() for lr in lrs]
        random.Random(17).shuffle(order)
        for name, lr in order:
            screens.append(learning_arm(name, lr, 17, 300, "lr-screen"))
        selected = {}
        for name in grid:
            eligible = [
                x
                for x in screens
                if x["optimizer"] == name
                and x["status"] == "completed"
                and x["result"]["learning_gate"]
            ]
            if eligible:
                selected[name] = min(
                    eligible, key=lambda x: x["result"]["validation_final"]
                )["lr"]
        run.record["selected_before_confirmation"] = selected
        run.save()
        (run.path / "selected-rates.json").write_text(json.dumps(selected, indent=2))
        quality = []
        for seed in [17, 29, 43]:
            names = list(selected)
            random.Random(seed + 1).shuffle(names)
            for name in names:
                quality.append(
                    learning_arm(name, selected[name], seed, 1000, "confirm-learning")
                )
        learning_summary = []
        for name, lr in selected.items():
            completed = [
                x
                for x in quality
                if x["optimizer"] == name and x["status"] == "completed"
            ]
            losses = [x["result"]["validation_final"] for x in completed]
            crossings = []
            for x in completed:
                hit = next(
                    (
                        p
                        for p in x["result"]["curve"]
                        if p["validation_loss"] <= 6.5 and p["update"] > 0
                    ),
                    None,
                )
                crossings.append(
                    {
                        "seed": x["seed"],
                        "first_observed_update": hit["update"] if hit else None,
                        "wall_s": hit["elapsed_s"] if hit else None,
                        "training_s": hit.get("training_s") if hit else None,
                    }
                )
            learning_summary.append(
                {
                    "optimizer": name,
                    "lr": lr,
                    "completed": len(completed),
                    "all_learning_gates": len(completed) == 3
                    and all(x["result"]["learning_gate"] for x in completed),
                    "mean_final_validation": statistics.mean(losses)
                    if losses
                    else None,
                    "validation_range": [min(losses), max(losses)] if losses else None,
                    "mean_update_ms": statistics.mean(
                        x["result"]["timed_update_ms"] for x in completed
                    )
                    if completed
                    else None,
                    "mean_training_s": statistics.mean(
                        x["result"]["training_seconds"] for x in completed
                    )
                    if completed
                    else None,
                    "mean_optimizer_bytes": statistics.mean(
                        x["result"]["optimizer_state_bytes"] for x in completed
                    )
                    if completed
                    else None,
                    "mean_peak_bytes": statistics.mean(
                        x["result"]["peak_mlx_bytes"] for x in completed
                    )
                    if completed
                    else None,
                    "time_to_6_5": crossings,
                    "records": [x.get("record") for x in completed],
                }
            )
        adam = next(
            (
                x
                for x in learning_summary
                if x["optimizer"] == "adamw" and x["completed"] == 3
            ),
            None,
        )
        for x in learning_summary:
            x["difference_from_adamw_nats"] = (
                x["mean_final_validation"] - adam["mean_final_validation"]
                if adam and x["mean_final_validation"] is not None
                else None
            )
            x["short_quality_gate"] = (
                x["all_learning_gates"]
                and x["difference_from_adamw_nats"] is not None
                and x["difference_from_adamw_nats"] <= 0.05
            )
        run.record["learning_summary"] = learning_summary
        run.save()
        shape = {"preset": "large", "layers": 4}
        speed = []
        for name in ["adamw", "lion", "sgd", "nesterov", "adafactor", "bf16-muon"]:
            if name in selected:
                speed.append(
                    launch(
                        run,
                        f"same-model-{name}",
                        shape,
                        optimizer=name,
                        lr=selected[name],
                        fallback_lr=0.0003,
                    )
                )
        for name in ["adamw", "lion", "adafactor"]:
            if name not in selected:
                continue
            for batch in [4, 8, 16]:
                row = launch(
                    run,
                    f"batch-{name}-B{batch}",
                    shape,
                    batch=batch,
                    optimizer=name,
                    lr=selected[name],
                    fallback_lr=0.0003,
                )
                speed.append(row)
                if row["status"] != "comfortable":
                    break
        speed.append(
            launch(
                run,
                "adamw-speed-bookend",
                shape,
                optimizer="adamw",
                lr=selected.get("adamw", 0.0003),
            )
        )
        capacity = {}
        for name, depths, rate in [
            ("lion", [12, 24, 36, 48], min(selected.get("lion", 0.0001), 0.0001)),
            ("adafactor", [24, 36, 48, 60], 0.0003),
        ]:
            passed = []
            for depth in depths:
                row = launch(
                    run,
                    f"capacity-{name}-L{depth}",
                    {"preset": "large", "layers": depth},
                    optimizer=name,
                    lr=rate,
                )
                if row["status"] != "comfortable":
                    break
                passed.append(depth)
            confirmations, chosen = [], None
            for depth in reversed(passed):
                pair = [
                    launch(
                        run,
                        f"capacity-confirm-{name}-L{depth}-s{seed}",
                        {"preset": "large", "layers": depth},
                        optimizer=name,
                        lr=rate,
                        seed=seed,
                        seconds=20,
                    )
                    for seed in [17, 29]
                ]
                confirmations.extend(pair)
                if all(x["status"] == "comfortable" for x in pair):
                    chosen = depth
                    break
            capacity[name] = {
                "selected_layers": chosen,
                "lr": rate,
                "confirmations": confirmations,
                "scope": "Conditional finite/resource operating point, not large-model quality proof or universal max",
            }
            run.record["capacity_selection"] = capacity
            run.save()
        if capacity["lion"]["selected_layers"]:
            launch(
                run,
                "adamw-at-lion-capacity",
                {"preset": "large", "layers": capacity["lion"]["selected_layers"]},
                optimizer="adamw",
                lr=0.0001,
            )
        result = {
            "lr_screens_attempted": len(screens),
            "lr_screens_completed": sum(x["status"] == "completed" for x in screens),
            "learning_confirmations_attempted": len(quality),
            "learning_confirmations_completed": sum(
                x["status"] == "completed" for x in quality
            ),
            "learning": learning_summary,
            "speed_and_batching": speed,
            "capacity": capacity,
            "scope": protocol["scope"],
        }
        (run.path / "analysis.json").write_text(json.dumps(result, indent=2))
        run.finish(result)
    except Exception as exc:
        run.fail(exc)
        raise


def sgd_decay_followup(parent_path):
    parent = json.loads(artifact_path(parent_path).read_text())
    if parent["status"] != "completed":
        raise ValueError("Main Transformer experiment must finish first")
    protocol = {
        "question": "Was SGD/Nesterov's weak learning due to applying coupled.01decay at their much larger learning rates?",
        "parent_record": str(Path(parent_path).resolve()),
        "reason": "Post-hoc control prompted by main study: SGD coupled decay has a different effective scale from AdamW's decoupled decay. Preserve the original fixed-decay results; test zero decay rather than dismissing the optimizer.",
        "comparison": "Same11.576832M Transformer, data hashes and16384token validation prefix, B4/seq128, BF16compute/FP32masters/state. SGD/Nesterov rates.03/.1/.3 with decay0 screen300updates seed17; choose lowest validation loss then rerun1000updates at17/29/43. FreshAdamW .0003/decay.01 at the same3seeds controls elapsedtime drift. Target6.5nats unchanged.",
        "quality_gate": "All3finite/improving and mean validation<=freshAdamW+.05; preliminary validation comparison, no statistical equivalence or independent test set",
        "resources": parent["config"]["learning_resources"],
        "speed": "Fresh53.6M/B1 synthetic screens for AdamW/SGD/Nesterov; B8 only for zero-decay optimizers passing quality gate; samecomfort/hardstop criteria as parent",
    }
    run = Run("transformer-sgd-decay", protocol)
    try:
        data_dir = ROOT / "runs/wikitext2-32k"
        run.record["data_manifest"] = json.loads(
            (data_dir / "manifest.json").read_text()
        )
        run.save()

        def arm(name, lr, seed, updates, phase):
            decay = 0.01 if name == "adamw" else 0.0
            row = launch_worker(
                run,
                f"{phase}-{name}-{lr}-s{seed}",
                [
                    sys.executable,
                    "-m",
                    "maclab.learning",
                    "--data-dir",
                    str(data_dir),
                    "--optimizer",
                    name,
                    "--lr",
                    str(lr),
                    "--weight-decay",
                    str(decay),
                    "--seed",
                    str(seed),
                    "--updates",
                    str(updates),
                    "--width",
                    "256",
                    "--layers",
                    "4",
                    "--heads",
                    "4",
                    "--vocab",
                    "32768",
                    "--seq",
                    "128",
                    "--batch",
                    "4",
                    "--validation-batches",
                    "32",
                ],
                "learning-gate",
            )
            row.update(
                optimizer=name, lr=lr, seed=seed, weight_decay=decay, phase=phase
            )
            run.save()
            return row

        screens = []
        order = [(n, lr) for n in ["sgd", "nesterov"] for lr in [0.03, 0.1, 0.3]]
        random.Random(29).shuffle(order)
        for name, lr in order:
            screens.append(arm(name, lr, 17, 300, "screen-zero-decay"))
        selected = {"adamw": 0.0003}
        for name in ["sgd", "nesterov"]:
            candidates = [
                x
                for x in screens
                if x["optimizer"] == name
                and x["status"] == "completed"
                and x["result"]["learning_gate"]
            ]
            if candidates:
                selected[name] = min(
                    candidates, key=lambda x: x["result"]["validation_final"]
                )["lr"]
        run.record["selected_before_confirmation"] = selected
        run.save()
        quality = []
        for seed in [17, 29, 43]:
            names = list(selected)
            random.Random(seed).shuffle(names)
            for name in names:
                quality.append(
                    arm(name, selected[name], seed, 1000, "confirm-zero-decay")
                )
        summary = []
        for name, lr in selected.items():
            rows = [
                x
                for x in quality
                if x["optimizer"] == name and x["status"] == "completed"
            ]
            values = [x["result"]["validation_final"] for x in rows]
            crossings = []
            for row in rows:
                hit = next(
                    (
                        x
                        for x in row["result"]["curve"]
                        if x["validation_loss"] <= 6.5 and x["update"] > 0
                    ),
                    None,
                )
                crossings.append(
                    {
                        "seed": row["seed"],
                        "update": hit["update"] if hit else None,
                        "wall_s": hit["elapsed_s"] if hit else None,
                    }
                )
            summary.append(
                {
                    "optimizer": name,
                    "lr": lr,
                    "weight_decay": 0.01 if name == "adamw" else 0.0,
                    "completed": len(rows),
                    "all_learning_gates": len(rows) == 3
                    and all(x["result"]["learning_gate"] for x in rows),
                    "mean_validation": statistics.mean(values) if values else None,
                    "validation_range": [min(values), max(values)] if values else None,
                    "mean_update_ms": statistics.mean(
                        x["result"]["timed_update_ms"] for x in rows
                    )
                    if rows
                    else None,
                    "mean_training_s": statistics.mean(
                        x["result"]["training_seconds"] for x in rows
                    )
                    if rows
                    else None,
                    "time_to_6_5": crossings,
                    "records": [x.get("record") for x in rows],
                }
            )
        adam = next(x for x in summary if x["optimizer"] == "adamw")
        for x in summary:
            x["short_quality_gate"] = (
                x["all_learning_gates"]
                and adam["mean_validation"] is not None
                and x["mean_validation"] <= adam["mean_validation"] + 0.05
            )
        run.record["learning_summary"] = summary
        run.save()
        speed = []
        for name, rate in selected.items():
            speed.append(
                launch(
                    run,
                    f"same-model-zero-decay-{name}",
                    {"preset": "large", "layers": 4},
                    optimizer=name,
                    lr=rate,
                    weight_decay=0.01 if name == "adamw" else 0.0,
                )
            )
        for name in ["sgd", "nesterov"]:
            if any(x["optimizer"] == name and x["short_quality_gate"] for x in summary):
                speed.append(
                    launch(
                        run,
                        f"batch8-zero-decay-{name}",
                        {"preset": "large", "layers": 4},
                        batch=8,
                        optimizer=name,
                        lr=selected[name],
                        weight_decay=0.0,
                    )
                )
        result = {
            "lr_screens_attempted": len(screens),
            "lr_screens_completed": sum(x["status"] == "completed" for x in screens),
            "confirmation_attempts": len(quality),
            "confirmation_completed": sum(x["status"] == "completed" for x in quality),
            "learning": summary,
            "speed": speed,
            "scope": protocol,
        }
        (run.path / "analysis.json").write_text(json.dumps(result, indent=2))
        run.finish(result)
    except Exception as exc:
        run.fail(exc)
        raise


def optimizer_report(parent_path, control_path=None):
    """Derive a compact report without overwriting primary experiment results."""
    parent_path = artifact_path(parent_path)
    record = json.loads(parent_path.read_text())
    if record["status"] != "completed":
        raise ValueError("Main experiment is not complete")
    result = record["result"]
    learning = result["learning"]
    ac_sets = []
    budget = {}
    for item in learning:
        seeds, durations = set(), []
        for path in item["records"]:
            child = json.loads(artifact_path(path).read_text())
            if "AC Power" in child["environment"]["power"].get("stdout", ""):
                seeds.add(child["config"]["seed"])
            parent_row = next(x for x in record["progress"] if x.get("record") == path)
            durations.append(parent_row["duration_s"])
        ac_sets.append(seeds)
        if durations:
            budget[item["optimizer"]] = {
                "mean_worker_s": statistics.mean(durations),
                "estimated_30_runs_minutes": statistics.mean(durations) / 2,
            }
    common_ac = set.intersection(*ac_sets) if ac_sets else set()
    power_counts = {}
    for row in record["progress"]:
        if "record" in row:
            child = json.loads(artifact_path(row["record"]).read_text())
            mode = (
                child["environment"]["power"]
                .get("stdout", "not recorded")
                .splitlines()[0]
            )
            phase = row.get("phase", "speed_or_capacity")
            power_counts.setdefault(phase, {})[mode] = (
                power_counts.setdefault(phase, {}).get(mode, 0) + 1
            )
    learning_rows = []
    for item in learning:
        crossings = [x for x in item["time_to_6_5"] if x["seed"] in common_ac]
        reached = [x["wall_s"] for x in crossings if x["wall_s"] is not None]
        learning_rows.append(
            {
                **item,
                "common_ac_seeds": sorted(common_ac),
                "common_ac_target_reached": len(reached),
                "mean_common_ac_first_observed_target_s": statistics.mean(reached)
                if len(reached) == len(common_ac) and reached
                else None,
            }
        )
    speed_rows = [
        x
        for x in result["speed_and_batching"]
        if x["label"].startswith("same-model-") and "measurement" in x
    ]
    baseline = next(
        x["measurement"] for x in speed_rows if x["label"] == "same-model-adamw"
    )
    speed = []
    for row in speed_rows:
        m = row["measurement"]
        speed.append(
            {
                "optimizer": row["config"]["optimizer"],
                "update_ms": m["median_update_ms"],
                "tokens_per_s": m["tokens_per_s"],
                "peak_gib": m["peak_mlx_bytes"] / 1024**3,
                "optimizer_mib": m["optimizer_state_bytes"] / 1024**2,
                "speedup_vs_adamw": baseline["median_update_ms"]
                / m["median_update_ms"],
                "peak_reduction_fraction": 1
                - m["peak_mlx_bytes"] / baseline["peak_mlx_bytes"],
            }
        )
    capacity = {}
    for name, item in result["capacity"].items():
        pair = item["confirmations"][-2:]
        if (
            item["selected_layers"]
            and len(pair) == 2
            and all(x["status"] == "comfortable" for x in pair)
        ):
            capacity[name] = {
                "parameters": pair[0]["parameters"],
                "layers": item["selected_layers"],
                "lr": item["lr"],
                "peak_gib": max(x["measurement"]["peak_mlx_bytes"] for x in pair)
                / 1024**3,
                "update_ms_range": [
                    min(x["measurement"]["median_update_ms"] for x in pair),
                    max(x["measurement"]["median_update_ms"] for x in pair),
                ],
                "tokens_per_s_range": [
                    min(x["measurement"]["tokens_per_s"] for x in pair),
                    max(x["measurement"]["tokens_per_s"] for x in pair),
                ],
                "minimum_available_gib": min(x["minimum_available_bytes"] for x in pair)
                / 1024**3,
                "max_new_swap_mib": max(x["swap_growth_bytes"] for x in pair) / 1024**2,
                "records": [x["record"] for x in pair],
            }
    opening = baseline["median_update_ms"]
    closing = next(
        x["measurement"]["median_update_ms"]
        for x in result["speed_and_batching"]
        if x["label"] == "adamw-speed-bookend"
    )
    output = {
        "source_record": str(Path(parent_path).resolve()),
        "learning": learning_rows,
        "speed": speed,
        "batching": [
            {
                "optimizer": x["config"]["optimizer"],
                "batch": x["config"]["batch"],
                "status": x["status"],
                "tokens_per_s": x.get("measurement", {}).get("tokens_per_s"),
                "peak_gib": x.get("measurement", {}).get("peak_mlx_bytes", 0) / 1024**3,
            }
            for x in result["speed_and_batching"]
            if x["label"].startswith("batch-")
        ],
        "capacity": capacity,
        "budget": budget,
        "adamw_bookend_drift_fraction": closing / opening - 1,
        "power_counts": power_counts,
        "power_alignment": "Quality uses all3seeds. Comparative target timing is a descriptive, post-hoc subset restricted to the common AC seeds shown in each learning row; no learning gate or score changed. Inspect per-phase startup power counts; mid-worker power changes are not continuously logged.",
        "limits": "Validation-prefix LR tuning, no independent test set;512k consumed training tokens per confirm. Synthetic packing/resource tests do not establish large-model quality. Capacity ordered/current-load-dependent, not universal maxima. Budget estimates30same-cost configs with oneLR each, no extra tuning/test/higher-order meta cost.",
    }
    if control_path:
        control = json.loads(artifact_path(control_path).read_text())
        if control["status"] != "completed":
            raise ValueError("SGD control is not complete")
        output["zero_decay_control"] = control["result"]
        output["zero_decay_control_record"] = str(Path(control_path).resolve())
    destination = Path(parent_path).parent / "optimizer-report.json"
    destination.write_text(json.dumps(output, indent=2))
    print(destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extend-record")
    parser.add_argument("--summarize-record")
    parser.add_argument("--batch-record")
    parser.add_argument("--transformer-optimizers", action="store_true")
    parser.add_argument("--sgd-decay-parent")
    parser.add_argument("--optimizer-report-parent")
    parser.add_argument("--optimizer-report-control")
    args = parser.parse_args()
    if args.optimizer_report_parent:
        return optimizer_report(
            args.optimizer_report_parent, args.optimizer_report_control
        )
    if args.sgd_decay_parent:
        return sgd_decay_followup(args.sgd_decay_parent)
    if args.transformer_optimizers:
        return transformer_optimizer_study()
    if args.summarize_record:
        return summarize(args.summarize_record)
    if args.batch_record:
        return batching(args.batch_record)
    if args.extend_record:
        return capacity_extension(args.extend_record)
    run = Run(
        "efficiency",
        {
            "question": "Can optimizer-state compression and loss recomputation fit more full-training parameters without sacrificing the short learning gate?",
            "baseline": "Compiled BF16 compute / FP32 master AdamW, block checkpointing, clipping norm 1",
            "primary_metrics": [
                "held-out validation cross-entropy after 300 updates",
                "steady update latency",
                "MLX peak bytes",
                "optimizer-state bytes",
            ],
            "learning": "0.93M parameter width128 depth2 seq64 batch4, 76800 train tokens/arm, 4096 fixed validation tokens; seeds17,29,43; official WikiText2 splits, train-only4096-word vocabulary",
            "selection": "For each optimizer select LR by mean validation loss across three seeds. Eligibility: all finite and validation improves in all seeds; mean final validation within 0.05 nats/token of best AdamW. Small surrogate gate only, not significance or long-run convergence proof.",
            "learning_grid": {
                "adamw": [1e-4, 3e-4],
                "adafactor": [1e-3, 3e-3],
                "muon": [0.003, 0.01],
                "bf16-muon": [0.003, 0.01],
                "metal-adamw": [3e-4],
            },
            "muon_fallback": "FP32 AdamW lr3e-4 on tied embeddings, position, bias and norms. Stock MLX Muon convention, including coupled hidden-weight decay.",
            "memory_protocol": "Same comfort and hard-stop thresholds as comfort_sweep. Screen53.6M same model across optimizer paths; Adafactor then110M,153M,196M ascending until non-comfortable; largest screen passing two seeds confirms120timedsec per seed. Synthetic capacity only.",
            "resource_limits": "4GiB learning,6GiB capacity, sequential GPU workers; capacity>=1GiB available RAM, <=256MiB added swap, drift<=1.25, stop512MiB available/new swap512MiB; 120s screen/200s confirmation.",
            "kernel_review": {
                "mlx-train-perf": {
                    "revision": "0894066ad9869e0ffe0a2a359917ced52dad27d5",
                    "status": "not enabled: upstream only verifies MLX0.31.2/0.32.0, installed0.32.4; quantized head is frozen",
                },
                "mlx-optimizers": {
                    "revision": "9eb343dd7b2658ad913b62ecda99707dfa8b4039",
                    "status": "Shampoo not enabled: CPU SVD and unblocked per-axis square matrices; tied32768x768 embedding alone would require >8GiB factors/inverse factors",
                },
            },
            "custom_kernel": "FP32 fused AdamW update, stock fixed defaults, no bias correction; regression tested, ordinary training only (no optimizer VJP).",
            "precision": "No quantized weights or states in this experiment. Adafactor factors FP32; BF16Muon Newton-Schulz only BF16, all master/momentum FP32.",
        },
    )
    try:
        data_dir = ROOT / "runs/wikitext2-packed"
        run.record["data_manifest"] = json.loads(
            (data_dir / "manifest.json").read_text()
        )
        run.save()
        arms = [
            (name, lr, 0)
            for name, lrs in run.record["config"]["learning_grid"].items()
            for lr in lrs
        ]
        arms.append(("adamw", 3e-4, 32))
        # Balanced seed blocks with deterministic randomized order within each block.
        import random

        quality = []
        for seed in [17, 29, 43]:
            order = list(arms)
            random.Random(seed).shuffle(order)
            for name, lr, chunk in order:
                label = f"learn-{name}-{lr}-{chunk}-{seed}"
                argv = [
                    sys.executable,
                    "-m",
                    "maclab.learning",
                    "--data-dir",
                    str(data_dir),
                    "--optimizer",
                    name,
                    "--lr",
                    str(lr),
                    "--fallback-lr",
                    ".0003",
                    "--seed",
                    str(seed),
                    "--loss-chunk",
                    str(chunk),
                    "--output-root",
                    str(run.path / "learning"),
                ]
                print("START", label, flush=True)
                with (
                    (run.path / f"{label}.stdout.log").open("w") as out,
                    (run.path / f"{label}.stderr.log").open("w") as err,
                ):
                    try:
                        result = subprocess.run(
                            argv, stdout=out, stderr=err, timeout=120, check=False
                        )
                        rc = result.returncode
                    except subprocess.TimeoutExpired:
                        rc = "timeout"
                row = {
                    "label": label,
                    "optimizer": name,
                    "lr": lr,
                    "loss_chunk": chunk,
                    "seed": seed,
                    "command": argv,
                    "returncode": rc,
                }
                payload = (run.path / f"{label}.stdout.log").read_text()
                if rc == 0:
                    row.update(json.loads(payload))
                quality.append(row)
                run.record["quality"] = quality
                run.save()
                print(
                    "END",
                    label,
                    rc,
                    row.get("result", {}).get("validation_final"),
                    flush=True,
                )
        # Identical-model comparison; these timings do not mix in LR tuning.
        shape = {"preset": "large", "layers": 4}
        for name in ["adamw", "metal-adamw", "adafactor", "muon", "bf16-muon"]:
            launch(run, f"same-model-{name}", shape, optimizer=name)
        launch(
            run,
            "same-model-loss-chunk32",
            shape,
            optimizer="adamw",
            loss_chunk=32,
            batch=4,
        )
        launch(run, "same-model-stock-batch4", shape, optimizer="adamw", batch=4)
        successes = []
        for layers in [4, 12, 18, 24]:
            row = launch(
                run,
                f"adafactor-screen-L{layers}",
                {"preset": "large", "layers": layers},
                optimizer="adafactor",
                lr=0.001,
            )
            if row["status"] != "comfortable":
                break
            successes.append(row)
        confirmations = []
        for row in reversed(successes):
            pair = [
                launch(
                    run,
                    f"adafactor-confirm-L{row['config']['layers']}-s{seed}",
                    {"preset": "large", "layers": row["config"]["layers"]},
                    optimizer="adafactor",
                    lr=0.001,
                    seconds=20,
                    seed=seed,
                )
                for seed in [17, 29]
            ]
            confirmations.extend(pair)
            if all(x["status"] == "comfortable" for x in pair):
                break
        run.finish(
            {
                "quality_attempts": len(quality),
                "quality_completed": sum(x["returncode"] == 0 for x in quality),
                "capacity_confirmations": confirmations,
            }
        )
    except Exception as exc:
        run.fail(exc)
        raise


if __name__ == "__main__":
    main()
