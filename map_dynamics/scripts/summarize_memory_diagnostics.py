"""Recompute exploratory memory diagnostics from raw predictions and gradients.

Peak plan: 512 MiB process reserve + one arm's <= 4096 JSON prediction rows
at <= 2 KiB each + six 96*32*4-byte final-state arrays and one
96*25*32*4-byte recording, plus all arm summaries, below 2 GiB.
One arm is read at a time. Use MemoryMax=2G on the fleet.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import signal
import time

import numpy as np

from analyze_memory_diagnostics import aggregate, prediction_rows


def read_jsonl(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def average(values):
    values = list(values)
    return sum(values)/len(values) if values else None


def frozen_readouts(root):
    path = root/"frozen_readouts/predictions.jsonl"
    groups = aggregate(read_jsonl(path))
    controls = [row for row in groups if row["arm"].startswith("synthetic_")]
    for row in controls:
        if row["kind"] == "label_shuffle":
            continue
        expected = None
        if row["arm"] == "synthetic_constant":
            expected = .5
        elif row["arm"] == "synthetic_shared":
            expected = 1.
        elif row["arm"] == "synthetic_sign_flipping":
            if row["kind"] == "pooled":
                expected = .5
            elif row["kind"] == "leave_age_out":
                expected = 0.
            elif row["kind"] == "cross_age":
                expected = float(row["trainage"] == row["testage"])
        if expected is not None and row["accuracy"] != expected:
            raise ValueError("Saved planted-control predictions fail their known answer")
    if {row["arm"] for row in controls} != {"synthetic_constant", "synthetic_shared", "synthetic_sign_flipping"}:
        raise ValueError("Missing planted-control prediction rows")
    return {"source": str(path), "prediction_rows": sum(row["n"] for row in groups),
            "rows": groups}


def policy_groups(path):
    groups, seen = {}, set()
    for row in read_jsonl(path):
        key = (row["endpoint"], row["age"], row["intervention"])
        trial_key = (*key, row["family"], row["trial"])
        if trial_key in seen:
            raise ValueError("Duplicate held-out policy prediction")
        seen.add(trial_key)
        if key not in groups:
            groups[key] = {"endpoint": key[0], "age": key[1], "intervention": key[2],
                           "correct": 0, "n": 0, "families": set()}
        group = groups[key]
        group["correct"] += int(row["prediction"] == row["target"])
        group["n"] += 1
        group["families"].add(row["family"])
    for group in groups.values():
        group["accuracy"] = group["correct"]/group["n"]
        group["families"] = len(group["families"])
    return list(groups.values())


def verify_endpoints(run, groups, expected_ages):
    reports = {"initial": run["initial"], "final": run["final"]}
    for checkpoint in run["history"]:
        reports[f"update_{checkpoint['update']:06d}"] = checkpoint["ages"]
    actual_endpoints = {row["endpoint"] for row in groups}
    if actual_endpoints != set(reports):
        raise ValueError("Saved prediction endpoints differ from the arm summary")
    for endpoint, reports_at_endpoint in reports.items():
        original = [row for row in groups if row["endpoint"] == endpoint and row["intervention"] == "original"]
        if sorted(row["age"] for row in original) != sorted(expected_ages):
            raise ValueError("Missing or duplicated original cue age")
        if sorted(row["cue_age"] for row in reports_at_endpoint) != sorted(expected_ages):
            raise ValueError("Arm summary has missing or duplicated cue ages")
        for report in reports_at_endpoint:
            measured = next(row for row in original if row["age"] == report["cue_age"])
            if measured["accuracy"] != report["policy_accuracy"]:
                raise ValueError("Raw prediction accuracy differs from saved original endpoint")


def gradients(path):
    rows = []
    if not path.exists():
        return rows
    for record in read_jsonl(path):
        cue = record["cue_frame"]
        for component in ("actor", "critic", "total"):
            raw = record["hidden_gradients"][component]
            if len(raw) != record["n_frames"] or not 0 <= cue < len(raw):
                raise ValueError("Gradient frame count or cue frame is invalid")
            rms = []
            for state in raw:
                elements, norm = state["n_elements"], state["l2_norm"]
                if elements <= 0 or norm < 0 or not math.isfinite(norm):
                    raise ValueError("Invalid saved gradient statistics")
                value = norm/math.sqrt(elements)
                if not math.isclose(value, state["rms"], rel_tol=1e-10, abs_tol=1e-15):
                    raise ValueError("Gradient L2 norm and saved RMS disagree")
                rms.append(value)
            denominator_zero = rms[-1] == 0
            rows.append({"update": record["update"], "cue_age": record["cue_age"],
                "cue_frame": cue, "component": component, "n_trials": record["n_trials"],
                "n_frames": len(raw), "hidden_rms_by_frame": rms,
                "cue_rms": rms[cue], "final_rms": rms[-1],
                "cue_to_final_rms_ratio": None if denominator_zero else rms[cue]/rms[-1],
                "denominator_zero": denominator_zero,
                "cue_connected": raw[cue]["connected"], "final_connected": raw[-1]["connected"],
                "connected_frames": sum(state["connected"] for state in raw)})
    return rows


def training_results(training):
    source = json.loads((training/"summary.json").read_text())
    config = source["config"]
    arms, gradient_rows, declared = [], [], []
    statuses = Counter(row["status"] for row in source["rows"])
    identities = set()
    for run in source["rows"]:
        identity = {key: run[key] for key in ("condition", "objective", "schedule", "seed")}
        unique = tuple(identity.values())
        if unique in identities:
            raise ValueError("A declared arm is duplicated")
        identities.add(unique)
        declared.append({**identity, "status": run["status"], "output": run.get("output"),
                         "error": run.get("error")})
        if "output" not in run:
            if run["status"] == "complete":
                raise ValueError("Complete arm lacks an output path")
            continue
        path = training/run["output"]
        gradient_rows.extend({**identity, **row} for row in gradients(path/"gradients.jsonl"))
        prediction_file = path/"predictions.jsonl"
        if not prediction_file.exists():
            if run["status"] == "complete":
                raise ValueError("Complete arm lacks raw predictions")
            continue
        groups = policy_groups(prediction_file)
        if run["status"] == "complete":
            verify_endpoints(run, groups, config["cue_ages"])
            final = [row for row in groups if row["endpoint"] == "final" and row["intervention"] == "original"]
            scores = [row["accuracy"] for row in final]
            seed_metrics = {"mean_accuracy": average(scores), "worst_age_accuracy": min(scores),
                "all_age_criterion": all(value >= config["criterion"] for value in scores),
                "cue_age_accuracies": {str(row["age"]): row["accuracy"] for row in final}}
            if seed_metrics["all_age_criterion"] != run["criterion_met"]:
                raise ValueError("Recomputed all-age criterion disagrees with the arm summary")
        else:
            seed_metrics = None
        arms.append({**identity, "status": run["status"], "prediction_rows": sum(row["n"] for row in groups),
                     "rows": groups, "seed_metrics": seed_metrics})
    expected = {(condition, objective, schedule, seed)
        for condition in config["sensory_conditions"] for objective in config["objectives"]
        for schedule in config["schedules"] for seed in config["initialization_seeds"]}
    if identities != expected:
        raise ValueError("Declared arm rows differ from the frozen factorial design")
    grouped = defaultdict(list)
    for arm in arms:
        if arm["status"] == "complete":
            grouped[(arm["condition"], arm["objective"], arm["schedule"])].append(arm)
    seed_summaries = []
    for condition in config["sensory_conditions"]:
        for objective in config["objectives"]:
            for schedule in config["schedules"]:
                complete = grouped[(condition, objective, schedule)]
                seed_summaries.append({"condition": condition, "objective": objective, "schedule": schedule,
                    "declared_seeds": config["initialization_seeds"], "completed_seeds": [arm["seed"] for arm in complete],
                    "n_seeds": len(complete), "mean_seed_accuracy": average(arm["seed_metrics"]["mean_accuracy"] for arm in complete),
                    "mean_seed_worst_age_accuracy": average(arm["seed_metrics"]["worst_age_accuracy"] for arm in complete),
                    "all_age_passes": sum(arm["seed_metrics"]["all_age_criterion"] for arm in complete)})
    by_identity = {(arm["condition"], arm["objective"], arm["schedule"], arm["seed"]): arm
                   for arm in arms if arm["status"] == "complete"}
    differences = []
    for condition in config["sensory_conditions"]:
        for objective in config["objectives"]:
            for left, right in (("mixed", "sequential"), ("sequential", "direct"), ("mixed", "direct")):
                for seed in config["initialization_seeds"]:
                    a, b = by_identity.get((condition, objective, left, seed)), by_identity.get((condition, objective, right, seed))
                    differences.append({"condition": condition, "objective": objective, "seed": seed,
                        "left": left, "right": right, "paired_complete": a is not None and b is not None,
                        "mean_accuracy_difference": None if a is None or b is None else
                            a["seed_metrics"]["mean_accuracy"]-b["seed_metrics"]["mean_accuracy"],
                        "worst_age_accuracy_difference": None if a is None or b is None else
                            a["seed_metrics"]["worst_age_accuracy"]-b["seed_metrics"]["worst_age_accuracy"]})
    gradient_summaries = []
    for key in sorted({(row["condition"], row["objective"], row["schedule"], row["seed"], row["component"]) for row in gradient_rows}):
        rows = [row for row in gradient_rows if (row["condition"], row["objective"], row["schedule"], row["seed"], row["component"]) == key]
        gradient_summaries.append(dict(zip(("condition", "objective", "schedule", "seed", "component"), key),
            n_profiles=len(rows), denominator_zero_profiles=sum(row["denominator_zero"] for row in rows),
            mean_cue_to_final_rms_ratio=average(row["cue_to_final_rms_ratio"] for row in rows if not row["denominator_zero"])))
    return {"source": str(training/"summary.json"), "source_status": source["status"],
        "declared_rows": len(source["rows"]), "status_counts": dict(statuses), "declared": declared,
        "criterion": config["criterion"], "arms": arms, "seed_summaries": seed_summaries,
        "paired_schedule_differences": differences, "gradient_profiles": gradient_rows,
        "gradient_summaries": gradient_summaries,
        "gradient_boundary": "Exact PPO loss derivatives before selected updates. Ratios do not establish a vanishing-gradient cause."}


def new_training_readouts(training, output):
    """Reuse the validated measurement on every completed final population."""
    source = json.loads((training/"summary.json").read_text())
    summaries, prediction_count = [], 0
    with (output/"new_readout_predictions.jsonl").open("x") as stream:
        for run in source["rows"]:
            if run["status"] != "complete":
                continue
            identity = {key: run[key] for key in ("condition", "objective", "schedule", "seed")}
            path = training/run["output"]
            features, banks = {}, {}
            if sorted(row["cue_age"] for row in run["final"]) != sorted(source["config"]["cue_ages"]):
                raise ValueError("Completed arm lacks a final cue age")
            for report in run["final"]:
                age = report["cue_age"]
                if report["checkpoint"] != "final":
                    raise ValueError("New final readout must use the saved final checkpoint")
                with np.load(path/f"bank_age_{age}.npz", allow_pickle=False) as data:
                    banks[age] = {key: data[key] for key in ("roles", "family", "target", "context")}
                with np.load(path/f"final_age_{age}_population.npz", allow_pickle=False) as data:
                    activity = data["activity"]
                    if (activity.ndim != 3 or activity.shape[0] > 96 or
                            activity.shape[1] > 25 or activity.shape[2] > 32):
                        raise ValueError("Final population exceeds the declared shape cap")
                    features[age] = activity[:, -1].copy()
                    del activity
            for targetkind in ("response", "context"):
                rows = list(prediction_rows(features, banks, run["output"], "final", targetkind))
                groups = aggregate(rows)
                for report in run["final"]:
                    age = report["cue_age"]
                    diagonal = next(row for row in groups if row["kind"] == "cross_age" and
                                    row["trainage"] == age and row["testage"] == age)
                    key = "refitted_response" if targetkind == "response" else "context_linear"
                    if targetkind == "response" and key not in report:
                        raise ValueError("Completed endpoint lacks its saved response decoder")
                    if key in report and diagonal["accuracy"] != report[key]["accuracy"]:
                        raise ValueError(f"Recomputed {targetkind} diagonal differs from saved decoder")
                summaries.append({**identity, "targetkind": targetkind, "rows": groups,
                                  "prediction_rows": len(rows)})
                for row in rows:
                    stream.write(json.dumps({**identity, **row}, allow_nan=False)+"\n")
                    prediction_count += 1
                stream.flush()
                del rows, groups
            del features, banks
    return {"source": str(training), "prediction_rows": prediction_count,
            "rows": summaries,
            "boundary": "Completed final recordings only; every failed or unstarted arm remains in training.declared. The classifier and family splits match the frozen analysis."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--training", type=Path, help="Explicit training directory; defaults to ROOT/training")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-wall-seconds", type=int, default=60)
    args = parser.parse_args()
    if not 0 < args.max_wall_seconds <= 60:
        parser.error("Wall limit must be in (0, 60] seconds")
    started = time.monotonic()

    def stop(signum, frame):
        raise TimeoutError("Aggregation wall-time limit reached")

    signal.signal(signal.SIGALRM, stop)
    signal.alarm(args.max_wall_seconds)
    args.output.mkdir(parents=True, exist_ok=False)
    frozen = frozen_readouts(args.root)
    training_path = args.training or args.root/"training"
    training = training_results(training_path)
    new_readouts = new_training_readouts(training_path, args.output)
    summary = {"status": "complete", "frozen_readouts": frozen, "training": training,
        "new_training_readouts": new_readouts,
        "wall_seconds": time.monotonic()-started,
        "boundary": "Exploratory diagnostics. Independent initialization is the replicate unit. No significance test or biological mechanism claim."}
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    signal.alarm(0)
    pooled = [row for row in frozen["rows"] if row["arm"] == "curriculum" and
              row["endpoint"] == "final" and row["kind"] == "pooled"]
    print(json.dumps({"status": summary["status"], "declared_rows": training["declared_rows"],
        "status_counts": training["status_counts"], "all_age_passes": training["seed_summaries"],
        "curriculum_pooled_readout": pooled, "wall_seconds": summary["wall_seconds"]}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
