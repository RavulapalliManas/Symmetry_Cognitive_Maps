"""Recount the frozen X0--X5 manifest and X1--X4 evidence on authorized AWS CPU.

No training or decoder fitting. A selected error array costs at most
1000000 x 8 bytes; one bank's labels and errors stay resident at a time.
JSON classification rows are bounded to 1000000 per probe. Allow a 1 GiB
library/container reserve. The caller must enforce MemoryMax=2G, CPUQuota=200
and RuntimeMaxSec<=1800. This script also stops at the fixed campaign deadline.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
import math
import os
from pathlib import Path
import sys
import time
import zipfile

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
import numpy as np

SCRIPT_PATH = Path(__file__)
SCRIPT_DIR = SCRIPT_PATH.resolve().parent
SCRIPTS_DIR = SCRIPT_DIR.parent
SUMMARY_SOURCE = SCRIPT_PATH.parent.parent/"summarize_objective_comparison.py"
for _directory in (SCRIPT_DIR, SCRIPTS_DIR):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

from recount_common import file_provenance, guard, read_json, read_jsonl, write_json
from summarize_objective_comparison import classification, spatial_scores, calibrate


SENSORY = ("raw_RGB_MSE", "arena_RGB_MSE", "repeat_raw_RGB_MSE", "repeat_arena_RGB_MSE")
STATES = ("notstarted", "running", "complete", "failed", "censored", "blocked")
DEADLINE = math.inf


def tick():
    guard(DEADLINE, "Fixed campaign/recount deadline reached", "Core recount exceeds 2 GiB RSS")


def record(path, provenance):
    tick()
    path = Path(path)
    if str(path) not in provenance:
        provenance[str(path)] = file_provenance(path)


def read(path, provenance):
    record(path, provenance)
    return read_json(path)


def lines(path, provenance):
    record(path, provenance)
    yield from read_jsonl(path, tick)


def close_check(actual, expected, label, mismatches):
    if not math.isfinite(actual) or not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-8):
        mismatches.append({"metric": label, "recomputed": actual, "recorded": expected})


def reconcile(results, provenance):
    manifest = read(results/"manifest.json", provenance)
    identities = [row["id"] for row in manifest]
    if len(set(identities)) != len(identities) or any(Path(name).name != name for name in identities):
        raise ValueError("Duplicate or invalid manifest identities")
    rows, counts, stages, missing, disagreements = [], Counter(), defaultdict(Counter), [], []
    for case in manifest:
        path = results/case["id"]/"status.json"
        raw = read(path, provenance) if path.exists() else None
        state = raw.get("status", "missing_status") if raw else "missing_status"
        if raw is None:
            missing.append(case["id"])
        elif any(raw.get(key) != case.get(key) for key in ("id", "stage", "seed")):
            disagreements.append({"id": case["id"], "kind": "raw_identity", "raw": raw.get("id")})
        counts[state] += 1
        stages[case["stage"]][state] += 1
        rows.append({"case": case, "status": state,
                     "started_epoch": raw.get("started_epoch") if raw else None,
                     "finished_epoch": raw.get("finished_epoch") if raw else None,
                     "error": raw.get("error") if raw else None})
    campaign_disagreements = []
    campaign_path = results/"campaign_status.json"
    if campaign_path.exists():
        campaign = read(campaign_path, provenance)
        for name in set(counts) | set(campaign.get("status_counts", {})):
            if counts[name] != campaign.get("status_counts", {}).get(name, 0):
                campaign_disagreements.append({"status": name, "raw": counts[name],
                                               "campaign": campaign.get("status_counts", {}).get(name, 0)})
        by_id = {row["case"]["id"]: row["status"] for row in rows}
        for row in campaign.get("rows", []):
            if by_id.get(row["id"]) != row["status"]:
                campaign_disagreements.append({"id": row["id"], "raw": by_id.get(row["id"]),
                                               "campaign": row["status"]})
    else:
        campaign_disagreements.append({"missing": "campaign_status.json"})
    return {"registered": len(manifest), "status_counts": {key: counts[key] for key in (*STATES, *sorted(set(counts)-set(STATES)))},
            "stage_counts": {key: dict(value) for key, value in stages.items()}, "missing_status": missing,
            "identity_disagreements": disagreements, "campaign_status_disagreements": campaign_disagreements,
            "rows": rows}


def recount_probe(directory, provenance):
    stored = read(directory/"summary.json", provenance)
    records = []
    for row in lines(directory/"predictions.jsonl", provenance):
        if len(records) >= 1000000:
            raise MemoryError("Classification row cap exceeded")
        records.append(row)
    measured = classification(records)
    mismatches, sensory, spatial = [], [], {}
    for row in measured:
        expected = next(point for point in stored["rows"] if point["cue_age_at_response"] == row["age"])
        for key in ("n_trials", "n_families"):
            close_check(row[key], expected[key], f"age{row['age']}/{key}", mismatches)
        close_check(row["accuracy"], expected[row["variant"]], f"age{row['age']}/{row['variant']}", mismatches)
    for name in ("spatial.json", "current_input_spatial.json"):
        saved = read(directory/name, provenance)
        spatial[name] = spatial_scores(saved["predictions"])
        for kind, value in spatial[name].items():
            close_check(value, saved[kind+"_context_coordinate_MSE"], name+"/"+kind, mismatches)
    for expected in stored["rows"]:
        age = expected["cue_age_at_response"]
        bank, population = directory/f"bank_age_{age}.npz", directory/f"population_age_{age}.npz"
        for path in (bank, population):
            record(path, provenance)
        with np.load(bank, allow_pickle=False) as data:
            selected = data["roles"] == stored.get("evaluation_role", "testing")
        if not selected.any():
            raise ValueError("Empty declared evaluation split")
        values = {"age": age, "n_trials": int(selected.sum())}
        with zipfile.ZipFile(population) as zipped:
            if any(zipped.getinfo(name+".npy").file_size > 16*2**20 for name in SENSORY):
                raise MemoryError("Scalar error array exceeds the input cap")
        with np.load(population, allow_pickle=False) as data:
            for name in SENSORY:
                error = data[name]
                if error.shape != selected.shape or error.size > 1000000 or not np.isfinite(error).all():
                    raise ValueError("Invalid per-trial sensory error array")
                values[name] = float(np.mean(error[selected], dtype=np.float64))
                close_check(values[name], expected[name], f"age{age}/{name}", mismatches)
        sensory.append(values)
    return {"checkpoint_update": stored["checkpoint_update"], "evaluation_role": stored.get("evaluation_role", "testing"),
            "classification": measured, "sensory": sensory, "spatial": spatial, "mismatches": mismatches,
            "controls": {"current_input": "memoryless_context", "refitted": "pooled_context_and_age_context",
                         "contextblind": "not_recorded_by_frozen_runner"},
            "sensory_boundary": "Independent mean of saved per-trial errors; forecast tensors were not saved"}


def paired_difference(left, right):
    expected = {61, 62, 63} | set(left) | set(right)
    seeds = sorted(set(left) & set(right))
    differences = [right[seed]-left[seed] for seed in seeds]
    return {"seeds": seeds, "n_network_pairs": len(seeds), "differences": differences,
            "mean_difference": float(np.mean(differences)) if differences else None,
            "missing_left": sorted(set(right)-set(left)), "missing_right": sorted(set(left)-set(right)),
            "missing_both": sorted(expected-set(left)-set(right)), "replicate_unit": "paired_network_seed"}


def recount_reduced(path, provenance):
    totals = defaultdict(lambda: [0., 0])
    for row in lines(path, provenance):
        error = (row["prediction_log_gain"]-row["target_log_gain"])**2
        if not math.isfinite(error):
            raise ValueError("Nonfinite reduced-model prediction")
        totals[row["model"]][0] += error
        totals[row["model"]][1] += 1
    return {name: {"MSE": total/count, "n_rows": count} for name, (total, count) in totals.items()}


def feedback_interactions(rows):
    groups = defaultdict(dict)
    for row in rows:
        key = (row["axis"], row["continuation"])
        if row["branch"] in groups[key]:
            raise ValueError("Duplicate feedback branch")
        change = (row["after"]["context_accuracy"]-row["before"]["context_accuracy"]
                  if "before" in row and "after" in row else row["change"])
        if not math.isfinite(change):
            raise ValueError("Nonfinite feedback change")
        groups[key][row["branch"]] = change
    required = {"perturbed_available", "sham_available", "perturbed_absent", "sham_absent"}
    result = []
    for (axis, continuation), cells in sorted(groups.items()):
        complete = set(cells) == required
        result.append({"axis": axis, "continuation": continuation,
            "status": "recomputed_saved_summary_arithmetic" if complete else "missing_cells",
            "missing": sorted(required-set(cells)), "changes": cells,
            "interaction": ((cells["perturbed_available"]-cells["sham_available"])
                            -(cells["perturbed_absent"]-cells["sham_absent"])) if complete else None,
            "boundary": "No independent refit of common-probe decoding; frozen-policy prediction-only feedback"})
    return result


def x2(directory, provenance):
    saved = read(directory/"results.json", provenance)
    counts = Counter()
    for row in lines(directory/"responses.jsonl", provenance):
        counts[row.get("status", "measured_response")] += 1
    reduced = recount_reduced(directory/"reduced_predictions.jsonl", provenance)
    mismatches = []
    for name, value in reduced.items():
        expected = saved["reduced_models"][name]
        close_check(value["MSE"], expected["heldout_log_gain_MSE"], name, mismatches)
        close_check(value["n_rows"], expected["n"], name+"/n", mismatches)
    topology = {}
    for name, status in saved.get("population_topology", {}).items():
        folder = directory/f"topology_{name}"
        entry = {"reported_status": status, "population_arrays_present": (folder/"population_arrays.npz").is_file()}
        for leaf in ("source.json", "failure.json", "population_topology.json"):
            if (folder/leaf).exists():
                entry[leaf] = read(folder/leaf, provenance)
        if (folder/"population_arrays.npz").exists():
            record(folder/"population_arrays.npz", provenance)
        topology[name] = entry
    freeze = directory/"reduced_model_freeze.json"
    temporal = read(directory/"temporal_transfer.json", provenance)
    return {"parent_checkpoint_update": saved["parent_checkpoint_update"],
            "parent_execution_status": saved["parent_execution_status"],
            "parent_checkpoint_sha256": saved["parent_checkpoint_sha256"],
            "response_status_counts": dict(counts), "reduced_models": reduced,
            "reduced_model_freeze": read(freeze, provenance) if freeze.exists() else {"status": "missing"},
            "topology": topology, "temporal_transfer": {"status": "saved_correct_counts_not_independently_reconstructed",
                "rows": temporal}, "mismatches": mismatches,
            "boundary": "Finite-displacement prediction; no information-loss, attractor or grid-cell claim"}


def x3(directory, provenance):
    saved = read(directory/"results.json", provenance)
    episodes, mismatches = [], []
    fitting = read(directory/"axis_fitting.json", provenance)
    fitting_path = directory/"matched_axis_fitting.npz"
    record(fitting_path, provenance)
    if provenance[str(fitting_path)]["sha256"] != fitting["fitting_history_sha256"]:
        mismatches.append({"metric": "axis_fitting_history_sha256", "status": "hash_mismatch"})
    branches = []
    for branch in saved.get("branches", []):
        entry = dict(branch)
        if "artifact" in branch:
            path = directory/branch["artifact"]
            entry["artifact_present"] = path.is_file()
            if path.is_file():
                record(path, provenance)
                entry["artifact_sha256"] = provenance[str(path)]["sha256"]
                entry["contents_independently_replayed"] = False
            else:
                mismatches.append({"metric": "branch_artifact", "missing": branch["artifact"]})
        branches.append(entry)
    for row in saved["episodes"]:
        path = directory/"evaluation"/f"episode_{row['episode']:03d}.npz"
        record(path, provenance)
        with np.load(path, allow_pickle=False) as raw:
            rewards = raw["rewards"]
            if not np.isfinite(rewards).all():
                raise ValueError("Nonfinite episode rewards")
            correct = bool(len(rewards) and rewards[-1] > .5)
            total = float(np.sum(rewards, dtype=np.float64))
        close_check(total, row["return"], f"episode{row['episode']}/return", mismatches)
        if "correct_response" in row:
            close_check(float(correct), float(row["correct_response"]), f"episode{row['episode']}/correct", mismatches)
        episodes.append({"episode": row["episode"], "correct_response": correct, "return": total,
                         "terminated_saved": row["terminated"], "truncated_saved": row["truncated"]})
    accuracy = float(np.mean([row["correct_response"] for row in episodes]))
    close_check(accuracy, saved["correct_response_rate"], "correct_response_rate", mismatches)
    interactions = feedback_interactions(saved.get("feedback", []))
    for row in interactions:
        if row["interaction"] is not None:
            expected = next((point for point in saved.get("feedback_interactions", [])
                             if (point["axis"], point["continuation"]) == (row["axis"], row["continuation"])), None)
            if expected:
                close_check(row["interaction"], expected["perturbation_by_evidence"], "feedback_interaction", mismatches)
    return {"episodes": episodes, "correct_response_rate": accuracy, "n_episodes": len(episodes),
            "axis_fitting": fitting, "branches": branches,
            "feedback_interactions": interactions, "mismatches": mismatches,
            "boundary": "Frozen-policy prediction-only feedback does not establish full joint policy development"}


def metric_values(probe):
    values = {f"accuracy/{row['variant']}/age{row['age']}": row["accuracy"] for row in probe["classification"]}
    values.update({f"sensory/{name}/age{row['age']}": row[name] for row in probe["sensory"] for name in SENSORY})
    values.update({f"spatial/{source}/{kind}": value for source, rows in probe["spatial"].items() for kind, value in rows.items()})
    return values


def probe_endpoints(case):
    if case["stage"] == "X4":
        first = "pre_common_validation" if case["phase"] == "common" else "validation_0"
    else:
        first = "initialization"
    return [(first, "validation_0"), ("final", "final")]


def topology_metric_rows(case, topology):
    """Extract fixed saved summary scalars, keeping condition and missingness."""
    paths = {
        "h1_longest_lifetime": ("topology", "h1", "longest_lifetime"),
        "h1_sum_finite_lifetimes": ("topology", "h1", "sum_finite_lifetimes"),
        "null_upper_tail_rank": ("topology", "null", "upper_tail_rank"),
        "room_balanced_accuracy": ("decoding", "room", "balanced_accuracy"),
        "room_constant_baseline": ("decoding", "room", "constant_baseline_balanced_accuracy"),
        "local_position_mse": ("decoding", "local_position", "mse"),
        "local_position_training_mean_baseline_mse": ("decoding", "local_position", "training_mean_baseline_mse"),
        "separation_normalized": ("paired_room_separation", "normalized_distance"),
        "separation_crossvalidated_signed": ("paired_room_separation", "cross_validated_normalized_squared_distance"),
        "participation_ratio_raw": ("participation_ratio", "raw_activity"),
        "participation_ratio_standardized": ("participation_ratio", "training_standardized_activity"),
    }
    rows = []
    for condition, entry in topology.items():
        saved = entry.get("population_topology.json")
        row = {"case": case, "endpoint": condition, "condition": condition, "values": {},
               "verification": "saved_summary_scalars_not_independent_metric_replay",
               "reported_status": entry.get("reported_status"),
               "boundary": "Marginal shuffles and zero-input recurrence are not a full time-matched spatial null; no time-mean residual control was recorded"}
        if saved is not None:
            for name, keys in paths.items():
                value = saved
                for key in keys:
                    value = value.get(key) if isinstance(value, dict) else None
                if value is not None and not math.isfinite(float(value)):
                    raise ValueError("Nonfinite saved population scalar: "+name)
                row["values"]["population/"+name] = float(value) if value is not None else None
            null = saved.get("topology", {}).get("null", {}).get("longest_h1")
            if null is not None and (not len(null) or not all(math.isfinite(float(value)) for value in null)):
                raise ValueError("Invalid saved H1 shuffle reference")
            row["values"]["population/null_longest_h1_mean"] = float(np.mean(null, dtype=np.float64)) if null is not None else None
            row["missing_scalar_metrics"] = [name for name, value in row["values"].items() if value is None]
        else:
            row["missing_scalar_metrics"] = ["population/"+name for name in (*paths, "null_longest_h1_mean")]
        rows.append(row)
    return rows


def comparisons(metric_rows):
    """Descriptive one-factor contrasts, retaining the full paired-seed denominator."""
    tables = defaultdict(dict)
    metadata = {}
    for row in metric_rows:
        case = row["case"]
        if case["stage"] in ("X1", "X2"):
            design = {"arm": case["arm"]["id"]}
        elif case["stage"] == "X3":
            design = {key: case[key] for key in ("mode", "distance", "evidence")}
        else:
            design = {key: case.get(key) for key in ("phase", "schedule", "objective", "optimizer_mode")}
        encoded = json.dumps(design, sort_keys=True)
        for name, value in row["values"].items():
            if value is None:
                continue
            if not math.isfinite(value):
                raise ValueError("Nonfinite seed comparison value")
            key = (case["stage"], row["endpoint"], name, encoded)
            if case["seed"] in tables[key]:
                raise ValueError("Duplicate network seed for a contrast cell")
            tables[key][case["seed"]] = value
            metadata[key] = design
    result = []
    strata = defaultdict(list)
    for key in tables:
        strata[key[:3]].append(key)
    for (stage, endpoint, metric), keys in sorted(strata.items()):
        for left, right in combinations(sorted(keys), 2):
            changed = [name for name in metadata[left] if metadata[left][name] != metadata[right][name]]
            if len(changed) == 1:
                result.append({"stage": stage, "endpoint": endpoint, "metric": metric, "factor": changed[0],
                               "left": metadata[left], "right": metadata[right],
                               **paired_difference(tables[left], tables[right])})
                if metric.startswith("population/"):
                    result[-1].update(condition=endpoint, verification="saved_summary_scalars_not_independent_metric_replay")
    conditions = defaultdict(dict)
    for key in tables:
        stage, endpoint, metric, design = key
        if stage == "X2" and metric.startswith("population/"):
            conditions[metric, design][endpoint] = key
    for (metric, design), keys in sorted(conditions.items()):
        for left_condition, right_condition in (("initial", "final"), ("zero_input_recurrence", "final")):
            if left_condition not in keys and right_condition not in keys:
                continue
            left = tables[keys[left_condition]] if left_condition in keys else {}
            right = tables[keys[right_condition]] if right_condition in keys else {}
            result.append({"stage": "X2", "metric": metric, "factor": "condition", "design": json.loads(design),
                           "left_condition": left_condition, "right_condition": right_condition,
                           "verification": "saved_summary_scalars_not_independent_metric_replay",
                           **paired_difference(left, right)})
    return result


def run(results, out, stop_epoch):
    global DEADLINE
    DEADLINE = min(stop_epoch, time.time()+1800)
    tick()
    out.mkdir(parents=True, exist_ok=False)
    provenance, metrics, failures, mismatches = {}, [], [], []
    calibration = calibrate()
    reconciliation = reconcile(results, provenance)
    config = read(results/"effective_config.json", provenance)
    source_manifest = read(results/"source_manifest.json", provenance)
    write_json(out/"reconciliation.json", reconciliation)
    with (out/"cases.jsonl").open("x") as stream:
        for row in reconciliation["rows"]:
            tick()
            case, directory = row["case"], results/row["case"]["id"]
            analyzed = {**row, "analysis_status": "not_recorded_or_not_applicable"}
            try:
                if case["stage"] in ("X1", "X4"):
                    probes = {}
                    for endpoint, leaf in probe_endpoints(case):
                        if (directory/leaf/"summary.json").exists():
                            probes[endpoint] = recount_probe(directory/leaf, provenance)
                            metrics.append({"case": case, "endpoint": endpoint, "values": metric_values(probes[endpoint])})
                            mismatches.extend({"case": case["id"], "endpoint": endpoint, **item} for item in probes[endpoint]["mismatches"])
                        else:
                            probes[endpoint] = {"status": "not_recorded"}
                    if row["status"] == "complete" and probes["final"].get("status") == "not_recorded":
                        raise FileNotFoundError("Completed case lacks final probe")
                    analyzed.update(analysis_status="recounted_available_probes", probes=probes)
                    if case["stage"] == "X4" and (directory/"results.json").exists():
                        saved = read(directory/"results.json", provenance)
                        threshold = config.get("X4", {}).get("criterion")
                        curve = []
                        for folder in sorted(directory.glob("validation_*"), key=lambda path: int(path.name.split("_")[-1])):
                            if (folder/"summary.json").exists():
                                point = recount_probe(folder, provenance)
                                mismatches.extend({"case": case["id"], "validation": folder.name, **item} for item in point["mismatches"])
                                actors = [r["accuracy"] for r in point["classification"] if r["variant"] == "original_actor"]
                                curve.append({"update": int(folder.name.split("_")[-1]), "all_ages_actor_accuracy": actors})
                        crossed = [r["update"] for r in curve if threshold is not None and r["all_ages_actor_accuracy"]
                                   and all(value >= threshold for value in r["all_ages_actor_accuracy"])]
                        criterion = {"threshold": threshold, "validation_curve": curve,
                                     "time_to_criterion": crossed[0] if crossed else None,
                                     "criterion_censored": not bool(crossed),
                                     "verification": "frozen_validation_recount" if threshold is not None else "threshold_unverified"}
                        if threshold is not None and criterion["time_to_criterion"] != saved.get("time_to_criterion"):
                            mismatches.append({"case": case["id"], "metric": "time_to_criterion", "recomputed": criterion["time_to_criterion"], "recorded": saved.get("time_to_criterion")})
                        analyzed["criterion"] = criterion
                        analyzed["schedule"] = read(directory/"schedule.json", provenance)
                        analyzed["regime_contracts"] = read(directory/"regime_contracts.json", provenance)
                elif case["stage"] in ("X2", "X3") and (directory/"results.json").exists():
                    value = (x2 if case["stage"] == "X2" else x3)(directory, provenance)
                    analyzed.update(analysis_status="recounted_saved_raw_evidence", evidence=value)
                    mismatches.extend({"case": case["id"], **item} for item in value["mismatches"])
                    values = ({"response_accuracy": value["correct_response_rate"]} if case["stage"] == "X3" else
                              {"reduced_MSE/"+key: point["MSE"] for key, point in value["reduced_models"].items()})
                    metrics.append({"case": case, "endpoint": "final", "values": values})
                    if case["stage"] == "X2":
                        metrics.extend(topology_metric_rows(case, value["topology"]))
                elif case["stage"] == "X5":
                    analyzed["analysis_status"] = "owned_by_transfer_recounter"
                elif row["status"] == "complete" and case["stage"] in ("X2", "X3"):
                    raise FileNotFoundError("Completed case lacks results.json")
            except (TimeoutError, MemoryError):
                raise
            except Exception as error:
                analyzed.update(analysis_status="recount_failed", error=repr(error))
                failures.append({"case": case["id"], "error": repr(error)})
            stream.write(json.dumps(analyzed, allow_nan=False)+"\n")
            stream.flush()
    write_json(out/"paired_contrasts.json", comparisons(metrics))
    write_json(out/"seed_metrics.json", metrics)
    record(Path(__file__), provenance)
    record(SUMMARY_SOURCE, provenance)
    write_json(out/"input_manifest.json", provenance)
    issues = (reconciliation["registered"] != 550 or reconciliation["missing_status"]
              or reconciliation["identity_disagreements"] or reconciliation["campaign_status_disagreements"]
              or failures or mismatches)
    summary = {"status": "recount_issues" if issues else "available_artifacts_recounted",
        "registered": reconciliation["registered"], "status_counts": reconciliation["status_counts"],
        "stage_counts": reconciliation["stage_counts"], "calibration": calibration,
        "failures": failures, "mismatches": mismatches, "stop_epoch": stop_epoch,
        "source_manifest_entries": len(source_manifest), "runtime_source_files_verified": False,
        "archive_transport_verified": False, "replicate_unit": "paired_network_initialization_seed",
        "scientific_completion": False,
        "limits": ["No new decoder fits or checkpoint reconstruction",
                   "Initialization absent when not recorded; validation and final testing remain distinct",
                   "Sensory errors are stored per-trial values, not reconstructed forecasts",
                   "Temporal transfer and feedback decoding retain saved-summary verification limits",
                   "Population seed contrasts use saved diagnostic scalars, not independent topology/decoder replay",
                   "Marginal shuffles and zero-input recurrence are not full time-matched spatial nulls; no time-mean residual control was recorded",
                   "Nested topology and axis statuses do not become successful from case completion",
                   "Frames, branches, ages and episodes do not increase independent network n",
                   "X5 scientific scoring belongs to the separate transfer recounter"]}
    write_json(out/"summary.json", summary)
    print(json.dumps(summary, allow_nan=False), flush=True)
    return 2 if issues else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--stop-epoch", type=float, default=1792396471)
    args = parser.parse_args()
    raise SystemExit(run(args.results.resolve(), args.out.resolve(), args.stop_epoch))
