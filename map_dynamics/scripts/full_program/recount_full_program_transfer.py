"""Frozen X5 recount on the authorized bounded AWS CPU host, without training.

Peak arrays: at most 4096 x 500 x 8 bytes per decoder matrix, at most
16 matrix-sized solver/preprocessing copies, and one <=128 MiB inflated NPZ.
Allow 512 MiB for imports and metadata within the external 2 GiB ceiling.
No population arrays accumulate between files. No state-by-state matrix forms.
Caller must enforce MemoryMax=2G, CPUQuota<=200%, RuntimeMaxSec<=1800 and
the original campaign stop. A fresh output directory has exactly one writer.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time
import zipfile

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "2")

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from recount_common import guard, read_json, sha256, write_json

FROZEN_UPDATES = (0, 30, 60, 120)
BASELINES = ("size", "pathlength", "cueage")


def emit(stream, value):
    stream.write(json.dumps(value, allow_nan=False) + "\n")
    stream.flush()


def tick(deadline):
    guard(deadline, "Original campaign or bounded recount deadline reached", "Transfer recount RSS exceeds 2 GiB")


def error_auc(curve):
    """Integrate error over all frozen endpoints, without endpoint selection."""
    updates = [row["update"] for row in curve]
    accuracies = np.asarray([row["accuracy"] for row in curve], dtype=np.float64)
    if (tuple(updates) != FROZEN_UPDATES or not np.isfinite(accuracies).all()
            or np.any((accuracies < 0) | (accuracies > 1))):
        raise ValueError("Curve does not contain the exact ordered frozen endpoints")
    return float(np.trapezoid(1 - accuracies, np.asarray(updates)) / FROZEN_UPDATES[-1])


def recount_evaluation(path):
    """Reuse diagnostics.decode unchanged on the stored original split roles."""
    from map_dynamics.diagnostics import decode
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        if sum(item.file_size for item in archive.infolist()) > 128 * 2**20:
            raise MemoryError("Evaluation inflated NPZ exceeds 128 MiB")
    with np.load(path, allow_pickle=False) as raw:
        prediction, target, bayes = (raw[key] for key in ("prediction", "target", "Bayes_prediction"))
        n = len(target)
        if (not 1 <= n <= 4096 or target.shape != (n,)
                or prediction.shape != target.shape or bayes.shape != target.shape
                or not all(np.isfinite(value).all() for value in (prediction, target, bayes))
                or not all(np.isin(value, (0, 1)).all() for value in (prediction, target, bayes))):
            raise ValueError("Invalid binary task choices or targets")
        logits = raw["logits"]
        if logits.shape != (n, 2) or not np.isfinite(logits).all():
            raise ValueError("Invalid saved actor logits")
        activity, current, room, roles = (raw[key] for key in ("activity", "current_input", "room", "roles"))
        if (activity.ndim != 2 or current.ndim != 2 or activity.shape[0] != n
                or current.shape[0] != n or activity.shape[1] > 500 or current.shape[1] > 500
                or room.ndim != 2 or room.shape[0] != n or room.shape[1] < 2
                or roles.shape != (n,) or not np.isin(roles, ("fitting", "validation", "testing")).all()):
            raise ValueError("Invalid bounded population, room labels, or split roles")
        family = raw["family"]
        if family.shape != (n,):
            raise ValueError("Invalid trajectory-family array")
        for identity in np.unique(family):
            if len(np.unique(roles[family == identity])) != 1:
                raise ValueError("Trajectory family crosses decoder split roles")
        labels = room[:, -2]
        hidden = decode(activity, labels, roles)
        memoryless = decode(current, labels, roles)
        _, counts = np.unique(labels[roles == "testing"], return_counts=True)
        _, task_counts = np.unique(target, return_counts=True)
        return {"update": int(path.stem.split("_")[-1]),
                "accuracy": float(np.mean(prediction == target)),
                "history_Bayes_accuracy": float(np.mean(bayes == target)),
                "task_majority_accuracy": float(task_counts.max() / n),
                "logit_prediction_mismatches": int(np.count_nonzero(logits.argmax(-1) != prediction)),
                "refitted_room_accuracy": hidden["accuracy"],
                "current_input_room_accuracy": memoryless["accuracy"],
                "room_test_majority_accuracy": float(counts.max() / counts.sum()),
                "room_classes": np.unique(labels).tolist(),
                "hidden_decoder": {key: hidden[key] for key in ("estimator", "kind", "n_fitting", "n_testing", "preprocessing_hash")},
                "input_decoder": {key: memoryless[key] for key in ("estimator", "kind", "n_fitting", "n_testing", "preprocessing_hash")},
                "n": n, "families": len(np.unique(family)), "data_sha256": sha256(path),
                "Bayes_filter_independently_replayed": False}


def prospective_checks(prediction, payload, case, status, descriptor, development_families, untouched_families):
    """Audit recorded ordering and identity; do not imply checkpoint replay."""
    saved, started = payload.get("predictions_saved_epoch"), status.get("started_epoch")
    time_valid = (isinstance(saved, (int, float)) and isinstance(started, (int, float))
                  and math.isfinite(saved) and math.isfinite(started) and saved < started)
    frozen_hash = prediction.get("initial_model_sha256")
    hash_matches = (isinstance(frozen_hash, str) and len(frozen_hash) == 64
                    and all(character in "0123456789abcdef" for character in frozen_hash)
                    and frozen_hash == descriptor.get("initial_model_sha256"))
    descriptor_matches = (isinstance(prediction.get("descriptor"), list)
                          and prediction["descriptor"] == descriptor.get("values"))
    checks = {"predictions_precede_started_epoch": time_valid,
              "recorded_initial_hash_matches": hash_matches,
              "recorded_descriptor_matches": descriptor_matches,
              "outcome_access_flag_false": payload.get("untouched_adaptation_outcomes_opened") is False,
              "prediction_case_matches": prediction.get("layout_family") == case.get("layout_family")
                  and prediction.get("mode") == case.get("mode") and case.get("phase") == "untouched",
              "manifest_layout_split_disjoint": bool(development_families) and bool(untouched_families)
                  and set(development_families).isdisjoint(untouched_families)
                  and case.get("layout_family") in untouched_families}
    return {**checks, "valid": all(checks.values()),
            "reasons": [key for key, value in checks.items() if not value],
            "predictions_saved_epoch": saved, "started_epoch": started,
            "checkpoint_hash_independently_replayed": False,
            "frozen_predictor_training_groups_independently_replayed": False}


def condition(row, exclude=()):
    keys = ("seed", "parent", "mode", "phase", "layout_family", "scale", "axis")
    return {key: row.get(key) for key in keys if key not in exclude}


def paired_differences(rows, field, first, second):
    """Pair exact conditions before any averaging; retain unsupported pairs."""
    groups = {}
    for row in rows:
        if row.get(field) not in (first, second) or row.get("phase") == "prospective":
            continue
        metadata = condition(row, exclude=(field,))
        key = json.dumps(metadata, sort_keys=True)
        group = groups.setdefault(key, {"metadata": metadata, "members": {}})
        if row[field] in group["members"]:
            raise ValueError("Duplicate case in a matched transfer condition")
        group["members"][row[field]] = row
    pairs = []
    for group in groups.values():
        members = group["members"]
        a, b = members.get(first), members.get(second)
        values = [row.get("fixed_budget_error_AUC") if row else None for row in (a, b)]
        valid = all(isinstance(value, (int, float)) and math.isfinite(value) for value in values)
        pairs.append({**group["metadata"], "field": field, "A": first, "B": second,
                      "case_A": a["id"] if a else None, "case_B": b["id"] if b else None,
                      "source_status_A": a.get("source_status") if a else "missing_record",
                      "source_status_B": b.get("source_status") if b else "missing_record",
                      "status": "paired" if valid else "missing_or_unscored_member",
                      "difference_A_minus_B": float(values[0] - values[1]) if valid else None})
    return pairs


def prospective_mse(rows):
    """Average squared errors within seed, then compare the same network seeds."""
    groups = defaultdict(list)
    for row in rows:
        if row.get("valid"):
            values = [row.get("actual_error_AUC"), row.get("predicted_error_AUC"),
                      *(row.get("baselines", {}).get(name) for name in BASELINES)]
            if all(isinstance(value, (int, float)) and math.isfinite(value) for value in values):
                groups[row["parent"], row["mode"], row["seed"]].append(row)
    seeds = []
    for (parent, mode, seed), members in sorted(groups.items()):
        actual = np.asarray([row["actual_error_AUC"] for row in members])
        predicted = np.asarray([row["predicted_error_AUC"] for row in members])
        baseline = {name: float(np.mean([(row["baselines"][name] - row["actual_error_AUC"])**2
                                         for row in members])) for name in BASELINES}
        seeds.append({"parent": parent, "mode": mode, "seed": seed, "n_layout_rows": len(members),
                      "predictor_MSE": float(np.mean((predicted - actual)**2)), "baseline_MSE": baseline})
    comparisons = []
    for parent, mode in sorted({(row["parent"], row["mode"]) for row in seeds}):
        selected = [row for row in seeds if (row["parent"], row["mode"]) == (parent, mode)]
        for name in BASELINES:
            comparisons.append({"parent": parent, "mode": mode, "baseline": name,
                "n_network_seeds": len(selected), "seeds": [row["seed"] for row in selected],
                "mean_predictor_MSE": float(np.mean([row["predictor_MSE"] for row in selected])),
                "mean_baseline_MSE": float(np.mean([row["baseline_MSE"][name] for row in selected])),
                "mean_predictor_minus_baseline_MSE": float(np.mean([
                    row["predictor_MSE"] - row["baseline_MSE"][name] for row in selected]))})
    return {"seed_rows": seeds, "paired_seed_comparisons": comparisons,
            "invalid_rows": sum(not row.get("valid", False) for row in rows),
            "replicate_unit": "Paired network seed; layouts and modes are nested conditions"}


def seed_tables(rows):
    groups = defaultdict(list)
    for row in rows:
        if row.get("phase") != "prospective":
            key = json.dumps(condition(row, exclude=("layout_family",)), sort_keys=True)
            groups[key].append(row)
    tables = []
    for key, members in sorted(groups.items()):
        table = {**json.loads(key), "registered_cases": len(members),
                 "source_status_counts": dict(Counter(row["source_status"] for row in members)),
                 "scored_cases": sum(row.get("fixed_budget_error_AUC") is not None for row in members),
                 "case_ids": [row["id"] for row in members]}
        for metric in ("fixed_budget_error_AUC", "initial_accuracy", "final_accuracy", "initial_history_Bayes_accuracy",
                       "final_history_Bayes_accuracy", "initial_refitted_room_accuracy", "final_refitted_room_accuracy",
                       "initial_current_input_room_accuracy", "final_current_input_room_accuracy"):
            values = [row[metric] for row in members if row.get(metric) is not None]
            table[metric] = {"mean": float(np.mean(values)) if values else None, "n_cases": len(values)}
        tables.append(table)
    return tables


def compare_saved(raw, saved, names, location):
    disagreements = []
    for name in names:
        a, b = raw.get(name), saved.get(name)
        if (not isinstance(b, (int, float)) or not math.isfinite(b)
                or a is None or not np.isclose(a, b, rtol=1e-7, atol=1e-10)):
            disagreements.append({"location": location, "metric": name, "raw": a, "saved": b})
    return disagreements


def run(results, out, *, stop_epoch=None):
    results, out = Path(results).resolve(), Path(out).resolve()
    if out == results or out.is_relative_to(results):
        raise ValueError("Recount output must not modify the source results")
    out.mkdir(parents=True, exist_ok=False)
    started = time.time()
    deadline = min(started + 1800, stop_epoch if stop_epoch is not None else float("inf"))
    streams = {name: (out / f"{name}.jsonl").open("x") for name in
               ("cases", "evaluations", "prospective", "paired_contrasts", "seed_tables", "provenance")}
    seen = set()

    def load(path):
        path = Path(path)
        if path not in seen:
            emit(streams["provenance"], {"path": str(path), "sha256": sha256(path)})
            seen.add(path)
        return read_json(path)

    rows, prospective = [], []
    try:
        manifest = load(results / "manifest.json")
        if len({row["id"] for row in manifest}) != len(manifest):
            raise ValueError("Duplicate registered campaign IDs")
        manifest_by_id = {row["id"]: row for row in manifest}
        registered = [row for row in manifest if row["stage"] == "X5"]
        config = load(results / "effective_config.json")
        if tuple(config["X5"]["checkpoints_at_updates"]) != FROZEN_UPDATES or config["X5"]["adaptation_updates"] != 120:
            raise ValueError("Source config differs from frozen X5 endpoints")
        status_path = results / "campaign_status.json"
        if status_path.exists():
            campaign = load(status_path)
            deadline = min(deadline, campaign.get("stop_epoch", deadline))
        source_manifest = load(results / "source_manifest.json")
        import map_dynamics.diagnostics as diagnostics
        decoder_path = Path(diagnostics.__file__)
        decoder_hash = sha256(decoder_path)
        original_hash = source_manifest.get("src/map_dynamics/diagnostics.py")
        if decoder_hash != original_hash:
            raise ValueError("Loaded decoder source differs from frozen campaign source")
        provenance = {"script": str(Path(__file__).resolve()), "script_sha256": sha256(__file__),
                      "decoder_source": str(decoder_path), "decoder_sha256": decoder_hash,
                      "frozen_decoder_sha256": original_hash, "decoder_source_matches": True,
                      "results": str(results), "started_epoch": started, "deadline_epoch": deadline,
                      "registered_campaign_records": len(manifest), "registered_X5_records": len(registered),
                      "expected_X5_records": 414, "X5_denominator_matches": len(registered) == 414,
                      "numpy_version": np.__version__, "argv": sys.argv}
        write_json(out / "metadata.json", provenance)
        for case in registered:
            row = {**case, "source_status": "missing_status", "recount_status": "notstarted",
                   "fixed_budget_error_AUC": None, "disagreements": []}
            path = results / case["id"] / "status.json"
            try:
                raw_status = load(path)
                if raw_status.get("id") != case["id"]:
                    raise ValueError("Raw status ID differs from manifest")
                row["source_status"] = raw_status["status"]
                row["started_epoch"] = raw_status.get("started_epoch")
            except Exception as error:
                row["status_error"] = repr(error)
            rows.append(row)
        for row in rows:
            folder = results / row["id"]
            try:
                tick(deadline)
                if row["phase"] == "prospective":
                    row["recount_status"] = "frozen_predictions_joined_separately"
                else:
                    curve = []
                    saved = load(folder / "results.json") if (folder / "results.json").exists() else {}
                    saved_curve = {entry["update"]: entry for entry in saved.get("curve", [])}
                    files = sorted(folder.glob("evaluation_*.npz"), key=lambda path: int(path.stem.split("_")[-1]))
                    for path in files:
                        tick(deadline)
                        try:
                            measured = recount_evaluation(path)
                            row["disagreements"].extend(compare_saved(measured, saved_curve.get(measured["update"], {}),
                                ("accuracy", "history_Bayes_accuracy", "refitted_room_accuracy", "current_input_room_accuracy", "n", "families"), str(path)))
                            if measured["logit_prediction_mismatches"]:
                                row["disagreements"].append({"location": str(path), "metric": "logit_prediction_mismatches",
                                                             "raw": measured["logit_prediction_mismatches"], "saved": 0})
                            emit(streams["evaluations"], {"case_id": row["id"], "seed": row["seed"], **measured})
                            curve.append(measured)
                        except Exception as error:
                            emit(streams["evaluations"], {"case_id": row["id"], "path": str(path), "status": "failed", "error": repr(error)})
                    row["recorded_updates"] = [entry["update"] for entry in curve]
                    for prefix, update in (("initial", 0), ("final", 120)):
                        endpoint = next((entry for entry in curve if entry["update"] == update), {})
                        for metric in ("accuracy", "history_Bayes_accuracy", "refitted_room_accuracy", "current_input_room_accuracy"):
                            row[f"{prefix}_{metric}"] = endpoint.get(metric)
                    row["fixed_budget_error_AUC"] = error_auc(curve)
                    row["disagreements"].extend(compare_saved(
                        {"fixed_budget_error_AUC": row["fixed_budget_error_AUC"], "fixed_budget_AUC": 1-row["fixed_budget_error_AUC"]},
                        saved, ("fixed_budget_error_AUC", "fixed_budget_AUC"), str(folder / "results.json")))
                    row["recount_status"] = "disagreement" if row["disagreements"] else "complete"
            except TimeoutError as error:
                row.update(recount_status="censored_recount_deadline", recount_error=str(error))
            except Exception as error:
                row.update(recount_status="missing_or_invalid_artifacts", recount_error=repr(error))
            emit(streams["cases"], row)
        for row in rows:
            if row.get("phase") != "untouched":
                continue
            joined = {**condition(row), "id": row["id"], "source_status": row["source_status"],
                      "actual_error_AUC": row["fixed_budget_error_AUC"], "valid": False}
            try:
                tick(deadline)
                predictor = results / row["dependencies"][1]
                payload = load(predictor / "untouched_predictions.json")
                matching = [entry for entry in payload["predictions"]
                            if entry["mode"] == row["mode"] and entry["layout_family"] == row["layout_family"]]
                if len(matching) != 1:
                    raise ValueError("Frozen prediction mapping is missing or duplicated")
                prediction = matching[0]
                descriptor = load(results / row["id"] / "descriptor.json")
                related = [case for case in registered if case["seed"] == row["seed"] and case["parent"] == row["parent"]]
                declared_predictor = manifest_by_id[row["dependencies"][1]]
                training_cases = [manifest_by_id[identity] for identity in declared_predictor["dependencies"]]
                if (not training_cases or any(case.get("phase") != "development" or case.get("seed") != row["seed"]
                        or case.get("parent") != row["parent"] for case in training_cases)):
                    raise ValueError("Frozen predictor dependencies cross the declared development split")
                development = {case["layout_family"] for case in training_cases}
                untouched = {case["layout_family"] for case in related if case["phase"] == "untouched"}
                checks = prospective_checks(prediction, payload, row, row, descriptor, development, untouched)
                joined.update(**checks, predicted_error_AUC=prediction["predicted_error_AUC"],
                              baselines=prediction["baselines"], predictor_case=row["dependencies"][1],
                              development_layout_families=sorted(development), untouched_layout_families=sorted(untouched))
                values = [joined["actual_error_AUC"], joined["predicted_error_AUC"],
                          *(joined["baselines"].get(name) for name in BASELINES)]
                if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in values):
                    joined["valid"] = False
                    joined["reasons"].append("missing_or_nonfinite_prediction_or_actual")
                if row["disagreements"]:
                    joined["valid"] = False
                    joined["reasons"].append("raw_saved_score_disagreement")
            except Exception as error:
                joined.update(valid=False, error=repr(error))
            prospective.append(joined)
            emit(streams["prospective"], joined)
        pairs = []
        for field, values in (("mode", config["X5"]["modes"]), ("parent", config["X5"]["parents"])):
            for first, second in itertools.combinations(values, 2):
                for paired in paired_differences(rows, field, first, second):
                    emit(streams["paired_contrasts"], paired)
                    pairs.append(paired)
        tables = seed_tables(rows)
        for table in tables:
            emit(streams["seed_tables"], {"table_type": "condition_means", **table})
        # Layout families remain nested: average matched differences within
        # each network seed before the descriptive cross-seed comparison.
        pair_groups = defaultdict(list)
        pair_keys = ("field", "A", "B", "seed", "parent", "mode", "phase", "scale", "axis")
        for pair in pairs:
            key = json.dumps({name: pair.get(name) for name in pair_keys}, sort_keys=True)
            pair_groups[key].append(pair)
        paired_seeds = []
        for key, members in sorted(pair_groups.items()):
            values = [row["difference_A_minus_B"] for row in members if row["status"] == "paired"]
            item = {**json.loads(key), "registered_condition_pairs": len(members),
                    "scored_condition_pairs": len(values),
                    "mean_difference_A_minus_B": float(np.mean(values)) if values else None}
            paired_seeds.append(item)
            emit(streams["seed_tables"], {"table_type": "paired_condition_differences", **item})
        across_seeds = defaultdict(list)
        for item in paired_seeds:
            key = json.dumps({name: item[name] for name in pair_keys if name != "seed"}, sort_keys=True)
            across_seeds[key].append(item)
        paired_summary = []
        for key, members in sorted(across_seeds.items()):
            supported = [row for row in members if row["mean_difference_A_minus_B"] is not None]
            values = [row["mean_difference_A_minus_B"] for row in supported]
            paired_summary.append({**json.loads(key), "registered_network_seeds": len(members),
                "n_network_seeds": len(supported), "seeds": [row["seed"] for row in supported],
                "mean_difference_A_minus_B": float(np.mean(values)) if values else None,
                "per_seed": members})
        summary = {**provenance, "finished_epoch": time.time(),
                   "source_status_counts": dict(Counter(row["source_status"] for row in rows)),
                   "recount_status_counts": dict(Counter(row["recount_status"] for row in rows)),
                   "raw_score_disagreements": sum(len(row["disagreements"]) for row in rows),
                   "complete_raw_curves": sum(row["fixed_budget_error_AUC"] is not None for row in rows),
                   "prospective": prospective_mse(prospective),
                   "matched_condition_pairs": dict(Counter(row["status"] for row in pairs)),
                   "paired_seed_comparisons": paired_summary,
                   "seed_table_rows": len(tables), "full_program_scientifically_complete": False,
                   "limits": ["Network seeds are replicate units; layout families and modes are nested conditions.",
                              "Response targets require parity, not complete room identity.",
                              "Refitted linear decoding measures accessibility, not absence of nonlinear information.",
                              "Bayes choices are rescored from saved arrays; the history filter is not replayed.",
                              "Initialization hashes and descriptors are compared as recorded; model states are not replayed.",
                              "Missing full curves remain missing; no extrapolation, imputation, or endpoint selection."]}
        write_json(out / "summary.json", summary)
        return summary
    finally:
        for stream in streams.values():
            stream.close()


def analysis_exit_code(summary):
    counts = summary["recount_status_counts"]
    allowed = {"complete", "frozen_predictions_joined_separately"}
    valid = (summary["X5_denominator_matches"] and summary["raw_score_disagreements"] == 0
             and sum(counts.values()) == 414
             and all(name in allowed or count == 0 for name, count in counts.items())
             and summary["prospective"]["invalid_rows"] == 0)
    return 0 if valid else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stop-epoch", type=float)
    args = parser.parse_args()
    summary = run(args.results, args.out, stop_epoch=args.stop_epoch)
    print(json.dumps({key: summary[key] for key in ("registered_X5_records", "source_status_counts", "recount_status_counts", "raw_score_disagreements")}))
    raise SystemExit(analysis_exit_code(summary))


if __name__ == "__main__":
    main()
