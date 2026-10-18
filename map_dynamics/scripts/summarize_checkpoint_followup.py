"""Recount frozen-checkpoint follow-up JSON on AWS; no fitting or training.

One network's JSON is loaded at a time. Memory scales with its saved prediction
rows, not trajectories or checkpoints. Use the existing managed worker cap.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median


def summarize(campaign, result):
    config = json.loads((campaign/"config.json").read_text())
    arms = config["design"]["main_arms"]+config["design"]["positive_controls"]
    jobs = [(f"{a['id']}__seed{s}", a["id"], s) for s in config["design"]["initialization_seeds"] for a in arms]
    jobs += [(f"initial_baseline_seed{s}", "initial", s) for s in config["design"]["initialization_seeds"]]
    missing, mismatches, networks = [], [], {}

    def read(path):
        if not path.is_file():
            missing.append(str(path))
            return None
        return json.loads(path.read_text())

    def compare(label, actual, stored):
        if stored is None or actual is None or not math.isclose(actual, stored, rel_tol=1e-6, abs_tol=1e-8):
            mismatches.append({"field": label, "recomputed": actual, "stored": stored})

    def classification(record, label):
        target, prediction = record["target"], record["prediction"]
        if not target or len(target) != len(prediction) or len(set(record["indices"])) != len(target):
            mismatches.append({"field": label, "error": "invalid or duplicate prediction rows"})
            return None
        accuracy = mean(a == b for a, b in zip(target, prediction))
        compare(label, accuracy, record.get("accuracy"))
        return {"accuracy": accuracy, "n_trials": len(target),
                **{k: record[k] for k in ("trained", "privileged_analyst_query") if k in record}}

    def errors(records, label):
        if not records:
            missing.append(label)
            return None
        values, outside, seen = [], [], set()
        for row in records:
            key = (row["index"], row["source_context"])
            if key in seen:
                mismatches.append({"field": label, "error": "duplicate spatial prediction", "key": key})
            seen.add(key)
            value = mean((a-b)**2 for a, b in zip(row["target"], row["prediction"]))
            compare(label+"/row"+str(key), value, row.get("squared_error"))
            values.append(value)
            outside.append(any(p < 1 or p > 18 for p in row["prediction"]))
        return {"MSE": mean(values), "median_squared_error": median(values), "max_squared_error": max(values),
                "outside_arena_fraction": mean(outside), "n_predictions": len(values)}

    def spatial(audit, label, stored_original):
        if audit is None:
            return None
        original = {}
        for kind in ("within", "cross"):
            original[kind] = errors([r for r in audit["original"]["predictions"] if r["kind"] == kind], label+"/original/"+kind)
            if original[kind] is not None:
                compare(label+"/original/"+kind, original[kind]["MSE"], audit["original"].get(kind+"_context_coordinate_MSE"))
                if stored_original is not None:
                    compare(label+"/campaign/"+kind, original[kind]["MSE"], stored_original.get(kind+"_context_coordinate_MSE"))
        variants = []
        for index, variant in enumerate(audit["variants"]):
            row = {k: variant[k] for k in ("standardized", "alpha", "solver")}
            row["metrics"] = {}
            for role in ("validation", "testing"):
                for kind in ("within", "cross"):
                    key = role+"_"+kind
                    value = errors([r for r in variant["predictions"] if r["role"] == role and r["kind"] == kind], label+f"/{index}/{key}")
                    row["metrics"][key] = value
                    if value:
                        for metric, stored in variant["metrics"][key].items():
                            compare(label+f"/{index}/{key}/{metric}", value.get(metric), stored)
            variants.append(row)
        eligible = [i for i, v in enumerate(variants) if v["metrics"]["validation_within"] is not None]
        selected = min(eligible, key=lambda i: variants[i]["metrics"]["validation_within"]["MSE"]) if eligible else None
        compare(label+"/validation_selection", selected, audit.get("selected_variant"))
        svd1 = next((v for v in variants if v["standardized"] and v["alpha"] == 1.), None)
        return {"original": original, "variants": variants, "selected_variant": selected,
                "selected": variants[selected] if selected is not None else None,
                "original_minus_standardized_SVD_alpha1": {k: original[k]["MSE"]-svd1["metrics"]["testing_"+k]["MSE"] for k in original} if svd1 and all(original.values()) else None,
                "fit_diagnostics": audit["fit_diagnostics"], "support": audit["support"],
                "selection": audit["selection"], "boundary": audit["boundary"]}

    expected_recoveries = []
    for name, arm, seed in jobs:
        original = campaign/name/("final_testing" if arm != "initial" else "")/"summary.json"
        recovered = result/"recovered"/name
        if not original.is_file():
            expected_recoveries.append(name)
        summary_path = original if original.is_file() else recovered/"summary.json"
        summary = read(summary_path)
        directory = result/"diagnostics"/name
        receipt = read(directory/"receipt.json")
        matched = read(directory/"matched_states.json")
        row = {"arm": arm, "seed": seed, "receipt": receipt, "summary_source": str(summary_path), "matched_states": []}
        if (recovered/"recovery_receipt.json").is_file():
            row["recovery_receipt"] = read(recovered/"recovery_receipt.json")
        if summary is not None:
            row["checkpoint_update"] = summary["checkpoint_update"]
            compare(name+"/checkpoint_update", summary["checkpoint_update"], 0 if arm == "initial" else config["learning"]["rollout_updates"])
            if receipt:
                compare(name+"/receipt_checkpoint_update", receipt.get("checkpoint_update"), summary["checkpoint_update"])
            row["sensory_prediction_source"] = "Stored evaluation summary, not recomputed from per-trial sensory arrays"
            row["sensory_by_age"] = [{k: r[k] for k in ("cue_age_at_response", "n_trials", "n_families", "raw_RGB_MSE", "arena_RGB_MSE", "repeat_raw_RGB_MSE", "repeat_arena_RGB_MSE") if k in r} for r in summary["rows"]]
        if matched is not None:
            for age_row in matched["rows"]:
                item = {k: age_row[k] for k in ("response_cue_age", "probe_cue_age")}
                for time in ("pre", "post", "cross_time"):
                    item[time] = {k: classification(v, f"{name}/{item['response_cue_age']}/{time}/{k}") for k, v in age_row[time].items()}
                row["matched_states"].append(item)
        for filename, key, original_key in (("spatial_robustness.json", "spatial", "spatial"), ("current_input_robustness.json", "current_input_spatial", "current_input_spatial")):
            row[key] = spatial(read(directory/filename), name+"/"+key, summary.get(original_key) if summary else None)
        networks[name] = row
    recovery_names = sorted(p.parent.name for p in (result/"recovered").glob("*/recovery_receipt.json"))
    diagnostic_names = sorted(p.parent.name for p in (result/"diagnostics").glob("*/receipt.json"))
    paired = []
    for name, arm, seed in jobs:
        if arm == "initial":
            continue
        initial = networks.get(f"initial_baseline_seed{seed}")
        endpoint = networks[name]
        paired.append({"network": name, "seed": seed, "arm": arm,
                       "initial_name": f"initial_baseline_seed{seed}",
                       "initial": {k: initial.get(k) for k in ("spatial", "sensory_by_age")} if initial else None,
                       "endpoint": {k: endpoint.get(k) for k in ("spatial", "sensory_by_age")}})
    return {"exploratory": True, "config_sha256": hashlib.sha256((campaign/"config.json").read_bytes()).hexdigest(),
            "summary_recipe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "coverage": {"declared_networks": len(jobs), "expected_recoveries": expected_recoveries,
                         "recovery_receipts": recovery_names, "diagnostic_receipts": diagnostic_names,
                         "missing_recoveries": sorted(set(expected_recoveries)-set(recovery_names)),
                         "missing_diagnostics": sorted({j[0] for j in jobs}-set(diagnostic_names))},
            "missing_artifacts": missing, "mismatches": mismatches, "networks": networks,
            "paired_initial_endpoint": paired,
            "boundaries": ["Networks are replicates; trials and ages are repeated measurements.",
                "Readout fits use fitting families; spatial selection uses within-context validation.",
                "Pre-query actors are counterfactual outputs, not observed behavior.",
                "Query-stratified diagnostics use privileged analyst labels.",
                "Chance readouts do not prove absence of information.",
                "Spatial centering uses analyst context; SVD or regularization sensitivity does not prove a neural mechanism.",
                "Stored sensory metrics are source-indexed but not independently recounted here."]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.campaign, args.result)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps({"coverage": report["coverage"], "missing_artifacts": len(report["missing_artifacts"]), "mismatches": len(report["mismatches"])}), flush=True)
