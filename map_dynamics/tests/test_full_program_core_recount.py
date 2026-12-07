"""Known-answer checks. Execute on authorized AWS CPU, never on the Mac."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest


def api():
    scripts = Path(__file__).parents[1] / "scripts/full_program"
    path = scripts / "recount_full_program_core.py"
    assert path.is_file(), "Core campaign recounter is missing"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    spec = importlib.util.spec_from_file_location("full_core_recount", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_denominator_preserves_missing_failed_censored_and_disagreements(tmp_path):
    module = api()
    rows = [{"id": f"case{i}", "stage": "X1", "seed": 61} for i in range(6)]
    save(tmp_path / "manifest.json", rows)
    for row, status in zip(rows, ["complete", "failed", "censored", "blocked", "notstarted"]):
        save(tmp_path / row["id"] / "status.json", {**row, "status": status})
    save(tmp_path / "campaign_status.json", {"status_counts": {"complete": 6}, "rows": []})
    report = module.reconcile(tmp_path, {})
    assert report["registered"] == 6
    assert report["status_counts"] == {"complete": 1, "failed": 1, "censored": 1,
                                       "blocked": 1, "notstarted": 1, "missing_status": 1, "running": 0}
    assert report["missing_status"] == ["case5"]
    assert report["campaign_status_disagreements"]
    assert len(report["rows"]) == len(rows)


def test_probe_recounts_positive_null_and_error_arrays(tmp_path):
    module = api()
    predictions = []
    for variant in ["pooled_context", "memoryless_context", "original_actor"]:
        for i in range(4):
            predictions.append(dict(age=4, variant=variant, family=i, query=0, context=i % 2,
                                    target=i % 2, prediction=0 if variant == "memoryless_context" else i % 2))
    (tmp_path / "predictions.jsonl").write_text("".join(json.dumps(row)+"\n" for row in predictions))
    row = dict(cue_age_at_response=4, n_trials=4, n_families=4, pooled_context=1.,
               memoryless_context=.5, original_actor=1.)
    for metric in module.SENSORY:
        row[metric] = 4.
    save(tmp_path / "summary.json", {"checkpoint_update": 1200, "rows": [row]})
    for name in ["spatial.json", "current_input_spatial.json"]:
        save(tmp_path / name, {"predictions": [dict(kind=kind, target=[0., 0.], prediction=[0., 0.])
                                                for kind in ["within", "cross"]],
                              "within_context_coordinate_MSE": 0., "cross_context_coordinate_MSE": 0.})
    np.savez(tmp_path / "bank_age_4.npz", roles=np.array(["testing"]*4), family=np.arange(4))
    np.savez(tmp_path / "population_age_4.npz", **{name: np.array([1., 3., 5., 7.]) for name in module.SENSORY})
    result = module.recount_probe(tmp_path, {})
    values = {row["variant"]: row["accuracy"] for row in result["classification"]}
    assert values["pooled_context"] == 1. and values["memoryless_context"] == .5
    assert result["sensory"][0]["raw_RGB_MSE"] == 4.
    assert result["mismatches"] == []
    row["raw_RGB_MSE"] = 99.
    save(tmp_path / "summary.json", {"checkpoint_update": 1200, "rows": [row]})
    assert module.recount_probe(tmp_path, {})["mismatches"]
    with (tmp_path / "predictions.jsonl").open("a") as stream:
        stream.write(json.dumps(predictions[0])+"\n")
    with pytest.raises(ValueError, match="Duplicate"):
        module.recount_probe(tmp_path, {})


def test_seed_pairing_does_not_treat_ages_as_replicates():
    module = api()
    left = {61: 1., 62: 2., 63: 4.}
    right = {61: 3., 62: 4.}
    positive = module.paired_difference(left, right)
    assert positive["seeds"] == [61, 62]
    assert positive["differences"] == [2., 2.]
    assert positive["missing_right"] == [63]
    null = module.paired_difference(left, left)
    assert null["differences"] == [0., 0., 0.]


def test_x2_squared_error_and_x3_interaction_use_saved_rows(tmp_path):
    module = api()
    (tmp_path / "reduced_predictions.jsonl").write_text("".join(json.dumps(row)+"\n" for row in [
        dict(model="population_dynamics", target_log_gain=1., prediction_log_gain=3.),
        dict(model="population_dynamics", target_log_gain=2., prediction_log_gain=2.)]))
    assert module.recount_reduced(tmp_path / "reduced_predictions.jsonl", {})["population_dynamics"]["MSE"] == 2.
    feedback = [dict(axis="context", continuation="free", branch=branch, change=change)
                for branch, change in [("perturbed_available", .5), ("sham_available", .1),
                                       ("perturbed_absent", .2), ("sham_absent", .1)]]
    result = module.feedback_interactions(feedback)
    assert result[0]["interaction"] == pytest.approx(.3)
    assert module.feedback_interactions(feedback[:-1])[0]["status"] == "missing_cells"
    for row in feedback:
        row["change"] = .1
    assert module.feedback_interactions(feedback)[0]["interaction"] == 0.


def test_topology_seed_comparisons_keep_conditions_and_missing_pairs_separate():
    module = api()
    rows = []
    for arm in ("predictive", "joint_context"):
        for seed in (61, 62, 63):
            case = {"id": f"X2_{arm}_s{seed}", "stage": "X2", "seed": seed, "arm": {"id": arm}}
            for condition, change in (("initial", 0.), ("final", 2.), ("zero_input_recurrence", -1.)):
                if arm == "predictive" and seed == 63 and condition == "final":
                    continue
                value = float(seed-60)+(10. if arm == "joint_context" else 0.)+change
                topology = {condition: {"reported_status": {"status": "complete"},
                    "population_topology.json": {
                        "topology": {"h1": {"longest_lifetime": value, "sum_finite_lifetimes": 2*value},
                                     "null": {"longest_h1": [0., 2.], "upper_tail_rank": 1/3}},
                        "decoding": {"room": {"balanced_accuracy": .8, "constant_baseline_balanced_accuracy": .5},
                                     "local_position": {"mse": 1., "training_mean_baseline_mse": 2.}},
                        "paired_room_separation": {"normalized_distance": None,
                            "cross_validated_normalized_squared_distance": -.1},
                        "participation_ratio": {"raw_activity": 5., "training_standardized_activity": 6.}}}}
                measured = module.topology_metric_rows(case, topology)
                assert measured[0]["condition"] == condition
                assert measured[0]["verification"] == "saved_summary_scalars_not_independent_metric_replay"
                assert measured[0]["values"]["population/null_longest_h1_mean"] == 1.
                assert measured[0]["values"]["population/separation_crossvalidated_signed"] == -.1
                assert measured[0]["values"]["population/separation_normalized"] is None
                rows.extend(measured)
    contrasts = module.comparisons(rows)
    change = next(row for row in contrasts if row["factor"] == "condition"
                  and row["left_condition"] == "initial" and row["right_condition"] == "final"
                  and row["design"]["arm"] == "predictive"
                  and row["metric"] == "population/h1_longest_lifetime")
    assert change["seeds"] == [61, 62] and change["differences"] == [2., 2.]
    assert change["missing_right"] == [63]
    # Arm sorting puts joint_context on the left and predictive on the right.
    # The fixture changes lifetime by ten, lifetime sum by twenty, and keeps
    # every baseline/control scalar equal. Assert each signed known answer.
    expected_arm_difference = {
        "population/h1_longest_lifetime": -10.,
        "population/h1_sum_finite_lifetimes": -20.,
        "population/null_upper_tail_rank": 0.,
        "population/null_longest_h1_mean": 0.,
        "population/room_balanced_accuracy": 0.,
        "population/room_constant_baseline": 0.,
        "population/local_position_mse": 0.,
        "population/local_position_training_mean_baseline_mse": 0.,
        "population/separation_crossvalidated_signed": 0.,
        "population/participation_ratio_raw": 0.,
        "population/participation_ratio_standardized": 0.,
    }
    seen_metrics = set()
    for row in contrasts:
        if row["factor"] == "arm":
            assert row["endpoint"] in ("initial", "final", "zero_input_recurrence")
            assert row["left"] == {"arm": "joint_context"}
            assert row["right"] == {"arm": "predictive"}
            assert row["differences"] == [expected_arm_difference[row["metric"]]]*len(row["seeds"])
            seen_metrics.add(row["metric"])
    assert seen_metrics == set(expected_arm_difference)


def test_x4_pre_common_validation_is_not_random_initialization():
    module = api()
    assert module.probe_endpoints({"stage": "X4", "phase": "common"}) == [
        ("pre_common_validation", "validation_0"), ("final", "final")]
    assert module.probe_endpoints({"stage": "X4", "phase": "pretrain"})[0][0] == "validation_0"
    assert module.probe_endpoints({"stage": "X1"})[0][0] == "initialization"
