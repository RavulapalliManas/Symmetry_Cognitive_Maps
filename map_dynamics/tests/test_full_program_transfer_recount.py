"""Planted transfer-recount cases. Execute on the authorized AWS CPU host."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest


def api():
    path = Path(__file__).parents[1] / "scripts/full_program/recount_full_program_transfer.py"
    assert path.is_file(), "Independent X5 recount is missing"
    spec = importlib.util.spec_from_file_location("transfer_recount", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_frozen_auc_exact_and_missing_endpoint():
    module = api()
    curve = [{"update": t, "accuracy": a} for t, a in zip((0, 30, 60, 120), (0., 1., 1., 1.))]
    assert module.error_auc(curve) == pytest.approx(.125)
    assert module.error_auc([dict(row, accuracy=1.) for row in curve]) == 0.
    assert module.error_auc([dict(row, accuracy=0.) for row in curve]) == 1.
    with pytest.raises(ValueError, match="frozen"):
        module.error_auc(curve[:-1])
    with pytest.raises(ValueError, match="frozen"):
        module.error_auc([curve[0], curve[2], curve[1], curve[3]])


def metadata():
    prediction = {"layout_family": 6, "mode": "full", "descriptor": [1., 2.],
                  "initial_model_sha256": "a" * 64, "predicted_error_AUC": .25,
                  "baselines": {"size": .5, "pathlength": .5, "cueage": .5}}
    payload = {"predictions_saved_epoch": 10., "untouched_adaptation_outcomes_opened": False}
    case = {"id": "heldout", "phase": "untouched", "layout_family": 6, "mode": "full"}
    status = {"started_epoch": 11.}
    descriptor = {"values": [1., 2.], "initial_model_sha256": "a" * 64}
    return prediction, payload, case, status, descriptor, {0, 1, 2, 3, 4, 5}, {6, 7, 8}


def test_prospective_metadata_accepts_fixed_recorded_contract():
    result = api().prospective_checks(*metadata())
    assert result["valid"]
    assert result["recorded_initial_hash_matches"]
    assert result["checkpoint_hash_independently_replayed"] is False


@pytest.mark.parametrize("fault", ["late", "descriptor", "hash", "outcomes", "overlap"])
def test_prospective_metadata_rejects_corruption(fault):
    args = list(metadata())
    if fault == "late":
        args[1]["predictions_saved_epoch"] = 12.
    elif fault == "descriptor":
        args[4]["values"] = [2., 1.]
    elif fault == "hash":
        args[4]["initial_model_sha256"] = "b" * 64
    elif fault == "outcomes":
        args[1]["untouched_adaptation_outcomes_opened"] = True
    else:
        args[5].add(6)
    result = api().prospective_checks(*args)
    assert not result["valid"]
    assert result["reasons"]


def record(identity, seed, mode, value, *, parent="predictive", phase="untouched", layout=6):
    return {"id": identity, "seed": seed, "parent": parent, "mode": mode,
            "phase": phase, "layout_family": layout,
            "scale": {"extent": 18, "rooms": 2, "cell_size": 1.},
            "source_status": "complete" if value is not None else "notstarted",
            "fixed_budget_error_AUC": value}


def test_pairing_retains_missing_cases_and_never_crosses_conditions():
    rows = [record("a", 61, "head", .6), record("b", 61, "full", .2),
            record("c", 62, "head", .5), record("d", 62, "full", None),
            record("e", 63, "head", .4, phase="development")]
    pairs = api().paired_differences(rows, "mode", "head", "full")
    assert len(pairs) == 3
    assert sum(row["status"] == "paired" for row in pairs) == 1
    assert pairs[0]["difference_A_minus_B"] == pytest.approx(.4)
    assert {row["seed"] for row in pairs if row["status"] != "paired"} == {62, 63}
    assert all(row["phase"] == "development" for row in pairs if row["seed"] == 63)


def test_baseline_mse_aggregates_within_network_seed_first():
    rows = [{"seed": 61, "parent": "predictive", "mode": "full", "valid": True,
             "actual_error_AUC": .25, "predicted_error_AUC": .25,
             "baselines": {"size": .5, "pathlength": .5, "cueage": .5}},
            {"seed": 62, "parent": "predictive", "mode": "full", "valid": True,
             "actual_error_AUC": .5, "predicted_error_AUC": .25,
             "baselines": {"size": .5, "pathlength": .5, "cueage": .5}},
            {"seed": 63, "parent": "predictive", "mode": "full", "valid": False,
             "actual_error_AUC": .5, "predicted_error_AUC": .5,
             "baselines": {"size": .5, "pathlength": .5, "cueage": .5}}]
    result = api().prospective_mse(rows)
    paired = result["paired_seed_comparisons"][0]
    assert paired["n_network_seeds"] == 2
    assert paired["mean_predictor_MSE"] == pytest.approx(.03125)
    assert paired["mean_baseline_MSE"] == pytest.approx(.03125)
    assert result["invalid_rows"] == 1
    assert len(result["seed_rows"]) == 2


def test_raw_evaluation_recomputes_choices_and_original_decoder(tmp_path):
    module = api()
    path = tmp_path / "evaluation_0.npz"
    room = np.repeat([0, 1], 3)
    roles = np.tile(["fitting", "validation", "testing"], 2)
    activity = (2 * room - 1.)[:, None]
    np.savez_compressed(path, prediction=room, target=room, Bayes_prediction=1-room,
                        room=np.repeat(room[:, None], 3, axis=1), family=np.tile(np.arange(3), 2),
                        logits=np.stack([1-room, room], axis=1), activity=activity,
                        current_input=np.zeros((6, 2)), roles=roles)
    result = module.recount_evaluation(path)
    assert result["accuracy"] == 1.
    assert result["history_Bayes_accuracy"] == 0.
    assert result["refitted_room_accuracy"] == 1.
    assert result["current_input_room_accuracy"] == .5
    assert result["update"] == 0
    assert result["n"] == 6


def test_incomplete_analysis_never_returns_success():
    module = api()
    summary = {"X5_denominator_matches": True, "raw_score_disagreements": 0,
               "recount_status_counts": {"complete": 405, "frozen_predictions_joined_separately": 9},
               "prospective": {"invalid_rows": 0}}
    assert module.analysis_exit_code(summary) == 0
    for status in ("missing_or_invalid_artifacts", "censored_recount_deadline", "notstarted"):
        broken = {**summary, "recount_status_counts": {status: 414}}
        assert module.analysis_exit_code(broken) != 0
    assert module.analysis_exit_code({**summary, "prospective": {"invalid_rows": 1}}) != 0
    assert module.analysis_exit_code({**summary, "raw_score_disagreements": 1}) != 0
    assert module.analysis_exit_code({**summary, "X5_denominator_matches": False}) != 0
    assert module.analysis_exit_code({**summary, "recount_status_counts": {}}) != 0
