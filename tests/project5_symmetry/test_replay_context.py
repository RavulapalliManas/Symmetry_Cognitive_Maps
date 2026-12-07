"""Planted paths test physical consistency before any model interpretation."""
import json

import pytest

from project5_symmetry.experiments.replay_context import (
    check_sequence, evaluate_bundle, main, predictive_view_feedback, prepare_control,
)


def _graph():
    return {
        "a0": {"east": ["a1"], "stay": ["a0"]},
        "a1": {"east": ["a2"], "stay": ["a1"]},
        "a2": {"east": ["a2"], "stay": ["a2"]},
        "b0": {"east": ["b1"], "stay": ["b0"]},
        "b1": {"east": ["b2"], "stay": ["b1"]},
        "b2": {"east": ["b2"], "stay": ["b2"]},
    }


def _orbit():
    return {f"{room}{i}": str(i) for room in "ab" for i in range(3)}


def test_valid_walk_has_a_complete_physical_witness():
    result = check_sequence([["a0"], ["a1"], ["a2"]], ["east"] * 2,
                            _graph(), _orbit())
    assert result["full_graph"]["status"] == "unique"
    assert result["full_graph"]["witness"] == ["a0", "a1", "a2"]


def test_disconnected_context_switch_is_impossible():
    result = check_sequence([["a0"], ["b1"]], ["east"], _graph(), _orbit())
    assert result["full_graph"]["status"] == "impossible"
    assert result["full_graph"]["first_impossible_step"] == 1


def test_aliasing_remains_ambiguous_instead_of_proving_a_jump():
    result = check_sequence([["a0", "b0"], ["b1", "a1"], ["a2", "b2"]],
                            ["east"] * 2, _graph(), _orbit())
    assert result["full_graph"]["status"] == "ambiguous"
    assert result["full_graph"]["path_count_capped"] == 2
    assert result["quotient_graph"]["status"] == "unique"


def test_quotient_path_does_not_clear_physical_impossibility():
    result = check_sequence([["a0"], ["b1"], ["a2"]], ["east"] * 2,
                            _graph(), _orbit())
    assert result["quotient_graph"]["status"] == "unique"
    assert result["full_graph"]["status"] == "impossible"


def test_locally_valid_edges_do_not_imply_a_whole_path():
    graph = {"s": {"go": ["u"]}, "u": {}, "v": {"go": ["t"]}, "t": {}}
    result = check_sequence([["s"], ["u", "v"], ["t"]], ["go", "go"],
                            graph, {s: s for s in graph})
    assert result["full_graph"]["locally_feasible"] == [True, True]
    assert result["full_graph"]["status"] == "impossible"


def test_independently_identified_context_filters_candidates():
    contexts = {s: s[0] for s in _graph()}
    result = check_sequence([["a0", "b0"], ["a1", "b1"]], ["east"],
                            _graph(), _orbit(), contexts=contexts,
                            identified_contexts=["a", "b"])
    assert result["full_graph"]["status"] == "impossible"


def test_query_controls_the_allowed_movement():
    result = check_sequence([["a0"], ["a1"]], ["stay"], _graph(), _orbit())
    assert result["full_graph"]["status"] == "impossible"


def test_empty_or_unknown_candidates_are_input_errors():
    with pytest.raises(ValueError, match="nonempty"):
        check_sequence([["a0"], []], ["east"], _graph(), _orbit())
    with pytest.raises(ValueError, match="unknown"):
        check_sequence([["missing"]], [], _graph(), _orbit())


def test_baselines_preserve_raw_candidates_queries_and_seed():
    sequence = {"candidates": [["a0"], ["a1"], ["a2"]], "queries": ["east"] * 2}
    bundle = {"graph": _graph(), "orbit": _orbit(), "offline": sequence,
              "wake": sequence, "offline_mode": "supplied_decoder_candidates"}
    result = evaluate_bundle(bundle, seed=17)
    assert result == evaluate_bundle(bundle, seed=17)
    assert result["raw"]["offline"] == sequence
    assert result["raw"]["shuffled_wake"]["queries"] == sequence["queries"]
    assert set(result["outcomes"]) == {"offline", "wake", "shuffled_wake"}
    assert result["config"]["seed"] == 17


def test_cap_and_mismatched_query_controls_fail_closed():
    sequence = {"candidates": [["a0"], ["a1"]], "queries": ["east"]}
    bundle = {"graph": _graph(), "orbit": _orbit(), "offline": sequence,
              "wake": sequence, "offline_mode": "supplied_decoder_candidates"}
    with pytest.raises(ValueError, match="cap"):
        evaluate_bundle(bundle, max_states=2)
    bundle["wake"] = dict(sequence, queries=["stay"])
    with pytest.raises(ValueError, match="matched"):
        evaluate_bundle(bundle)


def test_prepared_control_reuses_a_complete_world_including_corridor():
    bundle = prepare_control(steps=8, seed=3)
    result = evaluate_bundle(bundle, seed=3)
    assert result["outcomes"]["wake"]["full_graph"]["status"] == "unique"
    assert result["outcomes"]["offline"]["full_graph"]["status"] != "impossible"
    corridor = [s for s, context in bundle["contexts"].items() if context == "2"]
    assert corridor
    assert all(bundle["orbit"][s] == s for s in corridor)


def test_feedback_wrapper_preserves_existing_recurrence_and_caps_output():
    import torch
    from project5_symmetry.analysis.run_replay import offline_rollout
    from utils.Architectures import pRNN_th
    from utils.thetaRNN import LayerNormRNNCellEager

    torch.manual_seed(0)
    model = pRNN_th(obs_size=6, act_size=5, k=1, hidden_size=8,
                    cell=LayerNormRNNCellEager, dropp=0.0, trunc=4,
                    neuralTimescale=2, predOffset=0, hidden_init_sigma=0.1).eval()
    actions = torch.zeros(3, 5)
    actions[:, 1] = 1
    state = torch.zeros(8)
    result = predictive_view_feedback(model, state, actions)
    assert torch.equal(result["hidden"], offline_rollout(model, state, actions))
    assert result["mode"] == "predictive_view_feedback"
    assert result["locations"] is None
    with pytest.raises(ValueError, match="cap"):
        predictive_view_feedback(model, state, actions, max_output_bytes=1)


def test_evaluate_cli_preserves_inputs_and_refuses_output_overwrite(tmp_path, monkeypatch):
    sequence = {"candidates": [["a0"], ["a1"]], "queries": ["east"]}
    bundle = {"graph": _graph(), "orbit": _orbit(), "offline": sequence,
              "wake": sequence, "offline_mode": "supplied_decoder_candidates"}
    source, output = tmp_path / "input.json", tmp_path / "result.json"
    source.write_text(json.dumps(bundle))
    monkeypatch.setattr("sys.argv", ["replay_context", "evaluate", "--input", str(source),
                                     "--out", str(output), "--seed", "7"])
    main()
    assert json.loads(output.read_text())["raw"]["graph"] == bundle["graph"]
    with pytest.raises(FileExistsError):
        main()
