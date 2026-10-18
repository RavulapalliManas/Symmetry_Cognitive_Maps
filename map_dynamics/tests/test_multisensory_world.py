"""Information and symmetry boundaries for the multisensory world."""
import importlib

import numpy as np
import pytest


def world():
    return importlib.import_module("map_dynamics.multisensory_world")


def config(**kwargs):
    return dict(n_paths=3, steps=24, side=5, n_rooms=4, seed=11,
                topology="ring", odor="none", social="none", **kwargs)


def test_shapes_determinism_split_ids_and_modality_matched_paths():
    module = world()
    c = config()
    a, b = module.generate(c, "train"), module.generate(c, "train")
    assert a["obs"].shape == (12, 24, 32)
    assert a["actions"].shape == (12, 24, 4)
    assert a["target"].shape == (12, 24, 5)
    assert a["obs"].dtype == a["target"].dtype == np.float32
    assert len(np.unique(a["path_id"])) == 3
    for key in ("obs", "actions", "target", "room", "local_rc", "heading", "path_id"):
        np.testing.assert_array_equal(a[key], b[key])
    test = module.generate(c, "test")
    assert not set(a["path_id"]) & set(test["path_id"])
    assert not np.array_equal(a["local_rc"], test["local_rc"])
    odor = module.generate({**c, "odor": "continuous"}, "train")
    for key in ("actions", "room", "local_rc", "heading", "path_id"):
        np.testing.assert_array_equal(a[key], odor[key])
    np.testing.assert_array_equal(a["obs"][..., :27], odor["obs"][..., :27])


def test_actions_are_arrival_signals_and_reproduce_every_transition():
    module = world()
    data = module.generate(config(), "train")
    tables = module.tables(config())
    assert not data["actions"][:, 0].any()
    np.testing.assert_array_equal(data["actions"][:, 1:].sum(-1), 1)
    for episode in range(len(data["obs"])):
        states = data["state_id"][episode]
        executed = data["actions"][episode, 1:].argmax(-1)
        np.testing.assert_array_equal(tables["next"][states[:-1], executed], states[1:])
    # No task feedback, path labels, resets, or analyst coordinates enter the input.
    assert module.describe(config())["input_keys"] == ["obs", "actions"]


def test_ring_room_shift_is_global_transition_and_observation_symmetry():
    module = world()
    c = config()
    tables = module.tables(c)
    block = c["side"] ** 2 * 4
    ids = np.arange(len(tables["states"]))
    for shift in range(1, c["n_rooms"]):
        twin = (ids + shift * block) % len(ids)
        np.testing.assert_array_equal(tables["obs"], tables["obs"][twin])
        np.testing.assert_array_equal(tables["next"][twin], twin[tables["next"]])
    audit = module.symmetry_audit(c)
    assert audit["transition_equivariant"]
    assert audit["observation_invariant"]
    assert audit["exact_history_symmetry"]
    assert audit["states_checked"] == len(ids)
    assert audit["scope"] == "global_room_shift"


def test_ring_is_connected_and_chain_changes_the_global_graph():
    module = world()
    ring = module.tables(config())
    reached, frontier = {0}, [0]
    while frontier:
        for destination in ring["next"][frontier.pop()]:
            if int(destination) not in reached:
                reached.add(int(destination))
                frontier.append(int(destination))
    assert len(reached) == len(ring["states"])
    chain_c = {**config(), "topology": "chain"}
    chain = module.tables(chain_c)
    assert not np.array_equal(ring["next"], chain["next"])
    assert not module.symmetry_audit(chain_c)["transition_equivariant"]
    transfer = module.generate(chain_c, "transfer")
    assert not set(transfer["path_id"]) & set(module.generate(config(), "train")["path_id"])


def test_odor_breaking_is_physical_and_transient_cue_really_disappears():
    module = world()
    base = config()
    repeated = module.generate({**base, "odor": "repeated"}, "train")
    continuous = module.generate({**base, "odor": "continuous"}, "train")
    transient_c = {**base, "odor": "transient", "cue_duration": 3}
    transient = module.generate(transient_c, "train")
    assert repeated["obs"][..., 27:29].any()
    np.testing.assert_array_equal(transient["obs"][:, :3, 27:29], continuous["obs"][:, :3, 27:29])
    assert not transient["obs"][:, 3:, 27:29].any()
    for room in range(1, 4):
        np.testing.assert_array_equal(repeated["obs"][0, :, 27:29], repeated["obs"][room, :, 27:29])
    assert not np.array_equal(continuous["obs"][0, :, 27:29], continuous["obs"][1, :, 27:29])
    assert module.symmetry_audit({**base, "odor": "repeated"})["exact_history_symmetry"]
    assert not module.symmetry_audit({**base, "odor": "continuous"})["observation_invariant"]
    assert not module.symmetry_audit(transient_c)["exact_history_symmetry"]
    assert module.symmetry_audit(transient_c)["post_cue_observation_invariant"]


def test_scripted_agent_and_object_are_matched_and_joint_shift_is_audited():
    module = world()
    c = config()
    agent = module.generate({**c, "social": "informative"}, "test")
    obj = module.generate({**c, "social": "moving_object"}, "test")
    np.testing.assert_array_equal(agent["obs"], obj["obs"])
    np.testing.assert_array_equal(agent["other_room"], obj["other_room"])
    symmetric = module.generate({**c, "social": "symmetric"}, "test")
    for room in range(1, 4):
        np.testing.assert_array_equal(symmetric["obs"][0], symmetric["obs"][room])
        np.testing.assert_array_equal((symmetric["other_room"][room] - room) % 4,
                                      symmetric["other_room"][0])
    assert module.symmetry_audit({**c, "social": "symmetric"})["exact_history_symmetry"]
    assert not module.symmetry_audit({**c, "social": "informative"})["initial_support_invariant"]
    with pytest.raises(ValueError, match="joint"):
        module.tables({**c, "social": "informative"})


def test_room_targets_keep_every_room_distinct_and_are_not_inputs():
    module = world()
    data = module.generate(config(), "train")
    np.testing.assert_allclose(data["target"][..., 1:].sum(-1), data["target"][..., 0], rtol=0, atol=0)
    np.testing.assert_array_equal(data["target"][..., 1:].argmax(-1), data["room"])
    # Different analyst targets have exactly identical permitted base histories.
    np.testing.assert_array_equal(data["obs"][0], data["obs"][1])
    np.testing.assert_array_equal(data["actions"][0], data["actions"][1])
    assert not np.array_equal(data["target"][0], data["target"][1])


def test_memory_cap_precedes_allocation_and_invalid_contracts_fail():
    module = world()
    with pytest.raises(ValueError, match="memory"):
        module.generate({**config(), "n_paths": 4096, "steps": 2048}, "train")
    with pytest.raises(ValueError, match="memory"):
        module.generate({**config(), "max_bytes": 1024}, "train")
    for changes in ({"topology": "unknown"}, {"side": 2}, {"odor": "labels"}, {"social": "oracle"}):
        with pytest.raises(ValueError):
            module.generate({**config(), **changes}, "train")
    with pytest.raises(ValueError, match="split"):
        module.generate(config(), "mystery")


def test_noise_does_not_change_paths_and_exact_audit_refuses_noisy_inputs():
    module = world()
    quiet = module.generate(config(), "test")
    c = {**config(), "noise_std": .05}
    noisy = module.generate(c, "test")
    np.testing.assert_array_equal(quiet["state_id"], noisy["state_id"])
    assert not np.array_equal(quiet["obs"], noisy["obs"])
    with pytest.raises(ValueError, match="noise"):
        module.symmetry_audit(c)


@pytest.mark.parametrize("odor", ["none", "repeated"])
def test_exact_history_reference_preserves_symmetric_room_uncertainty(odor):
    module = world()
    c = {**config(), "odor": odor}
    data = module.generate(c, "test")
    result = module.exact_history_reference({key: data[key] for key in ("obs", "actions")}, c)
    np.testing.assert_allclose(result["room_posterior"], .25, rtol=0, atol=1e-14)
    np.testing.assert_allclose(result["bayes_room_accuracy"], .25, rtol=0, atol=1e-14)
    np.testing.assert_allclose(result["room_posterior"].sum(-1), 1, rtol=0, atol=1e-14)
    assert np.all(result["context_goal_bayes_risk"] >= 0)


def test_exact_history_reference_resolves_continuous_odor_without_assuming_local_position():
    module = world()
    c = {**config(), "odor": "continuous"}
    data = module.generate(c, "test")
    result = module.exact_history_reference(data, c)
    np.testing.assert_allclose(result["bayes_room_accuracy"], 1, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(result["room_posterior"].argmax(-1), data["room"])
    means = result["target_mean"]
    np.testing.assert_allclose(means[..., 1:].sum(-1), means[..., 0], rtol=0, atol=1e-14)
    np.testing.assert_array_equal(means[..., 1:].argmax(-1), data["room"])
    assert np.all(result["context_goal_bayes_risk"] >= 0)


def test_exact_history_reference_target_moments_match_enumerated_initial_support():
    module = world()
    c = config()
    table = module.tables(c)
    observations = table["obs"][[0], None]
    result = module.exact_history_reference({"obs": observations,
        "actions": np.zeros((1, 1, 4), dtype=np.float32)}, c)
    support = np.all(table["obs"] == observations[0, 0], axis=1)
    target = table["target"][support].astype(np.float64)
    np.testing.assert_allclose(result["target_mean"][0, 0], target.mean(0), rtol=0, atol=1e-14)
    risk = np.mean(np.var(target[:, 1:], axis=0))
    np.testing.assert_allclose(result["context_goal_bayes_risk"][0, 0], risk, rtol=0, atol=1e-14)


def test_exact_history_reference_remembers_transient_evidence_and_uses_arrival_actions():
    module = world()
    c = {**config(), "odor": "transient", "cue_duration": 1}
    data = module.generate(c, "test")
    assert not data["obs"][:, 1:, 27:29].any()
    result = module.exact_history_reference(data, c)
    np.testing.assert_allclose(result["bayes_room_accuracy"], 1, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(result["room_posterior"].argmax(-1), data["room"])
    # A delay-only history must lose the identifying evidence rather than inherit
    # the analyst's actual initial state or posterior from the earlier episode.
    delayed = {"obs": data["obs"][:, 1:], "actions": data["actions"][:, 1:].copy()}
    delayed["actions"][:, 0] = 0
    blank = {**c, "odor": "none"}
    reset = module.exact_history_reference(delayed, blank)
    np.testing.assert_allclose(reset["bayes_room_accuracy"], .25, rtol=0, atol=1e-14)


def test_exact_history_reference_rejects_unsupported_or_inconsistent_histories():
    module = world()
    c = config()
    data = module.generate(c, "test")
    for changes, message in (({"social": "informative"}, "joint"), ({"noise_std": .1}, "noise")):
        with pytest.raises(ValueError, match=message):
            module.exact_history_reference(data, {**c, **changes})
    corrupt = {"obs": data["obs"].copy(), "actions": data["actions"]}
    corrupt["obs"][0, 0, 0] = 9
    with pytest.raises(ValueError, match="history"):
        module.exact_history_reference(corrupt, c)
    invalid_actions = {"obs": data["obs"], "actions": data["actions"].copy()}
    invalid_actions["actions"][0, 1] = 0
    with pytest.raises(ValueError, match="action"):
        module.exact_history_reference(invalid_actions, c)
    with pytest.raises(ValueError, match="memory"):
        module.exact_history_reference(data, {**c, "max_bytes": 1024})
