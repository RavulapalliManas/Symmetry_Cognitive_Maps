"""Approved experiment-series boundaries, using actual renderer and recurrent cell."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def legacy():
    from map_dynamics.legacy import LegacyModules
    return LegacyModules(Path(os.environ["MAP_DYNAMICS_LEGACY_ROOT"]))


@pytest.fixture(scope="module")
def world(legacy):
    from map_dynamics.diagnostics import C2World
    return C2World(legacy)


def test_route_controls_match_experience_and_relocate_cues_and_decisions(world):
    from map_dynamics.series_tasks import RouteTask
    shared = RouteTask(world, rule="shared_rule", cue_step=10, decision_position=(12, 7), cue_reliability=1.)
    specific = RouteTask(world, cue_step=10, decision_position=(12, 7), cue_reliability=1.)
    a, b = shared.batch(6, 24, 42), specific.batch(6, 24, 42)
    np.testing.assert_array_equal(a.agent.obs, b.agent.obs)
    np.testing.assert_array_equal(a.agent.motion, b.agent.motion)
    np.testing.assert_array_equal(a.analyst.target, a.analyst.query)
    assert np.all(world.states[b.analyst.state_ids[:2, -1], :2] == [12, 7])
    assert np.all(specific.context_beliefs(b.agent)[:, :10] == .5)
    assert np.all(specific.context_beliefs(b.agent)[:, 10:].max(-1) == 1)
    moved = RouteTask(world, cue_step=10, cue_position=(8, 4), decision_position=(15, 7))
    bank = moved.batch(6, 24, 42)
    assert np.all(world.states[bank.analyst.state_ids[::4, 10], :2] == [8, 4])
    assert np.all(world.states[bank.analyst.state_ids[::4, -1], :2] == [15, 7])
    for row in range(0, 24, 4):
        np.testing.assert_array_equal(bank.agent.obs[row, 11:], bank.agent.obs[row+2, 11:])
        np.testing.assert_array_equal(bank.agent.motion[row], bank.agent.motion[row+2])


def test_interference_changes_evidence_not_routes_and_observer_uses_all_events(world):
    from map_dynamics.series_tasks import RouteTask
    quiet = RouteTask(world, cue_reliability=.75)
    noise = RouteTask(world, cue_reliability=.75, interference="distractor", interference_after=4)
    conflict = RouteTask(world, cue_reliability=.75, interference="conflict", interference_after=4)
    a, b, c = [task.batch(6, 24, 42) for task in (quiet, noise, conflict)]
    np.testing.assert_array_equal(a.analyst.state_ids, b.analyst.state_ids)
    np.testing.assert_array_equal(a.analyst.state_ids, c.analyst.state_ids)
    np.testing.assert_array_equal(quiet.context_beliefs(a.agent), noise.context_beliefs(b.agent))
    assert np.all(conflict.context_beliefs(c.agent)[:, -1].max(-1) == 1)
    assert not np.array_equal(a.agent.obs, b.agent.obs)


def test_barrier_layout_is_rendered_symmetric_and_blocks_movement(legacy):
    from map_dynamics.diagnostics import C2World
    barriers = [(8, row) for row in range(3, 9)] + [(11, row) for row in range(11, 17)]
    altered = C2World(legacy, barriers=barriers)
    assert not any(tuple(s[:2]) in barriers for s in altered.states)
    np.testing.assert_array_equal(altered.views, altered.views[altered.twin])
    np.testing.assert_array_equal(altered.next[altered.twin], altered.twin[altered.next])
    state = np.flatnonzero(np.all(altered.states == (7, 4, 0), axis=1))[0]
    assert altered.next[state, 2] == state
    with pytest.raises(ValueError, match="symmetric"):
        C2World(legacy, barriers=[(8, 4)])


def test_active_control_actions_feedback_and_exact_observer(world):
    from map_dynamics.series_tasks import ActiveArena, ActiveObserver
    env = ActiveArena(world, cue_position=(4, 4), start_state=(4, 4, 0), decision_position=(5, 4), max_steps=8)
    obs, info = env.reset(seed=5, context=0, query=1)
    observer = ActiveObserver(env)
    observer.reset(obs)
    assert observer.context_belief().max() == 1
    assert obs.motion.shape == (14,)
    assert obs.motion[-2] == 0
    assert not set(obs.__dataclass_fields__) & {"context", "target", "state_id", "belief"}
    result = env.step(2)
    observer.step(2, result[0])
    assert result[4]["state_id"] != info["state_id"], "Forward must actually move the agent"
    assert result[1] == -env.step_cost
    assert not result[2]
    assert observer.context_belief().max() == 1
    saved = env.clone_state()
    response = env.step(5)
    assert response[2] and response[1] == 1-env.step_cost
    assert response[0].motion[-2] == response[1], "Reward arrives after commitment"
    env.restore_state(saved)
    repeated = env.step(5)
    np.testing.assert_array_equal(response[0].obs, repeated[0].obs)
    assert repeated[1:4] == response[1:4]
    with pytest.raises(RuntimeError, match="reset"):
        env.step(0)


def test_active_null_cue_and_body_state_do_not_reveal_context(world):
    from map_dynamics.series_tasks import ActiveArena, ActiveObserver
    env = ActiveArena(world, cue_reliability=.5, cue_position=(4, 4))
    a, _ = env.reset(seed=7, context=0, query=0)
    b, _ = env.reset(seed=7, context=1, query=0)
    np.testing.assert_array_equal(a.motion, b.motion)
    # Noisy symbols may differ under paired draws, but have equal likelihood under contexts.
    observer = ActiveObserver(env)
    observer.reset(b)
    np.testing.assert_allclose(observer.context_belief(), [.5, .5])
    for action in (0, 1, 3, 2):
        result = env.step(action)
        observer.step(action, result[0])
        np.testing.assert_allclose(observer.context_belief(), [.5, .5])


def test_need_changes_payoff_with_external_scene_matched(world):
    from map_dynamics.series_tasks import ActiveArena
    high = ActiveArena(world, goal_mode="needs", energy=1., food_position=(4, 4), start_state=(4, 4, 0))
    low = ActiveArena(world, goal_mode="needs", energy=.25, food_position=(4, 4), start_state=(4, 4, 0))
    a, _ = high.reset(seed=3, context=0, query=0)
    b, _ = low.reset(seed=3, context=0, query=0)
    np.testing.assert_array_equal(a.obs, b.obs)
    np.testing.assert_array_equal(a.motion[:-1], b.motion[:-1])
    assert a.motion[-1] != b.motion[-1]
    assert low.step(6)[1] > high.step(6)[1]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_active_update_and_checkpoint_restore_actual_policy(legacy, world, tmp_path, device):
    from map_dynamics.active_learning import ActiveLearner
    from map_dynamics.series_tasks import ActiveArena
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable on CPU verification host")
    torch.set_num_threads(1)
    env = ActiveArena(world, max_steps=6)
    learner = ActiveLearner(legacy, env, hidden_size=8, seed=4, device=device)
    learner.update(episodes=2)
    learner.save(tmp_path / "active.pt")
    expected = learner.update(episodes=2)
    parameters = {k: v.clone() for k, v in learner.model.state_dict().items()}
    resumed = ActiveLearner(legacy, ActiveArena(world, max_steps=6), hidden_size=8, seed=4, device=device)
    resumed.load(tmp_path / "active.pt")
    assert resumed.update(episodes=2) == expected
    for name, value in resumed.model.state_dict().items():
        torch.testing.assert_close(value, parameters[name], rtol=0, atol=0)


def test_active_actor_gradient_matches_discounted_episode_return():
    from map_dynamics.active_learning import policy_loss
    log_probs = torch.tensor([-.4, -.8], requires_grad=True)
    returns = torch.tensor([3., 2.])
    baseline = torch.tensor([1., 1.], requires_grad=True)
    loss = policy_loss(log_probs, returns, baseline, .5)
    loss.backward()
    torch.testing.assert_close(log_probs.grad, torch.tensor([-2., -.5]), rtol=0, atol=0)
    assert baseline.grad is None, "The actor must not backpropagate through its baseline"


def test_active_shared_rule_changes_payoff_without_changing_inputs(world):
    from map_dynamics.series_tasks import ActiveArena
    options = dict(start_state=(4, 4, 0), cue_position=(7, 4), decision_position=(4, 4))
    for context in (0, 1):
        shared = ActiveArena(world, rule="shared_rule", **options)
        specific = ActiveArena(world, **options)
        a, _ = shared.reset(seed=8, context=context, query=1)
        b, _ = specific.reset(seed=8, context=context, query=1)
        np.testing.assert_array_equal(a.obs, b.obs)
        np.testing.assert_array_equal(a.motion, b.motion)
        assert shared.step(5)[1] == 1-shared.step_cost
        assert specific.step(5)[1] == (1-context)-specific.step_cost
    assert ActiveArena(world).contract()["version"] == "active_cue_goal_energy_v1"
    assert "rule" not in ActiveArena(world).contract(), "Preserve historical default contracts"


def test_active_evidence_gate_and_observer_use_the_declared_schedule(world):
    from map_dynamics.series_tasks import ActiveArena, ActiveObserver
    options = dict(start_state=(4, 4, 0), cue_position=(5, 4), decision_position=(7, 4),
                   evidence_after_step=1, checking_cost=.1)
    available = ActiveArena(world, future_evidence="available", **options)
    absent = ActiveArena(world, future_evidence="absent", **options)
    a, _ = available.reset(seed=8, context=0, query=1)
    b, _ = absent.reset(seed=8, context=0, query=1)
    np.testing.assert_array_equal(a.obs, b.obs)
    np.testing.assert_array_equal(a.motion, b.motion)
    observer = ActiveObserver(absent)
    observer.reset(b)
    a, b = available.step(2), absent.step(2)
    observer.step(2, b[0])
    np.testing.assert_allclose(observer.context_belief(), [.5, .5])
    assert a[0].obs[2] == 1 and b[0].obs[2] == 0
    assert a[1:4] == b[1:4], "Evidence suppression must retain route costs and timing"
    assert b[4]["cue_encounter"] and b[4]["cue_encounter_time"] == 1
    assert b[4]["cue_value"] is None and not b[4]["cue_informative"]
    assert a[4]["cue_age"] == 0 and b[4]["cue_age"] is None
    assert b[4]["path_cost"] == absent.step_cost+absent.checking_cost
    available.step(2)
    assert available.metadata()["cue_age"] == 1
    assert set(b[0].__dataclass_fields__) == {"obs", "motion"}
    with pytest.raises(ValueError, match="evidence"):
        ActiveArena(world, evidence_after_step=-1)


def test_active_frozen_branches_replay_full_state_and_keep_input_contract(legacy, world):
    from map_dynamics.active_learning import ActiveLearner
    from map_dynamics.series_tasks import ActiveArena
    env = ActiveArena(world, start_state=(4, 4, 0), cue_position=(5, 4),
                      decision_position=(7, 4), max_steps=6)
    learner = ActiveLearner(legacy, env, hidden_size=8, seed=4, noise_std=.03)
    parameters = {key: value.clone() for key, value in learner.model.state_dict().items()}
    torch_rng = torch.get_rng_state().clone()
    data_rng = learner.rng.bit_generator.state.copy()
    delta = np.full((1, 8), .2, dtype=np.float32)
    result = learner.evaluate_branches([], seed=41, perturbation=delta,
                                      continuation_actions=[2, 2, 2, 5])
    repeated = learner.evaluate_branches([], seed=41, perturbation=delta,
                                        continuation_actions=[2, 2, 2, 5])
    assert set(result["branches"]) == {"sham_available", "sham_absent", "perturbed_available", "perturbed_absent"}
    snapshot = result["snapshot"]
    assert set(snapshot) >= {"environment", "hidden", "observation", "noise_rng", "action_rng", "history"}
    for name, branch in result["branches"].items():
        for key in ("obs", "signals", "actions", "noise", "activity"):
            np.testing.assert_array_equal(branch[key], repeated["branches"][name][key])
        assert branch["terminated"] and not branch["truncated"]
        assert branch["events"][0]["cue_encounter"]
        assert branch["events"][0]["cue_informative"] == name.endswith("available")
    for evidence in ("available", "absent"):
        sham, perturbed = [result["branches"][prefix+"_"+evidence] for prefix in ("sham", "perturbed")]
        np.testing.assert_array_equal(sham["obs"], perturbed["obs"])
        np.testing.assert_array_equal(sham["signals"], perturbed["signals"])
        np.testing.assert_array_equal(sham["noise"], perturbed["noise"])
        assert not np.array_equal(sham["initial_hidden"], perturbed["initial_hidden"])
    torch.testing.assert_close(torch.get_rng_state(), torch_rng, rtol=0, atol=0)
    assert learner.rng.bit_generator.state == data_rng and env.done
    for key, value in learner.model.state_dict().items():
        torch.testing.assert_close(value, parameters[key], rtol=0, atol=0)
    sampled = learner.evaluate_branches([3], seed=45, perturbation=np.zeros((1, 8), np.float32))
    for evidence in ("available", "absent"):
        a, b = [sampled["branches"][prefix+"_"+evidence] for prefix in ("sham", "perturbed")]
        np.testing.assert_array_equal(a["actions"], b["actions"])
        np.testing.assert_array_equal(a["activity"], b["activity"])


def test_series_runs_every_experiment_in_bounded_cpu_smoke(tmp_path):
    from map_dynamics.series import run
    config = yaml.safe_load((ROOT / "configs/protocols/series_L4_pilot.yaml").read_text())
    config.update(purpose="series_software_smoke", device="cpu", seed_order=[9],
                  forced_updates=1, active_updates=1, checkpoint_every=1,
                  batch_families=2, evaluation_families=6, active_episodes=2,
                  evaluation_episodes=2, active_max_steps=8, hidden_size=8,
                  max_wall_seconds=120, max_wall_seconds_per_arm=60)
    config["legacy_root"] = os.environ["MAP_DYNAMICS_LEGACY_ROOT"]
    result = run(ROOT, config, tmp_path / "series")
    assert result["status"] == "complete_software_smoke"
    assert {row["experiment"] for row in result["runs"]} == {"relevance", "spatial", "memory", "checking", "rearing", "needs", "transfer"}
    assert all(row["status"] == "complete" for row in result["runs"])
    assert (tmp_path / "series/summary.json").is_file()
    for row in result["runs"]:
        assert (Path(row["output"]) / "checkpoint_final.pt").is_file()
    with pytest.raises(FileExistsError):
        run(ROOT, config, tmp_path / "series")
    config["forced_updates"] = 10000
    with pytest.raises(ValueError, match="limit"):
        run(ROOT, config, tmp_path / "over_limit")
