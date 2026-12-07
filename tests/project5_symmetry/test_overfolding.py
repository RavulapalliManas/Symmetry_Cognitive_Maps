"""Known-answer tests for the approximate-symmetry experiment."""
import importlib
import numpy as np
import pytest


def module():
    name = 'project5_symmetry.environments.overfolding'
    assert importlib.util.find_spec(name) is not None, 'overfolding calculator is missing'
    return importlib.import_module(name)


def test_grid_and_float_contrast():
    m = module()
    grid = m.conditions()
    assert len(grid) == 21
    low = m.Maze(grid['landmark_corner_c0.1'])
    high = m.Maze(grid['landmark_corner_c1'])
    base = m.Maze(grid['baseline'])
    np.testing.assert_allclose(low.views - base.views,
                               .1 * (high.views - base.views), atol=1e-7)
    assert np.any(low.views != base.views)


def test_filter_symmetric_prior_and_known_room():
    m = module()
    maze = m.Maze(m.conditions()['baseline'])
    a = maze.pairs[0, 0]
    obs = maze.views[a:a+1]
    act = np.array([[0, *maze.heading_code[a]]])
    prior = np.zeros(len(maze.states)); prior[maze.pairs[0]] = .5
    b = maze.filter(obs, act, prior=prior)
    assert b[0] == pytest.approx(.5)
    prior[:] = 0; prior[a] = 1
    assert maze.filter(obs, act, prior=prior)[0] == pytest.approx(1)


def test_filter_contains_true_state_on_generated_paths():
    m = module()
    maze = m.Maze(m.conditions()['baseline'])
    path = maze.sample(100, np.random.default_rng(17))
    beliefs = maze.filter(path['obs'][:-1], path['act_enc'], return_beliefs=True)
    assert np.all(beliefs[np.arange(100), path['state'][:-1]] > 0)
    np.testing.assert_allclose(beliefs.sum(1), 1)


def test_tint_risk_marginalizes_unobserved_gate():
    m = module()
    assert m.tint_value(.2, .5, .1) == pytest.approx(.25)
    assert m.tint_value(.2, .5, .1, gate_known=True) == pytest.approx(.5)
    assert m.tint_value(0, .5, .1) == 0


def test_value_zero_at_current_silent_view_and_positive_future():
    m = module()
    base = m.Maze(m.conditions()['baseline'])
    assert base.value(k=0)['V'] == pytest.approx(0, abs=1e-14)
    maze = m.Maze(m.conditions()['landmark_centre_c1'])
    assert maze.value(k=5)['V'] > 0
    assert maze.value(k=5)['n_silent'] > 0


def test_lag_does_not_invent_pre_start_evidence():
    name = 'project5_symmetry.analysis.overfolding'
    assert importlib.util.find_spec(name) is not None, 'retention analysis is missing'
    m = importlib.import_module(name)
    np.testing.assert_array_equal(m.silent_lags([True, True, False, True, True]),
                                  [-1, -1, 0, 1, 2])


def test_retention_fit_known_curve_and_unidentifiable_constant():
    m = importlib.import_module('project5_symmetry.analysis.overfolding')
    x = np.array([1, 4, 8, 15, 30, 60.])
    fit = m.fit_retention(x, .2 + .6 * np.exp(-x / 7))
    assert fit['plateau'] == pytest.approx(.2, abs=1e-5)
    assert fit['tau'] == pytest.approx(7, abs=1e-4)
    assert m.fit_retention(x, np.zeros(6))['status'] == 'flat'


def test_schedule_counts_and_continuation_sources():
    name = 'project5_symmetry.experiments.run_overfolding'
    assert importlib.util.find_spec(name) is not None, 'experiment runner is missing'
    m = importlib.import_module(name)
    rows = m.build_schedule('landmark_corner_c0.1', 'landmark_wall_c0.5', 'landmark_centre_c1')
    from collections import Counter
    assert Counter(r['block'] for r in rows) == dict(pilot=12, sweep=168, capacity=16,
        unlearning=16, horizon=24, truncation=8, size=24, hidden_noise=8, signal=16)
    assert len({r['id'] for r in rows}) == len(rows)
    for row in rows:
        if row['block'] == 'unlearning':
            assert row['source'].startswith('capacity/')
            assert row['room_weight'] == 0


def test_tabular_transitions_match_minigrid():
    m = module()
    from project5_symmetry.environments.compartment_arenas import make_compartment_env
    maze = m.Maze()
    env = make_compartment_env('translation'); env.reset(seed=0)
    for i in range(0, len(maze.states), 11):
        r, c, h = maze.states[i]
        for action in range(4):
            env.unwrapped.agent_pos = np.array([c, r]); env.unwrapped.agent_dir = int(h)
            obs, *_ = env.step(action)
            nxt = maze.next[i, action]
            np.testing.assert_allclose(obs['image'].reshape(-1)/255, maze.views[nxt])


def test_training_wrapper_preserves_original_prediction():
    import torch
    from project5_symmetry.experiments.run_overfolding import TrainingModel
    row = dict(k=2, hidden_size=8, trunc=5)
    m = TrainingModel(row).eval()
    obs, act = torch.rand(2, 13, 147), torch.rand(2, 12, 5)
    state = torch.rand(2, 8)
    nm, nr = torch.zeros(2, 12, 8), torch.zeros(2, 2, 3, 8)
    anchors = torch.tensor([0, 3, 8])
    actual, target, logits = m(obs, act, state, nm, nr, anchors)
    expected, _, expected_target = m.core(obs, act, state=state, noise_main=nm,
                                         noise_roll=nr, anchor_idx=anchors)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(target, expected_target, rtol=0, atol=0)
    assert logits.shape == (2, 12, 2)


def test_capacity_and_unlearning_smoke(tmp_path):
    import torch
    from project5_symmetry.experiments.run_overfolding import build_schedule, train
    rows = build_schedule('landmark_corner_c0.1', 'landmark_wall_c0.5', 'landmark_centre_c1')
    row = next(r for r in rows if r['id'] == 'capacity/weight_1/seed_00')
    row.update(hidden_size=8, k=1, trunc=5, length=12, n_steps=2)
    second = dict(row, id='capacity/weight_1/seed_01', seed=1)
    paths = train([row, second], tmp_path, batch_size=1, n_paths=4, device='cpu')
    ck = torch.load(paths[0], weights_only=False)
    assert ck['step'] == 'final'
    assert ck['optimizer_state']['core.W']['step'].item() == 2
    continued = dict(row, id='unlearning/test/seed_00', block='unlearning', room_weight=0.,
                     source='capacity/weight_1/seed_00/ckpt_final.pt')
    out = train([continued], tmp_path, batch_size=1, n_paths=4, device='cpu', source_root=tmp_path)
    ck2 = torch.load(out[0], weights_only=False)
    assert ck2['optimizer_state']['core.W']['step'].item() == 4
    from project5_symmetry.analysis.overfolding import evaluate
    from project5_symmetry.environments.overfolding import Maze
    curve, summary = evaluate(out[0], Maze(), n_states=600, length=40, seed=10000)
    assert len(curve) == 6
    assert summary['n_states'] == 600
    assert np.isfinite(summary['prediction_loss'])
    with pytest.raises(FileExistsError):
        train([row], tmp_path, batch_size=1, n_paths=4, device='cpu')


def test_axis_filter_preserves_half_turn_ambiguity():
    m = module()
    from project5_symmetry.environments.arena import SymmetryArena, PixelObsWrapper
    env = PixelObsWrapper(SymmetryArena(shape='square', size=18, U=0, F=7,
                         seed=0, use_landmarks=True, symmetry_condition='s2'), tile_size=1)
    maze = m.Maze(m.Condition(hd_mode='axis'), env=env)
    path = maze.sample(40, np.random.default_rng(8))
    beliefs = maze.filter(path['obs'][:-1], path['act_enc'], return_beliefs=True)
    twin = np.array([maze.index[(19-r, 19-c, (h+2)%4)] for r, c, h in maze.states])
    np.testing.assert_allclose(beliefs, beliefs[:, twin], atol=1e-12)


def test_development_midpoint_and_constant_censoring():
    m = importlib.import_module('project5_symmetry.analysis.overfolding')
    assert hasattr(m, 'fit_development'), 'development fit is missing'
    from scipy.special import expit
    steps = np.arange(2000, 82000, 2000)
    result = m.fit_development(steps, expit((steps-30000)/4000))
    assert result['midpoint'] == pytest.approx(30000, rel=1e-3)
    assert result['width'] == pytest.approx(4000, rel=1e-3)
    assert m.fit_development(steps, np.zeros(len(steps)))['status'] == 'no_transition'


def test_decoder_recovers_planted_room_signal_and_path_null():
    m = importlib.import_module('project5_symmetry.analysis.overfolding')
    paths = np.repeat(np.arange(10), 80)
    room = np.tile(np.repeat([0, 1], 40), 10)
    cells = np.tile(np.arange(40), 20)
    H = np.column_stack([room, cells])
    memoryless = cells[:, None]
    code = np.repeat(np.random.default_rng(0).normal(size=(10, 8)), 80, axis=0)
    rows = m.retention_rows(H, memoryless, code, room, cells, paths,
                           np.ones(len(room)), np.ones(len(room)), np.ones(len(room), bool))
    assert rows[0]['R'] == 1
    assert rows[0]['F'] == .5
    assert rows[0]['path_null'] == .5
    assert rows[0]['rho'] == 1


def test_probe_filter_uses_entry_schedule_not_training_gate_rate():
    m = module()
    maze = m.Maze(m.Condition(epsilon=.1, q=1.))
    path = maze.sample(60, np.random.default_rng(17), probe=True)
    beliefs = maze.filter(path['obs'][:-1], path['act_enc'], probe=True, return_beliefs=True)
    assert np.all(beliefs[np.arange(60), path['state'][:-1]] > 0)


def test_value_matches_brute_force_two_step_actions():
    from itertools import product
    m = module()
    maze = m.Maze(m.conditions()['landmark_wall_c0.5'])
    pairs = maze.pairs[maze.silent[maze.pairs[:, 0]]]
    total = 0.
    for actions in product(range(4), repeat=2):
        probability = np.prod(maze.probs[list(actions)])
        a, b = pairs[:, 0].copy(), pairs[:, 1].copy()
        costs = [0.]
        for action in actions:
            a, b = maze.next[a, action], maze.next[b, action]
            costs.append(np.square(maze.views[a]-maze.views[b]).mean()/4)
        total += probability*np.mean(costs)
    assert maze.value(2)['V'] == pytest.approx(total, abs=1e-12)


def test_collapse_predicts_heldout_dial_and_counts_conditions():
    from scipy.special import expit
    from project5_symmetry.analysis.overfolding import collapse
    rows = []
    for dial in ('landmark', 'tint'):
        for i, v in enumerate((.001, .01, .1, 1)):
            for seed in range(3):
                rows.append(dict(dial=dial, condition=f'{dial}{i}', v=v,
                                 plateau=expit(np.log(v/.03)), seed=seed,
                                 k=5, hidden_size=500, trunc=200))
    result = collapse(rows, permutations=9, bootstrap=9)
    assert result['mae'] < 1e-6
    assert result['v_star'] == pytest.approx(.03, rel=1e-4)
    assert result['n_conditions'] == 8
    assert result['n_networks'] == 24


def test_power_check_reports_null_as_not_detected():
    from project5_symmetry.analysis.overfolding import decoder_power
    paths = np.repeat(np.arange(20), 100)
    room = np.tile(np.repeat([0, 1], 50), 20)
    cells = np.tile(np.arange(50), 40)
    result = decoder_power(np.zeros((2000, 3)), room, cells, paths, bootstrap=100)
    assert result['status'] == 'not_detected'


def test_filter_can_recover_after_extreme_contrary_evidence():
    m = module()
    maze = m.Maze(m.Condition(epsilon=.1, q=1., sigma=.01))
    a, b = maze.pairs[0]
    prior = np.zeros(len(maze.states)); prior[[a, b]] = .5
    obs = np.tile(maze.views[a], (11, 1)); obs[:5] += .1
    act = np.tile(np.r_[0, maze.heading_code[a]], (11, 1))
    result = maze.filter(obs, act, prior=prior, return_beliefs=True)
    assert result[-1, a] > .999


def test_flat_response_does_not_invent_a_threshold():
    from project5_symmetry.analysis.overfolding import collapse
    rows = [dict(condition=f'landmark{i}', dial='landmark', v=v, plateau=0.,
                 status='flat', k=5, hidden_size=500, trunc=200)
            for i, v in enumerate((.001, .01, .1)) for _ in range(8)]
    result = collapse(rows, permutations=0, bootstrap=2)
    assert result['status'] == 'unidentified_threshold'
    assert np.isnan(result['v_star'])


def test_aggregation_preserves_controls_outside_collapse():
    from project5_symmetry.analysis.overfolding import summarize
    controls = [dict(block=block, condition='baseline', k=5, step=step,
                     seed=0, hidden_size=500, trunc=200, status='flat', plateau=0.)
                for block in ('capacity', 'unlearning', 'hidden_noise', 'signal')
                for step in (5000, 'final')]
    report = summarize(controls, [])
    assert report['controls'] == controls
    assert report['networks'] == []
    assert report['collapse'] == []
    assert report['development'] == []


def test_signal_control_enumeration_retains_metadata_without_silent_rows():
    m = module()
    value = m.Maze(m.Condition(name='rotation', mode='rotation')).value(5)
    assert value['condition']['name'] == 'rotation'
    assert value['k'] == 5
    assert value['n_silent'] == 0
    assert np.isnan(value['V'])
