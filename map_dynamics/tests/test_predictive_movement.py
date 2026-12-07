"""Predictive-only movement: exact exposure and no future-input leakage."""
import importlib.util
import os
from pathlib import Path
import warnings

import numpy as np
import torch


def api():
    assert importlib.util.find_spec('map_dynamics.predictive_movement') is not None, 'Predictive movement implementation is missing'
    from map_dynamics import predictive_movement
    return predictive_movement


def world():
    from map_dynamics.diagnostics import C2World
    from map_dynamics.legacy import LegacyModules
    return C2World(LegacyModules(Path(os.environ['MAP_DYNAMICS_LEGACY_ROOT'])))


def test_legal_permutations_match_exposure_and_change_future_transitions():
    m, w = api(), world()
    maps = m.movement_maps(w, 6101)
    n = len(w.states)
    for policy in maps:
        assert np.array_equal(np.sort(policy), np.arange(n))
        assert np.any(policy[:, None] == w.next, axis=1).all()
        assert np.any(np.any(w.states[policy, :2] != w.states[:, :2], axis=1))
    assert np.mean(maps[0] != maps[1]) > .1
    banks = [m.trajectory_bank(w, maps, regime, 701, frames=12) for regime in ('A', 'B')]
    for states, obs, signals in banks:
        for column in states.T:
            assert np.array_equal(np.sort(column), np.arange(n))
        assert np.array_equal(obs, w.views[states])
        assert signals.shape == (n, 12, 10)
    shuffled = m.shuffle_bank(banks[0], 51)
    assert np.array_equal(np.sort(shuffled[0], axis=1), np.sort(banks[0][0], axis=1))
    assert not np.array_equal(shuffled[0], banks[0][0])


def test_forecast_does_not_receive_future_observations_or_movement():
    m, w = api(), world()
    model = m.make_model(w.legacy, hidden=8, horizon=2, seed=17, device='cpu')
    states, obs, signals = m.trajectory_bank(w, m.movement_maps(w, 6101), 'A', 701, frames=8)
    obs, signals = torch.from_numpy(obs[:4]), torch.from_numpy(signals[:4])
    initial, noise = torch.zeros(4, 8), torch.zeros(4, 8, 8)
    original, target, _ = m.forecast(model, obs, signals, initial, noise, anchors=torch.tensor([0]))
    changed_obs, changed_signals = obs.clone(), signals.clone()
    changed_obs[:, 1:] = 3
    changed_signals[:, 1:] = -7
    changed, _, _ = m.forecast(model, changed_obs, changed_signals, initial, noise, anchors=torch.tensor([0]))
    assert torch.equal(original, changed)
    assert original.shape == target.shape == (4, 2, 1, 147)
    for pred, expected in ((target, 0.), (target+1, 1.)):
        assert torch.isclose(torch.square(pred-target).mean(), torch.tensor(expected))


def test_prediction_training_updates_core_and_restores_exact_checkpoint(tmp_path):
    m, w = api(), world()
    model = m.make_model(w.legacy, hidden=8, horizon=2, seed=17, device='cpu')
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    bank = m.trajectory_bank(w, m.movement_maps(w, 6101), 'A', 701, frames=8)
    batch = tuple(a[:4] for a in bank)
    before = {k:v.clone() for k,v in model.state_dict().items()}
    m.train_batch(model, optimizer, batch, seed=912)
    assert any(not torch.equal(before[k], v) for k,v in model.state_dict().items())
    path = tmp_path/'checkpoint.pt'
    m.save_checkpoint(path, model, optimizer, {'frozen':True}, epoch=1)
    expected = m.train_batch(model, optimizer, batch, seed=913)
    restored = m.make_model(w.legacy, hidden=8, horizon=2, seed=17, device='cpu')
    restored_optimizer = torch.optim.Adam(restored.parameters(), lr=.001)
    assert m.load_checkpoint(path, restored, restored_optimizer, {'frozen':True}) == 1
    actual = m.train_batch(restored, restored_optimizer, batch, seed=913)
    assert actual == expected
    assert all(torch.equal(v, restored.state_dict()[k]) for k,v in model.state_dict().items())


def test_future_geometry_calibration_and_visual_only_negative_control():
    m = api()
    rng = np.random.default_rng(187)
    future, current = rng.normal(size=(60, 5)), rng.normal(size=(60, 5))
    good = m.geometry_metrics(future, future, current)
    assert good['future_partial_rank_correlation_given_current_view'] > .999
    nuisance = m.geometry_metrics(current, future, current)
    assert nuisance['future_partial_rank_correlation_given_current_view'] is None


def test_geometry_metrics_are_warning_free_and_keep_every_other_metric():
    m = api()
    rng = np.random.default_rng(2031)
    activity, future, current = rng.normal(size=(48, 4)), rng.normal(size=(48, 4)), rng.normal(size=(48, 4))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        defined = m.geometry_metrics(activity, future, current)
        nuisance = m.geometry_metrics(current, future, current)
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    partial = defined['future_partial_rank_correlation_given_current_view']
    assert isinstance(partial, float) and -1. <= partial <= 1.
    assert nuisance['future_partial_rank_correlation_given_current_view'] is None
    for result in (defined, nuisance):
        assert result['n_trajectories'] == 48
        assert result['n_correlated_pairs'] == 48*47//2
        assert -1. <= result['future_rank_correlation'] <= 1.
        assert -1. <= result['current_view_rank_correlation'] <= 1.
        assert result['boundary']
