"""Planted decoding controls. Numerical checks execute on authorized AWS only."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def api():
    path = Path(__file__).resolve().parents[1] / 'scripts/decode_room_withdrawal.py'
    assert path.is_file(), 'Withdrawal decoding implementation is missing'
    spec = importlib.util.spec_from_file_location('decode_room_withdrawal', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_scaler_fits_train_only_and_recovers_planted_signal():
    m = api()
    rng = np.random.default_rng(16)
    y = np.tile([0, 1], 150)
    x = np.column_stack([4 * (2 * y - 1) + rng.normal(0, .1, len(y)), rng.normal(size=len(y))])
    fit, converged = m.fit_decoder(x, y)
    mean = fit[0].mean_.copy()
    predicted = fit.predict_proba(x)
    fit.predict_proba(x + 100)
    assert np.array_equal(fit[0].mean_, mean)
    score = m.score_probabilities(y, predicted, np.arange(len(y)) // 10)
    assert converged and score['balanced_accuracy'] == 1.
    assert score['log_loss'] < .1
    assert score['points'] == len(y) and score['paths'] == 30


def test_independent_path_label_null_preserves_vectors_and_removes_signal():
    m = api()
    rng = np.random.default_rng(17)
    train_y, test_y = rng.integers(2, size=(40, 8)), rng.integers(2, size=(40, 8))
    train_null, train_order = m.permute_path_labels(train_y, 74185)
    test_null, test_order = m.permute_path_labels(test_y, 74186)
    assert np.array_equal(train_null, train_y[train_order])
    assert np.array_equal(test_null, test_y[test_order])
    assert np.all(train_order != np.arange(40))
    assert np.all(test_order != np.arange(40))
    assert not np.array_equal(train_order, test_order)
    x_train = (2 * train_y.reshape(-1, 1) - 1).astype(float)
    x_test = (2 * test_y.reshape(-1, 1) - 1).astype(float)
    fit, converged = m.fit_decoder(x_train, train_null.ravel())
    score = m.score_probabilities(test_null.ravel(), fit.predict_proba(x_test), np.repeat(np.arange(40), 8))
    assert converged and .35 < score['balanced_accuracy'] < .65


def test_zero_eligible_and_single_class_bins_are_explicit():
    m = api()
    empty = m.score_probabilities(np.array([], int), np.empty((0, 2)), np.array([], int))
    assert empty['points'] == 0 and empty['paths'] == 0
    assert empty['balanced_accuracy'] is None and empty['log_loss'] is None
    single = m.score_probabilities(np.zeros(3, int), np.full((3, 2), .5), np.array([1, 1, 2]))
    assert single['class_counts'] == [3, 0]
    assert single['balanced_accuracy'] is None
    assert single['log_loss'] > 0


def test_lag_bins_use_latest_non_silent_input():
    m = api()
    lag = m.history_lags(np.array([[False, True, False, False, True, False]]))
    np.testing.assert_array_equal(lag, [[-1, 0, 1, 2, 0, 1]])
    masks = m.lag_masks(np.array([-1, 0, 1, 10, 11, 20, 21, 199]))
    np.testing.assert_array_equal(masks['1-10'], [False, False, True, True, False, False, False, False])
    np.testing.assert_array_equal(masks['11-20'], [False, False, False, False, True, True, False, False])
    np.testing.assert_array_equal(masks['21+'], [False, False, False, False, False, False, True, True])


def test_exact_uniform_prior_reference_has_ambiguous_and_identifying_controls():
    m = api()
    world = SimpleNamespace(views=np.zeros((2, 147), np.float32),
                            states=np.zeros((2, 3), int), next=np.tile(np.arange(2)[:, None], (1, 4)),
                            room=np.array([0, 1]), probs=np.array([.15, .15, .6, .1]))
    posterior = m.Filter(world).run(np.array([[0, 0]]), np.zeros((1, 2), bool), 0.)
    np.testing.assert_allclose(posterior[..., :2], .5)
    world.views[1, 0] = 1.
    posterior = m.Filter(world).run(np.array([[0, 0]]), np.zeros((1, 2), bool), 0.)
    np.testing.assert_array_equal(posterior[..., 0], 1.)
