"""Exact observers on a corridor whose answers are known: a marker at one end, blank elsewhere."""
from itertools import product
from types import SimpleNamespace

import numpy as np

from map_dynamics.observer_bounds import forecasts, targets

L = 6


def _corridor(marker=True):
    """Cells 0..L-1 facing east; action 0 moves east (blocked at the end), actions 1-3 stay."""
    states = np.array([(x, 0, 0) for x in range(L)])
    nxt = np.array([[min(x + 1, L - 1), x, x, x] for x in range(L)])
    views = np.zeros((L, 147), np.float32)
    if marker:
        views[0, 0] = 1.0                                   # marker A at the west end
        views[L - 1, 1] = 1.0                               # marker B at the east end
    return SimpleNamespace(states=states, next=nxt, views=views)


def _bank(world, starts, actions):
    n, T = len(starts), actions.shape[1] + 1
    s = np.empty((n, T), int)
    s[:, 0] = starts
    motion = np.zeros((n, T, 10), np.float32)
    motion[:, :, 1] = 1.0                                   # heading east throughout
    for t in range(1, T):
        s[:, t] = world.next[s[:, t - 1], actions[:, t - 1]]
        motion[:, t, 0] = np.abs(world.states[s[:, t], 0] - world.states[s[:, t - 1], 0])
        motion[np.arange(n), t, 5 + actions[:, t - 1]] = 1.0
    return {'states': s, 'obs': world.views[s], 'motion': motion, 'visible': np.ones((n, T), bool)}


def _brute_entropy(world, bank, row, t):
    """Count start cells whose deterministic rollout reproduces every input up to frame t."""
    actions = bank['motion'][row, 1:, 5:9].argmax(-1)
    consistent = 0
    for start in range(L):
        s = start
        ok = np.array_equal(world.views[s], bank["obs"][row, 0])
        for k in range(1, t + 1):
            nxt = world.next[s, actions[k - 1]]
            ok &= abs(world.states[nxt, 0] - world.states[s, 0]) == bank['motion'][row, k, 0]
            ok &= np.array_equal(world.views[nxt], bank['obs'][row, k])
            s = nxt
        consistent += ok
    return np.log2(consistent)


def test_history_observer_matches_brute_force_and_beats_current_input():
    world = _corridor()
    starts = np.arange(L)
    actions = np.zeros((L, 8), int)                          # always move east
    bank = _bank(world, starts, actions)
    anchors, horizon = [2], 3
    result = forecasts(world, bank, anchors, horizon, [0.5, 0.5, 0.0, 0.0], future='given')
    target = targets(bank, anchors, horizon)
    for row in range(L):
        assert np.isclose(result['history'][1][row, 0], _brute_entropy(world, bank, row, 2))
    history = ((result['history'][0] - target) ** 2).mean()
    current = ((result['current'][0] - target) ** 2).mean()
    assert history <= current + 1e-12
    assert current > 0
    # Start 0 saw marker A, so its history fixes the arrival at marker B three steps later.
    assert np.allclose(result['history'][0][0], target[0])
    assert not np.allclose(result['current'][0][0], target[0])


def test_unique_views_make_both_observers_exact():
    world = _corridor()
    world.views = np.eye(L, 147, dtype=np.float32)
    rng = np.random.default_rng(0)
    bank = _bank(world, np.arange(L), rng.integers(0, 4, size=(L, 8)))
    result = forecasts(world, bank, [1, 3], 3, [0.25] * 4, future='given')
    target = targets(bank, [1, 3], 3)
    for name in ('history', 'current'):
        assert np.allclose(result[name][0], target)
        assert np.allclose(result[name][1], 0.0)


def test_withheld_future_marginalizes_the_policy():
    """With only stay actions possible, the withheld forecast is the current posterior's mean view."""
    world = _corridor()
    bank = _bank(world, np.arange(L), np.ones((L, 6), int))
    probabilities = [0.0, 1.0, 0.0, 0.0]
    result = forecasts(world, bank, [2], 2, probabilities, future='withheld')
    target = targets(bank, [2], 2)
    assert np.allclose(result['history'][0], target)        # marker seen or excluded: stays put exactly
    assert all(np.isfinite(result[name][1]).all() for name in ('history', 'current'))
    for start, k in product(range(L), range(2)):
        assert np.isclose(result['history'][0][start, 0, k].sum(), target[start, 0, k].sum())


def test_windowed_observer_spans_current_to_full_history():
    """window 0 is the current observer; a window reaching frame 0 is the full history; in between is monotone."""
    world = _corridor()
    bank = _bank(world, np.arange(L), np.zeros((L, 8), int))
    anchors, horizon, probabilities = [4], 3, [0.5, 0.5, 0.0, 0.0]
    target = targets(bank, anchors, horizon)
    full = forecasts(world, bank, anchors, horizon, probabilities)
    errors = []
    for window in (0, 1, 2, 4, 8):
        result = forecasts(world, bank, anchors, horizon, probabilities, window=window)
        assert np.allclose(result['current'][0], full['current'][0])
        errors.append(((result['history'][0] - target) ** 2).mean())
        if window == 0:
            assert np.allclose(result['history'][0], full['current'][0])
            assert np.allclose(result['history'][1], full['current'][1])
        if window >= 4:
            assert np.allclose(result['history'][0], full['history'][0])
    assert all(a >= b - 1e-12 for a, b in zip(errors, errors[1:]))
    assert errors[0] > errors[-1]
