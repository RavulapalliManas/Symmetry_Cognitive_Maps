"""Planted ground truth: the place criterion must not change meaning with arena size."""
import numpy as np
import pytest

from map_dynamics.place_criteria import (classify_place_units, equalize_samples,
                                         skaggs_information)


def _walk(side, n_traj, length, rng):
    """Lattice walk with the legacy forward bias: 0.6 keep heading, else turn or stay."""
    moves = np.array([(1, 0), (0, 1), (-1, 0), (0, -1)])
    cells, trajectory = [], []
    for t in range(n_traj):
        x, y, h = rng.integers(side), rng.integers(side), rng.integers(4)
        for _ in range(length):
            u = rng.random()
            h = h if u < 0.6 else (h + 1) % 4 if u < 0.75 else (h - 1) % 4 if u < 0.9 else h
            nx, ny = x + moves[h][0], y + moves[h][1]
            if 0 <= nx < side and 0 <= ny < side and u < 0.9:
                x, y = nx, ny
            cells.append(x * side + y)
            trajectory.append(t)
    return np.array(cells), np.array(trajectory)


def _units(cells, side, n_place, n_null, sigma, noise, rng):
    """Gaussian single-field units (sigma in cells) and flat units, rectified noise."""
    x, y = cells // side, cells % side
    centres = rng.uniform(0, side, size=(n_place, 2))
    fields = np.exp(-((x[:, None] - centres[:, 0]) ** 2 + (y[:, None] - centres[:, 1]) ** 2)
                    / (2 * sigma ** 2))
    flat = np.full((len(cells), n_null), 0.3)
    clean = np.hstack([fields, flat])
    return np.maximum(clean + noise * rng.standard_normal(clean.shape), 0.0)


@pytest.fixture(scope='module')
def by_size():
    out = {}
    for side in (12, 18, 24):
        rng = np.random.default_rng(side)
        cells, trajectory = _walk(side, n_traj=60, length=200, rng=rng)
        activity = _units(cells, side, n_place=30, n_null=30, sigma=2.0, noise=0.3, rng=rng)
        result = classify_place_units(cells, activity, trajectory, side * side, rng, n_shuffles=100)
        maps_info = skaggs_information(*_maps_for(cells, activity, side))
        out[side] = (result, maps_info)
    return out


def _maps_for(cells, activity, side):
    from map_dynamics.place_criteria import _maps
    return _maps(cells, activity, side * side)


def test_recovery_and_false_positives_do_not_depend_on_arena_size(by_size):
    for side, (result, _) in by_size.items():
        recovered = result['place'][:30].mean()
        false_positive = result['place'][30:].mean()
        assert recovered >= 0.9, (side, recovered)
        assert false_positive <= 0.1, (side, false_positive)


def test_fixed_threshold_responds_to_sampling_not_tuning(by_size):
    """Flat units gain information as samples per cell fall: the artefact this module removes."""
    null_mean = [float(info[30:].mean()) for _, (_, info) in sorted(by_size.items())]
    assert null_mean[0] < null_mean[1] < null_mean[2]


def test_equalize_samples_gives_equal_counts():
    rng = np.random.default_rng(0)
    cells = np.array([0] * 5 + [1] * 3 + [2] * 7)
    keep = equalize_samples(cells, rng)
    assert np.bincount(cells[keep]).tolist() == [3, 3, 3]


def test_fixed_threshold_bias_sign_depends_on_baseline():
    side_info = {}
    for side in (12, 24):
        x, y = np.divmod(np.arange(side * side), side)
        field = np.exp(-((x - side / 2) ** 2 + (y - side / 2) ** 2) / 8)[:, None]
        occupancy = np.ones(side * side)
        side_info[side] = (skaggs_information(field, occupancy)[0],
                           skaggs_information(field + 0.12, occupancy)[0])
    assert side_info[24][0] > side_info[12][0]
    assert side_info[24][1] < side_info[12][1]


def test_signed_activity_is_rejected():
    with pytest.raises(ValueError):
        classify_place_units(np.zeros(100, int), -np.ones((100, 1)), np.zeros(100, int), 4,
                             np.random.default_rng(0), n_shuffles=2)
