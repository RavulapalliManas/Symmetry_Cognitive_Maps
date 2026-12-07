"""Planted controls for the initialization study's interpretation-critical assays."""

import numpy as np
import pytest

from project5_symmetry.analysis.initialization_development import (
    activity_fields,
    column_correlation,
    confirmed_crossing,
    factor_partition,
    fit_position,
    predict_position,
)
from project5_symmetry.environments.local_worlds import make_world


def test_flat_activity_is_not_a_field_and_separated_regions_are_counted():
    world = make_world("open")
    assert activity_fields(np.ones(81), world.next_state) == []
    activity = np.zeros(81)
    activity[[0, 1, 79, 80]] = 1
    assert sorted(map(len, activity_fields(activity, world.next_state))) == [2, 2]
    with pytest.raises(ValueError):
        activity_fields(activity - 1, world.next_state)


def test_silent_units_do_not_become_reliable_by_zero_division():
    x = np.column_stack([np.arange(10), np.zeros(10)])
    r = column_correlation(x, x)
    assert r[0] == pytest.approx(1.0) and np.isnan(r[1])


def test_acquisition_requires_confirmation_and_preserves_nonreachers():
    assert confirmed_crossing([0, 20, 40, 60], [1.0, 0.1, 0.3, 0.1], 0.2, 2) is None
    assert confirmed_crossing([0, 20, 40, 60], [1.0, 0.1, 0.1, 0.1], 0.2, 2) == 40
    assert confirmed_crossing([0, 20, 40], [0.1, 0.9, 0.9], 0.8, 2, lower=False) == 40


@pytest.mark.parametrize("factor", ["seed", "experience_seed"])
def test_crossed_variation_partition_identifies_a_planted_factor(factor):
    rows = [
        {"seed": s, "experience_seed": e, "value": float(s if factor == "seed" else e)}
        for s in range(3)
        for e in range(2)
    ]
    result = factor_partition(rows, "value")
    expected = "weight_seed" if factor == "seed" else "experience_stream"
    assert result[expected] == pytest.approx(1.0)


def test_fixed_position_readout_handles_time_axis_without_refitting():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(100, 4))
    y = x[:, :2] * 2 + 1
    fit = fit_position(x, y, 1e-8)
    assert np.allclose(predict_position(fit, x[:, None, :])[:, 0], y, atol=1e-6)
