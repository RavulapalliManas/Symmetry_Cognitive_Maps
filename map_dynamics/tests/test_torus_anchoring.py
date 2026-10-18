"""Planted anchoring maps: each analysis must recover the known answer and reject the wrong one."""
import numpy as np
import pytest

from map_dynamics.torus_anchoring import (decompose_change, fit_anchoring, fit_by_region,
                                          offset_shift, readout_periods, torus_phase, winding)

L0 = np.array([[1 / 5.0, 0.04], [-0.03, 1 / 6.0]])


def _grid(side=18):
    x, y = np.meshgrid(np.arange(1, side + 1), np.arange(1, side + 1), indexing='ij')
    return np.column_stack([x.ravel(), y.ravel()]).astype(float)


def _rotation(degrees):
    a = np.radians(degrees)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def test_fit_recovers_planted_anchoring_under_noise():
    rng = np.random.default_rng(0)
    x = _grid()
    phases = (torus_phase(x, L0, [0.3, 0.7]) + 0.01 * rng.standard_normal((len(x), 2))) % 1
    L, offset, residual = fit_anchoring(x, phases, rng)
    assert np.allclose(L, L0, atol=2e-3)
    assert np.allclose(offset_shift([0.3, 0.7], offset), 0, atol=0.02)
    assert residual < 0.02


def test_fit_rejects_a_code_anchored_to_a_hole():
    rng = np.random.default_rng(1)
    x = _grid()
    angle = (np.arctan2(x[:, 1] - 9.5, x[:, 0] - 9.5) / (2 * np.pi)) % 1
    phases = np.column_stack([angle, (np.hypot(x[:, 0] - 9.5, x[:, 1] - 9.5) / 4) % 1])
    *_, residual = fit_anchoring(x, phases, rng)
    assert residual > 0.1


@pytest.mark.parametrize('rotation,scale', [(0.0, 1.0), (30.0, 1.0), (0.0, 1.25), (-15.0, 0.8)])
def test_change_decomposition_recovers_rotation_and_scale(rotation, scale):
    rng = np.random.default_rng(2)
    x = _grid()
    L1 = scale * L0 @ _rotation(rotation).T
    La, *_ = fit_anchoring(x, torus_phase(x, L0, [0.1, 0.2]), rng)
    Lb, *_ = fit_anchoring(x, torus_phase(x, L1, [0.6, 0.9]), rng)
    change = decompose_change(La, Lb)
    assert abs(change['anisotropy']) < 0.02
    assert np.allclose(change['scales'], [scale, scale], atol=0.02)
    assert abs(change['rotation_deg'] - rotation) < 1.0


def test_reflection_is_reported_not_raised():
    flip = np.array([[1.0, 0.0], [0.0, -1.0]])
    change = decompose_change(L0, L0 @ flip)
    assert change['reflection'] and np.allclose(change['scales'], [1, 1])


def test_shear_is_reported_as_anisotropy():
    rng = np.random.default_rng(3)
    x = _grid()
    shear = np.array([[1.0, 0.3], [0.0, 1.0]])
    La, *_ = fit_anchoring(x, torus_phase(x, L0, [0, 0]), rng)
    Lb, *_ = fit_anchoring(x, torus_phase(x, L0 @ shear, [0, 0]), rng)
    assert decompose_change(La, Lb)['anisotropy'] > 0.2


def test_anchored_code_has_zero_winding_round_a_hole_and_hole_code_has_one():
    t = np.linspace(0, 2 * np.pi, 400)
    loop = np.column_stack([9.5 + 6.5 * np.cos(t), 9.5 + 6.5 * np.sin(t)])
    assert np.allclose(winding(torus_phase(loop, L0, [0.2, 0.4])), 0, atol=1e-9)
    hole = (np.arctan2(loop[:, 1] - 9.5, loop[:, 0] - 9.5) / (2 * np.pi)) % 1
    assert np.isclose(winding(hole[:, None])[0], 1.0)


def test_readout_repeats_on_the_period_lattice():
    periods = readout_periods(L0)
    x0 = np.array([[3.0, 4.0]])
    for vector in periods:
        assert np.allclose(torus_phase(x0 + vector, L0, [0.5, 0.5]),
                           torus_phase(x0, L0, [0.5, 0.5]), atol=1e-9)


def test_region_fits_expose_fragmented_anchoring():
    rng = np.random.default_rng(4)
    x = _grid()
    regions = (x[:, 0] > 9).astype(int)
    offsets = np.where(regions[:, None] == 1, [0.5, 0.25], [0.0, 0.0])
    phases = (torus_phase(x, L0, [0, 0]) + offsets) % 1
    *_, global_residual = fit_anchoring(x, phases, rng)
    parts = fit_by_region(x, phases, regions, rng)
    assert global_residual > 0.1
    assert all(residual < 1e-6 for *_, residual in parts.values())
    assert np.allclose(np.abs(offset_shift(parts[0][1], parts[1][1])), [0.5, 0.25], atol=1e-6)
