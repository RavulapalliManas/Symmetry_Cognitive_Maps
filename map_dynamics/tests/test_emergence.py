"""Planted state spaces: the pipeline must find a ring, a torus, and nothing in a flat arena."""
import numpy as np
import pytest

from map_dynamics.emergence import (bars_above_null, circular_coordinate, cohomology, downsample,
                                    radius_scaled, reduce_population, smooth_field_null)


def _uniform(n, dims, rng):
    """Uniform coverage; persistent cohomology needs the space sampled evenly."""
    return rng.uniform(0, 2 * np.pi, size=(n, dims))


def _pipeline(activity, rng, maxdim, max_points=300, n_null=5):
    """Observed cloud against smooth fields sampled uniformly on a flat square."""
    reduced = reduce_population(activity, 6)
    keep = downsample(reduced, max_points, rng)
    result = cohomology(radius_scaled(reduced[keep]), maxdim=maxdim)
    flat = rng.uniform(0, 20, size=(len(activity), 2))
    nulls = []
    for _ in range(n_null):
        null = reduce_population(smooth_field_null(flat, activity.shape[1], 2.0, rng, noise=0.05), 6)
        nulls.append(cohomology(radius_scaled(null[downsample(null, max_points, rng)]), maxdim=maxdim))
    return reduced, keep, result, bars_above_null(result, nulls)


def _alignment(theta, phase, m, n):
    return abs(np.mean(np.exp(2j * np.pi * theta - 1j * (m * phase[:, 0] + n * phase[:, 1]))))


def test_ring_population_gives_one_loop_and_a_matching_coordinate():
    rng = np.random.default_rng(0)
    angle = _uniform(6000, 1, rng)[:, 0]
    centres = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    activity = np.exp(2 * np.cos(angle[:, None] - centres)) + 0.1 * rng.standard_normal((6000, 40))
    reduced, keep, result, bars = _pipeline(activity, rng, maxdim=1)
    assert bars[1]['count'] == 1
    theta, _ = circular_coordinate(radius_scaled(reduced[keep]), result)
    true = angle[keep]
    alignment = max(abs(np.mean(np.exp(2j * np.pi * theta - 1j * s * true))) for s in (1, -1))
    assert alignment > 0.9


def test_torus_population_gives_two_loops_one_void_and_a_basis():
    rng = np.random.default_rng(1)
    phase = _uniform(8000, 2, rng)
    centres = rng.uniform(0, 2 * np.pi, size=(80, 2))
    activity = np.exp(1.5 * (np.cos(phase[:, None, 0] - centres[:, 0]) + np.cos(phase[:, None, 1] - centres[:, 1])))
    activity += 0.1 * rng.standard_normal(activity.shape)
    reduced, keep, result, bars = _pipeline(activity, rng, maxdim=2, max_points=400)
    assert bars[1]['count'] == 2 and bars[2]['count'] == 1
    winding = []
    for rank in (0, 1):
        theta, _ = circular_coordinate(radius_scaled(reduced[keep]), result, bar_rank=rank)
        scores = {(m, n): _alignment(theta, phase[keep], m, n)
                  for m in (-1, 0, 1) for n in (-1, 0, 1) if (m, n) != (0, 0)}
        best = max(scores, key=scores.get)
        assert scores[best] > 0.8
        winding.append(best)
    assert abs(round(np.linalg.det(np.array(winding, dtype=float)))) == 1


def test_flat_arena_population_gives_no_loop():
    rng = np.random.default_rng(2)
    position = rng.uniform(0, 20, size=(6000, 2))  # a bounded square: no wrap-around
    centres = rng.uniform(0, 20, size=(60, 2))
    activity = np.exp(-((position[:, None] - centres) ** 2).sum(-1) / 8) + 0.05 * rng.standard_normal((6000, 60))
    _, _, _, bars = _pipeline(activity, rng, maxdim=2)
    assert bars[1]['count'] == 0 and bars[2]['count'] == 0
