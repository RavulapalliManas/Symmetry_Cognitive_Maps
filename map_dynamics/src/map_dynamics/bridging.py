"""Door-bridging index: does a population code join the two sides of a cut it cannot see?

On the cells common to a sham ring and a cut ring every view is identical, so any
code that depends only on the current view gives the same index in both layouts.
The index is the mean population-vector correlation of cell pairs that straddle the
cut (one cell north of it, one south, L1 distance <= max_distance) minus that of
non-straddling pairs on the same side at matched L1 distances (min_same..max_distance).
Maps are per cell and heading, concatenated over the four headings.

Validated in tests/test_bridging.py: a view-driven code gives sham minus cut = 0
exactly; a successor representation (Stachenfeld et al. 2017) gives sham > cut.
A recurrent network also bridges through memory of recent states, so a learned
effect must be measured against the same network before training.

Memory: maps n_cells x 4 x n_units x 8 bytes (288 x 4 x 500: 4.6 MB); one
n_cells x n_cells correlation matrix (288^2 x 8: 0.7 MB).
"""
from __future__ import annotations

import numpy as np


def state_maps(world, cells, values):
    """(len(cells), 4 * units) maps from per-state values (S, units) for the listed cells."""
    index = {tuple(s): i for i, s in enumerate(world.states)}
    return np.stack([np.concatenate([values[index[(x, y, h)]] for h in range(4)]) for x, y in cells])


def sampled_maps(world, cells, states, activity):
    """Per-cell, per-heading mean activity from samples; NaN rows where a heading is unsampled."""
    S = len(world.states)
    total = np.zeros((S, activity.shape[1]))
    count = np.bincount(states, minlength=S).astype(float)
    np.add.at(total, states, activity)
    with np.errstate(invalid='ignore'):
        mean = total / count[:, None]
    return state_maps(world, cells, mean)


def bridging_index(cells, maps, cut, max_distance=6, min_same=3):
    """Straddling minus same-side mean correlation; cut is the (x0, x1, y0, y1) wall block."""
    x0, x1, y0, y1 = cut
    xy = np.asarray(cells)
    ok = np.isfinite(maps).all(1)
    xy, m = xy[ok], maps[ok]
    m = (m - m.mean(1, keepdims=True)) / (m.std(1, keepdims=True) + 1e-12)
    corr = np.einsum('iu,ju->ij', m, m) / m.shape[1]
    column = (xy[:, 0] >= x0) & (xy[:, 0] <= x1)
    north, south = column & (xy[:, 1] < y0), column & (xy[:, 1] > y1)
    distance = np.abs(xy[:, None] - xy[None]).sum(-1)
    straddle = north[:, None] & south[None] & (distance <= max_distance)
    same = ((north[:, None] & north[None]) | (south[:, None] & south[None])) \
        & (distance >= min_same) & (distance <= max_distance)
    return float(corr[straddle].mean() - corr[same].mean())


def successor_representation(world, probabilities, gamma):
    """Exact SR M = (I - gamma P)^-1 over states under the policy (S x S)."""
    from map_dynamics.observer_bounds import policy_matrix
    S = len(world.states)
    return np.linalg.solve(np.eye(S) - gamma * policy_matrix(world, probabilities), np.eye(S))
