"""Place-unit classification that does not change meaning when the arena changes.

The project5 criterion (Skaggs information >= 0.3 bits on unsmoothed per-cell
means; project5_symmetry/analysis/cell_types.py:143) is a fixed threshold. The
naive information estimate is biased upward when samples per cell are few
(Treves & Panzeri 1995), and the samples per cell fall as the arena grows at a
fixed step budget, so a fixed threshold can manufacture a size effect.

This criterion follows the shuffle practice of Grijseels et al. (2021, PLoS
Comput Biol) and Muessig et al. (2015): a unit is a place unit when
    1. its information exceeds the 95th percentile of its own null, built by
       circularly shifting its activity in time within each trajectory, and
    2. its split-half map correlation (even against odd trajectories) exceeds
       the 95th percentile of the same shifted null.
The null carries the same sampling bias as the data, so the threshold moves
with the arena. The bias of a fixed threshold has no fixed sign: for one
Gaussian field (sigma 2 cells) on uniform occupancy, information rises from
1.13 to 3.08 bits between 12 x 12 and 24 x 24 arenas with zero baseline, and
falls from 0.38 to 0.30 bits with a 0.12 baseline (measured 2026-10-18). Optionally, samples are first equalized to the same count in
every visited cell. Field size is reported in cells and as a fraction of the
visited area; neither is used to classify.

The Skaggs formula assumes non-negative rates. The pinned pRNN_th cell uses
ReLU (legacy utils/thetaRNN.py:207); signed units raise an error here.

Memory: one sparse occupancy matrix (n_samples nonzeros) and dense maps of
n_cells x n_units x 8 bytes per shuffle, freed each iteration. For 324 cells x
500 units this is 1,296,000 bytes per map.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse


def _maps(cells, activity, n_cells):
    """Per-cell mean activity (n_cells, n_units) and visit counts (n_cells,)."""
    occupancy = sparse.csr_matrix((np.ones(len(cells)), (cells, np.arange(len(cells)))),
                                  shape=(n_cells, len(cells)))
    counts = np.asarray(occupancy.sum(1)).ravel()
    sums = occupancy @ activity
    return sums / np.maximum(counts, 1)[:, None], counts


def skaggs_information(maps, counts):
    """Skaggs bits per unit activity (n_units,); unvisited cells carry no weight."""
    p = counts / counts.sum()
    mean = np.einsum('c,cu->u', p, maps)  # matmul raises spurious FP warnings on macOS Accelerate
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = maps / mean[None, :]
        terms = p[:, None] * ratio * np.log2(ratio)
    terms[~np.isfinite(terms)] = 0.0
    return terms.sum(0)


def _split_half(cells, activity, trajectory, n_cells):
    even = trajectory % 2 == 0
    a, ca = _maps(cells[even], activity[even], n_cells)
    b, cb = _maps(cells[~even], activity[~even], n_cells)
    both = (ca > 0) & (cb > 0)
    a, b = a[both] - a[both].mean(0), b[both] - b[both].mean(0)
    denominator = np.sqrt((a * a).sum(0) * (b * b).sum(0))
    return np.divide((a * b).sum(0), denominator, out=np.zeros(a.shape[1]), where=denominator > 0)


def equalize_samples(cells, rng, per_cell=None):
    """Indices that keep the same number of samples in every visited cell."""
    visited, counts = np.unique(cells, return_counts=True)
    per_cell = int(counts.min()) if per_cell is None else per_cell
    if per_cell > counts.min():
        raise ValueError(f'{per_cell} samples per cell exceeds the minimum visit count {counts.min()}')
    keep = [rng.choice(np.flatnonzero(cells == c), per_cell, replace=False) for c in visited]
    return np.sort(np.concatenate(keep))


def _shift_within(activity, trajectory, rng, min_shift):
    """Circularly shift each trajectory's activity by one random lag >= min_shift."""
    shifted = np.empty_like(activity)
    for t in np.unique(trajectory):
        rows = np.flatnonzero(trajectory == t)
        length = len(rows)
        if length <= 2 * min_shift:
            raise ValueError('Trajectory too short for the minimum circular shift')
        shifted[rows] = np.roll(activity[rows], rng.integers(min_shift, length - min_shift + 1), axis=0)
    return shifted


def classify_place_units(cells, activity, trajectory, n_cells, rng, n_shuffles=200,
                         min_shift=20, percentile=95.0):
    """Shuffle-referenced information and stability for every unit.

    cells: (n_samples,) visited cell index; activity: (n_samples, n_units) >= 0;
    trajectory: (n_samples,) trajectory id, samples in time order within each id.
    min_shift should exceed the network's effective memory, in steps.
    """
    activity = np.asarray(activity, dtype=float)
    if (activity < 0).any():
        raise ValueError('Skaggs information needs non-negative activity')
    maps, counts = _maps(cells, activity, n_cells)
    information = skaggs_information(maps, counts)
    stability = _split_half(cells, activity, trajectory, n_cells)
    null_information = np.empty((n_shuffles, activity.shape[1]))
    null_stability = np.empty_like(null_information)
    for k in range(n_shuffles):
        shifted = _shift_within(activity, trajectory, rng, min_shift)
        shifted_maps, _ = _maps(cells, shifted, n_cells)
        null_information[k] = skaggs_information(shifted_maps, counts)
        null_stability[k] = _split_half(cells, shifted, trajectory, n_cells)
        del shifted, shifted_maps
    information_bar = np.percentile(null_information, percentile, axis=0)
    stability_bar = np.percentile(null_stability, percentile, axis=0)
    return {
        'information': information, 'information_bar': information_bar,
        'stability': stability, 'stability_bar': stability_bar,
        'place': (information > information_bar) & (stability > stability_bar),
        'visited_cells': int((counts > 0).sum()), 'min_visits': int(counts[counts > 0].min()),
    }
