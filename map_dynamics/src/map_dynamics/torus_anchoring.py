"""Decompose a toroidal population code into anchoring and readout.

Working hypothesis (Gardner et al. 2022; Guardamagna et al. 2026, preprint):
the torus is a state space that exists before spatial experience, and
experience anchors world position onto it. Under that hypothesis a code is

    phase(x) = L x + o  (mod 1, per torus axis)

where L (2 x 2, cycles per cell) and o (offset) are the anchoring map, and
place-like units are readouts of the phase. A change between environments or
checkpoints then splits into an anchoring change (L, o) and a readout change.
This module fits L and o from phases and positions, decomposes the change of L
into rotation, scale and shear, measures winding on closed paths, and fits
anchoring separately per region to detect fragmentation.

Phases must be given. For a model with an explicit angle state they are read
directly; for an unconstrained population they need cohomological decoding
(Gardner et al. 2022), which this module does not implement.

The fit uses neighbouring sample pairs: wrapped phase differences are linear
in displacement while |L dx| < 0.5 cycles. Memory: n_pairs x 2 x 8 bytes;
pairs are capped by `max_pairs`.
"""
from __future__ import annotations

import numpy as np


def wrap(values):
    """Map cycles to [-0.5, 0.5)."""
    return (np.asarray(values) + 0.5) % 1.0 - 0.5


def torus_phase(positions, L, offset):
    """Phases in [0, 1) of an anchored torus code at (n, 2) positions."""
    return (np.asarray(positions, float) @ np.asarray(L, float).T + offset) % 1.0


def fit_anchoring(positions, phases, rng, radius=1.5, max_pairs=200_000):
    """Least-squares anchoring map from neighbouring pairs, then circular offset.

    Returns L, offset, and the circular RMS residual in cycles. A residual near
    0 means the phases are an anchored torus code; a large residual means they
    are not (for example a code anchored to a hole or fragmented by region).
    """
    positions, phases = np.asarray(positions, float), np.asarray(phases, float)
    n = len(positions)
    i = rng.integers(0, n, size=max_pairs)
    j = rng.integers(0, n, size=max_pairs)
    dx = positions[j] - positions[i]
    near = (np.linalg.norm(dx, axis=1) <= radius) & (i != j)
    if near.sum() < 10:
        raise ValueError('Too few neighbouring pairs to fit the anchoring map')
    dphase = wrap(phases[j[near]] - phases[i[near]])
    L, *_ = np.linalg.lstsq(dx[near], dphase, rcond=None)
    L = L.T
    angle = 2 * np.pi * (phases - positions @ L.T)
    offset = (np.angle(np.exp(1j * angle).mean(0)) / (2 * np.pi)) % 1.0
    residual = wrap(phases - torus_phase(positions, L, offset))
    return L, offset, float(np.sqrt((residual ** 2).mean()))


def decompose_change(L_from, L_to):
    """Rotation (degrees), singular scales and anisotropy of the world-frame change.

    With L_to = L_from N, N acts on world coordinates; the decomposition uses
    N^T = U diag(s) V^T, so a grid pattern rotated by +a degrees in the world
    reports +a. A rigid realignment gives scales (1, 1); a uniform rescale
    gives equal scales other than 1; shear makes the scales unequal.
    """
    M = (np.linalg.inv(np.asarray(L_from, float)) @ np.asarray(L_to, float)).T
    U, s, Vt = np.linalg.svd(M)
    reflection = bool(np.linalg.det(M) < 0)
    R = U @ np.diag([1.0, -1.0 if reflection else 1.0]) @ Vt
    rotation = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    return {'rotation_deg': rotation, 'scales': s.tolist(),
            'anisotropy': float(s[0] / s[1] - 1.0), 'reflection': reflection}


def offset_shift(offset_from, offset_to):
    """Wrapped phase shift between two offsets, per torus axis."""
    return wrap(np.asarray(offset_to) - np.asarray(offset_from))


def winding(phases_on_closed_path):
    """Net cycles traversed on each torus axis along a closed, ordered path."""
    steps = wrap(np.diff(np.asarray(phases_on_closed_path, float), axis=0))
    return steps.sum(0)


def readout_periods(L):
    """Spatial lattice vectors (cells) on which any single-torus readout repeats."""
    return np.linalg.inv(np.asarray(L, float)).T


def fit_by_region(positions, phases, regions, rng, **kwargs):
    """Anchoring fitted separately in each region label; detects fragmented maps."""
    out = {}
    for label in np.unique(regions):
        keep = regions == label
        out[label] = fit_anchoring(positions[keep], phases[keep], rng, **kwargs)
    return out
