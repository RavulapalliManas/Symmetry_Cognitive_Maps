"""Pins the Proposition: RA is the (k=0 minus k=2) isotypic power under C4.

If this ever fails, either the RA definition or the character convention moved,
and every conclusion drawn from the spectrum needs re-deriving.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import pearsonr

from project5_symmetry.analysis.isotypic import (isotypic_power, odd_power,
                                                 ra_from_spectrum)

RNG = np.random.default_rng(0)
ARENA = 18


def _ra_pearson(f):
    a, b = f.ravel(), np.rot90(f).ravel()
    return pearsonr(a, b)[0]


def _c4_folded():
    """f(x) == f(R x): constant on every C4 orbit."""
    base = RNG.normal(size=(ARENA, ARENA))
    return sum(np.rot90(base, j) for j in range(4))


def _c2_folded():
    """f(x) == f(R^2 x) but not C4-symmetric."""
    base = RNG.normal(size=(ARENA, ARENA))
    return base + np.rot90(base, 2)


def test_parseval_power_sums_to_norm():
    f = RNG.normal(size=(ARENA, ARENA))
    fc = f - f.mean()
    assert isotypic_power(f).sum() == pytest.approx((fc ** 2).sum(), rel=1e-10)


def test_conjugate_characters_have_equal_power_for_real_maps():
    for f in (RNG.normal(size=(ARENA, ARENA)), _c2_folded(), _c4_folded()):
        P = isotypic_power(f)
        assert P[1] == pytest.approx(P[3], abs=1e-9)


@pytest.mark.parametrize('make', [
    lambda: RNG.normal(size=(ARENA, ARENA)),
    _c2_folded,
    _c4_folded,
])
def test_ra_equals_p0_minus_p2(make):
    f = make()
    assert _ra_pearson(f) == pytest.approx(ra_from_spectrum(isotypic_power(f)), abs=1e-9)


def test_ra_is_blind_to_c2_structure():
    """A perfectly C2-folded code reads RA ~ 0 -- the same as noise."""
    P = isotypic_power(_c2_folded())
    assert odd_power(P) == pytest.approx(0.0, abs=1e-9)      # all power is even
    assert abs(ra_from_spectrum(P)) < 0.35                   # yet RA is uninformative


def test_ra_is_one_for_c4_folded_code():
    P = isotypic_power(_c4_folded())
    assert ra_from_spectrum(P) == pytest.approx(1.0, abs=1e-9)
    assert P[1] == pytest.approx(0.0, abs=1e-9)
    assert P[2] == pytest.approx(0.0, abs=1e-9)


def _c4_place_code(rng, n_units=120, width=2.5):
    """A C4-invariant place code: each unit is the sum of a Gaussian field and its three
    quarter-turn images, so every rate map is exactly C4-symmetric (known RA = 1)."""
    rows, cols = np.mgrid[1:ARENA + 1, 1:ARENA + 1]
    pos = np.stack([cols.ravel(), rows.ravel()], 1)                     # (col, row), 1-indexed
    centres = rng.uniform(1, ARENA, size=(n_units, 2))
    code = np.zeros((len(pos), n_units))
    c0 = (ARENA + 1) / 2
    for j in range(4):
        th = j * np.pi / 2
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        cj = (centres - c0) @ rot.T + c0
        d2 = ((pos[:, None, :] - cj[None]) ** 2).sum(-1)
        code += np.exp(-d2 / (2 * width ** 2))
    return pos, code


def test_rate_maps_average_repeated_visits():
    """Regression, 2026-11-20: rate_maps must average repeated visits. Raw states with 20 noisy
    visits per cell (SD 0.5) of a C4-invariant code: RA on raw states must equal RA on per-cell
    means and recover the fold. One visit per cell (the old last-visit fill) misses it. Own
    generator, so the result does not depend on test order."""
    rng = np.random.default_rng(1)
    from project5_symmetry.analysis.isotypic import isotypic_spectrum
    pos, code = _c4_place_code(rng)
    visits = 20
    idx = rng.permutation(np.repeat(np.arange(len(pos)), visits))
    hidden = code[idx] + rng.normal(scale=0.5, size=(len(idx), code.shape[1]))
    p = pos[idx]
    means = np.stack([hidden[idx == i].mean(0) for i in range(len(pos))])
    ra_raw = ra_from_spectrum(isotypic_spectrum(hidden, p))
    ra_means = ra_from_spectrum(isotypic_spectrum(means, pos))
    last = np.array([np.flatnonzero(idx == i)[-1] for i in range(len(pos))])
    ra_last = ra_from_spectrum(isotypic_spectrum(hidden[last], pos))
    assert ra_raw == pytest.approx(ra_means, abs=1e-9)
    assert ra_raw > 0.8                      # the fold is recovered
    assert ra_last < ra_raw - 0.2            # one noisy visit per cell (the old behaviour) misses it
