"""Visit counting on hand-made room sequences (0 = room A, 1 = room B, 2 = corridor)."""
from __future__ import annotations

import numpy as np

from project7_retention.analysis.stays import km_quantiles, visits


def test_complete_cut_and_unknown_start():
    paths = [np.array([2, 0, 0, 0, 2, 1, 1]),     # A visit of 3 (complete); B visit of 2 cut by the end
             np.array([0, 0, 2, 2, 1, 2, 0])]     # visit under way at step 0 dropped; B of 1; A of 1 cut
    L, observed = visits(paths)
    assert list(L) == [3, 2, 1, 1]
    assert list(observed) == [True, False, True, False]


def test_room_to_room_without_corridor_counts_two_visits():
    L, observed = visits([np.array([2, 0, 0, 1, 1, 2])])
    assert list(L) == [2, 2] and list(observed) == [True, True]


def test_km_restricted_mean_equals_mean_without_censoring():
    L = np.array([1, 2, 3, 4]); observed = np.ones(4, bool)
    out = km_quantiles(L, observed)
    assert np.isclose(out['km_restricted_mean'], L.mean())
    assert out['km_q50'] == 3.0   # first time with survival strictly below 1 - p (statsmodels, SAS)
