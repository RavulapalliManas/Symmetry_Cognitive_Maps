"""matched-anchor helpers: subset F recovers a planted value, and the curve gate detects a change."""
import numpy as np

from project7_retention.analysis.weights import anchor_subset as an
from project7_retention.analysis.weights import matched_score as ms


def test_subset_curve_recovers_planted_F_on_each_side():
    rng = np.random.default_rng(0)
    n = 4000
    lag = np.ones(n, int)
    dqq = rng.uniform(0.5, 2, n)
    keep = np.arange(n) % 2 == 0
    proj = np.where(keep, 0.8, 0.2) * dqq
    assert np.isclose(an.curve(proj, dqq, lag, keep, [(1, 1)])[0][1], 0.8)
    assert np.isclose(an.curve(proj, dqq, lag, ~keep, [(1, 1)])[0][1], 0.2)
    assert an.curve(proj, dqq, lag, np.zeros(n, bool), [(1, 1)]) == []


def test_gate_detects_a_difference_and_a_missing_bin():
    a = [[1.0, 0.5, 300], [2.0, 0.4, 300]]
    assert ms.curve_gap(a, a) == 0.0
    assert np.isclose(ms.curve_gap(a, [[1.0, 0.5, 300], [2.0, 0.41, 300]]), 0.01)
    assert ms.curve_gap(a, a[:1]) == np.inf and ms.curve_gap([], []) == np.inf
