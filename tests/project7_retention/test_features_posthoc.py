"""Known answers for analysis/features/posthoc_reading.py: 4-fold aliased position, reading = quadrant symbol with error."""
import numpy as np

from project7_retention.analysis.features import posthoc_reading as R


def test_copy_of_reading_gains_nothing():
    rng = np.random.default_rng(0)
    n, K = 40_000, 40
    cell = rng.integers(0, K, n)
    base, quad = cell % 10, cell // 10
    sym = np.where(rng.random(n) < 0.8, quad, rng.integers(0, 4, n))
    half = np.arange(n) < n // 2
    e = lambda i, k: np.eye(k)[i]  # noqa: E731
    noise = lambda d: 0.2 * rng.standard_normal((n, d))  # noqa: E731
    alias = np.concatenate([e(base, 10), np.zeros((n, 4))], 1) + noise(14)
    copy = np.concatenate([e(base, 10), e(sym, 4)], 1) + noise(14)
    true = np.concatenate([e(base, 10), e(quad, 4)], 1) + noise(14)
    a, c, t = (R.conditional_accuracy(X, cell, sym, half, K) for X in (alias, copy, true))
    assert c['acc'] > a['acc'] + 0.3                       # without conditioning the copy looks like a better map
    assert abs(c['acc_cond'] - a['acc_cond']) < 0.06       # with the reading given it does not
    assert t['acc_cond'] > a['acc_cond'] + 0.1             # a code of the true position does
