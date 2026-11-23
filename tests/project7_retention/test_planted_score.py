"""planted_score: monotone, spread and class-bar rules on curves with a known answer."""
import numpy as np

from project7_retention.analysis.weights import planted_score as ps


def test_monotone_true_false_and_missing():
    good = {0.0: 0.0, 3.0: 0.05, 10.0: 0.3, 30.0: 0.6, 100.0: 0.9}
    assert ps.monotone(good) is True
    assert ps.monotone(good | {30.0: 0.2}) is False
    assert ps.monotone({t: 0.5 for t in ps.TS}) is False
    assert ps.monotone({3.0: 0.1}) is None


def test_T_at_recovers_an_exponential():
    lag, r = 14.0, {t: 2 ** (-14.0 / t) for t in ps.TS[1:]}
    assert abs(np.log(ps.T_at(r, 0.3)) - np.log(lag / np.log2(1 / 0.3))) < 0.25
    assert ps.T_at({3.0: 0.9, 10.0: 0.95, 30.0: 0.97, 100.0: 0.99}, 0.3) == '<= 3'
    assert ps.T_at({3.0: 0.0, 10.0: 0.1, 30.0: 0.2, 100.0: 0.25}, 0.8) == '> 100'


def test_spread():
    assert np.isclose(ps.spread([0.1, 0.25, 0.2]), 0.15) and np.isnan(ps.spread([0.1, np.nan]))
