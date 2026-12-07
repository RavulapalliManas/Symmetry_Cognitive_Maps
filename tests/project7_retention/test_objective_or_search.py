"""Planted checks of workstream Q's statistics (EXPERIMENT_LEDGER.md section 42)."""
import numpy as np
import pytest
from scipy import stats as st

from project7_retention.analysis.objective_or_search import stats as q


def sim(d, n, rng):
    k = rng.binomial(n, st.norm.cdf(d / 2)).astype(float)
    return np.full(len(d), float(n)), k


LAG = np.arange(5, 61, dtype=float)


@pytest.mark.parametrize('A,T', [(30, 4.5), (12, 8.0), (22, 5.4)])
def test_probit_exp_recovered(A, T):
    n, k = sim(A * np.exp(-LAG / T), 500, np.random.default_rng(1))
    s = q.curve_summary(LAG, n, k)
    assert s['T'] == pytest.approx(T, rel=0.12) and np.log(s['A']) == pytest.approx(np.log(A), abs=0.3)
    assert s['T_identified'] and s['T_lo'] <= T <= s['T_hi'] * 1.2
    assert s['ho_best'] == 'probit_exp'


def test_power_law_rejected():
    n, k = sim(40 * LAG ** -1.2, 500, np.random.default_rng(2))
    assert q.curve_summary(LAG, n, k, with_profile=False)['ho_best'] == 'probit_pow'


def test_accuracy_exponential_rejected():
    rng = np.random.default_rng(3)
    n = np.full(len(LAG), 500.0); k = rng.binomial(500, 0.5 + 0.5 * np.exp(-LAG / 9)).astype(float)
    assert q.curve_summary(LAG, n, k, with_profile=False)['ho_best'] == 'acc_exp'


def test_hold_is_not_identified():
    n, k = sim(np.full(len(LAG), 7.0), 500, np.random.default_rng(4))
    assert not q.curve_summary(LAG, n, k)['T_identified']
    n, k = sim(np.full(len(LAG), 2.0), 500, np.random.default_rng(5))
    s = q.curve_summary(LAG, n, k)
    assert s['T_lo'] > 100


def test_cells_rule():
    lag = np.repeat([1, 2, 3], [300, 150, 300]); path = np.r_[np.arange(300), np.arange(150), np.zeros(300)]
    L, n, k = q.cells(lag, np.ones(750), path)
    assert L.tolist() == [1.0]                       # 150 states dropped; one path dropped


def test_gauss_check_flags_mixture():
    rng = np.random.default_rng(6)
    lag = np.full(4000, 14)
    x = rng.normal(1.0, 1, 4000)                     # Gaussian, d' 2
    r = q.gauss_check(lag, x, x > 0)[0]
    assert r['d_moment'] / r['d_z'] == pytest.approx(1, abs=0.08)
    m = np.where(rng.random(4000) < 0.6, rng.normal(4, 1, 4000), rng.normal(0, 1, 4000))
    r = q.gauss_check(lag, m, m > 0)[0]
    assert r['exkurt'] < -0.7


STEPS = (1133, 1818, 2918, 4683, 7516, 12061, 19356, 31063, 49850, 80000)


def curves(n, f, rng, sd=0.02):
    base = np.array([[f(s) for s in STEPS]])
    return (base + rng.normal(0, sd, (n, len(STEPS))) * 0.5 + rng.normal(0, sd, (n, 1)))[..., None]


def test_rescale_recovers_and_does_not_reject():
    rng = np.random.default_rng(7)
    f = lambda s: 1 / (1 + (12000 / s) ** 1.2)  # noqa: E731
    X, Y = curves(9, f, rng), curves(9, lambda s: f(1.8 * s), rng)
    r = q.rescale_test(STEPS, X, Y, 100)
    assert r['c'] == pytest.approx(1.8, rel=0.12) and r['p'] > 0.05


def test_rescale_rejects_level():
    rng = np.random.default_rng(8)
    f = lambda s: 1 / (1 + (12000 / s) ** 1.2)  # noqa: E731
    X, Y = curves(9, f, rng), curves(9, lambda s: 1.35 * f(s), rng)
    assert q.rescale_test(STEPS, X, Y, 100)['p'] < 0.05


def test_rescale_rejects_two_factors():
    rng = np.random.default_rng(9)
    f = lambda s: 1 / (1 + (12000 / s) ** 1.2)  # noqa: E731
    X = np.concatenate([curves(9, f, rng), curves(9, f, rng)], 2)
    Y = np.concatenate([curves(9, lambda s: f(2 * s), rng), curves(9, lambda s: f(0.7 * s), rng)], 2)
    assert q.rescale_test(STEPS, X, Y, 100)['p'] < 0.05


def test_room_part():
    rng = np.random.default_rng(10)
    e, f = rng.random((50, 735)), rng.random((50, 735))
    D = e - f
    DD = (D ** 2).sum(1)
    part = lambda p: q.room_part(((p - f) * D).sum(1), DD)  # noqa: E731
    assert part(e)[0] == pytest.approx(1) and part(e)[1] == pytest.approx(1)
    assert part(f) == pytest.approx((0, 0), abs=1e-9)
    assert part(f + 0.5 * D) == pytest.approx((0.5, 0.75))
    orth = rng.normal(size=D.shape); orth -= (orth * D).sum(1, keepdims=True) / DD[:, None] * D
    assert part(f + orth) == pytest.approx((0, 0), abs=1e-9)       # error unrelated to the room does not enter
