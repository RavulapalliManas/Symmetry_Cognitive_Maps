"""Planted checks of analysis/manifold/belief_modes_followup.py (F1 statistics)."""
import numpy as np
import pytest

from project7_retention.analysis.manifold import belief_modes_followup as bf


def test_first_crossing_interpolates_and_censors():
    steps = [100, 200, 400]
    g = np.array([[0.2, 0.2, 0.6], [0.4, 0.45, 0.7], [0.6, 0.49, 0.8]]).astype(float)
    T, st = bf.first_crossing(steps, g, 0.5)
    assert st.tolist() == [0, 1, -1] or st[2] == -1
    assert st[0] == 0 and st[1] == 1
    g2 = np.array([[0.2], [0.8]])
    T, st = bf.first_crossing([100, 400], g2, 0.5)
    assert st[0] == 0 and np.exp(T[0]) == pytest.approx(200, rel=1e-6)


def test_aft_recovers_planted_coefficients_with_censoring():
    rng = np.random.default_rng(0)
    b_hat, c_hat = [], []
    for k in range(30):
        n = 60
        loglam, age = rng.normal(-8, 1.2, n), rng.choice([5.0, 6.0, 8.0, 12.0], n)
        logT = 12 - 0.4 * loglam + 0.06 * age - 3.2 - 0 + rng.normal(0, 0.15, n)
        c1, c0 = np.quantile(logT, 0.8), np.quantile(logT, 0.03)
        st = np.where(logT > c1, 1, np.where(logT < c0, -1, 0))
        y = np.clip(logT, c0, c1)
        f = bf.aft(y, st, np.column_stack([loglam, age]))
        b_hat.append(f[1]); c_hat.append(f[2])
    assert np.mean(b_hat) == pytest.approx(-0.4, abs=0.03) and np.mean(c_hat) == pytest.approx(0.06, abs=0.01)


def test_aft_age_coefficient_zero_when_no_effect():
    rng = np.random.default_rng(1)
    c = []
    for k in range(60):
        n = 60
        loglam, age = rng.normal(-8, 1, n), rng.uniform(2, 12, n)
        logT = 9 - 0.4 * loglam + rng.normal(0, 0.3, n)
        st = (logT > np.quantile(logT, 0.8)).astype(int)
        c.append(bf.aft(np.minimum(logT, np.quantile(logT, 0.8)), st, np.column_stack([loglam, age]))[2])
    assert abs(np.mean(c)) < 0.02 and abs(np.median(c)) < 0.02
