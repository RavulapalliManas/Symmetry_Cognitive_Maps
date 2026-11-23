"""Ground truth for analysis/diagnostics/real_planted.py, stated before the first run.

1. whitening/direction on Gaussian states with a random covariance of rank 400 in 500 dimensions: the planted
   direction has whitened length 1 (v' S+ v = 1 within 1e-8) and lies in the support.
2. On 100,000 such Gaussian states, planting rho = 0.3 at every step (B = 0.998) gives an oracle rho within 0.02
   of 0.3, and rho = 0 gives an oracle rho within 0.02 of 0.
3. Profiles: l4_profile(4, r) = r; rooms_profile(16, 16) = 0.5; both cap at 0.95 and are 0 at level 0.
4. binned_truth on lags uniform over 0..60 with rooms_profile(h = 16) returns a half-life within 1 step of 16.
"""
import numpy as np

from project7_retention.analysis.diagnostics import real_planted as rp


def gaussian_states(n, rng, dim=500, rank=400):
    A = rng.standard_normal((dim, rank)) * rng.uniform(0.1, 3, rank)
    return (rng.standard_normal((n, rank)) @ A.T).astype(np.float32)


def test_direction_whitened_length():
    rng = np.random.default_rng(0)
    H = gaussian_states(5000, rng)
    mu, sq, Sp, V = rp.whitening(H)
    v = rp.direction(V, sq, rng)
    assert abs(v @ Sp @ v - 1) < 1e-8
    assert np.linalg.norm(v - V @ (V.T @ v)) < 1e-8 * np.linalg.norm(v)


def test_oracle_recovers_planted():
    rng = np.random.default_rng(1)
    n = 100_000
    H = gaussian_states(n, rng)
    mu, sq, Sp, V = rp.whitening(H)
    v = rp.direction(V, sq, rng)
    y = np.where(rng.random(n) < 0.5, 1.0, -1.0)
    lag, B = np.full(n, 4), np.full(n, 0.998)
    for rho in (0.3, 0.0):
        Hp = H + (rp.amplitude(np.full(n, rho), B) * y)[:, None] * v[None, :]
        assert abs(rp.oracle_rho(Hp, mu, Sp, v, y, lag, B, 4, 4) - rho) < 0.02


def test_profiles():
    assert abs(rp.l4_profile([4], 0.3)[0] - 0.3) < 1e-12
    assert abs(rp.rooms_profile([16], 16)[0] - 0.5) < 1e-12
    assert rp.l4_profile([0], 0.8)[0] == rp.CAP and rp.rooms_profile([0], 16)[0] == rp.CAP
    assert (rp.l4_profile([1, 5], 0) == 0).all() and (rp.rooms_profile([1, 5], 0) == 0).all()


def test_binned_truth():
    lag = np.repeat(np.arange(61), 100)
    assert abs(rp.binned_truth(dict(lag=lag), rp.rooms_profile(lag, 16)) - 16) < 1.0


def test_reliability_mode_exact_truth():
    """Amendment 1: with a perfectly decodable y', the share of steps whose y' equals y is 0.5 + p / 2, so the
    best accuracy for y gives back rho; checked on 200,000 steps at rho 0.3 and 0 (tolerance 0.01)."""
    rng = np.random.default_rng(2)
    n = 200_000
    B = np.full(n, 0.998)
    y = np.where(rng.random(n) < 0.5, 1.0, -1.0)
    for rho in (0.3, 0.0):
        p = np.clip(rho * (2 * B - 1), 0, 1)
        coin = np.where(rng.random(n) < 0.5, 1.0, -1.0)
        yp = np.where(rng.random(n) < p, y, coin)
        acc = np.mean(yp == y)
        assert abs((acc - 0.5) / (0.998 - 0.5) - rho) < 0.01
    assert (rp.l4_profile([0, 9], -1) == rp.CAP).all() and (rp.rooms_profile([0, 90], -1) == rp.CAP).all()
