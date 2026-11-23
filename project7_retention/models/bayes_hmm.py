"""Rival model 2: the Bayesian hidden-state model, an exact HMM forward filter.

    forward(P, start, lik)            posteriors b_t over the hidden states of a Markov chain
    gaussian_grid_posterior(...)      closed form for a fixed hidden value seen through Gaussian noise
    morph_trial_posterior(world, ...) the A1 posterior over the morph from the summed wall evidence

The model's population code is the posterior itself: unit j's activity at step t is b_t(j) (the
belief that the hidden state is j, or its marginal on a declared latent). On the twin worlds the
model's posterior is the oracle's (`project7_retention.pomdp.oracle.run`, which filters the full
POMDP with actions); this module is the independent filter the tests compare it with, and the
closed forms the oracle must reproduce. Known-answer tests: tests/project7_retention/test_twins.py.

Memory: forward holds (T + 1) x N x 8 bytes per path.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def forward(P, start: np.ndarray, lik: np.ndarray) -> np.ndarray:
    """(T + 1, N) posteriors: b_0 ∝ start lik_0, b_{t+1} ∝ lik_{t+1} (P' b_t). lik: (T + 1, N)."""
    P = sp.csr_matrix(P)
    PT = P.T.tocsr()
    out = np.empty(lik.shape)
    b = np.asarray(start, float) * lik[0]
    out[0] = b / b.sum()
    for t in range(1, len(lik)):
        b = (PT @ out[t - 1]) * lik[t]
        out[t] = b / b.sum()
    return out


def gaussian_grid_posterior(values: np.ndarray, prior: np.ndarray, total: float, n_obs: float,
                            gain: float, sigma: float) -> np.ndarray:
    """Posterior over a grid of `values` of a hidden x, after n_obs observations y_i = gain_i x + noise
    with sum of gain_i^2 = n_obs gain^2 and sufficient statistic total = sum gain_i y_i (noise SD
    sigma per observation): log p ∝ log prior + (x total - x^2 n_obs gain^2 / 2) / sigma^2."""
    v = np.asarray(values, float)
    lp = np.log(np.asarray(prior, float)) + (v * total - 0.5 * v ** 2 * n_obs * gain ** 2) / sigma ** 2
    lp -= lp.max()
    p = np.exp(lp)
    return p / p.sum()


def morph_trial_posterior(world, wall_obs: np.ndarray, bins: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """A1 closed form: the posterior over the 25 morph values from wall observations `wall_obs`
    (n, 8) taken at track bins `bins` (n,) of one trial, with the trial's morph prior `prior` (25,).
    The wall mean is 0.5 + g (S - 0.5) u(bin), linear in S, so the evidence is Gaussian in S."""
    from project7_retention.pomdp.layouts import WALL_GAIN
    S = np.array(world.latents['morph'].values)
    wall = world.channels['wall']
    M = len(S)
    u = (wall.mean()[np.asarray(bins) * M] - 0.5) / (WALL_GAIN * (S[0] - 0.5))   # u(bin) from the S[0] row
    y = (np.asarray(wall_obs) - 0.5 + 0.5 * WALL_GAIN * u) / WALL_GAIN            # = S u + noise / g
    total = float((u * y).sum())
    n = float((u ** 2).sum())
    return gaussian_grid_posterior(S, prior, total * WALL_GAIN ** 2, n, WALL_GAIN, wall.sigma)
