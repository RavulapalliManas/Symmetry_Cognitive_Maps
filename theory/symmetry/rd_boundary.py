"""Approximate symmetry as a soft quotient: the rate-distortion boundary (NOTES.md, section 2).

A predictive map trained on squared error pays the oracle's predictive value V for a distinction it
merges. Rate-distortion with squared-error distortion (deterministic annealing, Rose 1998) at
temperature tau (the price of one nat of code, per predicted dimension and step) keeps two codewords
apart only when the spread of the points it codes exceeds tau / 2 along one direction. For the twin
pair of an approximate symmetry the points are the ideal observer's predictive means. Their spread
along the twin direction equals the oracle's V_k (derivation in NOTES.md), so the merged code is
stable exactly when V_k <= tau / 2 =: V*. The split amplitude solves the self-consistency equation

    y = E[ x tanh(2 x y / tau) ],

with x the projection of a predictive mean on the twin direction. Delay enters through the learning
layer (L5): the effective value is V / 10^h(D), so V*(D) = V*_0 10^h(D).

    split_amplitude(x, w, tau)         y >= 0 solving y = sum_i w_i x_i tanh(2 x_i y / tau) (fixed point)
    critical_tau(x, w)                 2 sum_i w_i x_i^2: the largest tau with y > 0
    anneal_critical(points, w, ...)    deterministic annealing with 2 codewords on points in R^D, bisection
                                       on tau for the split: the numerical check of critical_tau
    twin_points(world, latent, ...)    x from the oracle: (b_A - 1/2) |f_A - f_B| at the prediction steps of
                                       a graded_lag world, with V_k from the same oracle run

Memory: the points are n x D (n paths' prediction steps, D <= 148): under 5 MB; oracle as harmonic.py.
"""
from __future__ import annotations

import numpy as np


def split_amplitude(x, w, tau, tol=1e-13, max_iter=200_000) -> float:
    x, w = np.asarray(x, float), np.asarray(w, float) / np.sum(w)
    y = np.sqrt(np.sum(w * x * x)) + 1e-3          # start split; the iteration is monotone to the fixed point
    for _ in range(max_iter):
        y2 = np.sum(w * x * np.tanh(2.0 * x * y / tau))
        if abs(y2 - y) < tol:
            break
        y = y2
    return float(max(y2, 0.0)) if y2 > 1e-9 * np.sqrt(np.sum(w * x * x)) else 0.0


def critical_tau(x, w, centred: bool = False) -> float:
    """Linearising y = E[x tanh(2 x y / tau)] at y = 0 gives y = (2 E[x^2] / tau) y: the merged code is
    unstable exactly when tau < 2 E[x^2]. The merged codeword of the theory is the reset prediction, x = 0;
    annealing on a sample merges at the sample centroid instead, whose threshold is 2 Var(x)
    (centred=True). The two agree when E[x] = 0, which the twin symmetry gives in the population."""
    x, w = np.asarray(x, float), np.asarray(w, float) / np.sum(w)
    m = np.sum(w * x) if centred else 0.0
    return float(2.0 * np.sum(w * (x - m) ** 2))


def _da_split(P, w, tau, iters=3000, eps=1e-7, seed=0) -> float:
    """Two-codeword deterministic annealing at temperature tau on points P (n, D), weights w, started from
    the centroid split by +-eps u: the ratio of the final to the initial codeword distance. Above 1 the merged
    code is unstable at tau (the split grows), below 1 it is stable (linear stability of the merged code)."""
    rng = np.random.default_rng(seed)
    mean = w @ P
    u = rng.standard_normal(P.shape[1])
    u /= np.linalg.norm(u)
    Y = np.stack([mean + eps * u, mean - eps * u])
    d0 = 2 * eps
    for _ in range(iters):
        d = ((P[:, None, :] - Y[None]) ** 2).sum(-1)
        d -= d.min(1, keepdims=True)
        q = np.exp(-d / tau)
        q /= q.sum(1, keepdims=True)
        wq = w[:, None] * q
        Y = (wq.T @ P) / wq.sum(0)[:, None]
    return float(np.linalg.norm(Y[0] - Y[1]) / d0)


def anneal_critical(P, w, lo=None, hi=None, n_bisect=40) -> float:
    """The largest tau at which a near-merged start splits under annealing (bisection on tau)."""
    P, w = np.asarray(P, float), np.asarray(w, float) / np.sum(w)
    c = P - w @ P
    lam = np.linalg.eigvalsh((c * w[:, None]).T @ c).max()
    lo, hi = (0.5 * 2 * lam if lo is None else lo), (2.0 * 2 * lam if hi is None else hi)
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        if _da_split(P, w, mid) > 1.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def twin_points(world, latent='last_room', n=2000, T=200, seed=0, k=5):
    """At every prediction step of `latent` (the steps where value[1] > 0, the step before a payoff), the
    ideal observer's beliefs b_A, b_B and V_1, V_k from oracle.run on n random-walk paths. The twin
    direction is f_A - f_B, the difference of the predicted next observation (the payoff) between the two
    values; x = (b_A - b_B) / 2 x |f_A - f_B|_D (norm per predicted dimension). The reset belief splits each
    twin class in half at these steps (twins have equal priors and likelihoods), so x^2 is the oracle's V_1
    there; the check compares the two. Returns x, V_1 and V_k at those steps, the oracle's mean V_k over all
    steps, and n_events."""
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import oracle
    from project7_retention.pomdp.symmetry_worlds import WALK
    states, actions = world.sample_paths(RandomWalk(), n, T, seed)
    obs = world.observe(states, actions, seed)
    r = oracle.run(world, WALK, states, obs, latents=[latent], ks=(1, k))[latent]
    pred = r['value'][1] > 1e-12
    post = r['post'][..., 0][pred] - r['post'][..., 1][pred]
    pay = world.channels['payoff'].mean()
    D = sum(c.mean().shape[1] for c in world.channels.values() if c.predicted)
    lab = world.latents[latent].label
    amp = np.abs(pay[lab == 0]).max() if (lab == 0).any() else 0.0
    delta = 2.0 * amp * np.sqrt(pay.shape[1] / D)          # |f_A - f_B| per predicted dimension
    x = 0.5 * post * delta
    return dict(x=x, v1=r['value'][1][pred], vk=r['value'][k][pred], v1_mean=float(r['value'][1].mean()),
                vk_mean=float(r['value'][k].mean()), n_events=int(pred.sum()), delta=float(delta), D=int(D))
