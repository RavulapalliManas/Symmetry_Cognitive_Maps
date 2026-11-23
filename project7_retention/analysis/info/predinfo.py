#!/usr/bin/env python3
"""Predictive information of the hidden latent about future observations (parent task, 22 Nov 2026; exploratory).

Quantity, per anchor step t of a held-out path and horizon k (bits):

    I_k(t) = I( L_t ; O_{t+1..t+k} | H_t, X_{t..t+k} )

L_t is the registered latent's value at t (the class of the true state), H_t is every observation up to t (all channels
the oracle filter uses), X is the future input the network receives (the efference-copy bit at t..t+k-1 and the heading
channel at t+1..t+k), and O is the future observation the network is trained to predict (the channels with
`predicted = True`). All Markov-state, noise and policy structure is the oracle's (project7_retention.pomdp.oracle).

Estimator. The pointwise form of the mutual information, evaluated on the actual future of a held-out path:

    i_k(t) = log2 P(L_t = c* | H_t, X, O_{t+1..t+k})  -  log2 P(L_t = c* | H_t, X),        c* = class of the true state.

Its expectation over paths is I_k(t) exactly, when the paths come from the model and the filter is the exact Bayes
filter (E over (c*, O) of the log ratio of the two posteriors is I(L; O | H, X): Bayes' rule gives
p(O | c, H, X) / p(O | H, X) = P(c | H, X, O) / P(c | H, X)). The numerator is the fixed-lag smoothed posterior of L_t
with lag k. Both posteriors are computed by forward passes of the oracle's own filter step (`oracle._predict`,
`oracle._likelihood`) over the augmented state (s_{t+j}, L_t = c*), so a Gaussian channel needs no approximation: its
density is evaluated at the observed value. Two vectors per anchor and pass, the class-c* part and the total, are carried
unnormalised relative to each other and rescaled together by the total.
Assumptions: (1) the held-out paths are draws of the model the oracle filters (true by construction of worlds.sample_paths
and world.observe); (2) the policy is state-independent, so conditioning on the realised actions does not tell the observer
about L_t (the actions are observed only through the efference bit, as in the oracle); (3) the estimate is unbiased, not
exact per anchor: one path gives one draw of the observation. A world mean over many anchors has a standard error that
`bootstrap` gives by resampling paths. Per-anchor values can be negative. The mean cannot be below 0 in expectation.

Peak memory (stated before launch). W holds (k_max + 1) x passes x 2 x m x N x 8 bytes: 21 x 2 x 2 x 20 x 2,392 x 8 =
32 MB for the largest world (m = 20 paths, N = 2,392); the propagate step makes about 6 copies of the age slice
(20 x 2 x 2 x 20 x 2,392 x 8 = 31 MB each): about 250 MB. The caller holds one chunk of observations.
"""
from __future__ import annotations

import numpy as np

from project7_retention.pomdp import oracle

KS = (1, 5, 20)


def _unnormalised_predict(TT, PT, probs, X, la):
    """oracle._predict without its row normalisation: the mass is restored with f = sum_s X(s) sum_a pi(a|s) la(a)."""
    out = oracle._predict(TT, PT, probs, X, la)
    if la is None:
        return out
    return out * (((X @ probs) * la).sum(1))[:, None]


def pmi(world, probs, states, obs, latent, targets, conditions=(), ks=KS, chunk=20):
    """Pointwise mutual information in bits per anchor.

    states (n, T) true states; obs: channel name -> (n, T, ...) for state channels and (n, T - 1) for action channels, as
    `World.observe` returns them. targets: names of the state channels in O. conditions: names of the state channels in X
    (they enter both posteriors). The denominator pass always runs: with a state-dependent policy the future efference bits
    alone shift P(L_t | H_t); with a state-independent policy (RandomWalk) that shift is exactly 0. Returns dict(pmi={k: (n, T) array, nan where t + k > T - 1}, true=(n, T) class of the
    true state, post_true=(n, T) the filter posterior P(L_t = c* | H_t)).
    """
    ks = tuple(int(k) for k in ks)
    states = np.asarray(states)
    n, T = states.shape
    N, A = world.N, world.A
    probs = np.ascontiguousarray(np.broadcast_to(np.asarray(probs, float), (N, A)))
    if probs.min() < 0 or np.abs(probs.sum(1) - 1).max() > 1e-9:
        raise ValueError('probs must be action probabilities')
    targets, conditions = tuple(sorted(targets)), tuple(sorted(conditions))
    if not targets or set(targets) & set(conditions):
        raise ValueError('targets must be non-empty and disjoint from conditions')
    for c in targets + conditions:
        if c not in world.channels or c not in obs:
            raise ValueError(f'{c!r} is not a state channel of the world present in obs')
    hist = [world.channels[c] for c in sorted(world.channels) if c in obs]
    tg = [world.channels[c] for c in targets]
    cd = [world.channels[c] for c in conditions]
    achans = [world.action_channels[c] for c in sorted(world.action_channels) if c in obs]
    for c, steps in [(c, T) for c in hist] + [(c, T - 1) for c in achans]:
        if obs[c.name].shape[:2] != (n, steps):
            raise ValueError(f'obs[{c.name!r}] must be (n, {steps}, ...), got {obs[c.name].shape}')
    tab = oracle._tables(world.latents[latent])
    label = tab['label']
    P = world.policy_matrix(probs)
    PT, TT = P.T.tocsr(), [Ta.T.tocsr() for Ta in world.transition]
    kmax, npass = max(ks), 2                  # pass 0: with the target channels; pass 1: the future input X only
    out = {k: np.full((n, T), np.nan) for k in ks}
    true = label[states]
    post_true = np.empty((n, T))
    for lo in range(0, n, chunk):
        sl = slice(lo, min(lo + chunk, n))
        m = sl.stop - sl.start
        c_true = true[sl]
        pred = np.broadcast_to(world.start, (m, N))
        W = np.zeros((kmax + 1, npass, 2, m, N))            # slot j: the anchor t - j after the observation at t
        la_prev = None
        for t in range(T):
            Lh = oracle._likelihood(hist, obs, sl, t, (m, N))
            b = pred * Lh
            b /= b.sum(1, keepdims=True)
            la = oracle._likelihood(achans, obs, sl, t, (m, A)) if t < T - 1 and achans else None
            if t > 0:
                s = min(t, kmax)                             # anchors of age 0..s-1 advance to age 1..s
                Lo = oracle._likelihood(tg, obs, sl, t, (m, N))
                Lx = oracle._likelihood(cd, obs, sl, t, (m, N)) if cd else None
                X = W[:s].reshape(-1, N)
                la_rows = None if la_prev is None else np.broadcast_to(
                    la_prev, (s, npass, 2, m, A)).reshape(-1, A)
                Y = _unnormalised_predict(TT, PT, probs, X, la_rows).reshape(s, npass, 2, m, N)
                Y[:, 0] *= (Lo * Lx if cd else Lo)[None, None]
                if cd:
                    Y[:, 1] *= Lx[None, None]
                z = Y[:, :, 1].sum(-1, keepdims=True)         # total mass of each (anchor, pass)
                Y /= z[:, :, None]
                W[1:s + 1] = Y
            mask = label[None, :] == c_true[:, t][:, None]
            W[0, :, 0] = (b * mask)[None]
            W[0, :, 1] = b[None]
            post_true[sl, t] = (b * mask).sum(1)
            for k in ks:
                if t >= k:
                    num = W[k, 0, 0].sum(1) / W[k, 0, 1].sum(1)
                    den = W[k, 1, 0].sum(1) / W[k, 1, 1].sum(1)
                    out[k][sl, t - k] = np.log2(num) - np.log2(den)
            pred = oracle._predict(TT, PT, probs, b, la)
            la_prev = la
    return dict(pmi=out, true=true, post_true=post_true)


def bootstrap(per_path_sum, per_path_count, n_boot=2000, seed=0):
    """Mean of sum / count over paths with a percentile bootstrap over paths: (mean, lo95, hi95)."""
    s, c = np.asarray(per_path_sum, float), np.asarray(per_path_count, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    boot = s[idx].sum(1) / c[idx].sum(1)
    return float(s.sum() / c.sum()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def per_path_totals(pm, true, ks):
    """Per path and k: sum and count of the valid values (all steps), the number of latent runs (maximal stretches of one
    true label) that touch a valid anchor, and the number and total of complete runs (every step valid, followed by a
    label change). A run cut by the end of the path or of the valid window is not complete."""
    n, T = true.shape
    change = np.zeros((n, T), bool)
    change[:, 1:] = true[:, 1:] != true[:, :-1]
    rid = np.cumsum(change, axis=1)
    out = {}
    for k in ks:
        v = pm[k]
        ok = ~np.isnan(v)
        d = dict(sum=np.where(ok, v, 0).sum(1), count=ok.sum(1), runs=np.zeros(n), complete=np.zeros(n),
                 complete_sum=np.zeros(n))
        last_valid = T - 1 - k
        for i in range(n):
            r = rid[i]
            nr = r[-1] + 1
            tot = np.bincount(r[ok[i]], weights=v[i][ok[i]], minlength=nr)
            has = np.bincount(r[ok[i]], minlength=nr) > 0
            end = np.bincount(r, minlength=nr).cumsum() - 1
            comp = (end <= last_valid) & (np.arange(nr) < nr - 1)
            d['runs'][i] = has.sum()
            d['complete'][i] = comp.sum()
            d['complete_sum'][i] = tot[comp].sum()
        out[k] = d
    return out
