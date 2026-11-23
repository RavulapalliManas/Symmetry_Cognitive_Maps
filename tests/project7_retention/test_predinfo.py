"""Predictive information of the latent about future observations (project7_retention/analysis/info/predinfo.py).

1. Toy world with a binary latent revealed with known probability per step: the mean pointwise value at every anchor
   equals (1 - q)^(t + 1) (1 - (1 - q)^k) bits, and each value is exactly 0 or 1 bit.
2. A stochastic hidden Markov world (noisy efference copy, noisy symbols, a conditioning channel): the exact expectation of
   the estimator over every (class, future observation) equals the mutual information by explicit enumeration of every
   state path, to 1e-9.
3. A latent whose twin states are identical in dynamics and emission: the value is 0 to 1e-12 (the negative answer).
4. A Gaussian target channel: the mean value matches binary-input Gaussian mutual information by quadrature.
5. An uninformative conditioning channel changes nothing (the two-pass branch equals the one-pass branch), and the
   forward filter's posterior of the true class equals oracle.run.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.integrate import quad

from project7_retention.analysis.info import predinfo as pi
from project7_retention.pomdp import oracle
from project7_retention.pomdp.channels import ActionCategorical, CategoricalChannel, TableChannel
from project7_retention.pomdp.model import Latent, World


# ---------------------------------------------------------------- 1. the reveal world
def reveal_world(q, latent_changes=False):
    """Two states that never change (the latent), one action, symbols {blank, 'it is state 0', 'it is state 1'}."""
    P = np.array([[1 - q, q, 0.0], [1 - q, 0.0, q]])
    return World(name='reveal', params=dict(family='reveal', q=q), actions=('stay',),
                 transition=[sp.identity(2, format='csr')], start=np.array([0.5, 0.5]),
                 pose=np.array([[0, 0, 0], [0, 0, 0]]),
                 latents={'which': Latent('which', ('A', 'B'), np.array([0, 1]), np.array([0, 0]), 'fixed_per_episode')},
                 channels={'c': CategoricalChannel('c', P, depends_on=('which',), predicted=True)})


def test_reveal_world_matches_the_closed_form():
    q, n, T = 0.2, 40000, 12
    w = reveal_world(q)
    rng = np.random.default_rng(1)
    st = np.repeat(rng.integers(0, 2, size=(n, 1)), T, axis=1)
    obs = {'c': w.channels['c'].sample(st, rng)}
    r = pi.pmi(w, (1.0,), st, obs, 'which', targets=['c'], ks=(1, 5))
    for k in (1, 5):
        for t in (0, 2, 6):
            v = r['pmi'][k][:, t]
            expect = (1 - q) ** (t + 1) * (1 - (1 - q) ** k)
            se = v.std() / math.sqrt(n)
            print(f'k={k} t={t} mean {v.mean():.5f} closed form {expect:.5f} se {se:.5f}')
            assert abs(v.mean() - expect) < 4 * se
        assert np.isnan(r['pmi'][k][:, -k:][:, 1:]).all() or k == 1     # the last k anchors have no window
        assert np.isnan(r['pmi'][k][:, T - k:]).all()
    v = r['pmi'][5][:, :7]
    assert np.all(np.isclose(v, 0, atol=1e-12) | np.isclose(v, 1, atol=1e-12))      # 0 if known or unrevealed, 1 bit if revealed


# ---------------------------------------------------------------- 2. exact enumeration on a stochastic HMM
N, A, M = 4, 2, 3


def hmm_world(with_condition=True):
    rng = np.random.default_rng(5)
    trans = []
    for _ in range(A):
        Tm = np.zeros((N, N))
        for s in range(N):
            Tm[s, rng.choice(N, 2, replace=False)] = rng.dirichlet(np.ones(2))
        trans.append(Tm)
    o = rng.dirichlet(np.ones(M), size=N)
    h = rng.dirichlet(np.ones(2), size=N)
    pol = rng.dirichlet(np.ones(A), size=N)
    eff = np.array([[0.8, 0.2], [0.3, 0.7]])
    ch = {'o': CategoricalChannel('o', o, depends_on=('pose',), predicted=True)}
    if with_condition:
        ch['h'] = CategoricalChannel('h', h, depends_on=('pose',))
    w = World(name='hmm', params=dict(family='hmm'), actions=('a0', 'a1'), transition=trans,
              start=rng.dirichlet(np.ones(N)), pose=np.stack([np.arange(N), np.zeros(N, int), np.zeros(N, int)], 1),
              latents={'L': Latent('L', ('x', 'y'), np.array([0, 1, 0, 1]), np.array([0, 0, 1, 1]), 'drifts')},
              channels=ch, action_channels={'eff': ActionCategorical('eff', eff)})
    return w, pol, o, h, trans, eff


def brute_force(w, pol, o, h, trans, eff, hist_o, hist_h, fut_h, effs, t, k, with_condition=True):
    """Exact joint p(class at t, future target symbols y | history, future conditioning) by summing every state path and every
    action path. Returns I in bits and the joint J[c, y-tuple] normalised."""
    T = t + 1 + k
    label = w.latents['L'].label
    J = np.zeros((2,) + (M,) * k)
    for ys in itertools.product(range(M), repeat=k):
        for path in itertools.product(range(N), repeat=T):
            p = w.start[path[0]]
            for u in range(T):
                s = path[u]
                ou = hist_o[u] if u <= t else ys[u - t - 1]
                p *= o[s, ou]
                if with_condition:
                    p *= h[s, hist_h[u] if u <= t else fut_h[u - t - 1]]
                if u < T - 1:
                    p *= sum(pol[s, a] * eff[a, effs[u]] * trans[a][s, path[u + 1]] for a in range(A))
            J[(label[path[t]],) + ys] += p
    J /= J.sum()
    pc, py = J.sum(tuple(range(1, k + 1))), J.sum(0)
    I = sum(J[(c,) + ys] * math.log2(J[(c,) + ys] / (pc[c] * py[ys]))
            for c in range(2) for ys in itertools.product(range(M), repeat=k) if J[(c,) + ys] > 0)
    return I, J


@pytest.mark.parametrize('with_condition', [True, False])
@pytest.mark.parametrize('k', [1, 2])
def test_estimator_expectation_equals_enumerated_mutual_information(k, with_condition):
    w, pol, o, h, trans, eff = hmm_world(with_condition)
    t = 1
    T = t + 1 + k
    hist_o, hist_h, fut_h = [2, 0], [1, 0], [1, 1][:k]
    effs = [0, 1, 1][:T - 1]
    I, J = brute_force(w, pol, o, h, trans, eff, hist_o, hist_h, fut_h, effs, t, k, with_condition)
    ys_all = list(itertools.product(range(M), repeat=k))
    rows = [(c, ys) for c in range(2) for ys in ys_all]
    st = np.array([[c] * T for c, _ in rows])                              # state c carries class c (label = [0, 1, 0, 1])
    obs_o = np.array([hist_o + list(ys) for _, ys in rows])
    obs = {'o': obs_o, 'eff': np.tile(effs, (len(rows), 1))}
    if with_condition:
        obs['h'] = np.tile(hist_h + fut_h, (len(rows), 1))
    r = pi.pmi(w, pol, st, obs, 'L', targets=['o'], conditions=['h'] if with_condition else (), ks=(k,))
    f = r['pmi'][k][:, t]
    mean = sum(J[(c,) + ys] * f[i] for i, (c, ys) in enumerate(rows))
    print(f'k={k} conditioned={with_condition}: enumerated I = {I:.9f} bits, estimator expectation = {mean:.9f}')
    assert I > 1e-3
    assert abs(mean - I) < 1e-9


# ---------------------------------------------------------------- 3. the negative control
def test_identical_twins_carry_no_information():
    P = np.array([[0.5, 0.3, 0.2], [0.5, 0.3, 0.2]])
    w = World(name='twins', params=dict(family='twins'), actions=('stay',), transition=[sp.identity(2, format='csr')],
              start=np.array([0.5, 0.5]), pose=np.array([[0, 0, 0], [0, 0, 0]]),
              latents={'which': Latent('which', ('A', 'B'), np.array([0, 1]), np.array([0, 0]), 'fixed_per_episode')},
              channels={'c': CategoricalChannel('c', P, predicted=True)})
    rng = np.random.default_rng(2)
    st = np.repeat(rng.integers(0, 2, size=(300, 1)), 10, axis=1)
    r = pi.pmi(w, (1.0,), st, {'c': w.channels['c'].sample(st, rng)}, 'which', targets=['c'], ks=(1, 5))
    for k in (1, 5):
        v = r['pmi'][k][~np.isnan(r['pmi'][k])]
        assert v.size > 0 and np.abs(v).max() < 1e-12


# ---------------------------------------------------------------- 4. Gaussian channel
def gaussian_mi(snr_mu2_over_sigma2):
    """Binary input +-mu, equal prior, N(0, sigma^2) noise: I in bits, for d = mu^2 / sigma^2 (unit sigma, mean sqrt(d))."""
    mu = math.sqrt(snr_mu2_over_sigma2)

    def pdf(y, m):
        return math.exp(-0.5 * (y - m) ** 2) / math.sqrt(2 * math.pi)

    def f(y):
        p, q = pdf(y, mu), pdf(y, -mu)
        mix = 0.5 * (p + q)
        return 0.5 * p * math.log2(p / mix) + 0.5 * q * math.log2(q / mix) if mix > 0 else 0.0
    return quad(f, -mu - 12, mu + 12, limit=200)[0]


def test_gaussian_target_channel_matches_quadrature():
    mu, sigma, n = 0.8, 1.0, 60000
    mean = np.array([[-mu], [mu]])
    w = World(name='gauss', params=dict(family='gauss'), actions=('stay',), transition=[sp.identity(2, format='csr')],
              start=np.array([0.5, 0.5]), pose=np.array([[0, 0, 0], [0, 0, 0]]),
              latents={'which': Latent('which', ('A', 'B'), np.array([0, 1]), np.array([0, 0]), 'fixed_per_episode')},
              channels={'g': TableChannel('g', mean, sigma=sigma, depends_on=('which',), predicted=True)})
    rng = np.random.default_rng(3)
    st = np.repeat(rng.integers(0, 2, size=(n, 1)), 3, axis=1)
    r = pi.pmi(w, (1.0,), st, {'g': w.channels['g'].sample(st, rng)}, 'which', targets=['g'], ks=(1,))
    v = r['pmi'][1][:, 0]
    # the observation at t = 0 is already in the history: I(L; Y_1 | Y_0) = I(L; Y_0, Y_1) - I(L; Y_0)
    expect = gaussian_mi(2 * mu ** 2 / sigma ** 2) - gaussian_mi(mu ** 2 / sigma ** 2)
    se = v.std() / math.sqrt(n)
    print(f'gaussian: mean {v.mean():.5f} quadrature {expect:.5f} se {se:.5f}')
    assert abs(v.mean() - expect) < 4 * se


# ---------------------------------------------------------------- 5. consistency
def test_uninformative_condition_changes_nothing_and_filter_matches_oracle():
    w, pol, o, h, trans, eff = hmm_world(True)
    w_flat = hmm_world(True)[0]
    w_flat.channels['h'] = CategoricalChannel('h', np.tile([0.3, 0.7], (N, 1)))    # the same symbols in every state
    rng = np.random.default_rng(9)
    n, T = 30, 8
    st = np.zeros((n, T), np.int64)
    acts = np.zeros((n, T - 1), np.int64)
    for i in range(n):
        s = rng.choice(N, p=w_flat.start)
        for u in range(T):
            st[i, u] = s
            if u < T - 1:
                a = rng.choice(A, p=pol[s])
                acts[i, u] = a
                s = w_flat.step(s, a, rng)
    ob = w_flat.observe(st, acts, 4)
    one = pi.pmi(w_flat, pol, st, ob, 'L', targets=['o'], conditions=(), ks=(1, 3))
    two = pi.pmi(w_flat, pol, st, ob, 'L', targets=['o'], conditions=['h'], ks=(1, 3))
    for k in (1, 3):
        a, b = one['pmi'][k], two['pmi'][k]
        assert np.array_equal(np.isnan(a), np.isnan(b))
        assert np.nanmax(np.abs(a - b)) < 1e-9
        assert np.nanmax(np.abs(a)) > 0.01                                          # not a vacuous equality
    ref = oracle.run(w_flat, pol, st, ob, latents=['L'], ks=(1,))['L']['post']
    want = np.take_along_axis(ref, one['true'][:, :, None], axis=2)[:, :, 0]
    assert np.abs(one['post_true'] - want).max() < 1e-9
