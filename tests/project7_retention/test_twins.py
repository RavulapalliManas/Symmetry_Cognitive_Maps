"""Known-answer tests for the comparison link: the twin worlds A1 and A2, the two rival models
(successor representation, Bayesian hidden-state filter) and the two published statistics
(repetition index, similarity fraction). Each statistic is checked on a known positive and a known
negative case."""
from __future__ import annotations

import itertools

import numpy as np
import pytest
import scipy.sparse as sp

from project7_retention.analysis import twins
from project7_retention.models import bayes_hmm, successor
from project7_retention.policies import RandomWalk
from project7_retention.pomdp import layouts, oracle
from project7_retention.pomdp.calibrate import WALK


# ---------------------------------------------------------------- successor representation
def _random_chain(N, seed):
    rng = np.random.default_rng(seed)
    P = rng.random((N, N)) * (rng.random((N, N)) < 0.4) + np.eye(N) * 0.1
    return P / P.sum(1, keepdims=True)


def test_sr_equals_geometric_series():
    P = _random_chain(12, 0)
    M = successor.sr_matrix(P, 0.8)
    S, Pt = np.zeros_like(P), np.eye(12)
    for t in range(400):
        S += 0.8 ** t * Pt
        Pt = Pt @ P
    assert np.abs(M - S).max() < 1e-10
    assert np.allclose(M.sum(1), 1 / (1 - 0.8))          # each row sums to the horizon


def test_sr_ring_is_circulant_with_fourier_eigenvectors():
    N = 16
    P = np.zeros((N, N))
    for i in range(N):
        P[i, (i + 1) % N] = P[i, (i - 1) % N] = 0.5
    M = successor.sr_matrix(P, 0.9)
    for k in range(N):
        assert np.allclose(np.roll(np.roll(M, k, 0), k, 1), M)
    U, w = successor.eigen_code(M, 2)                    # the slowest Fourier pair after the constant mode
    x = np.arange(N)
    basis = np.stack([np.cos(2 * np.pi * x / N), np.sin(2 * np.pi * x / N)], 1)
    proj = basis @ np.linalg.lstsq(basis, U, rcond=None)[0]
    assert np.abs(proj - U).max() < 1e-8


def test_sr_eigenvectors_respect_a_swap_symmetry():
    # two identical 5-node paths joined to one hub: the swap of the two arms is a symmetry, so every
    # eigenvector is symmetric or antisymmetric across the arms (known answer); a lopsided graph is not
    arm = 5
    N = 2 * arm + 1
    A = np.zeros((N, N))
    for off in (0, arm):
        for i in range(arm - 1):
            A[off + i, off + i + 1] = A[off + i + 1, off + i] = 1
        A[off + arm - 1, N - 1] = A[N - 1, off + arm - 1] = 1
    P = A / A.sum(1, keepdims=True)
    U, _ = successor.eigen_code(successor.sr_matrix(P, 0.9), N - 1)
    a, b = U[:arm], U[arm:2 * arm]
    assert all(np.allclose(a[:, j], b[:, j], atol=1e-8) or np.allclose(a[:, j], -b[:, j], atol=1e-8)
               for j in range(U.shape[1]))
    A2 = A.copy()
    A2[0, 1] = A2[1, 0] = 3                              # break the symmetry
    U2, _ = successor.eigen_code(successor.sr_matrix(A2 / A2.sum(1, keepdims=True), 0.9), N - 1)
    a, b = U2[:arm], U2[arm:2 * arm]
    assert not all(np.allclose(a[:, j], b[:, j], atol=1e-3) or np.allclose(a[:, j], -b[:, j], atol=1e-3)
                   for j in range(U2.shape[1]))


# ---------------------------------------------------------------- Bayesian filter
def test_forward_equals_enumeration():
    rng = np.random.default_rng(1)
    N, T, Y = 3, 4, 2
    P = _random_chain(N, 2)
    E = rng.random((N, Y))
    E /= E.sum(1, keepdims=True)
    start = rng.random(N)
    start /= start.sum()
    y = rng.integers(0, Y, T + 1)
    post = bayes_hmm.forward(P, start, E[:, y].T)
    for t in range(T + 1):
        joint = np.zeros(N)
        for path in itertools.product(range(N), repeat=t + 1):
            p = start[path[0]] * E[path[0], y[0]]
            for u in range(1, t + 1):
                p *= P[path[u - 1], path[u]] * E[path[u], y[u]]
            joint[path[-1]] += p
        assert np.allclose(post[t], joint / joint.sum(), atol=1e-12)


def test_gaussian_grid_posterior_equals_product_of_likelihoods():
    rng = np.random.default_rng(3)
    v = np.linspace(-1, 2, 31)
    prior = rng.random(31)
    prior /= prior.sum()
    x, sigma, g = 0.7, 0.4, 0.5
    y = g * x + sigma * rng.standard_normal(9)
    direct = prior * np.exp(-0.5 * ((y[:, None] - g * v[None]) ** 2).sum(0) / sigma ** 2)
    direct /= direct.sum()
    cf = bayes_hmm.gaussian_grid_posterior(v, prior, g * y.sum(), len(y), g, sigma)
    assert np.allclose(cf, direct, atol=1e-12)


def test_oracle_morph_posterior_equals_closed_form():
    w = layouts.make_morph_track('rare')
    st, ac = w.sample_paths(RandomWalk(), 3, 250, 5)
    obs = w.observe(st, ac, 5)
    res = oracle.run(w, WALK, st, obs, latents=['morph', 'position'], ks=(1,))
    trials = twins._trials(w, st)
    assert trials
    M = len(w.latents['morph'].values)
    nd = w.params['dark_bins']
    for i, s0, s1 in trials:
        bins = w.latents['position'].label[st[i, s0:s1 + 1]]
        on = bins >= nd
        cf = bayes_hmm.morph_trial_posterior(w, obs['wall'][i, s0:s1 + 1][on], bins[on], w.start[:M] / w.start[:M].sum())
        assert np.abs(cf - res['morph']['post'][i, s1]).max() < 1e-9
    assert res['position']['bound'].min() > 1 - 1e-12          # the efference copy gives the bin exactly


# ---------------------------------------------------------------- twin worlds
def test_morph_track_structure():
    w = layouts.make_morph_track('frequent')
    M, nb = 25, w.params['track_bins'] + w.params['dark_bins']
    assert w.N == M * nb
    fwd = w.transition[2]
    last = (nb - 1) * M
    assert np.allclose(fwd[last].toarray().ravel()[:M], np.full(M, 1 / M))     # frequent: uniform over 25
    assert np.allclose(w.start[:M], np.full(M, 1 / M))
    r = layouts.make_morph_track('rare')
    q = r.start[:M].reshape(5, 5).sum(1)
    assert np.allclose(q, [0.48, 0.04 / 3, 0.04 / 3, 0.04 / 3, 0.48])
    assert abs(layouts.morph_wall_sigma() - 0.1046 * np.sqrt(75 * 8 * 0.25)) < 1e-12
    # views do not depend on the morph; the wall does, only on the track
    assert not layouts.varies(w.channels['vision'].mean(), w.latents['morph'].base)
    wall = w.channels['wall'].mean()
    dark = w.latents['position'].label < w.params['dark_bins']
    assert np.all(wall[dark] == 0.5) and layouts.varies(wall, w.latents['morph'].base)
    assert wall.min() >= 0 and wall.max() <= 1


def test_compartments_structure():
    w = layouts.make_compartments()
    c = w.latents['compartment']
    assert np.bincount(c.label).tolist() == [52, 52, 52, 52, 120]
    bins = twins.aligned_bins(w, 'compartment')
    assert bins.shape == (4, 13)
    cell_lat = w.latents['position'].label
    assert len(set(bins.ravel().tolist())) == 52
    # the back-wall row seen facing the back wall (north) is the same view in every compartment
    V = w.channels['vision'].mean()
    back = [np.flatnonzero((c.label == k) & (w.pose[:, 1] == 2) & (w.pose[:, 2] == 3)) for k in range(4)]
    for k in range(1, 4):
        assert np.array_equal(V[back[0]], V[back[k]])
    # translation keeps the heading: an hd signal never separates twins
    for b in np.unique(c.base[c.label < 4]):
        assert len(set(w.pose[c.base == b, 2].tolist())) == 1
    assert cell_lat.max() + 1 == w.latents['position'].K


# ---------------------------------------------------------------- statistics
def test_repetition_index_known_cases():
    rng = np.random.default_rng(0)
    U, K, B = 40, 4, 12
    field = rng.random((U, 1, B)) ** 4
    same = np.repeat(field, K, 1)
    rep = twins.repetition_index(same)
    assert rep['ordered'] > 0.999 and abs(rep['shuffled']) < 0.3
    one = np.zeros((U, K, B))
    one[:, 0] = field[:, 0]
    assert twins.repetition_index(one)['ordered'] == 0.0
    leak = same * np.array([1, 0.05, 0.05, 0.05])[None, :, None]
    assert twins.repetition_index(leak)['ordered'] < 0.05             # the floor removes a 5% leak
    assert twins.repetition_index(leak, None)['ordered'] > 0.999      # Pearson alone does not
    indep = rng.random((400, K, B)) ** 4
    assert abs(twins.repetition_index(indep)['ordered']) < 0.05
    # rule v2: units silent in both compartments of a pair do not count (rule v1 counted them as repeating)
    silent = np.concatenate([one, 1e-6 * same], 0)                    # 40 single-field units + 40 near-silent
    rep = twins.repetition_index(silent)
    assert rep['ordered'] == 0.0 and rep['n_left_out'] == U
    assert twins.repetition_index(1e-6 * same)['ordered'] > 0.999       # all silent alike: the scale is relative


def test_similarity_fraction_known_cases():
    rng = np.random.default_rng(1)
    D, per = 50, 40
    A, Bv = np.zeros(D), np.zeros(D)
    A[:25], Bv[25:] = 1, 1
    shared = np.repeat(np.arange(5), per)
    noise = 0.05 * rng.random((len(shared), D))
    step = np.where((shared >= 2)[:, None], Bv, A) + noise
    sf = twins.similarity_fraction(step, shared)
    curve = [sf[shared == k].mean() for k in range(5)]
    assert curve[0] < 0.1 and curve[4] > 0.9 and twins.stepness(curve) > 0.95
    s = shared / 4
    graded = (1 - s)[:, None] * A + s[:, None] * Bv + noise
    sf = twins.similarity_fraction(graded, shared)
    curve = [sf[shared == k].mean() for k in range(5)]
    assert np.all(np.diff(curve) > 0) and twins.stepness(curve) < 0.5
    flat = rng.random((len(shared), D))                                  # no morph information
    sf = twins.similarity_fraction(flat, shared)
    assert abs(sf[shared == 4].mean() - sf[shared == 0].mean()) < 0.02


def test_stepness():
    assert twins.stepness([0, 0.25, 0.5, 0.75, 1]) == pytest.approx(0.25)
    assert twins.stepness([0, 0, 1, 1, 1]) == pytest.approx(1.0)


# ---------------------------------------------------------------- Part 5 worlds (added 2026-11-20)
def _view_diff_classes(w, lat):
    V = w.channels['vision'].mean()
    l = w.latents[lat]
    return sum(int(np.abs(V[m] - V[m[0]]).max() > 0) for b in np.unique(l.base[l.label < l.K - 1])
               for m in [np.flatnonzero(l.base == b)] if len(m) > 1)


def test_radial_and_four_rooms_are_exactly_aliased():
    from project7_retention.pomdp import twin_worlds as tw
    for w, lat in ((tw.make_radial_compartments(hd='const'), 'compartment'), (tw.make_four_rooms(hd='const'), 'box')):
        assert _view_diff_classes(w, lat) == 0                  # every twin class sees the same views
        assert np.bincount(w.latents[lat].label)[:4].tolist() == [np.bincount(w.latents[lat].label)[0]] * 4
    r = tw.make_radial_compartments(hd='full')                  # the quarter turn moves the heading
    c = r.latents['compartment']
    for b in np.unique(c.base[c.label < 4])[:20]:
        assert len(set(r.pose[c.base == b, 2].tolist())) == 4


def test_four_rooms_dummy_and_real_doors_look_alike():
    from project7_retention.pomdp import twin_worlds as tw
    w = tw.make_four_rooms()
    box = w.latents['box']
    # box 0 (top left) has a real door east and a dummy door west; facing each from the middle cell of the box
    # gives the same view only if the two door panels render alike and neither shows what is behind it
    s0 = [i for i in range(w.N) if box.label[i] == 0 and tuple(w.pose[i]) == (4, 4, 0)][0]
    s1 = [i for i in range(w.N) if box.label[i] == 0 and tuple(w.pose[i]) == (4, 4, 2)][0]
    V = w.channels['vision'].mean()
    assert np.array_equal(V[s0], V[s1])


def test_cue_delay_sequences_match_the_paper():
    from project7_retention.pomdp import twin_worlds as tw
    near, far = tw.sun_sequences(0)
    assert near.index(4) == 13 and near[14] == 6 and far[19] == 6            # reward cue at 130-150 cm
    near5, far5 = tw.sun_sequences(5)
    assert len(near5) == len(near) + 10                                       # 230 -> 330 cm
    assert near5.index(4) == 18 and far5.index(5) == 28                       # [180, 200] and [280, 300] cm
    w = tw.make_cue_delay_track(5)
    assert w.N == 2 * len(near5) and layouts.varies(w.channels['vision'].mean(), w.latents['trial_type'].base)


def test_entry_curve_known_answer():
    label = np.array([[2, 0, 0, 0, 2, 1, 1]])
    bound = np.arange(7, dtype=float)[None]
    out = twins.entry_curve(label, bound, K=2, max_steps=3)
    assert out['n'] == [2, 2, 1, 0]
    assert out['mean'][:3] == [3.0, 4.0, 3.0]                                 # steps 1 and 5; 2 and 6; 3


def test_odour_identity_raises_the_bound_and_shared_does_not():
    from project7_retention.pomdp import twin_worlds as tw
    out = {}
    for mode in ('identity', 'shared'):
        w = tw.make_compartments_odour(mode)
        st, ac = w.sample_paths(RandomWalk(), 20, 300, 3)
        res = oracle.run(w, WALK, st, w.observe(st, ac, 3), latents=['compartment'], ks=(1,))
        inside = w.latents['compartment'].label[st] < 4
        out[mode] = res['compartment']['bound'][inside].mean()
    assert out['identity'] > out['shared']


def test_trainer_rebuilds_every_twin_from_an_entry():
    from project7_retention.training import bridge
    for family, kw in (('compartments', dict(hd='const')), ('morph_track', dict(prior='rare')),
                       ('radial_compartments', dict(hd='full')), ('compartments_odour', dict(odour='shared')),
                       ('four_rooms', dict(hd='const')), ('cue_delay_track', dict(extend=10))):
        w = layouts.make(family, **kw)
        w2 = bridge.world_from_entry(dict(params=w.params, spec_hash=w.spec_hash()))
        assert w2.spec_hash() == w.spec_hash()
        lay = bridge.layout(w2)                                  # every channel has a column rule
        assert lay.obs_dim > 0


def test_payoff_since_entry_known_answer():
    label = np.array([[2, 0, 0, 0, 0, 2, 1, 1, 1]])
    # payoff onsets where next_payoff == t: steps 3 (since entry 2) and 8 (since entry 2); step 4 continues the
    # payoff at 3 (not an onset); step 0 is outside every compartment
    nxt = np.array([[0, 3, 3, 3, 4, 8, 8, 8, 8]])
    out = twins.payoff_since_entry(label, dict(next_payoff=nxt), K=2)
    assert out['n'] == 2 and out['median'] == 2.0 and out['n_onsets_inside'] == 2
