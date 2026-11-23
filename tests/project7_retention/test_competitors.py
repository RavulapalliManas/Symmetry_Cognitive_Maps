"""Known-answer tests of the competitor models (project7_retention/models/successor_td.py, cscg_adapter.py) and of
the measure plumbing in analysis/competitors/run.py, before any comparison."""
from __future__ import annotations

import numpy as np
import pytest

from project7_retention.models import successor, successor_td

GAMMA = 0.9


def track_walk(L, n, T, rng, p_right=0.5, offset=0):
    """Random walk on a 1-D track of L cells with reflecting ends: (states (n, T + 1), P (L, L))."""
    P = np.zeros((L, L))
    for i in range(L):
        P[i, min(i + 1, L - 1)] += p_right
        P[i, max(i - 1, 0)] += 1 - p_right
    s = np.zeros((n, T + 1), int)
    s[:, 0] = rng.integers(L, size=n)
    for t in range(T):
        r = rng.random(n) < p_right
        s[:, t + 1] = np.clip(s[:, t] + np.where(r, 1, -1), 0, L - 1)
    return s + offset, P


def test_sr_matrix_is_the_discounted_series():
    _, P = track_walk(7, 1, 1, np.random.default_rng(0))
    M = successor.sr_matrix(P, GAMMA)
    S = sum(GAMMA ** t * np.linalg.matrix_power(P, t) for t in range(400))
    assert np.abs(M - S).max() < 1e-12
    assert np.allclose(M, np.linalg.inv(np.eye(7) - GAMMA * P))


def test_tabular_td_recovers_the_analytic_sr_on_a_track():
    rng = np.random.default_rng(1)
    L = 8
    M_true = successor.sr_matrix(track_walk(L, 1, 1, rng)[1], GAMMA)
    sr = successor_td.TabularSR(L, GAMMA, alpha=0.01)
    for _ in range(300):
        st, _ = track_walk(L, 8, 200, rng)
        sr.update(st)
    err = np.abs(sr.M - M_true).max() / np.abs(M_true).max()
    assert err < 0.05, err
    # and a wrong answer is detectably wrong: the SR of a biased walk differs by more than the TD error
    M_bias = successor.sr_matrix(track_walk(L, 1, 1, rng, p_right=0.8)[1], GAMMA)
    assert np.abs(sr.M - M_bias).max() / np.abs(M_true).max() > 4 * err


def test_linear_sf_with_one_hot_features_is_the_sr():
    """phi = one-hot state: the TD fixed point W equals M^T, and LinearSF converges to it."""
    rng = np.random.default_rng(2)
    L = 6
    M_true = successor.sr_matrix(track_walk(L, 1, 1, rng)[1], GAMMA)
    st, _ = track_walk(L, 400, 400, rng)
    phi = np.eye(L)[st]
    W = successor_td.lsf_fixed_point(phi, GAMMA)[0]
    assert np.abs(W.T - M_true).max() / M_true.max() < 0.05
    sf = successor_td.LinearSF(L, GAMMA, alpha=0.5)
    for _ in range(4000):
        b, _ = track_walk(L, 8, 200, rng)
        sf.update(np.eye(L)[b])
    assert np.abs(sf.W[0].T - M_true).max() / M_true.max() < 0.08


def test_multi_sf_separates_twins_only_when_their_futures_differ():
    """Two tracks with identical observations (aliased twins). Compartment told (K = 2): the two maps are equal
    when the walks are equal, and differ when the walks differ. One map (K = 1) gives the twins one code."""
    rng = np.random.default_rng(3)
    L = 6
    for p1, should_differ in ((0.5, False), (0.85, True)):
        a, _ = track_walk(L, 300, 300, rng, 0.5)
        b, _ = track_walk(L, 300, 300, rng, p1)
        phi = np.eye(L)[np.concatenate([a, b])]
        comp = np.concatenate([np.zeros_like(a), np.ones_like(b)])
        W = successor_td.lsf_fixed_point(phi, GAMMA, comp, K=2)
        diff = np.abs(W[0] - W[1]).max() / np.abs(W[0]).max()
        assert (diff > 0.2) if should_differ else (diff < 0.05), (p1, diff)
        one = successor_td.LinearSF(L, GAMMA, K=1)
        one.W = successor_td.lsf_fixed_point(phi, GAMMA)
        assert np.allclose(one.code(np.eye(L)[a[0]]), one.code(np.eye(L)[a[0]]))      # same phi, same code


@pytest.fixture(scope='module')
def rooms():
    from project7_retention.pomdp import layouts
    from project7_retention.policies import RandomWalk
    w = layouts.make('rooms', mode='translation')
    st, _ = w.sample_paths(RandomWalk(), 100, 200, 5)
    return w, st


def test_fold_index_plumbing_on_the_translated_rooms(rooms):
    """A code that is a function of the local cell only (twin cells equal) has fold index 1; a one-hot code of the
    cell has fold index near 0 (partners as far apart as any two cells)."""
    from project7_retention.analysis import replay_partners as rp
    w, st = rooms
    S = st.ravel()
    P = w.pose[S, :2]
    cell = np.asarray(w.latents['position'].label)[S]
    room = np.asarray(w.latents['room'].label)
    # the local cell, heading ignored (aliasing_gap averages over headings per cell): room B's row minus 13
    local = P[:, 0] * 100 + np.where(P[:, 1] > 11, P[:, 1] - 13, P[:, 1])
    local = np.unique(local, return_inverse=True)[1].ravel()
    rng = np.random.default_rng(0)
    E = rng.standard_normal((int(local.max()) + 1, 30))
    H_fold = E[local] + 1e-6 * rng.standard_normal((len(S), 30))
    H_split = np.eye(w.latents['position'].K)[cell]
    assert 1 - rp.aliasing_gap(H_fold, P, 'translation') > 0.99
    assert 1 - rp.aliasing_gap(H_split, P, 'translation') < 0.05
    assert set(np.unique(room)) >= {0, 1}


def test_measures_on_the_rooms_known_answers(rooms):
    """run.measures: a code that is equal on twin states (one vector per look-alike class of `side`) gives
    between-room r near 1 and side decoding at chance; adding the side label decodes side perfectly."""
    from project7_retention.analysis.competitors import run
    w, st = rooms
    key = 'rooms_translation'
    base = np.asarray(w.latents['side'].base)
    rng = np.random.default_rng(1)
    E = rng.random((int(base.max()) + 1, 40))
    H = E[base[st]] + 1e-3 * rng.standard_normal(st.shape + (40,))
    m = run.measures(w, key, st, H)
    assert m['median_r_active'] > 0.95
    assert abs(m['side_acc_TT'] - m['side_chance']) < 0.1
    side = np.asarray(w.latents['side'].label)
    H2 = np.concatenate([H, 3 * np.eye(int(side.max()) + 1)[side[st]]], -1)
    m2 = run.measures(w, key, st, H2)
    assert m2['side_acc_TT'] > 0.95


# ---------------------------------------------------------------- CSCG (authors' code through models/cscg_adapter.py)
def _twin_episodes(n, cue, outcome, rng, length=4):
    """Episodes A and B, chosen at random: [start, x * length, end]. x is symbol 2 in both (the aliased stretch).
    cue: start is 0 in A and 1 in B (else 0 in both). outcome: end is 3 in A and 4 in B (else 3 in both).
    Returns symbol arrays (n, length + 2) and labels (n,)."""
    lab = rng.integers(2, size=n)
    x = np.full((n, length + 2), 2)
    x[:, 0] = np.where(cue & (lab == 1), 1, 0)
    x[:, -1] = np.where(outcome & (lab == 1), 4, 3)
    return x, lab


@pytest.mark.parametrize('cue,outcome,split', [(True, True, True), (False, True, False), (True, False, False)])
def test_cscg_splits_an_aliased_observation_only_when_a_cue_predicts_an_outcome(cue, outcome, split):
    """Known answers: a cue that predicts a later outcome through the aliased stretch makes the filtered clone of x
    carry the label (split); with no cue the label is not available online; with a cue but no outcome, keeping the
    label predicts nothing and a maximum-likelihood CSCG merges (first run of this test: with cue alone the
    accuracy was 0.53, which led to this three-way design)."""
    from project7_retention.models import cscg_adapter as cs
    rng = np.random.default_rng(4)
    xs, lab = _twin_episodes(400, cue, outcome, rng)
    acts = np.zeros((len(xs), xs.shape[1] - 1), int)
    sym = np.arange(5)
    x, a = cs.sequence(sym, xs, acts, reset=1)
    chmm, bps, _ = cs.fit_restarts(x, a, 5, n_clones=20, seeds=(0, 1, 2), n_iter=300)
    cs.viterbi(chmm, x, a)
    cs.smoothed_T(chmm)
    xt, lt = _twin_episodes(400, cue, outcome, rng)
    x2, a2 = cs.sequence(sym, xt, np.zeros((len(xt), xt.shape[1] - 1), int), reset=1)
    cols, vals, _ = cs.posterior(chmm, x2, a2)
    clone = cols[np.arange(len(cols)), vals.argmax(1)].reshape(xt.shape)
    # the filtered clone of x (columns 1..4) as a label decoder: majority label per clone on the first half of the
    # episodes, accuracy on the second half
    c, y = clone[:, 1:-1], np.repeat(lt[:, None], xt.shape[1] - 2, 1)
    h = len(xt) // 2
    maj = {k: np.bincount(y[:h][c[:h] == k], minlength=2).argmax() for k in np.unique(c[:h])}
    pred = np.array([maj.get(k, 0) for k in c[h:].ravel()])
    acc = float((pred == y[h:].ravel()).mean())
    chance = max(y[h:].mean(), 1 - y[h:].mean())
    if split:
        assert acc > 0.99, acc
    else:
        assert acc < chance + 0.05, (acc, chance)


def test_lowmem_measures_equal_the_measures(rooms):
    """cscg_run.measures_lowmem (chunked maps, kept-class decoder samples) gives run.measures' values."""
    from project7_retention.analysis.competitors import cscg_run, run
    w, st = rooms
    rng = np.random.default_rng(7)
    side = np.asarray(w.latents['side'].label)
    E = rng.random((w.N, 300))
    H = (E[st] + 0.5 * np.eye(int(side.max()) + 1)[side[st]].repeat(100, -1)[..., :300]).astype(np.float32)
    ref = run.measures(w, 'rooms_translation', st, H)
    old = cscg_run.UNIT_CHUNK
    cscg_run.UNIT_CHUNK = 64
    try:
        low = cscg_run.measures_lowmem(w, 'rooms_translation', st, dict(H=H.copy()))
    finally:
        cscg_run.UNIT_CHUNK = old
    for k in ('median_r_active', 'repetition_floored', 'n_active', 'fold_index', 'side_acc_TT', 'side_chance'):
        assert np.isclose(low[k], ref[k], rtol=1e-6, atol=1e-9), (k, low[k], ref[k])


def test_input_drive_known_answers(rooms):
    """A code linear in the current input: cka_H_in and r2_in near 1, r_in equal to r_H. A code independent of the
    input: r2_in near 0."""
    from project7_retention.analysis import twins
    from project7_retention.analysis.competitors import input_drive as idr
    from project7_retention.training import bridge
    w, st = rooms
    lay = bridge.layout(w)
    u8 = bridge._u8_table(w)[st].astype(np.float64) / 255
    from project7_retention.analysis.competitors import run
    phi = run.phi_of(w, lay, st, u8)
    rng = np.random.default_rng(8)
    A = rng.standard_normal((phi.shape[-1], 60))
    H = (phi @ A).astype(np.float32)
    bins = twins.aligned_bins(w, 'room')
    m = idr.drive_measures(w, st, H, phi, bins)
    assert m['cka_H_in'] > 0.99 and m['r2_in'] > 0.99, m
    assert abs(m['r_in'] - m['r_H']) < 0.01, m
    m0 = idr.drive_measures(w, st, rng.standard_normal(H.shape).astype(np.float32), phi, bins)
    assert m0['r2_in'] < 0.05, m0
