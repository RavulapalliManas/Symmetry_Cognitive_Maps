"""Known answers for the predictive information bottleneck (analysis/ib_merge.py).

The IB solver is pinned on toy problems whose answer is fixed analytically or published: equal
futures merge at every beta, the 2x2 phase transition at 1/lambda_2(Q), the shape conditions of
the IB curve, and the Bernoulli-through-BSC curve of Asoodeh & Calmon (2020, Lemma 4, Eq. 24).
The exact reductions (proportional columns, equal rows, pooled clusters) and the Slonim-Tishby
merge cost are checked against direct computation. The world tests need the MiniGrid
environment and are skipped where it is missing.
"""
from __future__ import annotations

import numpy as np
import pytest

from project5_symmetry.analysis import ib_merge as ibm


@pytest.fixture(scope='module')
def selftest_rows():
    ok, rows = ibm.selftest(log=lambda m: None)
    return {r['test']: r for r in rows}


@pytest.mark.parametrize('name', ['a_identical_futures', 'b_2x2_symmetric', 'b_2x2_asymmetric',
                                  'c_curve_shape', 'd_published_curve_p0.5', 'd_published_curve_p0.3'])
def test_selftest(selftest_rows, name):
    assert selftest_rows[name]['ok'], selftest_rows[name]['detail']


def test_beta_critical_dsbs_closed_form():
    for eps in (0.05, 0.1, 0.3):
        P = np.array([[1 - eps, eps], [eps, 1 - eps]])
        assert abs(ibm.beta_critical([0.5, 0.5], P) - 1 / (1 - 2 * eps) ** 2) < 1e-9


def test_published_curve_endpoints():
    """IB(0) = 0 and IB(h(p)) = I(X;Y)."""
    for p in (0.5, 0.3):
        d = 0.1
        P = np.array([[1 - d, d], [d, 1 - d]])
        I = ibm.mutual_info_rows(np.array([1 - p, p]), P) / ibm.LN2
        assert abs(ibm.ib_bsc_published(0.0, p, d)) < 1e-9
        assert abs(ibm.ib_bsc_published(float(ibm.h2(p)), p, d) - I) < 1e-9


def test_equal_rows_groups_within_tolerance():
    rng = np.random.default_rng(0)
    X = rng.random((6, 50))
    X[3] = X[0] + 1e-13
    X[5] = X[2]
    X[4] = X[1] + 1e-6                     # not equal at tol 1e-11
    lab = ibm.equal_rows(X, 1e-11)
    assert lab[0] == lab[3] and lab[2] == lab[5]
    assert len(np.unique(lab)) == 4


def test_column_reduction_is_exact():
    rng = np.random.default_rng(1)
    base = rng.random((7, 5))
    X = np.concatenate([base, 2.5 * base[:, :2], 0.1 * base[:, 4:5]], 1)
    X /= X.sum(1, keepdims=True)
    p = rng.dirichlet(np.ones(7))
    lab, n = ibm.proportional_columns(X)
    assert n == 5
    Xr = ibm.sum_columns(X, lab, n)
    assert abs(ibm.mutual_info_rows(p, X) - ibm.mutual_info_rows(p, Xr)) < 1e-12
    q = rng.dirichlet(np.ones(3), size=7)
    a, b = ibm.IB(p, X).info(q), ibm.IB(p, Xr).info(q)
    assert abs(a[0] - b[0]) < 1e-12 and abs(a[1] - b[1]) < 1e-12


def test_pool_keeps_information_and_merges_split_cluster():
    """A cluster split by a B-independent coin carries no information: pooling leaves I unchanged."""
    rng = np.random.default_rng(2)
    p = rng.dirichlet(np.ones(5))
    P = rng.dirichlet(np.ones(4), size=5)
    ib = ibm.IB(p, P)
    q = rng.dirichlet(np.ones(3), size=5)
    q4 = np.concatenate([q[:, :2], 0.3 * q[:, 2:], 0.7 * q[:, 2:]], 1)
    pooled = ib.pool(q4)
    assert pooled.shape[1] == 3
    assert np.allclose(ib.info(q4), ib.info(q), atol=1e-12)
    assert np.allclose(ib.info(pooled), ib.info(q), atol=1e-12)


def test_merge_cost_matches_direct_lagrangian_change():
    """Slonim & Tishby: merging t_i, t_j lowers I(B;T) by (p_i + p_j) JS(p(b|t_i), p(b|t_j)) and
    I(T;Y) by (p_i + p_j) JS(p(y|t_i), p(y|t_j))."""
    rng = np.random.default_rng(3)
    p = rng.dirichlet(np.ones(6))
    P = rng.dirichlet(np.ones(5), size=6)
    ib = ibm.IB(p, P)
    q = rng.dirichlet(np.ones(4), size=6)
    pt, Wj, Pyt = ib.clusters(q)
    Pct = Wj / pt
    i, j = 1, 3
    s = pt[i] + pt[j]
    dB = s * ibm.js(pt[i] / s, Pct[:, i], Pct[:, j])
    dY = s * ibm.js(pt[i] / s, Pyt[i], Pyt[j])
    qm = q.copy()
    qm[:, i] += qm[:, j]
    qm = np.delete(qm, j, axis=1)
    (R0, I0), (R1, I1) = ib.info(q), ib.info(qm)
    assert abs((R0 - R1) - dB) < 1e-12 and abs((I0 - I1) - dY) < 1e-12


def test_trivial_below_beta_one():
    """For beta < 1 the optimum is T independent of B (I(T;Y) <= I(B;T))."""
    rng = np.random.default_rng(4)
    p = rng.dirichlet(np.ones(5))
    P = rng.dirichlet(np.ones(4), size=5)
    rows = ibm.anneal(ibm.IB(p, P), ibm.beta_grid(50, 0.9, 20))
    assert rows[-1]['I_BT_bits'] < 1e-6


@pytest.fixture(scope='module')
def maze_world():
    pytest.importorskip('minigrid')
    return ibm.world()[1]


def test_joint_futures_marginals(maze_world):
    M, err = ibm.futures_joint(maze_world, 2)
    assert err < 1e-12
    assert np.allclose(np.asarray(M.sum(1)).ravel(), 1.0, atol=1e-12)


def test_distinction_pair_counts(maze_world):
    """Every point mass and every in-room twin belief present: the candidate counts follow from the
    6 x 6 rooms (144 room-states per room): room 144, heading 2 x 36 x 6 = 432,
    position 2 x 60 edges x 4 headings = 480, resolved 2 x 144 = 288."""
    W = maze_world
    y, tw = ibm._twin(W)
    N = W['N']
    A = np.where(y == 0)[0]
    Bm = np.concatenate([np.eye(N), np.zeros((len(A), N))])
    for i, s in enumerate(A):
        Bm[N + i, s] = Bm[N + i, tw[s]] = 0.5
    kind = np.array(['point'] * N + ['twin'] * len(A))
    pairs, missing = ibm.distinction_pairs(W, Bm, kind)
    assert {t: len(v) for t, v in pairs.items()} == dict(room=144, heading=432, position=480, resolved=288)
    assert all(v == 0 for v in missing.values())
    st = W['states']
    for b1, b2, s1, s2 in pairs['room']:
        assert y[s1] == 0 and y[s2] == 1 and st[s1, 2] == st[s2, 2] and tw[s1] == s2
    for b1, b2, s1, s2 in pairs['position']:
        assert y[s1] == y[s2] and st[s1, 2] == st[s2, 2] and np.abs(st[s1, :2] - st[s2, :2]).sum() == 1
    for b1, b2, s1, s2 in pairs['heading']:
        assert np.array_equal(st[s1, :2], st[s2, :2]) and st[s1, 2] != st[s2, 2]
