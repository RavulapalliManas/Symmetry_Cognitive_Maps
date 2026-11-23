"""Planted checks of analysis/weights/latch.py (the pieces the generalisation adds): the class-shift twin map, the
multi-class mask and the K-class subspace."""
import numpy as np
import pytest

from project7_retention.analysis.weights import latch as lt


def test_class_shift_two_and_four_classes():
    label = np.array([0, 1, 0, 1, 2, 3, 0, 2])
    base = np.array([0, 0, 1, 1, 1, 1, 2, 3])        # group 0: 2 classes; group 1: 4 classes; groups 2, 3: singletons
    tw = lt.class_shift(label, base)
    assert tw[0] == 1 and tw[1] == 0                    # two classes: a swap
    g1 = [2, 3, 4, 5]
    assert [label[tw[s]] for s in g1] == [1, 2, 3, 0]   # four classes: next class, cyclic
    assert tw[6] == 6 and tw[7] == 7                    # singletons unchanged
    assert sorted(tw[g1]) == g1                          # a permutation inside the group
    assert lt.multi_class(label, base).tolist() == [True] * 6 + [False, False]


def test_class_shift_rejects_duplicate_class():
    with pytest.raises(ValueError):
        lt.class_shift(np.array([0, 0, 1]), np.array([0, 0, 0]))


def test_subspace_K_recovers_planted_directions():
    rng = np.random.default_rng(0)
    H, G, K = 60, 12, 4
    U = np.linalg.qr(rng.standard_normal((H, 3)))[0]           # class code in a planted 3-D subspace
    codes = rng.standard_normal((K, 3)) * 2.0
    sums, counts = np.zeros((G, K, H)), np.full((G, K), 50.0)
    for g in range(G):
        pos = rng.standard_normal(H) * 3.0                      # group (position) code, shared by the classes
        for c in range(K):
            h = pos + U @ codes[c] + rng.standard_normal((50, H)) * 0.05
            sums[g, c] = h.sum(0)
    Q, n = lt.subspace_K(sums, counts)
    assert n == G and Q.shape[1] <= 3
    assert np.linalg.norm(U.T @ Q) ** 2 / Q.shape[1] > 0.99     # Q lies in the planted subspace
    R = np.linalg.qr(rng.standard_normal((H, Q.shape[1])))[0]
    assert np.linalg.norm(U.T @ R) ** 2 / Q.shape[1] < 0.3     # a random subspace does not


def test_gate_row_censored_is_not_a_reproduction():
    """Amendment 1: the part file stores a censored half-life as the string 'inf'; the gate must read it as a failure,
    not crash."""
    p = dict(F_T_rel='inf', dyn_T_rel=2.9, F_censor_lag=23.9, R=8.0, match_rate=1.0)
    r = lt.gate_row(p, 26.75, 2.97)
    assert r['err_F'] == np.inf and not r['err_F'] <= 0.10
    assert r['err_dyn'] < 0.05
    ok = lt.gate_row(dict(F_T_rel=25.0, dyn_T_rel=3.0, F_censor_lag=60.0, R=8.3, match_rate=1.0), 26.75, 2.97)
    assert ok['err_F'] <= 0.10 and ok['err_dyn'] <= 0.10


def test_recipient_range_amendment():
    assert lt.RECIP == (1400, 9400) and lt.RECIP[0] == lt.DONOR[1]


def test_f_at_interpolates_inside_and_refuses_outside():
    cur = [[1.0, 0.9, 300], [3.0, 0.5, 300], [10.0, 0.1, 300]]
    assert lt.f_at(cur, 2.0) == pytest.approx(0.7)
    assert lt.f_at(cur, 6.5) == pytest.approx(0.3)
    assert np.isnan(lt.f_at(cur, 12.0)) and np.isnan(lt.f_at(cur, 0.5)) and np.isnan(lt.f_at([], 3.0))


def test_planted_eps_of_half_life():
    from project7_retention.analysis.weights import planted_hold as ph
    assert ph.eps_of_half_life(0) == 1.0 and ph.eps_of_half_life(float('inf')) == 0.0
    for T in (3, 10, 30):
        assert (1 - ph.eps_of_half_life(T)) ** T == pytest.approx(0.5)


def test_ideal_ratio_and_half_lag():
    from project7_retention.analysis.weights import ideal_ratio as ir
    net = [[1.0, 0.8, 300], [2.0, 0.4, 300], [3.0, 0.1, 300], [4.0, None, 300]]
    ideal = [[1.0, 0.8, 300], [2.0, 0.8, 300], [3.0, 0.05, 300], [4.0, 0.5, 300]]
    rc, dropped = ir.rho_curve(net, ideal)
    assert [c[1] for c in rc] == [1.0, 0.5] and dropped == 1
    assert ir.l_half([[1.0, 1.0, 1, 1], [3.0, 0.0, 1, 1]]) == pytest.approx(2.0)
    assert ir.l_half([[1.0, 0.9, 1, 1]]) == float('inf')
