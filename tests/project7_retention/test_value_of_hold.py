"""value_of_hold: the patch moves, the loss gain on a toy network with a set answer, and the registered readings."""
import numpy as np

from project7_retention.analysis.weights import value_of_hold as vh


def test_class_means_drop_sparse_and_single_class_groups():
    sums = np.zeros((2, 3, 2))
    counts = np.array([[10, 10, 2], [10, 0, 0]], float)
    sums[0, 0], sums[0, 1], sums[0, 2], sums[1, 0] = [10, 0], [-10, 0], [99, 99], [5, 5]
    c, ubar = vh.class_means(sums, counts, n_min=5)
    assert np.allclose(c[0, 0], [1, 0]) and np.isnan(c[0, 2]).all()
    assert np.allclose(ubar[0], [0, 0]) and np.isnan(ubar[1]).all()


def test_moves_size_matched_and_true_in_span():
    rng = np.random.default_rng(0)
    H, k, m = 12, 3, 50
    Q = np.linalg.qr(rng.standard_normal((H, k)))[0]
    uQ, tt, tw = rng.standard_normal((3, m, k))
    mv = vh.moves(uQ, Q, tt, tw, rng)
    n = np.linalg.norm(mv['true'], axis=1)
    assert np.allclose(np.linalg.norm(mv['wrong'], axis=1), n) and np.allclose(np.linalg.norm(mv['random'], axis=1), n)
    assert np.allclose(mv['true'] - mv['true'] @ Q @ Q.T, 0, atol=1e-12)
    assert np.allclose(mv['true'] @ Q, tt - uQ)


def test_toy_recovers_the_set_gain():
    res = vh.toy(n=6000)
    for c, e in res.items():
        for nm, v in e.items():
            assert abs(v['measured'] - v['expected']) <= 4 * v['se'], (c, nm, v)
    assert res['true']['L5']['expected'] > 0 > res['wrong']['L5']['expected']


def test_toy_blind_readout_gives_zero():
    res = vh.toy(n=2000, blind=True)
    for c in ('true', 'wrong'):
        for v in res[c].values():
            assert abs(v['measured']) <= 1e-12 and abs(v['expected']) <= 1e-12


def test_boot_ci_brackets_the_mean():
    rng = np.random.default_rng(3)
    paths = np.repeat(np.arange(200), 5)
    x = rng.normal(1.0, 1.0, len(paths))
    lo, hi = vh.boot_ci(paths, {'x': x}, lambda m: m['x'], n_boot=300)
    assert lo < x.mean() < hi and hi - lo < 0.5


def test_world_reading_bars():
    pay = [dict(S=1, S_lo=0.5, r=0.6)] * 3
    assert vh.world_reading(pay)['verdict'].startswith('holding would pay')
    assert vh.world_reading([dict(S=1, S_lo=0.5, r=0.3)] * 3)['verdict'] == 'partial'
    assert vh.world_reading([dict(S=0.01, S_lo=-1, r=0.05)] * 3)['verdict'] == 'not worth it to this network'
    assert vh.world_reading([dict(S=0.01, S_lo=-1, r=0.05)] * 3, rooms_pays=False)['verdict'].startswith('not interpretable')
    assert vh.world_reading([dict(S=1, S_lo=-0.1, r=0.6)] * 3)['verdict'] == 'inconclusive'
