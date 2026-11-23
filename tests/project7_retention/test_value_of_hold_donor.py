"""value_of_hold_donor: donor band, paired donor choice, the toy transplant with a set answer, and the registered readings."""
import numpy as np

from project7_retention.analysis.weights import value_of_hold_donor as vd


def test_band():
    assert vd.band(8.59) == [5, 6, 7, 8]
    assert vd.band(5.43) == [3, 4, 5]
    assert vd.band(26.75) == list(range(14, 27))
    assert vd.band(1.0) == [1]


def test_pick_pair_matches_lag_and_needs_both_pools():
    rng = np.random.default_rng(0)
    pool = {(1, 3): ['a3'], (2, 3): ['b3'], (1, 4): ['a4']}
    for _ in range(20):
        lag, t, w = vd.pick_pair(pool, 1, 2, [3, 4, 5], rng)
        assert (lag, t, w) == (3, 'a3', 'b3')
    assert vd.pick_pair(pool, 1, 2, [4, 5], rng) is None


def test_toy_transplant_recovers_the_set_gain():
    res = vd.toy_donor(n=6000)
    for k, v in res.items():
        assert abs(v['measured'] - v['expected']) <= 4 * max(v['se'], 1e-15), (k, v)
    assert res['T_L5']['expected'] > 0


def test_toy_blind_readout_T_near_zero():
    res = vd.toy_donor(n=6000, blind=True)
    for k in ('T_L1', 'T_L5'):
        assert abs(res[k]['measured']) <= 4 * res[k]['se_raw']


def test_world_reading_bars():
    pay = [dict(G=1, G_lo=0.5, T=1, T_lo=0.5, r=0.6, rT=1.0)] * 3
    assert vd.world_reading(pay)['verdict'].startswith('holding would pay')
    assert vd.world_reading([dict(G=1, G_lo=0.5, T=1, T_lo=0.5, r=0.2, rT=1.0)] * 3)['verdict'] == 'partial'
    zero = [dict(G=0.01, G_lo=-1, T=0.01, T_lo=-1, r=0.05, rT=-0.05)] * 3
    assert vd.world_reading(zero)['verdict'] == 'not worth it to this network'
    assert vd.world_reading(zero, rooms_pays=False)['verdict'].startswith('not interpretable')
    cost = [dict(G=-1, G_lo=-2, T=1, T_lo=0.5, r=-3, rT=2)] * 3
    assert vd.world_reading(cost)['verdict'].startswith('inconclusive: the class is used')
