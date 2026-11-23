"""value_of_hold_component: the component patch keeps the state outside Q, and the toy with a set answer."""
import numpy as np

from project7_retention.analysis.weights import value_of_hold_component as vc


def test_component_patch_replaces_only_inside_Q():
    rng = np.random.default_rng(0)
    H, k = 10, 3
    Q = np.linalg.qr(rng.standard_normal((H, k)))[0]
    h, hd = rng.standard_normal((2, 40, H))
    hp = vc.component_patch(h, hd, Q)
    P = Q @ Q.T
    assert np.allclose(hp @ Q, hd @ Q)
    assert np.allclose(hp - hp @ P, h - h @ P)


def test_toy_component_recovers_the_set_gain():
    res = vc.toy_component(n=6000)
    for key, v in res.items():
        assert abs(v['measured'] - v['expected']) <= 4 * max(v['se'], 1e-15), (key, v)
    assert res['true_L5']['measured'] > 0 and res['T_L5']['measured'] > 0


def test_toy_component_blind_is_exactly_zero():
    res = vc.toy_component(n=2000, blind=True)
    for v in res.values():
        assert abs(v['measured']) <= 1e-12
