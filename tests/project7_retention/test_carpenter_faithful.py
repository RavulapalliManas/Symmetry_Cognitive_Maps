"""Planted-effect tests of the faithful Carpenter twin analysis (project7_retention/analysis/carpenter_faithful.py),
registered in predictions/T_carpenter_faithful.json. Synthetic populations on rodent_no_home paths of the two worlds."""
from __future__ import annotations

import numpy as np
import pytest

from project7_retention import rodent
from project7_retention.analysis import carpenter_faithful as cf
from project7_retention.analysis import carpenter_twin as ct
from project7_retention.analysis import twins
from project7_retention.pomdp import history_twins as ht


@pytest.fixture(scope='module')
def pair():
    out = {}
    for start in ('link', 'uniform'):
        w = ht.make_carpenter(side=6, stub=7, link=7, start=start)
        st, _ = rodent.policy_paths(w, 30, 1000, (5,), 'rodent_no_home')
        out[start] = (w, twins.aligned_bins(w, 'room'), st.ravel())
    return out


def _H(world, bins, S, kind, rng, R=None):
    R = ct.synthetic_maps(world, bins, 150, kind, rng) if R is None else R
    return ct.synthetic_hidden(world, R, S, rng, 0.05), R


def test_matching_equalises_room_steps(pair):
    (wc, bc, Sc), (wu, bu, Su) = pair['link'], pair['uniform']
    rng = np.random.default_rng(0)
    Hc, R = _H(wc, bc, Sc, 'local', rng)
    Hu, _ = _H(wu, bu, Su, 'local', rng, R)
    nc, nu = len(cf.room_rows(Sc, wc, bc)), len(cf.room_rows(Su, wu, bu))
    assert nc != nu
    vc, vu, n = cf.matched_values(Hc, Sc, Hu, Su, wc, wu, bc, bu, [1])
    assert n == min(nc, nu) and vc['room_steps'] == vu['room_steps'] == n
    assert vc['median_r_active'] >= 0.9 and vu['median_r_active'] >= 0.9


def test_planted_global_map_in_corridor_condition(pair):
    (wc, bc, Sc), (wu, bu, Su) = pair['link'], pair['uniform']
    rng = np.random.default_rng(2)
    Hc, _ = _H(wc, bc, Sc, 'independent', rng)
    Hu, _ = _H(wu, bu, Su, 'local', rng)
    vc, vu, _ = cf.matched_values(Hc, Sc, Hu, Su, wc, wu, bc, bu, [3])
    assert vc['median_r_active'] < 0.2 < 0.9 < vu['median_r_active']


def test_verdict_rule():
    nine = [(0.5, 0.9)] * 9 + [(0.95, 0.9)]
    eight = [(0.5, 0.9)] * 8 + [(0.95, 0.9)] * 2
    assert cf.verdict(nine, [-0.1] * 8 + [0.2] * 2)['refuted']
    assert not cf.verdict(eight, [-0.1] * 10)['refuted']                 # criterion (i) needs 9 of 10
    assert not cf.verdict(nine, [-0.1] * 7 + [0.2] * 3)['refuted']       # criterion (ii) needs 8 of 10
    assert abs(cf.verdict(nine, [-0.1] * 10)['sign_test_p_one_sided'] - 11 / 1024) < 1e-12


def test_views_control_runs():
    from project7_retention.analysis import colgin_twin as cg
    w, acc = cg.measure_views('morph_disk', 3, 240, 400)
    s = cg.summarize(w, acc)
    assert len(s['sf_curve']) == 6 and np.isfinite(s['stepness'])
