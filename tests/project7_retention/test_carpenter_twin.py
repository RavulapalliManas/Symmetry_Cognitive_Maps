"""Planted-effect tests of the Carpenter twin measure (project7_retention/analysis/carpenter_twin.py), registered in
predictions/T_carpenter_twin.json. Synthetic populations on the states of the real M6 worlds; no network."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import spearmanr

from project7_retention.analysis import carpenter_twin as ct
from project7_retention.analysis import twins
from project7_retention.policies import RandomWalk

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope='module')
def setup():
    from project7_retention.training import bridge
    d = json.load(open(REPO / 'project7_retention' / 'predictions' / 'M6.json'))
    out = {}
    for tag in ('matched_junction', 'matched_none'):
        w = bridge.world_from_entry(d['entries'][tag]['document'])
        st, _ = w.sample_paths(RandomWalk(), 100, 200, 1)
        out[tag] = (w, twins.aligned_bins(w, 'room'), st.ravel())
    return out


def _value(world, bins, S, kind, rng, mix=0.0, U=200, noise=0.05):
    R = ct.synthetic_maps(world, bins, U, kind, rng, mix=mix)
    return ct.population_value(ct.synthetic_hidden(world, R, S, rng, noise), S, world, bins, place=False)


def test_bins(setup):
    w, bins, _ = setup['matched_junction']
    assert bins.shape == (2, 36)


def test_local_maps_read_as_repeated(setup):
    w, bins, S = setup['matched_junction']
    v = _value(w, bins, S, 'local', np.random.default_rng(0))
    assert v['median_r_active'] >= 0.9 and v['n_active'] >= 150


def test_independent_maps_read_as_distinct(setup):
    w, bins, S = setup['matched_junction']
    v = _value(w, bins, S, 'independent', np.random.default_rng(1))
    assert abs(v['median_r_active']) <= 0.15


def test_gain_and_offset_do_not_move_r(setup):
    # rate remapping between rooms (gain and offset per unit) leaves Carpenter's r at 1
    w, bins, S = setup['matched_junction']
    v = _value(w, bins, S, 'gain', np.random.default_rng(2))
    assert v['median_r_active'] >= 0.95


def test_shuffled_units_at_chance(setup):
    w, bins, S = setup['matched_junction']
    v = _value(w, bins, S, 'local', np.random.default_rng(3))
    assert abs(v['median_r_shuffle_active']) <= 0.15


def test_drift_recovered_as_negative_trend(setup):
    w, bins, S = setup['matched_junction']
    rng = np.random.default_rng(4)
    vals = [_value(w, bins, S, 'drift', rng, mix=m)['median_r_active'] for m in np.linspace(0, 1, 20)]
    assert spearmanr(np.arange(20), vals).statistic <= -0.8


def test_flat_trend_has_no_drift(setup):
    w, bins, S = setup['matched_junction']
    rng = np.random.default_rng(5)
    rhos = []
    for _ in range(20):
        vals = [_value(w, bins, S, 'drift', rng, mix=0.5, U=100)['median_r_active'] for _ in range(10)]
        rhos.append(spearmanr(np.arange(10), vals).statistic)
    assert abs(np.mean(rhos)) <= 0.2


def test_registered_rule_false_positive_rate(setup):
    # the same generative maps in both worlds, each on its own world's paths: the 5-of-5 rule fires at about 1/32
    rng = np.random.default_rng(6)
    hits = 0
    n_rep = 100
    for _ in range(n_rep):
        dj = [_value(*setup['matched_junction'], 'drift', rng, mix=0.3, U=100)['median_r_active'] for _ in range(5)]
        dn = [_value(*setup['matched_none'], 'drift', rng, mix=0.3, U=100)['median_r_active'] for _ in range(5)]
        hits += all(a < b for a, b in zip(dj, dn))
    assert hits / n_rep <= 0.08


def test_silent_and_constant_units_excluded(setup):
    w, bins, S = setup['matched_junction']
    rng = np.random.default_rng(7)
    R = ct.synthetic_maps(w, bins, 100, 'local', rng)
    R[:20] = 0.0                                   # silent
    R[20:40, bins[1]] = 0.5                        # constant in room B
    v = ct.population_value(ct.synthetic_hidden(w, R, S, rng, 0.0), S, w, bins, place=False)
    assert v['n_active'] == 60 and v['median_r_active'] >= 0.99


def test_place_units(setup):
    w, bins, S = setup['matched_junction']
    rng = np.random.default_rng(8)
    R = ct.synthetic_maps(w, bins, 60, 'local', rng)
    R[30:] = 1.0                                   # no spatial tuning, noise only
    H = ct.synthetic_hidden(w, R, S, rng, 0.05)
    v = ct.population_value(H, S, w, bins, place=True)
    assert v['n_place'] >= 25 and v['n_place'] <= 31
