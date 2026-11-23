"""Planted-effect tests of the Colgin twin analysis (project7_retention/analysis/colgin_twin.py). No network."""
from __future__ import annotations

import numpy as np
import pytest

from project7_retention.analysis import colgin_twin as cg
from project7_retention.policies import RandomWalk
from project7_retention.pomdp import history_twins as ht

X = np.repeat(np.arange(6), cg.N_SESSIONS).astype(float)


@pytest.fixture(scope='module')
def morph():
    w = ht.make_colgin('morph_disk', door=3)
    st, _ = w.sample_paths(RandomWalk(), 240, 400, 0)
    return w, st


def _rate(kind, noise, n=200, seed=0):
    rng = np.random.default_rng(seed)
    res = [cg.fit_field(X, cg.planted_sessions(kind, rng, noise).ravel()) for _ in range(n)]
    return (np.mean([r['p_vs_constant'] < cg.ALPHA for r in res]), np.mean([r['abrupt'] for r in res]),
            np.median([r['x0'] for r in res]))


def test_abrupt_criterion_false_positives_on_ramps_and_flat_noise():
    for noise in (0.1, 0.2, 0.4):
        assert _rate('ramp', noise)[1] <= 0.10
        assert _rate('flat', noise)[1] <= 0.10


def test_significant_criterion_fires_on_ramps():
    # Colgin's 'sigmoid fit P < 0.05' alone does not separate a ramp from a step: a ramp beats a constant
    assert _rate('ramp', 0.1)[0] >= 0.9
    assert _rate('flat', 0.2)[0] <= 0.10


def test_steps_detected_and_located():
    sig, abr, x0 = _rate('step_mid', 0.2)
    assert abr >= 0.8 and 2.0 <= x0 <= 3.0
    sig, abr, x0 = _rate('step_end', 0.2)
    assert abr >= 0.8 and x0 <= 1.0


def test_sf_stepness_midpoint_remap(morph):
    w, st = morph
    rng = np.random.default_rng(1)
    acc = cg.accumulate(cg.planted_population(w, st, rng, 'remap_mid'), st, w)
    s = cg.stepness(*cg.sf_curve(acc))
    assert s['stepness'] >= 0.7 and s['jump_at'] == 2 and s['defined']


def test_stepness_undefined_without_a_distinction(morph):
    w, st = morph
    rng = np.random.default_rng(6)
    acc = cg.accumulate(cg.planted_population(w, st, rng, 'same'), st, w)
    assert not cg.stepness(*cg.sf_curve(acc))['defined']


def test_sf_stepness_end_remap(morph):
    w, st = morph
    rng = np.random.default_rng(2)
    acc = cg.accumulate(cg.planted_population(w, st, rng, 'remap_end'), st, w)
    s = cg.stepness(cg.sf_curve(acc)[0])
    assert s['stepness'] >= 0.7 and s['jump_at'] == 0


def test_sf_stepness_gradual(morph):
    w, st = morph
    rng = np.random.default_rng(3)
    acc = cg.accumulate(cg.planted_population(w, st, rng, 'morph_linear'), st, w)
    assert cg.stepness(cg.sf_curve(acc)[0])['stepness'] <= 0.4


def test_spatial_and_pv_correlation(morph):
    w, st = morph
    rng = np.random.default_rng(4)
    same = cg.rate_maps(cg.accumulate(cg.planted_population(w, st, rng, 'same'), st, w))
    remap = cg.rate_maps(cg.accumulate(cg.planted_population(w, st, rng, 'remap_mid'), st, w))
    r_same, chance = cg.spatial_r(same, 0, 5, rng)
    r_remap, _ = cg.spatial_r(remap, 0, 5, rng)
    assert np.median(r_same) >= 0.9 and abs(np.median(chance)) <= 0.2 and np.median(r_remap) <= 0.3
    assert cg.pv_r(same, 0, 5) >= 0.9 and cg.pv_r(remap, 0, 5) <= 0.3


def test_fields_from_planted_population(morph):
    w, st = morph
    rng = np.random.default_rng(5)
    acc = cg.accumulate(cg.planted_population(w, st, rng, 'same', U=60), st, w)
    rates, units = cg.fields(acc)
    assert len(units) >= 50
    ft = cg.field_tests(rates)
    assert ft['frac_abrupt'] <= 0.15                      # one map in every shape: no abrupt fields


def test_accumulate_drops_warmup_and_outside(morph):
    w, st = morph
    H = np.ones(st.shape + (3,), np.float32)
    acc = cg.accumulate(H, st, w)
    enc = ht.enclosure_table(w)[0]
    assert acc['count'].sum() == (enc[st[:, cg.WARMUP:]] >= 0).sum()


def test_noise_free_curvature_is_not_abrupt():
    # a noise-free smooth curve (a quadratic) beats a line at any significance, but has no step
    y = np.repeat((np.arange(6) / 5.0) ** 2, cg.N_SESSIONS) + 1e-9 * np.random.default_rng(9).standard_normal(48)
    r = cg.fit_field(X, y)
    assert r['p_vs_line'] < cg.ALPHA and not r['abrupt'] and r['step_frac'] < cg.STEP_FRAC
