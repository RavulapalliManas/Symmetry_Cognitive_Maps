"""Known-answer tests of audit/timing.py: class rule, split time, the fixed-decoder read and the VIF and power
helpers. Written before any timing quantity was computed."""
import math

import numpy as np

from project7_retention.analysis.audit import timing as tm
from tests.project7_retention.test_audit_repchange import noise, world


def m(**k):
    base = dict(detect_0=True, detect_T=True, acc_TT=0.9, acc_T0=0.5, acc_00=0.6, chance=0.5)
    base.update(k)
    return base


def test_class_rule():
    assert tm.classify(m(detect_T=False)) == 'never'
    assert tm.classify(m()) == 'acquired'                                  # gain 0.4, refit at 0 only 0.1 above chance
    assert tm.classify(m(acc_T0=0.88)) == 'present_at_start'               # gain 0.02 <= 0.05
    assert tm.classify(m(acc_00=0.95)) == 'present_at_start'               # refit at 0: 0.45 >= gain 0.4
    assert tm.classify(m(detect_0=False, acc_TT=0.52, acc_T0=0.5)) == 'never'   # nothing at start, gain 0.02
    assert tm.classify(m(detect_0=False, acc_00=0.95)) == 'acquired'       # no detectable step-0 code


def test_split_time_interpolates_in_log_steps_and_counts_falls():
    steps = [0, 9, 99, 999]
    acc = [0.5, 0.6, 0.8, 0.9]                       # level 0.7 between 9 and 99: half way in log10(step + 1)
    t, falls = tm.split_time(steps, acc, 0.5, 0.9, 999)
    assert abs(t - (10 ** 1.5 - 1)) < 1e-9 and falls == 0
    t, falls = tm.split_time([0, 9, 99, 999], [0.5, 0.8, 0.6, 0.9], 0.5, 0.9, 999)   # crosses 0.7 at 2/3 of 0..9
    assert abs(t - (10 ** (2 / 3) - 1)) < 1e-9
    assert falls == 1
    tn, _ = tm.split_time(steps, acc, 0.5, 0.9, 999, normalise=True)
    assert abs(tn - 1.5 / math.log10(1000)) < 1e-9


def test_fixed_decoder_reads_rebuild_as_chance_and_same_code_as_itself():
    w = world(7)
    XT = w['pos'][w['grp']] + w['dA'] + noise(w)
    Xr = w['pos'][w['grp']] + w['dB'] + noise(w)
    half = w['path'] % 2 == 0
    keep = np.ones(w['n_cls'], bool)
    dec = tm.fit_final_decoder(XT, w['cls'], w['grp_of_cls'], keep, half)
    assert tm.read_decoder(dec, XT, w['cls'], w['grp_of_cls'], keep, ~half) > 0.9
    assert abs(tm.read_decoder(dec, Xr, w['cls'], w['grp_of_cls'], keep, ~half) - 0.5) < 0.06


def test_vif_and_power():
    rng = np.random.default_rng(0)
    a = rng.standard_normal(200)
    X = np.column_stack([a, a + 0.1 * rng.standard_normal(200), rng.standard_normal(200)])
    v = tm.vifs(X)
    assert v[0] > 50 and v[2] < 1.2
    p = tm.tau_power(12, taus=(0.0, 0.7), alphas=(0.05,), n_null=4000, n_sim=1000)
    assert abs(p['power']['0.0']['0.05'] - 0.05) < 0.03 and p['power']['0.7']['0.05'] > 0.7
