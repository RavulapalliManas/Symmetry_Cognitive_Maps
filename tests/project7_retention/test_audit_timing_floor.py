"""Known-answer tests of audit/timing_floor.py (written before any planted run on real states)."""
import math

import numpy as np

from project7_retention.analysis.audit import timing_floor as tf
from tests.project7_retention.test_audit_repchange import noise, world

STEPS = [0, 10, 100, 300, 1000, 3000, 10000, 30000, 80000]


def base():
    w = world(11)
    X0 = (w['pos'][w['grp']] + noise(w)).astype(np.float32)        # no twin code at step 0
    lab = w['cls'] % 2
    return w, X0, lab


def test_ramp_is_one_at_the_end_and_near_zero_at_the_start():
    f = tf.ramp(STEPS, 80000)
    assert abs(f[-1] - 1) < 1e-12 and f[0] < 0.01 and all(b >= a for a, b in zip(f, f[1:]))


def test_strong_plant_is_acquired_and_a_stronger_plant_splits_earlier():
    """The half-level of acc_{T->t} is reached at a ramp fraction that falls as the final code strength rises (the
    accuracy saturates), so split time depends on strength: a first version of this test expected the ramp midpoint
    and failed (split 92 updates at strength 0.05)."""
    w, X0, lab = base()
    r = tf.run_planted(X0, lab, w['cls'], w['grp_of_cls'], w['path'], w['n_cls'], STEPS, 80000, strengths=(0.002, 0.05))
    lo, hi = r['0.002'], r['0.05']
    assert lo['class'] == 'acquired' and hi['class'] == 'acquired'
    assert 0 < hi['split'] < lo['split'] < 80000


def test_negligible_plant_is_never_detected():
    w, X0, lab = base()
    r = tf.run_planted(X0, lab, w['cls'], w['grp_of_cls'], w['path'], w['n_cls'], STEPS, 80000, strengths=(1e-8,))
    assert r['1e-08']['class'] == 'never' and not r['1e-08']['detect_T']


def test_tau_ci_flags_constant_detection():
    assert tf.tau_ci([1, 2, 3], [1.0, 1.0, 1.0])['tau'] is None
    t = tf.tau_ci(list(range(20)), list(range(20)))
    assert t['tau'] > 0.99 and t['ci95'][0] > 0.9
