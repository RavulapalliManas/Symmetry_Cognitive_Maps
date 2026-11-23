"""Known-answer tests of audit/timing_endstate.py (written before the registered end-state test was computed)."""
import math

import numpy as np

from project7_retention.analysis.audit import timing as tm
from project7_retention.analysis.audit import timing_endstate as te
from project7_retention.analysis.audit import timing_floor as tf


def fake(true_effect, bias=-0.09, n_worlds=30, seed=0, monkey=None):
    rng = np.random.default_rng(seed)
    delays = {f'w{i}': float(d) for i, d in enumerate(rng.uniform(0, 30, n_worlds))}
    monkey.setattr(tm, 'predictors', lambda: {w: dict(delay=d) for w, d in delays.items()})
    rows = []
    for w, d in delays.items():
        x = math.log2(1 + d)
        for k in range(5):
            planted = {str(s): dict(S_star=10 ** (math.log10(s) + bias * x + rng.normal(0, 0.03)), S=0, L=0)
                       for s in tf.STRENGTHS}
            y = math.log10(0.005) + bias * x + true_effect * x + rng.normal(0, 0.05)
            rows.append(dict(world=w, seed=k, planted=planted,
                             real=dict(S=10 ** y, L=1e-6, S_star=10 ** y, below_limit=False)))
    return rows


def test_measurement_bias_alone_gives_no_end_state_effect(monkeypatch):
    r = te.endstate(fake(0.0, monkey=monkeypatch), n_boot=300)
    assert abs(r['b_real'] - (-0.09)) < 0.03 and abs(r['D']) < 0.03
    assert r['D_ci95'][0] < 0 < r['D_ci95'][1]


def test_a_true_effect_survives_the_bias_correction(monkeypatch):
    r = te.endstate(fake(-0.2, monkey=monkeypatch), n_boot=300)
    assert abs(r['D'] - (-0.2)) < 0.04 and r['D_ci95'][1] < 0


def test_tobit_recovers_a_slope_under_censoring():
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 5, 400)
    y_true = -2.0 + 0.0 * x + rng.normal(0, 0.5, 400)
    lim = np.full(400, -2.2)
    cens = y_true < lim
    y = np.where(cens, lim, y_true)
    _, b, _, ok = te.tobit_slope(y, x, cens, lim)
    assert ok and abs(b) < 0.06
