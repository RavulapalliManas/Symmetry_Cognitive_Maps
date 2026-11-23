"""Known-answer tests of audit/timing_strength.py (written before any strength run)."""
import math

import numpy as np

from project7_retention.analysis.audit import repchange as rc
from project7_retention.analysis.audit import timing_strength as ts
from tests.project7_retention.test_audit_repchange import noise, world


def test_strength_recovers_a_planted_energy_fraction():
    w = world(12)
    X0 = (w['pos'][w['grp']] + noise(w)).astype(np.float64)
    tot = float(X0.var(0).sum())
    rng = np.random.default_rng(0)
    u = rng.standard_normal((2, X0.shape[1]))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    lab = w['cls'] % 2
    a = math.sqrt(0.02 * tot)
    XT = X0 + a * u[lab]
    m = rc.distinction_measures(X0, XT, w['cls'], w['grp_of_cls'], w['path'], w['n_cls'])
    s = ts.strength(m, float(XT.var(0).sum()))
    # residual of a two-label code within a group: a (u_l - mean) -> energy a^2 |u0 - u1|^2 / 4 per class
    expect = a ** 2 * np.sum((u[0] - u[1]) ** 2) / 4 / float(XT.var(0).sum())
    assert not s['below_limit'] and abs(s['S'] / expect - 1) < 0.15


def test_no_code_is_below_the_limit_and_substituted():
    w = world(13)
    X0 = (w['pos'][w['grp']] + noise(w)).astype(np.float64)
    XT = X0 + noise(w)
    m = rc.distinction_measures(X0, XT, w['cls'], w['grp_of_cls'], w['path'], w['n_cls'])
    s = ts.strength(m, float(XT.var(0).sum()))
    assert s['below_limit'] and s['S_star'] == s['L'] > 0


def test_clustered_slope_null_and_known():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(30), 5)
    x = np.repeat(rng.uniform(0, 5, 30), 5)
    y0 = rng.standard_normal(150) * 0.2 + np.repeat(rng.standard_normal(30) * 0.1, 5)
    n = ts.clustered_slope(y0, x, g)
    assert n['ci95'][0] < 0 < n['ci95'][1]
    k = ts.clustered_slope(y0 - 0.3 * x, x, g)
    assert k['ci95'][0] < -0.3 < k['ci95'][1] and k['ci95'][1] < 0
