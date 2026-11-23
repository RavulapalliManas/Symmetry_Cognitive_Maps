"""Known-answer tests of audit/value_link.py (written before any value-frequency number was computed)."""
import math

import numpy as np

from project7_retention.analysis.audit import timing as tm
from project7_retention.analysis.audit import timing_cohort as tco
from project7_retention.analysis.audit import timing_inherit as ti
from project7_retention.analysis.audit import value_link as vl


def setup(monkey, slope, fam_effect, fam_det_x=False, seed=0, n_w=24):
    rng = np.random.default_rng(seed)
    fams = ['fa', 'fb', 'fc']
    worlds = {}
    for i in range(n_w):
        f = fams[i % 3]
        lx = (-2.0 + fams.index(f) * 0.6) if fam_det_x else rng.uniform(-2.5, -0.2)
        worlds[f'w{i}'] = (f, lx)
    monkey.setattr(tm, 'predictors', lambda: {w: dict(delay=1.0, value=1e-4) for w in worlds})
    monkey.setattr(ti, 'families', lambda: {w: f for w, (f, _) in worlds.items()})
    vfrac = {w: dict(frac5=10 ** lx, mag5=1e-4, steps=97500) for w, (_, lx) in worlds.items()}
    rows = []
    for w, (f, lx) in worlds.items():
        for k in range(5):
            y = -2.0 + slope * lx + fam_effect * fams.index(f) + rng.normal(0, 0.05)
            rows.append(dict(world=w, experiment='Y3', real=dict(S=10 ** y, L=1e-5, S_star=10 ** y, below_limit=False),
                             planted={repr(s): dict(S_star=s * 0.5) for s in tco.REF_STRENGTHS}))
    return rows, vfrac


def test_a_within_family_relation_is_found(monkeypatch):
    r = vl.link(*setup(monkeypatch, 0.5, 0.3))
    assert r['primary']['spearman_rho'] > 0.5 and r['secondary_family']['ci95'][0] > 0
    assert r['secondary_family']['verdict'].startswith('frac5 relates')


def test_family_only_counts_against_and_family_determined_x_is_not_informative(monkeypatch):
    r = vl.link(*setup(monkeypatch, 0.0, 0.5))
    assert r['secondary_family']['verdict'].startswith('against')
    r2 = vl.link(*setup(monkeypatch, 0.5, 0.0, fam_det_x=True))
    assert r2['secondary_family']['verdict'].startswith('not informative')


def test_amendment5_outputs(monkeypatch):
    r = vl.link(*setup(monkeypatch, 0.5, 0.3))
    assert 'primary_inrange' in r and 'above_limit' in r and 'matched_check' in r
    assert r['above_limit']['family_sense']['ci95'][0] > 0
