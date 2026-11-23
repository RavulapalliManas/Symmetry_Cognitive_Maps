"""Known-answer tests of audit/timing_inherit.py (written before any inheritance number was computed)."""
import math

import numpy as np

from project7_retention.analysis.audit import timing as tm
from project7_retention.analysis.audit import timing_cohort as tco
from project7_retention.analysis.audit import timing_inherit as ti


def rows_for(kind, monkey, n_worlds=40, seed=0):
    rng = np.random.default_rng(seed)
    fams = ['fa', 'fb', 'fc', 'fd']
    worlds = {f'w{i}': (float(rng.uniform(0, 30)), fams[i % 4]) for i in range(n_worlds)}
    monkey.setattr(tm, 'predictors', lambda: {w: dict(delay=d) for w, (d, _) in worlds.items()})
    monkey.setattr(ti, 'families', lambda: {w: f for w, (_, f) in worlds.items()})
    rows = []
    for w, (d, f) in worlds.items():
        for k in range(5):
            s0 = rng.normal(-2.5 + (0.6 if f in ('fa', 'fb') else 0), 0.5)
            if kind == 'inherit':
                low = s0 < -2.4 + rng.normal(0, 0.2)
            else:                                            # family only: within a family every network is the same
                low = f in ('fc', 'fd')
            real = (dict(S=1e-7, L=1e-6, S_star=1e-6, below_limit=True) if low else
                    dict(S=0.05, L=1e-4, S_star=0.05, below_limit=False))
            rows.append(dict(world=w, experiment='Y3', real=real,
                             planted={repr(s): dict(S_star=s * 0.5) for s in tco.REF_STRENGTHS},
                             step0=dict(S_star=10 ** s0, below_limit=s0 < -2.5)))
    return rows


def test_inheritance_is_detected_within_family(monkeypatch):
    r = ti.inheritance(rows_for('inherit', monkeypatch))
    assert r['models']['M3_s0_family']['s0_profile_ci95'][1] < 0 and r['outcome'].startswith('consistent')


def test_family_only_counts_against_inheritance(monkeypatch):
    r = ti.inheritance(rows_for('family', monkeypatch))
    assert r['models']['M1_s0']['s0_profile_ci95'][1] < 0            # s0 differs between families
    assert r['outcome'].startswith('against')
