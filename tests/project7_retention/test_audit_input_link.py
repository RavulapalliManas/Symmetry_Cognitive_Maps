"""Known-answer tests of audit/input_link.py (written before the full-path readouts were computed)."""
import numpy as np

from project7_retention.analysis.audit import input_link as il
from project7_retention.analysis.audit import timing as tm
from project7_retention.analysis.audit import timing_cohort as tco
from project7_retention.analysis.audit import timing_inherit as ti


def setup(monkey, relation):
    rng = np.random.default_rng(0)
    worlds = {}
    for i in range(20):
        f = ['A2', 'wall', 'floor', 'odour'][i % 4]
        lx = rng.uniform(-3, -1)
        worlds[f'w{i}'] = (f, lx)
    monkey.setattr(tm, 'predictors', lambda: {w: dict(delay=1.0) for w in worlds})
    monkey.setattr(ti, 'families', lambda: {w: f for w, (f, _) in worlds.items()})
    inp = {w: dict(experiment='A2' if f == 'A2' else 'Y3', n_paths=400,
                   input={'obs_k1': dict(S=10 ** lx, L=10 ** -2.5, S_star=max(10 ** lx, 10 ** -2.5), below_limit=lx < -2.5)})
           for w, (f, lx) in worlds.items()}
    rows = []
    for w, (f, lx) in worlds.items():
        for k in range(5):
            on = (lx > -2.0) if relation else (rng.random() < 0.5)
            y = -1.5 if on else -3.0
            rows.append(dict(world=w, experiment=inp[w]['experiment'],
                             real=dict(S=10 ** y, L=1e-4, S_star=10 ** y, below_limit=False),
                             planted={repr(s): dict(S_star=s * 0.5) for s in tco.REF_STRENGTHS}))
    return rows, inp


def test_relation_found(monkeypatch):
    r = il.link(*setup(monkeypatch, True))
    assert r['spearman']['rho'] > 0.5 and r['spearman']['p_one_sided_perm'] < 0.05


def test_null_counts_against(monkeypatch):
    r = il.link(*setup(monkeypatch, False))
    assert r['verdict'].startswith('against')
