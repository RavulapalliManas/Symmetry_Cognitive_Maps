"""Known-answer tests of audit/inherit_gain.py (written before any gain network is trained)."""
import itertools

import numpy as np

from project7_retention.analysis.audit import inherit_gain as ig


def test_one_stratum_matches_brute_force():
    y = np.array([3.0, 2.5, 2.9, 1.0, 1.2, 0.8, 2.0, 1.1])
    grp = np.array([1, 1, 1, 0, 0, 0, 1, 0])
    obs, p, n = ig.stratified_exact_diff(y, grp, ['a'] * 8)
    vals = [y[list(c)].mean() - np.delete(y, list(c)).mean() for c in itertools.combinations(range(8), 4)]
    assert n == 70 and abs(obs - (y[grp == 1].mean() - y[grp == 0].mean())) < 1e-12
    assert abs(p - np.mean(np.array(vals) >= obs - 1e-12)) < 1e-12


def rows(effect_S, effect_F, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for w in ('odour', 'wall'):
        for g in (0.5, 1.0, 2.0):
            for s in range(5):
                meas = g == 0.5 or (g == 1.0 and s < (4 if w == 'odour' else 3))
                S0 = 10 ** (-2.45 if meas else -2.75)
                out.append(dict(world=w, gain=g, seed=20 + s,
                                step0=dict(S=S0, L=10 ** -2.6, S_star=max(S0, 10 ** -2.6), below_limit=not meas),
                                final=dict(S=10 ** (-2.5 + effect_S * meas + rng.normal(0, 0.03)), L=1e-4,
                                           S_star=10 ** (-2.5 + effect_S * meas + rng.normal(0, 0.03)), below_limit=False),
                                F_final=0.4 + effect_F * meas + rng.normal(0, 0.03), F_step0=0.0))
    return out


def test_inheritance_on_both_outcomes_is_confirmed():
    r = ig.analyze(rows(0.3, 0.3))
    assert r['coprimary']['log10_S_final']['confirmed'] and r['coprimary']['F_final']['confirmed']
    assert r['coprimary']['F_final']['n_reassignments'] == 252 ** 2
    assert r['secondary_gain1']['F_final']['n_reassignments'] == 50
    assert r['outcome'].startswith('inheritance supported')


def test_null_and_s_only():
    assert ig.analyze(rows(0.0, 0.0))['outcome'].startswith('inheritance prediction not confirmed')
    assert ig.analyze(rows(0.3, 0.0))['outcome'].startswith('S* only')
