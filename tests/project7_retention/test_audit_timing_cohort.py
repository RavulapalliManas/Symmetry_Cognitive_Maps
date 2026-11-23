"""Known-answer tests of audit/timing_cohort.py (written before the cohort registration and before any cohort network
or the exploratory original-seed analysis was computed)."""
import math

import numpy as np

from project7_retention.analysis.audit import timing as tm
from project7_retention.analysis.audit import timing_clean as tc
from project7_retention.analysis.audit import timing_cohort as tco
from tests.project7_retention.test_audit_repchange import noise, world


def test_chunked_variance_equals_the_float64_copy():
    X = np.random.default_rng(0).normal(3, 2, (45_001, 7)).astype(np.float32)
    assert abs(tco.tot_var(X) - float(X.astype(np.float64).var(0).sum())) < 1e-9 * float(X.var(0).sum())


def test_clean_strengths_equal_timing_clean():
    w = world(14)
    X0 = (w['pos'][w['grp']] + w['dA'] + noise(w)).astype(np.float32)
    lab = w['cls'] % 2
    a = tco.clean_strengths(X0, lab, w['cls'], w['grp_of_cls'], w['path'], w['n_cls'])
    b = tc.clean_run(X0, lab, w['cls'], w['grp_of_cls'], w['path'], w['n_cls'], strengths=tco.REF_STRENGTHS)
    assert a['projection_dim'] == b['projection_dim']
    for s in map(repr, tco.REF_STRENGTHS):
        for k in ('S', 'L'):
            assert math.isclose(a['planted'][s][k], b['planted'][s][k], rel_tol=1e-6)


def fake(true_effect, bias=-0.09, n_worlds=30, seed=0, monkey=None, n_low=0):
    rng = np.random.default_rng(seed)
    delays = {f'w{i}': float(d) for i, d in enumerate(rng.uniform(0, 30, n_worlds))}
    monkey.setattr(tm, 'predictors', lambda: {w: dict(delay=d) for w, d in delays.items()})
    rows = []
    for w, d in delays.items():
        x = math.log2(1 + d)
        for k in range(5):
            planted = {repr(s): dict(S_star=10 ** (math.log10(s) + bias * x + rng.normal(0, 0.03)))
                       for s in tco.REF_STRENGTHS}
            y = -1.0 + bias * x + true_effect * x + rng.normal(0, 0.05)
            if k < n_low:
                y = -4.0                                    # above its limit but below the planted range
            rows.append(dict(world=w, seed=k, planted=planted,
                             real=dict(S=10 ** y, L=1e-6, S_star=10 ** y, below_limit=False)))
    return rows


def test_out_of_range_networks_are_excluded(monkeypatch):
    r = tco.endstate_inrange(fake(0.0, monkey=monkeypatch, n_low=1), n_boot=50)
    assert r['n_below_range'] == 30 and r['n_in_range'] == 120 and r['n_above_range'] == 0
    assert abs(r['b_real'] - (-0.09)) < 0.03 and abs(r['D']) < 0.03


def test_bias_alone_gives_no_effect_over_replicates(monkeypatch):
    """A single draw's interval excludes 0 about 1 time in 10 (first version of this test failed on seed 0 with
    D -0.0070 [-0.0129, -0.0021]; 40 null replicates: mean D -0.0004, SD 0.0039, coverage 36 of 40)."""
    D, cover = [], 0
    for seed in range(20):
        r = tco.endstate_inrange(fake(0.0, monkey=monkeypatch, seed=seed), n_boot=200)
        D.append(r['D'])
        cover += r['D_ci95'][0] < 0 < r['D_ci95'][1]
    assert abs(np.mean(D)) < 0.003 and cover >= 15


def test_equals_timing_endstate_when_every_network_is_in_range(monkeypatch):
    from project7_retention.analysis.audit import timing_endstate as te
    from project7_retention.analysis.audit import timing_floor as tf
    rows = fake(0.0, monkey=monkeypatch, seed=3)
    a = tco.endstate_inrange(rows, n_boot=100)
    monkeypatch.setattr(te, 'LOGS', np.log10(np.array(tco.REF_STRENGTHS)))
    monkeypatch.setattr(tf, 'STRENGTHS', tco.REF_STRENGTHS)
    b = te.endstate([dict(r, planted={str(s): r['planted'][repr(s)] for s in tco.REF_STRENGTHS}) for r in rows], n_boot=100)
    assert a['n_in_range'] == b['n_above'] and a['D'] == b['D'] and a['D_ci95'] == b['D_ci95']


def test_a_true_effect_survives(monkeypatch):
    r = tco.endstate_inrange(fake(-0.1, monkey=monkeypatch), n_boot=300)
    assert abs(r['D'] - (-0.1)) < 0.03 and r['D_ci95'][1] < 0


def test_reference_strengths_are_the_validated_ones():
    assert tco.REF_STRENGTHS == tuple(tc.STRENGTHS[3:]) and len(tco.REF_STRENGTHS) == 5
    assert sum(len(v) for v in tco.WORLDS.values()) == 36


def fake_below(effect, n_worlds=30, seed=0, monkey=None):
    """Planted reference as fake(); real codes in range, except a fraction pushed below the limit that rises with
    delay at logit slope `effect` per unit of log2(1 + delay)."""
    rows = fake(0.0, n_worlds=n_worlds, seed=seed, monkey=monkey)
    rng = np.random.default_rng(seed + 100)
    P = tm.predictors()
    for r in rows:
        x = math.log2(1 + P[r['world']]['delay'])
        r['experiment'] = 'Y3' if int(r['world'][1:]) % 2 else 'S2'
        if rng.random() < 1 / (1 + math.exp(-(-1.5 + effect * x))):
            r['real'] = dict(S=1e-7, L=1e-6, S_star=1e-6, below_limit=True)
    return rows


def test_below_range_fraction_detects_a_rise_with_delay(monkeypatch):
    r = tco.below_range_logistic(fake_below(0.8, monkey=monkeypatch))
    assert r['ci95'][0] > 0 and abs(r['slope'] - 0.8) < 0.4
    f = tco.below_range_logistic(fake_below(0.8, monkey=monkeypatch), experiments=('Y3',))
    assert f['n'] == 75 and f['slope'] > 0


def test_below_range_fraction_null(monkeypatch):
    cover = 0
    for seed in range(20):
        r = tco.below_range_logistic(fake_below(0.0, monkey=monkeypatch, seed=seed))
        cover += r['ci95'][0] < 0 < r['ci95'][1]
    assert cover >= 15


def test_below_range_counts_networks_under_the_floor(monkeypatch):
    rows = fake(0.0, monkey=monkeypatch, n_low=1)
    for r in rows:
        r['experiment'] = 'Y3'
    r = tco.below_range_logistic(rows)
    assert r['n_below'] == 30 and r['n'] == 150


def test_firth_equals_the_half_count_correction_for_one_binary_covariate():
    a, b, c, d = 12, 3, 0, 9                     # x=1: 12 events, 3 non-events; x=0: 0 events, 9 non-events (separated)
    y = np.r_[np.ones(a), np.zeros(b), np.ones(c), np.zeros(d)]
    x = np.r_[np.ones(a + b), np.zeros(c + d)]
    beta, _ = tco.firth_fit(y, np.column_stack([np.ones(len(x)), x]))
    assert abs(beta[1] - math.log((a + .5) * (d + .5) / ((b + .5) * (c + .5)))) < 1e-6
    _, ci = tco.firth_profile_ci(y, np.column_stack([np.ones(len(x)), x]))
    assert np.isfinite(ci).all() and ci[0] > 0


def test_firth_is_close_to_the_mle_without_separation():
    import statsmodels.api as sm
    rng = np.random.default_rng(1)
    x = rng.normal(size=4000)
    y = (rng.random(4000) < 1 / (1 + np.exp(-(0.3 + 0.8 * x)))).astype(float)
    X = np.column_stack([np.ones(4000), x])
    assert abs(tco.firth_fit(y, X)[0][1] - sm.Logit(y, X).fit(disp=0).params[1]) < 0.01


def step_rows(kind, monkey, n_worlds=60, seed=0):
    """kind 'step': below w.p. 0 at delay <= 5 and 0.8 above (flat); kind 'graded': logit slope 1.5 in log2(1 + d)."""
    rng = np.random.default_rng(seed)
    delays = {f'w{i}': float(v) for i, v in enumerate(np.r_[rng.uniform(0, 5, n_worlds // 3),
                                                           rng.uniform(7, 40, n_worlds - n_worlds // 3)])}
    monkey.setattr(tm, 'predictors', lambda: {w: dict(delay=v) for w, v in delays.items()})
    rows = []
    for w, v in delays.items():
        x = math.log2(1 + v)
        p = (0.0 if v <= 5 else 0.8) if kind == 'step' else 1 / (1 + math.exp(-(-4.5 + 1.5 * x)))
        for k in range(5):
            planted = {repr(s): dict(S_star=s * 0.5) for s in tco.REF_STRENGTHS}
            low = rng.random() < p
            real = dict(S=1e-7, L=1e-6, S_star=1e-6, below_limit=True) if low else dict(S=0.05, L=1e-4, S_star=0.05,
                                                                                       below_limit=False)
            rows.append(dict(world=w, experiment='Y3', seed=k, planted=planted, real=real))
    return rows


def test_model_comparison_prefers_the_step_for_step_data_and_delay_for_graded_data(monkeypatch):
    assert tco.hold_model_comparison(step_rows('step', monkeypatch))['delta_aic_continuous_minus_indicator'] > 2
    assert tco.hold_model_comparison(step_rows('graded', monkeypatch))['delta_aic_continuous_minus_indicator'] < -2


def test_long_hold_equivalence_for_flat_and_graded_data(monkeypatch):
    r = tco.long_hold_equivalence(step_rows('step', monkeypatch, n_worlds=120))
    assert r['outcome'].startswith('equivalent')
    g = tco.long_hold_equivalence(step_rows('graded', monkeypatch))
    assert g['outcome'].startswith('graded')


def test_firth_profile_survives_far_fixed_slopes():
    """Regression (22 Nov 2026): on the original-seed long-hold data (125 networks, 103 below, x 2.8-5.3) the profile
    at a fixed slope of -2 started from intercept 0, accepted a failed line search and raised a singular matrix."""
    x = np.repeat(np.linspace(2.8, 5.3, 25), 5)
    y = np.ones(125)
    y[[0, 1, 2, 3, 4, 60, 61, 110, 111, 112, 113, 114, 120, 121, 122, 123, 124, 40, 41, 80, 81, 82]] = 0
    X = np.column_stack([np.ones(125), x])
    for b in (-8, -4, -2, 2, 8):
        _, pl = tco.firth_fit(y, X, fixed=(1, b))
        assert np.isfinite(pl)
    b, ci = tco.firth_profile_ci(y, X)
    assert ci[0] < b < ci[1] and np.isfinite(ci).all()
