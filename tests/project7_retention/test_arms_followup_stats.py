"""Known-answer tests of the workstream M statistics and verdict rules (planted rise, planted null, floor)."""
import numpy as np

from project7_retention.analysis.arms_followup import aggregate as A
from project7_retention.analysis.arms_followup import stats as S

RULES = dict(min_effect_rho4=0.1, min_effect_halflife_ratio_log=0.1823,
             sets={'l4_cue_lag_refractory_L8': ['last_room:lag_moved'], 'rooms_translation': ['derived_m4']})
ORDER = ['aux_w0', 'aux_w0.01', 'aux_w0.1', 'aux_w1']


def recs(slope, noise=0.01, base=0.2, seeds=range(20, 25), sets=('last_room:lag_moved',)):
    rng = np.random.default_rng(0)
    out = []
    for i, a in enumerate(ORDER):
        for s in seeds:
            r = dict(experiment='M3', tag='l4_cue_lag_refractory_L8', arm=a, seed=s, hidden=500)
            for k in sets:
                r[f'rho4__{k}'] = base + slope * i + rng.normal(0, noise)
                r[f'hl__{k}'] = 1.0 + 10 * slope * i
            out.append(r)
    return out


def test_t_interval_and_pairing():
    t = S.t_interval([1, 2, 3, 4, 5])
    assert t['n'] == 5 and abs(t['mean'] - 3) < 1e-12 and t['lo'] < 3 < t['hi']
    d = S.paired_difference({1: 1.0, 2: 2.0, 3: 5.0}, {1: 0.5, 2: 1.0})
    assert d['n'] == 2 and abs(d['mean'] - 0.75) < 1e-12              # seed 3 is not paired


def test_planted_rise_is_confirmed_and_null_fails():
    rise = A.verdict_M3(recs(0.1), 'l4_cue_lag_refractory_L8', RULES, {})
    assert rise['verdict'] == 'confirmed'
    null = A.verdict_M3(recs(0.0), 'l4_cue_lag_refractory_L8', RULES, {})
    assert null['verdict'] == 'failed'
    drop = A.verdict_M3(recs(-0.1, base=0.5), 'l4_cue_lag_refractory_L8', RULES, {})
    assert drop['verdict'] == 'failed'


def test_floor_gives_not_testable():
    v = A.verdict_M3(recs(0.001, base=0.01), 'l4_cue_lag_refractory_L8', RULES, {'l4_cue_lag_refractory_L8': 0.128})
    assert v['verdict'].startswith('not testable')


def test_m7_gap_and_fold():
    rows = []
    for h in (250, 500, 1000):
        for s in range(20, 25):
            rows.append(dict(experiment='M7', tag='rooms_translation', hidden=h, seed=s, arm=f'h{h}_report_w1',
                             **{'rho4__derived_m4': 0.8 + 0.01 * s % 3}))
            rows.append(dict(experiment='M7', tag='rooms_translation', hidden=h, seed=s, arm=f'h{h}_report_w0',
                             **{'rho4__derived_m4': 0.05 + 0.01 * (s % 3), 's0_rho4__derived_m4': 0.02}))
    v = A.verdict_M7(rows, 'rooms_translation', RULES)
    assert v['verdict'] == 'confirmed' and all(x['report_keeps'] and x['prediction_only_folds'] for x in v['sizes'].values())
    for r in rows:                                                    # capacity closes the gap at 1000 units
        if r['hidden'] == 1000 and r['arm'].endswith('w0'):
            r['rho4__derived_m4'] = 0.78
    assert A.verdict_M7(rows, 'rooms_translation', RULES)['verdict'] == 'failed'


def test_half_life_rank_scale():
    assert S.half_life_value(float('nan')) == 0.0 and S.half_life_value(float('inf')) == 1e6 and S.half_life_value(3.5) == 3.5


def test_null_half_life_is_read_from_the_curve():
    never = dict(half_life=None, curve=[dict(rho_net_logit=None), dict(rho_net_logit=0.99), dict(rho_net_logit=0.9)])
    gone = dict(half_life=None, curve=[dict(rho_net_logit=0.2), dict(rho_net_logit=0.1)])
    assert A.half_life_of(never) == float('inf') and np.isnan(A.half_life_of(gone)) and A.half_life_of(dict(half_life=3.5)) == 3.5
