"""Known-answer tests of audit/horizon_analysis.py."""
from scipy.stats import mannwhitneyu

from project7_retention.analysis.audit import horizon_analysis as ha


def rows(vals):
    return [dict(world=w, k=k, seed=s, rho=v) for w, d in vals.items() for k, xs in d.items() for s, v in enumerate(xs)]


def test_two_groups_equal_mann_whitney():
    a, b = [0.1, 0.3, 0.2], [0.4, 0.25, 0.6]
    null = ha.jt_null(a + b, [3, 3])
    j = ha.jt([a, b])
    p = sum(c for v, c in null.items() if v >= j) / sum(null.values())
    assert abs(p - mannwhitneyu(b, a, alternative='greater', method='exact').pvalue) < 1e-12


def test_perfect_order_is_significant_and_reverse_is_not():
    up = {'w': {1: [0.1, 0.11, 0.12], 5: [0.2, 0.21, 0.22], 20: [0.3, 0.31, 0.32]},
          'o': {1: [0.01, 0.02, 0.03], 5: [0.04, 0.05, 0.06], 20: [0.07, 0.08, 0.09]}}
    r = ha.stratified(rows(up))
    assert r['p_one_sided'] < 1e-5 and r['outcome'].startswith('value account supported')
    assert abs(r['per_world']['w']['p_one_sided'] - 1 / 1680) < 1e-12
    down = {w: {1: d[20], 5: d[5], 20: d[1]} for w, d in up.items()}
    assert ha.stratified(rows(down))['p_one_sided'] > 0.99
