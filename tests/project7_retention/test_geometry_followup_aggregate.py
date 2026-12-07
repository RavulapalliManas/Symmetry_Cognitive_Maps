"""Aggregation rules of the geometry follow-up (geometry_followup/aggregate.py) on planted per-network records.
No network and no world. A correlation produced only by family offsets must fail the within-family bar."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from project7_retention.analysis.geometry_followup import aggregate as ag


def _rec(i, exp, tag, family, seed, step, r2, part, shuf=0.0, spec='h', n_steps=80000):
    return dict(id=f'{exp}__{tag}__seed{seed}__{step}', exp=exp, tag=tag, family=family, seed=seed, step=step, spec_hash=spec + tag,
                n_steps=n_steps, policy='random_walk', g7={'r2_alpha100': r2, 'r2_shuffled_alpha100': shuf, 'r2_alpha10': r2,
                                                           'r2_alpha1000': r2, 'n_states': 400, 'n_goals': 20},
                partial={'pred_agg5|controls': part, 'visual|pred_k5,others': 0.0})


def _population(within_slope, between=True, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for f, (r0, p0) in enumerate([(0.2, 0.1), (0.5, 0.3), (0.8, 0.5), (0.35, 0.2)]):   # family offsets rise together
        if not between:
            r0, p0 = 0.5, 0.3
        for c in range(6):
            for s in range(5):
                p = p0 + rng.normal() * 0.05
                r = r0 + within_slope * (p - p0) + rng.normal() * 0.02
                parts.append(_rec(0, 'G4', f'fam{f}_c{c}', f'fam{f}', 20 + s, 'final', r, p, shuf=rng.normal() * 0.01))
                parts.append(_rec(0, 'G4', f'fam{f}_c{c}', f'fam{f}', 20 + s, '0', r - 0.1 + rng.normal() * 0.02, p - 0.05, shuf=0.0))
    return parts


def test_g7_survives_when_the_dependence_holds_inside_families(tmp_path):
    res = ag.g7_summary(_population(1.5), [], tmp_path)
    b = res['bars']
    assert res['registered_trained']['rho'] > 0.8
    assert b['A_trained_rho_positive_interval_excludes_0'] and b['B_two_thirds_of_families_positive']
    assert res['families_positive'] == 4 and res['n_trained'] == 120


def test_g7_fails_the_family_bar_when_only_family_offsets_correlate(tmp_path):
    res = ag.g7_summary(_population(0.0), [], tmp_path)                    # within-family slope zero
    assert res['registered_trained']['rho'] > 0.5                          # the pooled number is high
    assert res['families_positive'] <= 2 and not res['bars']['B_two_thirds_of_families_positive'] and not res['bars']['survives']


def test_g7_dedupes_the_same_network_trained_under_two_files(tmp_path):
    a = _rec(0, 'G4', 'x', 'arena', 20, 'final', 0.5, 0.2, spec='same')
    b = dict(a, id='Y1__y__seed20__final', exp='Y1', tag='y')
    kept, dropped = ag.dedupe([a, dict(b, spec_hash=a['spec_hash'])])
    assert len(kept) == 1 and dropped == [b['id']]
    c = dict(b, spec_hash=a['spec_hash'], g7=dict(a['g7'], r2_alpha100=0.6))
    assert len(ag.dedupe([a, c])[0]) == 2                                   # differing values are kept


def test_y2_rule_matches_symmetry_part1():
    pm = dict(r2=0.9, r2_identity=0.5, r2_random=0.0, n_near_minus1=2)
    assert ag.y2_pass('equivariant', pm) and not ag.y2_pass('invariant', pm)
    pm2 = dict(r2=0.9, r2_identity=0.85, r2_random=0.0, n_near_minus1=0)
    assert ag.y2_pass('invariant', pm2) and not ag.y2_pass('equivariant', pm2)
    assert ag.y1_pass(dict(groups=dict(quotient=[0, 1]), F_q=0.6, off_quotient=0.05))[0]
    assert not ag.y1_pass(dict(groups=dict(quotient=[0, 1]), F_q=0.4, off_quotient=0.05))[0]
    assert ag.y1_pass(dict(groups=dict(quotient=[0]), F_q=float('nan'), off_quotient=0.05))[0]
