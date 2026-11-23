"""Known-answer tests of audit/timing_amend.py nested LR tests (written before any timing quantity)."""
import math

import numpy as np

from project7_retention.analysis.audit import timing_amend as ta


def data(effect_key, n=400, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        x = {k: rng.standard_normal() for k in ('value', 'delay', 'bound', 'G0', 'E_total', 'E_dist')}
        t = rng.exponential(1 / math.exp(1.0 * x[effect_key]))
        c = 2.0
        out.append(dict(world=f'w{i % 40}', figure='fig4', dur=min(t, c), event=int(t < c), x=x))
    return out


def test_nested_lr_finds_the_block_that_carries_the_hazard_in_both_orders():
    d = data('value')
    fwd = {r['added']: r['p'] for r in ta.nested(d, ta.FORWARD)}
    rev = {r['added']: r['p'] for r in ta.nested(d, ta.FORWARD[::-1])}
    assert fwd['economics'] < 1e-6 and rev['economics'] < 1e-6
    assert fwd['base'] > 0.01 and fwd['inputs'] > 0.01


def test_nested_lr_null():
    d = data('value', seed=1)
    rng = np.random.default_rng(2)
    for r in d:
        r['x']['value'] = rng.standard_normal()      # value no longer related to the hazard
    p = {r['added']: r['p'] for r in ta.nested(d, ta.FORWARD)}
    assert min(p.values()) > 0.001
