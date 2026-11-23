"""The information sheet (project7_retention/analysis/info_sheet.py).

1. On the translated rooms (small n): every section is present; fields that are not built carry
   the string 'not built'; the filter of derived.trace reproduces the oracle's bound for every
   named latent; the random walk has zero policy leakage; the sheet is never overwritten.
   The retrospective secondary lag of `side` equals the oracle's forward secondary lag at every
   step where both exist; n_retro limits the retrospective part to the first paths.
2. The flag rule on hand-made quantities (information without value, value without information).
3. The cell map of a field is the mean over visits.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from project7_retention.analysis import info_sheet as ish


@pytest.fixture(scope='module')
def rooms_sheet():
    from project7_retention.pomdp import layouts
    w = layouts.make('rooms', mode='translation', side=6)
    return w, ish.sheet(w, n=12, T=80, seed=0, tag='test_rooms')


def test_sheet_sections(rooms_sheet, tmp_path):
    w, doc = rooms_sheet
    for key in ('distinctions', 'quantities', 'fields', 'movement', 'scene', 'flags', 'settings'):
        assert key in doc
    assert doc['pdf'] == ish.NOT_BUILT and doc['task_value'] == ish.NOT_BUILT
    assert all(v == ish.NOT_BUILT for v in doc['scene'].values())
    assert doc['flags']['predictable_fraction_outside_band'] == ish.NOT_BUILT
    assert doc['movement']['scan_rate'] == ish.NOT_BUILT
    assert set(doc['quantities']) == set(w.latents) | {'derived_m1', 'derived_m4'}
    for name in w.latents:
        assert doc['quantities'][name]['bound_filter_max_abs_diff'] < 1e-10
        assert set(doc['quantities'][name]['value']) == {str(k) for k in ish.KS}
    assert doc['flags']['policy_leakage']['flag'] is False and doc['flags']['policy_leakage']['max_nats'] == 0.0
    for name in ('derived_m1', 'side'):
        q = doc['quantities'][name]
        for k in ish.PAYOFF_KS:
            assert set(q['delay_retrospective'][f'payoff_k{k}']) >= {'discriminating', 'moved'}
    path = ish.write(doc, tmp_path)
    assert path.name == f'{w.spec_hash()}.json'
    json.loads(path.read_text())
    with pytest.raises(FileExistsError):
        ish.write(doc, tmp_path)


def test_retro_secondary_equals_forward_on_side(rooms_sheet):
    w, doc = rooms_sheet
    c = doc['quantities']['side']['retro_vs_forward_secondary']
    assert c['n_both'] > 0 and c['frac_equal'] == 1.0


def test_n_retro_limits_the_retrospective_paths():
    from project7_retention.pomdp import layouts
    w = layouts.make('rooms', mode='translation', side=6)
    doc = ish.sheet(w, n=8, T=60, seed=0, n_retro=3)
    assert doc['n_retro'] == 3
    assert doc['fields']['derived_m1']['n_paths_iota'] == 3 and doc['fields']['position']['n_paths_iota'] == 8
    assert doc['quantities']['side']['retro_vs_forward_secondary']['n_paths'] == 3
    full = ish.sheet(w, n=8, T=60, seed=0)
    for name in w.latents:       # the named quantities do not depend on n_retro
        assert doc['quantities'][name]['bound'] == full['quantities'][name]['bound']


def test_flag_rule():
    q = lambda wb, wc, v5, twin=10: dict(within_bound=dict(mean=wb), within_chance=dict(mean=wc),   # noqa: E731
                                         n_twin_steps=twin, value={str(ish.HORIZON): dict(mean=v5)})
    quantities = {'position': q(0.9, 0.1, 1e-4), 'a': q(0.9, 0.5, 0.0), 'b': q(0.5, 0.5, 1e-6),
                  'c': q(0.9, 0.5, 1e-6), 'd': q(0.5, 0.5, 0.0)}

    c = {'base_world': type('W', (), {'params': {}, 'channels': {}})(), 'leakage': np.zeros((2, 2))}
    f = ish.flags(c, quantities)['per_distinction']
    assert f['a']['information_without_value'] and not f['a']['value_without_information']
    assert f['b']['value_without_information'] and not f['b']['information_without_value']
    assert not f['c']['information_without_value'] and not f['c']['value_without_information']
    assert not f['d']['information_without_value'] and not f['d']['value_without_information']


def test_cells_mean_over_visits():
    class W:
        pose = np.array([[1, 1, 0], [1, 1, 1], [2, 1, 0]])
    states = np.array([[0, 1, 2, 2]])
    field = np.array([[1.0, 3.0, 5.0, 7.0]])
    cells = {(c, r): (n, m) for c, r, n, m in ish._cells(W, states, field)}
    assert cells == {(1, 1): (2, 2.0), (2, 1): (2, 6.0)}
