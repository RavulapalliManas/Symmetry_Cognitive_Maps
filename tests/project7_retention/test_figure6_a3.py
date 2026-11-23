"""Known-answer tests for the A3 statistics of figure 6 (analysis/figure6_a3.py)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from project7_retention.analysis import figure6 as f6
from project7_retention.analysis import figure6_a3 as a3
from project7_retention.policies import RandomWalk
from project7_retention.pomdp import layouts


def _paths(extend=5, n=12, T=600):
    w = layouts.make('cue_delay_track', extend=extend)
    st, ac = w.sample_paths(RandomWalk(), n, T, 1)
    return w, st, ac


def test_shared_and_last_grey_bins():
    assert a3.last_grey_bin(0) == 12 and a3.last_grey_bin(5) == 17
    sb = a3.shared_bins(0)
    assert 12 in sb and not set(range(6, 10)) & set(sb) and 14 not in sb and 19 not in sb


def test_position_only_population_repeats_fully():
    w, st, _ = _paths()
    L = w.N // 2
    h = np.eye(L, dtype=np.float32)[st // 2]                        # one unit per bin, blind to the trial type
    maps, visits, signed = a3.state_maps(w, [(0, st, h)])
    m = a3.a3_measures(maps, 5)
    assert not signed and visits.min() > 0
    assert m['repetition'] == pytest.approx(1.0) and m['pv_last_grey'] == pytest.approx(1.0)


def test_type_conjunctive_population_does_not_repeat():
    w, st, _ = _paths()
    h = np.eye(w.N, dtype=np.float32)[st]                           # one unit per (bin, type)
    m = a3.a3_measures(a3.state_maps(w, [(0, st, h)])[0], 5)
    assert m['repetition'] == pytest.approx(0.0) and m['pv_last_grey'] < 0


def test_mixed_population_known_fraction():
    w, st, _ = _paths()
    L = w.N // 2
    h = np.concatenate([np.eye(L, dtype=np.float32)[st // 2], np.eye(w.N, dtype=np.float32)[st]], -1)
    m = a3.a3_measures(a3.state_maps(w, [(0, st, h)])[0], 5)
    # shared bins B: B position units with r = 1, 2B conjunctive units with r = 0; other units are inactive there
    assert m['repetition'] == pytest.approx(1 / 3)


def test_perm_spearman_positive_and_null():
    rng = np.random.default_rng(0)
    x = np.repeat([0, 5, 10, 20], 5)
    pos = a3.perm_spearman(x, x + 0.1 * rng.standard_normal(20), n_perm=999)
    assert pos['rho'] > 0.9 and pos['perm_p_one_sided_positive'] <= 0.002
    null = a3.perm_spearman(x, rng.standard_normal(20), n_perm=999)
    assert null['perm_p_one_sided_positive'] > 0.01 or null['perm_p_one_sided_negative'] > 0.01


def test_collect_a3_on_a_fake_mirror(tmp_path, monkeypatch):
    import torch
    from project7_retention.training import bridge
    world, _ = f6.world_of('A3', 'cue_delay_5')
    core = f6.untrained_core(world, 2)
    lay = bridge.layout(world)
    d = tmp_path / 'mirror' / 'runs' / 'A3' / 'abc' / 'seed_2'
    d.mkdir(parents=True)
    for step in ('final', '0'):
        torch.save({'model': core.state_dict()}, d / f'ckpt_{step}.pt')
    (d / 'config.json').write_text(json.dumps(dict(spec_hash=world.spec_hash(), seed=2, k=5, hidden=500,
                                                   policy='random_walk',
                                                   layout=dict(obs=[dict(width=lay.obs_dim)], act=[dict(width=lay.act_dim)]))))
    monkeypatch.setattr(f6, 'held_out_paths', lambda w, policy='random_walk', n=6, T=300:
                        w.sample_paths(RandomWalk(), 6, 300, 0))
    out = tmp_path / 'net'
    out.mkdir()
    w1 = a3.collect([tmp_path / 'mirror'], out)
    assert sorted(p.split('/')[-1] for p in w1) == ['A3_cue_delay_5_seed2_0.json', 'A3_cue_delay_5_seed2_final.json']
    r = json.load(open(out / 'A3_cue_delay_5_seed2_final.json'))
    assert r['measures']['extend'] == 5 and r['measures']['last_grey_bin'] == 17
    assert a3.collect([tmp_path / 'mirror'], out) == []
