"""Known-answer tests for project7_retention/analysis/regions/measures.py: each measure recovers a planted answer
on a synthetic W-track session and returns the null on shuffled or answer-free data."""
from __future__ import annotations

import numpy as np
import pytest

from project7_retention.analysis.regions import measures as M


@pytest.fixture(scope='module')
def planted():
    s = M.synth_session(seed=1, n_units=60, n_trials=80, splitter_frac=0.5, repeat_frac=0.25)
    return s, M.epoch_tables(s, 0)


@pytest.fixture(scope='module')
def empty():
    s = M.synth_session(seed=2, n_units=60, n_trials=80)
    return s, M.epoch_tables(s, 0)


def test_linearization_recovers_segments(planted):
    s, tab = planted
    g = tab['geometry']
    for k, true in (('C', (0, 0)), ('L', (-35, 0)), ('R', (35, 0)), ('JC', (0, -70))):
        assert np.linalg.norm(g[k] - np.array(true)) < 4.0, (k, g[k])
    seg, dist, _ = M.linearize(s['pos_xy'], g)
    moving = s['pos_speed'] > 0
    assert np.mean(seg[moving] == s['truth']['seg'][moving]) > 0.95


def test_trial_types(planted):
    _, tab = planted
    n = {k: int((tab['names'] == k).sum()) for k in M.TYPES.values()}
    assert sum(n.values()) == 80 and min(n.values()) >= 15


def test_splitter_planted_and_null(planted, empty):
    s, tab = planted
    kind = s['truth']['kind']
    units = np.arange(len(kind))
    for d in ('OUT', 'IN'):
        r = M.splitter(tab, units, d, n_shuffle=200)
        split, elig = np.array(r['split_mask']), np.array(r['eligible_mask'])
        planted_split = kind == 'split'
        assert split[planted_split].mean() >= 0.8, d
        others = elig & ~planted_split
        assert split[others].mean() <= 0.15, d
    # no planted splitters: false-positive rate near 5%
    _, tab0 = empty
    fr = [M.splitter(tab0, units, d, n_shuffle=200)['fraction'] for d in ('OUT', 'IN')]
    assert max(fr) <= 0.2, fr
    # the planted session with shuffled trial labels: the split units disappear
    tab_sh = M.epoch_tables(M.shuffle_trial_labels(s, seed=3), 0)
    r = M.splitter(tab_sh, units, 'OUT', n_shuffle=200)
    assert np.array(r['split_mask'])[planted_split].mean() <= 0.2


def test_repetition_planted_and_null(planted, empty):
    s, tab = planted
    kind = s['truth']['kind']
    rep = M.repetition(tab, np.flatnonzero(kind == 'repeat'))
    assert rep['ordered'] >= 0.6, rep['ordered']
    assert abs(rep['shuffled']) <= 0.2, rep['shuffled']
    _, tab0 = empty
    arm_units = np.flatnonzero(np.isin(empty[0]['truth']['field_seg'], (3, 4)))
    rep0 = M.repetition(tab0, arm_units)
    assert abs(rep0['ordered']) <= 0.15, rep0['ordered']


def test_decoding_planted_and_null(planted, empty):
    s, tab = planted
    kind = s['truth']['kind']
    d = M.decoding(tab, np.flatnonzero(kind == 'split'), 'OUT', n_units=10, n_draws=5, n_perm=50)
    assert d['acc'] >= 0.85 and d['p_perm'] <= 0.05, d
    assert d['behaviour_acc'] <= 0.75, d          # the synthetic rat's stem behaviour carries no trial type
    _, tab0 = empty
    d0 = M.decoding(tab0, np.arange(60), 'OUT', n_perm=50)
    assert d0['acc'] <= 0.75 and d0['p_perm'] > 0.01, d0


def test_repetition_permutation_null(planted, empty):
    s, tab = planted
    r = M.repetition_null(tab, np.flatnonzero(s['truth']['kind'] == 'repeat'), n_perm=100)
    assert r['p'] <= 0.02 and r['ordered'] > r['null_p95']
    s0, tab0 = empty
    r0 = M.repetition_null(tab0, np.flatnonzero(np.isin(s0['truth']['field_seg'], (3, 4))), n_perm=100)
    assert r0['p'] > 0.05
