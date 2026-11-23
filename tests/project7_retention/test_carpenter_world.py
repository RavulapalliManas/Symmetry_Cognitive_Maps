"""Known-answer tests for the faithful Carpenter twin world (history_twins.make_carpenter)."""
from __future__ import annotations

import numpy as np
import pytest

from project7_retention import rodent
from project7_retention.analysis import twins
from project7_retention.pomdp import history_twins as ht


@pytest.fixture(scope='module')
def worlds():
    return {s: ht.make_carpenter(start=s) for s in ('link', 'uniform')}


def test_start(worlds):
    side = worlds['link'].latents['side'].label
    room = worlds['link'].latents['room'].label
    assert worlds['link'].start[side != 2].sum() == 0 and (room[worlds['link'].start > 0] == 2).all()
    assert np.ptp(worlds['uniform'].start) == 0


def test_rooms_look_alike(worlds):
    w = worlds['link']
    assert 'room' not in w.channels['vision'].depends_on            # every interior view is shared by its twin
    assert twins.aligned_bins(w, 'room').shape == (2, 81)            # side 9: 81 equivalent bins per room


def test_same_tables_both_starts(worlds):
    a, b = worlds['link'], worlds['uniform']
    assert a.N == b.N and all((x != y).nnz == 0 for x, y in zip(a.transition, b.transition))
    assert np.array_equal(a.channels['vision'].mean(), b.channels['vision'].mean())


def test_rodent_runs_and_starts_in_corridor(worlds):
    w = worlds['link']
    st, ac = rodent.policy_paths(w, 20, 100, (7,), 'rodent')
    assert (w.latents['side'].label[st[:, 0]] == 2).all()
    assert st.shape == (20, 101)


def test_rebuild(worlds):
    for w in worlds.values():
        assert ht.make(**w.params).spec_hash() == w.spec_hash()
