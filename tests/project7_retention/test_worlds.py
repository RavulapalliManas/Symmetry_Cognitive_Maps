"""The side-s twin-room world: exact at s = 6, view-identical twins at every side."""
from __future__ import annotations

import numpy as np
import pytest

from project5_symmetry.analysis import ceiling_exact as ce
from project5_symmetry.analysis import stage2_retention as s2
from project5_symmetry.analysis.run_compartments import label_rooms
from project5_symmetry.environments.compartment_arenas import CompartmentArena
from project7_retention import worlds
from project7_retention.policies import Plan

SIDES = (6, 9, 12, 18)


@pytest.fixture(scope='module')
def paper():
    return ce.build_world(ce.make_world_env('translation'))


@pytest.fixture(scope='module', params=SIDES)
def scaled(request):
    return request.param, ce.build_world(worlds.make_env(request.param))


def test_side_6_is_the_paper_world(paper):
    w = ce.build_world(worlds.make_env(6))
    assert np.array_equal(w['states'], paper['states'])
    assert np.array_equal(w['obs'], paper['obs'])
    assert np.array_equal(w['nxt'], paper['nxt'])
    ours, theirs = w['inner'], CompartmentArena('translation')
    for attr in ('passable', 'room_a', 'room_b', 'door_a', 'door_b'):
        assert getattr(ours, attr) == getattr(theirs, attr), attr
    assert ours._get_landmark_tiles() == theirs._get_landmark_tiles()


def test_side_6_geometry_helpers_match_stage2(paper):
    pos = paper['states'][:, :2]
    room, loc = worlds.label_rooms_for(6)(pos)
    room0, loc0 = label_rooms(pos, 'translation')
    assert np.array_equal(room, room0) and np.array_equal(loc, loc0)
    pair = worlds.pair_for(6)
    for c, r, h in paper['states']:
        assert pair('translation', r, c, h) == s2.pair('translation', r, c, h)
    views, informative = worlds.view_tables(paper, 6)
    views0, informative0 = s2.render_table('translation', 0.0)
    assert informative == informative0
    assert all(np.array_equal(views[k], views0[k]) for k in views0)


def test_twins_are_view_identical(scaled):
    s, w = scaled
    inner, shift = w['inner'], worlds.geometry(s)['shift']
    for (r, c) in inner.room_a:
        for h in range(4):
            a = w['index'][(c, r, h)]
            b = w['index'][(c, r + shift, h)]
            assert np.array_equal(w['obs'][a], w['obs'][b]), (s, r, c, h)


def test_only_the_junction_tells_the_rooms_apart(scaled):
    s, w = scaled
    _, informative = worlds.view_tables(w, s)
    room, _ = worlds.label_rooms_for(s)(w['states'][:, :2])
    keys = [(int(r), int(c), int(h)) for c, r, h in w['states']]
    assert not any(informative[k] for k, x in zip(keys, room) if x >= 0)   # every room step is silent
    junction = worlds.geometry(s)['junction']
    assert any(informative[k] for k in keys if k[1] == junction)


def test_rooms_are_connected(scaled):
    s, w = scaled
    plan = Plan(w)
    in_a = np.flatnonzero(plan.room == 0)
    assert np.all(plan.dist_room[1][in_a] < 10 ** 6)
