"""Known-answer tests for the Colgin twin worlds (project7_retention/pomdp/history_twins.py)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse.csgraph import connected_components

from project7_retention.pomdp import history_twins as ht


def _components(world):
    A = sum(world.transition)
    return connected_components(A + A.T, directed=False)[0]


@pytest.fixture(scope='module')
def worlds():
    return {c: ht.make_colgin(c) for c in ht.CONDITIONS}


def _views(world):
    enc, r, c = ht.enclosure_table(world)
    names = ht.CONDITIONS[world.params['condition']]
    view = world.channels['vision'].mean()
    return {(names[e], int(r[n]), int(c[n]), int(world.pose[n, 2])): view[n]
            for n, e in enumerate(enc) if e >= 0}


def test_shapes_nested_and_ratio():
    cells = {s: ht.shape_cells(s) for s in ht.MORPHS}
    order = ('square', '1:7', '2:6', '3:5', '4:4')
    for a, b in zip(order, order[1:]):
        assert cells[b] < cells[a]                          # each octagon strictly inside the previous shape
    assert len(cells['square']) == 144
    assert [144 - len(cells[s]) for s in order] == [0, 4, 12, 24, 40]   # 4 corners x c (c + 1) / 2
    assert 144 - len(cells['circle']) == 32                 # 8 cells per corner (module docstring)
    for s in ht.MORPHS:                                     # cue and both door rows exist in every shape
        assert set(ht.cue_cells()) <= cells[s]
        assert (ht.door_row(), 0) in cells[s] and (ht.door_row(), ht.SIDE - 1) in cells[s]


def test_disk_series():
    assert ht.disk_profile() == (4, 2, 1, 1)
    order = ('square', 'd1', 'd2', 'd3', 'd4', 'circle')
    cells = {s: ht.shape_cells(s) for s in order}
    for a, b in zip(order, order[1:]):
        assert cells[b] < cells[a]                          # nested from the square down to the disk
    assert cells['d1'] == ht.shape_cells('1:7') and cells['d2'] == ht.shape_cells('2:6')
    assert [144 - len(cells[s]) for s in order] == [0, 4, 12, 20, 28, 32]


def test_components(worlds):
    assert _components(worlds['double']) == 1
    assert _components(worlds['single']) == 2
    assert _components(worlds['morph']) == 6
    assert _components(worlds['morph_disk']) == 6


def test_state_counts(worlds):
    shape_states = {s: 4 * len(ht.shape_cells(s)) for s in ht.MORPHS}
    outside = 4 * (2 + 2 * ht.ARM)                          # two doors and two corridors per enclosure
    assert worlds['single'].N == shape_states['square'] + shape_states['circle'] + 2 * outside
    assert worlds['double'].N == worlds['single'].N - 4 * ht.ARM   # the shared corridor is counted once
    assert worlds['morph'].N == sum(shape_states.values()) + 6 * outside


def test_views_inside_shapes_equal_across_conditions(worlds):
    v = {c: _views(w) for c, w in worlds.items()}
    for other in ('double', 'morph', 'morph_disk'):
        shared = set(v['single']) & set(v[other])
        assert len(shared) == len(v['single'])              # every single-condition interior state exists there
        assert all(np.array_equal(v['single'][k], v[other][k]) for k in shared)


def test_conditions_differ_outside_the_shapes_only(worlds):
    # at ARM = 4 a door-to-door view down the shared corridor (a door panel at both ends) exists in 'double'
    # and in no state of 'single'; every view that differs belongs to a door or corridor state, never to a
    # state inside a shape (test_views_inside_shapes_equal_across_conditions)
    d, s = worlds['double'], worlds['single']
    vs = {r.tobytes() for r in s.channels['vision'].mean()}
    enc = ht.enclosure_table(d)[0]
    new = [n for n, r in enumerate(d.channels['vision'].mean()) if r.tobytes() not in vs]
    assert new and all(enc[n] < 0 for n in new)


def test_shape_latent(worlds):
    for c, w in worlds.items():
        lat = w.latents['shape']
        names = ht.CONDITIONS[c]
        enc = ht.enclosure_table(w)[0]
        assert np.array_equal(np.where(enc >= 0, enc, len(names)), lat.label)
        assert 'shape' in w.channels['vision'].depends_on          # some twin views differ (the corners)
        # twins share a local cell and heading; the centre cells of square and circle look alike
        sizes = np.bincount(lat.base)
        assert sizes[lat.base[enc >= 0]].max() == len(names)


def test_aliasing_fraction(worlds):
    # share of interior states whose view the other training shape also shows (measured 2026-11-21:
    # square 128 / 576 = 0.222, circle 50 / 448 = 0.112): the shape is visible from most states, and in the
    # rest (the centre) telling square from circle needs memory
    w = worlds['single']
    enc = ht.enclosure_table(w)[0]
    view = w.channels['vision'].mean()
    by = [{view[n].tobytes() for n in np.flatnonzero(enc == e)} for e in (0, 1)]
    shared = [int(sum(view[n].tobytes() in by[1 - e] for n in np.flatnonzero(enc == e))) for e in (0, 1)]
    assert shared == [128, 50]
    assert [int((enc == e).sum()) for e in (0, 1)] == [576, 448]


def test_door_panels_keep_interior_views_equal_at_any_arm():
    for arm in (1, 2, 4):
        d, s = _views(ht.make_colgin('double', arm=arm)), _views(ht.make_colgin('single', arm=arm))
        assert set(d) == set(s) and all(np.array_equal(d[k], s[k]) for k in s)


def test_open_doors_short_arm_breaks_view_equality():
    # control for the door panel: with open door cells and a 2-cell corridor some interior view of 'double'
    # sees the other shape
    d = _views(ht.make_colgin('double', arm=2, doors=False))
    s = _views(ht.make_colgin('single', arm=2, doors=False))
    assert any(not np.array_equal(d[k], s[k]) for k in s)


def test_rebuild_and_hash(worlds):
    w = worlds['double']
    assert ht.make(**w.params).spec_hash() == w.spec_hash()
    assert worlds['double'].spec_hash() != worlds['single'].spec_hash()


def test_default_worlds_keep_their_oracle_hashes(worlds):
    # the oracle tables of 2026-11-21 (twins_design_20261121/oracle/) were made before `door` and `start_corridor`
    assert worlds['double'].spec_hash().startswith('fa0a9cb4bb7c')
    assert worlds['single'].spec_hash().startswith('4e9b42e8fb1c')
    assert worlds['morph'].spec_hash().startswith('7daaa1bd2732')
    assert worlds['morph_disk'].spec_hash().startswith('ed4c661a936c')


@pytest.mark.parametrize('door', [2, 3])
def test_wide_doors_keep_interior_views_equal(door):
    d = ht.make_colgin('double', door=door)
    s = ht.make_colgin('single', door=door)
    m = ht.make_colgin('morph_disk', door=door)
    assert _components(d) == 1 and _components(s) == 2 and _components(m) == 6
    vd, vs, vm = _views(d), _views(s), _views(m)
    assert set(vd) == set(vs) and all(np.array_equal(vd[k], vs[k]) for k in vs)
    assert all(np.array_equal(vm[k], vs[k]) for k in vs)
    assert len(ht.layout('double', door=door)['doors']) == 4 * door


def test_corridor_start():
    w = ht.make_colgin('double', start_corridor=0.25)
    L = ht.layout('double')
    corr = np.array([(int(r), int(c)) in L['corridor'] for c, r, _ in w.pose])
    assert abs(w.start[corr].sum() - 0.25) < 1e-12 and not w.legacy_start
    assert np.ptp(w.start[corr]) == 0 and np.ptp(w.start[~corr]) == 0
    assert w.spec_hash() != ht.make_colgin('double').spec_hash()
