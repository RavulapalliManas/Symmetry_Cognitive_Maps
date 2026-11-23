"""Known-answer tests for the W-track twin (project7_retention/pomdp/wtrack.py) and the bridge that runs the
region measures on it (project7_retention/analysis/regions/twin.py)."""
from __future__ import annotations

import numpy as np
import pytest

from project7_retention.analysis.regions import measures as M
from project7_retention.analysis.regions import twin as tw
from project7_retention.pomdp import oracle
from project7_retention.pomdp import wtrack as wt


@pytest.fixture(scope='module')
def world():
    return wt.make_wtrack()


def test_layout_is_mirror_symmetric(world):
    inner = world.tables['inner']
    c = inner.cols['C']
    assert {(r, 2 * c - col) for r, col in inner.passable} == inner.passable


def test_views_do_not_depend_on_phase(world):
    prec = oracle.precision(world, 'trajectory')
    assert prec['vision']['frac_positive'] == 0.0 and prec['hd']['frac_positive'] == 0.0


def test_arm_twins_share_views_unless_they_see_the_connector(world):
    """Facing the connector, an outer arm shows the corridor turning inward (east on the left arm, west on the right):
    those twin views are mirror images. Every other arm view equals its translate on the other arm."""
    inner, n = world.tables['inner'], world.tables['n_pose']
    view = world.channels['vision'].mean()
    for p, (c, r, h) in enumerate(world.pose[:n]):
        dc, dr = {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}[int(h)]
        window = {(int(r) + f * dr + l * dc, int(c) + f * dc - l * dr) for f in range(7) for l in range(-3, 4)}
        sees_connector = bool(window & inner.connector)                    # the 7 x 7 view window holds a connector cell
        if int(c) == inner.cols['L'] and int(r) <= inner.arm and not sees_connector:
            q = [i for i, (c2, r2, h2) in enumerate(world.pose[:n])
                 if (c2, r2, h2) == (c + 2 * inner.spacing, r, h)][0]
            assert np.array_equal(view[p], view[q]), (c, r, h)


def _wells(world, st):
    inner = world.tables['inner']
    rc = {v: k for k, v in inner.wells.items()}
    seq = []
    for s in st:
        c, r, _ = world.pose[s]
        k = rc.get((int(r), int(c)))
        if k and (not seq or seq[-1] != k):
            seq.append(k)
    return seq


@pytest.mark.parametrize('error', [0.0, 0.25])
def test_policy_alternates(error):
    w = wt.make_wtrack(error=error)
    st, _ = wt.sample_paths(w, wt.WTrackAlternation(w), 40, 800, 0)
    rep = tot = 0
    for path in st:
        seq = _wells(w, path)
        assert all(x == 'C' for x in seq[::2]) and all(x in 'LR' for x in seq[1::2])
        outer = seq[1::2]
        rep += sum(a == b for a, b in zip(outer[:-1], outer[1:]))
        tot += max(len(outer) - 1, 0)
    assert tot > 200
    assert abs(rep / tot - error) < 0.06


def test_measures_on_twin_units(world):
    st, _ = wt.sample_paths(world, wt.WTrackAlternation(world), 60, 600, 1)
    seg, dist = wt.segment_table(world)
    phase = world.tables['phase'][st]
    sideL = np.isin(phase, (0, 1))
    stem = (seg[st] == 0) & (dist[st] >= 2) & (dist[st] <= 6)
    arm = np.isin(seg[st], (3, 4)) & (dist[st] == 3)
    H = np.stack([10.0 * (stem & sideL),                 # splitter: stem, left-side trials only
                  10.0 * stem,                           # place unit on the stem, no trajectory dependence
                  10.0 * arm,                            # the same field on both arms (repeats)
                  10.0 * (arm & sideL)], -1)             # a field on the left arm only
    tab = tw.twin_tables(world, st, H)
    for d in ('OUT', 'IN'):
        r = M.splitter(tab, np.array([0, 1]), d, n_shuffle=200)
        assert r['split_mask'] == [True, False], (d, r['si'])
    assert M.repetition(tab, np.array([2]))['ordered'] > 0.95
    assert abs(M.repetition(tab, np.array([3]))['ordered']) < 0.05
    dec = M.decoding(tab, np.array([0]), 'OUT', n_perm=20)
    assert dec['acc'] > 0.95
    dec0 = M.decoding(tab, np.array([1]), 'OUT', n_perm=20)
    assert dec0['acc'] < 0.75
