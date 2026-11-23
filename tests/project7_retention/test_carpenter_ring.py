"""Known-answer tests for the ring-corridor control (history_twins.make_carpenter_ring)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse.csgraph import connected_components

from project7_retention.analysis import twins
from project7_retention.pomdp import carpenter_ring as cr
from project7_retention.pomdp import history_twins as ht


@pytest.fixture(scope='module', params=[11, 7])
def ring(request):
    return cr.make_carpenter_ring(side=6, link=request.param)


def _twin_map(w):
    P = w.params['link']
    index = {tuple(int(x) for x in p): i for i, p in enumerate(w.pose)}
    side = w.latents['side'].label
    colc = int(w.pose[side == 2][0, 0])
    colrows = sorted({int(r) for c, r, _ in w.pose if int(c) == colc})
    lo, n = colrows[0], len(colrows)
    out = np.empty(w.N, np.int64)
    for i, (c, r, h) in enumerate(w.pose):
        c, r, h = int(c), int(r), int(h)
        if c == colc:
            out[i] = index[(c, lo + (r - lo + P) % n, h)]
        else:
            rr = r + P if side[i] == 0 else r - P
            out[i] = index[(c, rr, h)]
    return out


def test_size_and_connected(ring):
    A = sum(ring.transition)
    assert connected_components(A + A.T, directed=False)[0] == 1
    assert twins.aligned_bins(ring, 'room').shape == (2, 36)
    side = ring.latents['side'].label
    colc = int(ring.pose[side == 2][0, 0])
    assert len({int(r) for c, r, _ in ring.pose if int(c) == colc}) == 2 * ring.params['link']


def test_translation_is_a_symmetry(ring):
    g = _twin_map(ring)
    assert sorted(g.tolist()) == list(range(ring.N)) and np.array_equal(g[g], np.arange(ring.N))
    V = ring.channels['vision'].mean()
    assert np.array_equal(V[g], V)                                     # every view equals its translate's view
    for T in ring.transition:
        nxt = T.indices[T.indptr[:-1]]
        assert np.array_equal(nxt[g], g[nxt])                          # transitions commute with the translation
    assert np.array_equal(ring.start[g], ring.start)
    room = ring.latents['room'].label
    assert np.array_equal(room[g][room < 2], 1 - room[room < 2])       # rooms swap


def test_room_views_match_carpenter(ring):
    w = ht.make_carpenter(side=6, stub=7, link=7)
    a, b = twins.aligned_bins(ring, 'room'), twins.aligned_bins(w, 'room')
    lab_r, lab_w = ring.latents['room'].label, w.latents['room'].label
    Vr = {r.tobytes() for r in ring.channels['vision'].mean()[lab_r < 2]}
    Vw = {r.tobytes() for r in w.channels['vision'].mean()[lab_w < 2]}
    assert Vr == Vw                                                    # the same room views in both worlds


def test_rebuild(ring):
    assert cr.make(**ring.params).spec_hash() == ring.spec_hash()
