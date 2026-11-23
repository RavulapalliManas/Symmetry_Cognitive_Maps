"""The memory changes of the figure-5 scorer (21 November 2026) change no value."""
from __future__ import annotations

import numpy as np

from project7_retention.analysis import geometry_g3 as g3
from project7_retention.pomdp import layouts


def test_chunked_oracle_distances_equal_one_chunk_exactly():
    w = layouts.make('maze_tree', cells=6, seed=0)
    probs = g3.random_walk_probs(w)
    idx = np.sort(np.random.default_rng(1).choice(w.N, 120, replace=False))
    one = g3.world_distances_subset(w, probs, idx, chunk=10_000)
    many = g3.world_distances_subset(w, probs, idx, chunk=7)
    assert set(one) == set(many)
    for k in one:
        assert np.array_equal(one[k], many[k]), k


def test_world_cache_round_trip(tmp_path):
    w = layouts.make('box', width=12, height=12)
    doc = dict(params=w.params, spec_hash=w.spec_hash(), tag='g1_box_a1')
    wrote = g3.fig5_world_cache(doc, tmp_path / 'c.npz')
    idx, d, coll = g3.load_world_cache(tmp_path / 'c.npz', w.spec_hash())
    assert np.array_equal(idx, wrote['idx']) and coll == wrote['coll']
    assert all(np.array_equal(d[k], wrote['d'][k]) for k in wrote['d'])
