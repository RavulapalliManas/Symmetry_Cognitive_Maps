"""Bridging index: exact view-driven null and successor-representation positive control."""
from pathlib import Path

import numpy as np
import pytest

from map_dynamics.bridging import bridging_index, sampled_maps, state_maps, successor_representation
from map_dynamics.legacy import LegacyModules
from map_dynamics.topology_arenas import RING_CUT
from map_dynamics.torus_study import build_world, make_bank, policy

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def setting():
    legacy = LegacyModules(ROOT / 'legacy_reference')
    worlds = {name: build_world(legacy, name, 'topology', 'card') for name in ('sham_ring', 'cut_ring')}
    return policy(legacy), worlds, worlds['cut_ring'].cells


def test_view_driven_code_cannot_separate_sham_from_cut(setting):
    _, worlds, common = setting
    weights = np.random.default_rng(0).standard_normal((147, 300))
    index = {name: bridging_index(common, state_maps(w, common, np.maximum(w.views @ weights / 4, 0)), RING_CUT)
             for name, w in worlds.items()}
    assert index['sham_ring'] == pytest.approx(index['cut_ring'], abs=1e-12)


def test_successor_representation_bridges_only_the_sham_door(setting):
    probabilities, worlds, common = setting
    cut = worlds['cut_ring']
    targets = [tuple(s) for s in cut.states[np.random.default_rng(1).choice(len(cut.states), 300, replace=False)]]
    index = {}
    for name, w in worlds.items():
        key = {tuple(s): i for i, s in enumerate(w.states)}
        sr = successor_representation(w, probabilities, 0.95)[:, [key[t] for t in targets]]
        index[name] = bridging_index(common, state_maps(w, common, sr), RING_CUT)
    assert index['sham_ring'] - index['cut_ring'] > 0.1


def test_sampled_maps_match_exact_maps_for_a_state_function(setting):
    probabilities, worlds, common = setting
    w = worlds['cut_ring']
    values = np.random.default_rng(2).standard_normal((len(w.states), 5))
    bank = make_bank(w, probabilities, 3, frames=64, starts=np.arange(len(w.states)))
    states = bank['states'].ravel()
    sampled = sampled_maps(w, common, states, values[states])
    exact = state_maps(w, common, values)
    ok = np.isfinite(sampled).all(1)
    assert ok.mean() > 0.95 and np.allclose(sampled[ok], exact[ok])
