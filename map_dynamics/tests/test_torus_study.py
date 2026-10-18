"""Torus study contracts: worlds, banks, prior integration, analysis and job denominator."""
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from map_dynamics.legacy import LegacyModules
from map_dynamics.torus_study import (PRIOR_CHANNELS, PriorPredictor, analyze, build_world, jobs,
                                      make_bank, policy, ring_loop_cells, train_epoch)

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = yaml.safe_load((ROOT / 'configs/protocols/torus_anchoring_A10G.yaml').read_text())


@pytest.fixture(scope='module')
def legacy():
    return LegacyModules(ROOT / 'legacy_reference')


@pytest.fixture(scope='module')
def worlds(legacy):
    return {name: build_world(legacy, name) for name in ('open', 'ring', 'sham_ring', 'cut_ring')}


def test_transitions_stay_on_passable_cells_and_enter_sham_cells(worlds):
    for world in worlds.values():
        cells = set(world.cells)
        targets = world.states[world.next.ravel(), :2]
        assert all(tuple(c) in cells for c in targets)
    sham = worlds['sham_ring']
    assert any(sham.sham[x, y] for x, y in sham.cells)


def test_sham_and_cut_views_match_off_the_sham_cells(worlds):
    sham, cut = worlds['sham_ring'], worlds['cut_ring']
    off = ~sham.sham[sham.states[:, 0], sham.states[:, 1]]
    assert np.array_equal(sham.states[off], cut.states)
    assert np.array_equal(sham.views[off], cut.views)


def test_bank_follows_the_legacy_policy_and_motion_is_consistent(legacy, worlds):
    world = worlds['open']
    bank = make_bank(world, policy(legacy), 0, frames=64)
    assert np.allclose(policy(legacy), [0.15 / 1.0, 0.15, 0.60, 0.10])
    actions = bank['motion'][:, 1:, 5:9].argmax(-1)
    assert np.array_equal(bank['motion'][:, 1:, 5:9].sum(-1), np.ones(actions.shape))
    frequency = np.bincount(actions.ravel(), minlength=4) / actions.size
    assert np.allclose(frequency, policy(legacy), atol=0.01)
    step = np.abs(np.diff(world.states[bank['states'], :2], axis=1)).sum(-1)
    assert np.array_equal(step, bank['motion'][:, 1:, 0])
    assert np.array_equal(bank['motion'][..., 1:5].argmax(-1), world.states[bank['states'], 2])


def test_torus_phase_is_exact_path_integration(legacy, worlds):
    world = worlds['open']
    bank = make_bank(world, policy(legacy), 1, frames=64, starts=np.arange(32))
    model = PriorPredictor(legacy, 'torus', 16, 0)
    obs, motion = torch.from_numpy(bank['obs']), torch.from_numpy(bank['motion'])
    _, phase = model.prior_state(obs, motion)
    displacement = (world.states[bank['states'], :2] - world.states[bank['states'][:, :1], :2]).astype(np.float32)
    expected = (phase[:, :1].detach().numpy() + displacement @ model.velocity[0].detach().numpy().T) % 1
    difference = (phase.detach().numpy() - expected + 0.5) % 1 - 0.5
    assert np.abs(difference).max() < 1e-4


def test_none_prior_is_zero_and_parameter_counts_match(legacy, worlds):
    world = worlds['open']
    bank = make_bank(world, policy(legacy), 2, frames=64, starts=np.arange(8))
    obs, motion = torch.from_numpy(bank['obs']), torch.from_numpy(bank['motion'])
    channels, phase = PriorPredictor(legacy, 'none', 16, 0).prior_state(obs, motion)
    assert phase is None and channels.shape[-1] == PRIOR_CHANNELS and not channels.any()
    counts = {p: sum(x.numel() for x in PriorPredictor(legacy, p, 16, 0).parameters())
              for p in ('none', 'plane', 'torus', 'torus2')}
    assert len(set(counts.values())) == 1


def test_forecast_shape_and_one_training_epoch_is_finite(legacy, worlds):
    world = worlds['ring']
    bank = make_bank(world, policy(legacy), 3, frames=64, starts=np.arange(64))
    model = PriorPredictor(legacy, 'torus2', 16, 0)
    obs, motion = torch.from_numpy(bank['obs']), torch.from_numpy(bank['motion'])
    assert model.forecast(obs, motion, (15, 23)).shape == (64, 2, 5, 147)
    loss = train_epoch(model, torch.optim.Adam(model.parameters(), lr=1e-3), bank, 32, (15, 23), 0)
    assert np.isfinite(loss)


def test_analysis_recovers_planted_anchoring_and_zero_winding(legacy, worlds):
    world = worlds['sham_ring']
    bank = make_bank(world, policy(legacy), 4, frames=64)
    L = np.array([[1 / 6.0, 0.02], [-0.01, 1 / 7.0]])
    position = world.states[bank['states'], :2].astype(float)
    phase = (position @ L.T + [0.3, 0.6]) % 1
    rng = np.random.default_rng(0)
    activity = rng.random((*bank['states'].shape, 8)).astype(np.float16)
    recording = {'activity': activity, 'states': bank['states'], 'loss': 0.0, 'phase': phase}
    summary, maps = analyze(world, recording, rng, place_shuffles=5, min_shift=16)
    fit = summary['anchoring'][0]
    assert fit['residual'] < 1e-3 and np.allclose(fit['L'], L, atol=1e-3)
    assert np.allclose(fit['winding'], 0, atol=1e-9)
    assert maps.shape == (len(world.cells), 8)
    assert len(ring_loop_cells(world)) == 52


def test_job_denominator_and_parent_order():
    planned = jobs(PROTOCOL)
    assert len(planned) == 156 and len({j['id'] for j in planned}) == 156
    seen = set()
    for job in planned:
        assert job['parent'] is None or job['parent'] in seen
        seen.add(job['id'])
