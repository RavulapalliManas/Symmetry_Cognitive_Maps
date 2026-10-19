"""Ensemble training equals independent run_job-style training on the same batches."""
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from map_dynamics.ensemble_training import Ensemble, TrajectorySampler
from map_dynamics.legacy import LegacyModules
from map_dynamics.torus_study import PriorPredictor, build_world, forecast_loss, policy

ROOT = Path(__file__).resolve().parents[1]
ANCHORS = (15, 23)


@pytest.fixture(scope='module')
def setting():
    legacy = LegacyModules(ROOT / 'legacy_reference')
    worlds = [build_world(legacy, 'open', 'topology', objects) for objects in ('none', 's1')]
    return legacy, worlds


def _independent_step(model, optimizer, obs, motion, visible):
    optimizer.zero_grad(set_to_none=True)
    loss = forecast_loss(model, obs, motion, ANCHORS, visible)
    loss.backward()
    nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1., error_if_nonfinite=True)
    optimizer.step()
    return float(loss)


@pytest.mark.parametrize('future', ['given', 'withheld'])
def test_ensemble_update_matches_independent_full_and_echo_training(setting, future):
    legacy, worlds = setting
    modes = ['full', 'echo']
    models = [PriorPredictor(legacy, 'none', 24, seed, horizon=3, future=future) for seed in (7, 8)]
    reference = [PriorPredictor(legacy, 'none', 24, seed, horizon=3, future=future) for seed in (7, 8)]
    for model, mode in zip(reference, modes):
        if mode == 'echo':
            readout = {id(q) for q in model.native.outlayer.parameters()}
            for p in model.parameters():
                p.requires_grad_(id(p) in readout)
    optimizers = [torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=1e-2) for m in reference]
    ensemble = Ensemble(models, modes, ANCHORS, learning_rate=1e-2)
    sampler = TrajectorySampler(worlds, policy(legacy), 'cpu')
    generator = torch.Generator().manual_seed(0)
    states, motion, visible = sampler.sample(32, generator, mask=0.3)
    batches = [torch.arange(0, 16), torch.arange(16, 40), torch.arange(40, 56)]
    for index in batches:
        obs = sampler.views_of(states[:, index])
        losses = ensemble.step(obs, motion[:, index], visible[:, index])
        for k in range(2):
            expected = _independent_step(reference[k], optimizers[k], obs[k], motion[k, index], visible[k, index].float())
            assert losses[k].item() == pytest.approx(expected, rel=1e-5)
    for k in range(2):
        stacked = ensemble.state_dict(k, PriorPredictor(legacy, 'none', 24, 0, horizon=3, future=future))
        for name, value in reference[k].state_dict().items():
            assert torch.allclose(stacked[name], value, atol=1e-6), (k, name)
    initial = PriorPredictor(legacy, 'none', 24, 8, horizon=3, future=future).state_dict()
    echo = ensemble.state_dict(1, PriorPredictor(legacy, 'none', 24, 0, horizon=3, future=future))
    assert torch.equal(echo['native.rnn.cell.weight_hh'], initial['native.rnn.cell.weight_hh'])
    assert not torch.equal(echo['native.outlayer.0.weight'], initial['native.outlayer.0.weight'])


def test_sampler_matches_make_bank_semantics(setting):
    legacy, worlds = setting
    sampler = TrajectorySampler(worlds, policy(legacy), 'cpu')
    states, motion, visible = sampler.sample(64, torch.Generator().manual_seed(1))
    states, motion = states.numpy(), motion.numpy()
    world = worlds[0]
    assert (states[:, :, 0] == np.arange(len(world.states))).all()
    actions = motion[0, :, 1:, 5:9].argmax(-1)
    assert (world.next[states[0, :, :-1], actions] == states[0, :, 1:]).all()
    step = np.abs(world.states[states[0, :, 1:], :2] - world.states[states[0, :, :-1], :2]).sum(-1)
    assert (motion[0, :, 1:, 0] == step).all()
    assert (motion[0, :, :, 1:5].argmax(-1) == world.states[states[0], 2]).all()
    frequency = np.bincount(actions.ravel(), minlength=4) / actions.size
    assert np.allclose(frequency, policy(legacy), atol=0.01)
    assert visible.all()


def test_sampler_withholds_heading_per_model_only(setting):
    legacy, worlds = setting
    sampler = TrajectorySampler(worlds, policy(legacy), 'cpu', withhold_heading=[False, True])
    _, motion, _ = sampler.sample(16, torch.Generator().manual_seed(2))
    assert motion[0, ..., 1:5].sum(-1).eq(1).all()
    assert motion[1, ..., 1:5].eq(0).all()
    assert motion[1, :, 1:, 5:9].sum(-1).eq(1).all()          # turns stay known through the action one-hot
