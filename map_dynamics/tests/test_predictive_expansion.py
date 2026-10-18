"""Focused contracts for the expanded predictive study. Run on AWS only."""
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


def api():
    assert importlib.util.find_spec('map_dynamics.predictive_expansion') is not None, 'Expanded predictive implementation is missing'
    from map_dynamics import predictive_expansion
    return predictive_expansion


@pytest.fixture(scope='module')
def world():
    from map_dynamics.diagnostics import C2World
    from map_dynamics.legacy import LegacyModules
    return C2World(LegacyModules(Path(os.environ['MAP_DYNAMICS_LEGACY_ROOT'])))


def test_shared_banks_anchors_and_intact_curriculum(world):
    m = api()
    maps = m.movement_maps(world, 8101)
    a = m.make_bank(world, maps, 'A', 8111, frames=64)
    b = m.make_bank(world, maps, 'B', 8111, frames=64)
    for bank in (a, b):
        for column in bank['states'].T:
            assert np.array_equal(np.sort(column), np.arange(len(world.states)))
        assert np.array_equal(bank['obs'], world.views[bank['states']])
        assert bank['motion'].shape[-1] == 10
        assert np.all(bank['motion'][..., -1] == 0)
    orders = [m.block_order(name) for name in ('AB', 'BA', 'interleaved')]
    assert all(sorted(order) == sorted(orders[0]) for order in orders)
    assert orders[0] != orders[1] != orders[2]
    assert m.ANCHORS == (15, 23, 31, 39, 47)


def test_no_future_leakage_or_observed_history_in_local_controls(world):
    m = api()
    bank = m.make_bank(world, m.movement_maps(world, 8101), 'A', 8111, frames=64)
    obs = torch.from_numpy(bank['obs'][:2])
    motion = torch.from_numpy(bank['motion'][:2])
    for family in ('linear', 'mlp', 'reset', 'window4', 'window16', 'rnn', 'gru'):
        model = m.Predictor(world.legacy, family, 8, 51).eval()
        first, _ = model.forecast(obs, motion, (15,), 3)
        changed_obs, changed_motion = obs.clone(), motion.clone()
        changed_obs[:, 16:] = 7
        changed_motion[:, 16:] = -9
        second, _ = model.forecast(changed_obs, changed_motion, (15,), 3)
        assert torch.equal(first, second), family
        assert first.shape == (2, 1, 3, 147)
        if family in ('linear', 'mlp', 'reset'):
            changed_obs[:, :15] = -5
            changed_motion[:, :15] = 9
            third, _ = model.forecast(changed_obs, changed_motion, (15,), 3)
            assert torch.equal(first, third), family


def test_observer_on_fully_observed_ground_truth_and_without_state_labels(world):
    m = api()
    n = len(world.states)
    visible = np.repeat((np.arange(n, dtype=np.float32)/(n+1))[:, None], 147, axis=1)
    fixture = SimpleNamespace(legacy=world.legacy, states=world.states,
                              next=world.next, views=visible)
    maps = m.movement_maps(fixture, 8101)
    bank = m.make_bank(fixture, maps, 'A', 8111, frames=10)
    states = bank.pop('states')[:2]
    bank = {key:value[:2] for key,value in bank.items()}
    full, current = m.observer_forecasts(fixture, maps, bank, 'A', (3,), 2)
    expected = m.expected_futures(fixture.views, maps, .9, 2)
    assert np.allclose(full[:, 0], expected[:, states[:, 3]].transpose(1, 0, 2))
    assert np.allclose(full, current)
    assert np.square(full-full).mean() == 0
    assert np.square(full+1-full).mean() == 1


def test_complete_checkpoint_continuation(world, tmp_path):
    m = api()
    model = m.Predictor(world.legacy, 'rnn', 8, 51)
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    bank = m.make_bank(world, m.movement_maps(world, 8101), 'A', 8111, frames=64)
    obs = torch.from_numpy(bank['obs'][:2])
    motion = torch.from_numpy(bank['motion'][:2])
    def step(net, optimizer):
        optimizer.zero_grad(set_to_none=True)
        forecast, _ = net.forecast(obs, motion, (15,), 2)
        target = torch.stack([obs[:, 16], obs[:, 17]], dim=1)[:, None]
        loss = (forecast-target).square().mean()
        loss.backward()
        optimizer.step()
        return loss.item()
    step(model, opt)
    m.save_checkpoint(tmp_path/'state.pt', model, opt, {'fixture':True}, epoch=1)
    expected = step(model, opt)
    restored = m.Predictor(world.legacy, 'rnn', 8, 51)
    restored_opt = torch.optim.Adam(restored.parameters(), lr=.001)
    assert m.load_checkpoint(tmp_path/'state.pt', restored, restored_opt, {'fixture':True}) == 1
    assert step(restored, restored_opt) == expected
    assert all(torch.equal(v, restored.state_dict()[k]) for k,v in model.state_dict().items())


def test_observer_planted_history_advantage_and_impossible_history(world):
    m=api()
    # A deterministic four-state cycle. States0/2 share current inputs; their
    # distinct predecessor views identify which of the two future colors follows.
    views=np.repeat(np.array([0.,.5,0.,1.],dtype=np.float32)[:,None],147,axis=1)
    cycle=np.array([1,2,3,0])
    fixture=SimpleNamespace(legacy=world.legacy,states=np.zeros((4,3),dtype=np.int64),
                            next=np.repeat(cycle[:,None],4,axis=1),views=views)
    motion=np.zeros((2,2,10),dtype=np.float32)
    motion[:,:,1:5]=world.legacy.headings._matrix('axis').T[0]
    motion[:,1,5]=1
    bank={'obs':views[np.array([[1,2],[3,0]])], 'motion':motion}
    full,current=m.observer_forecasts(fixture,np.stack([cycle,cycle]),bank,'A',(1,),1)
    assert np.allclose(full[:,0,0,0],[1.,.5])
    assert np.allclose(current,.75)
    null={'obs':np.repeat(views[0][None,None],2,axis=0),'motion':motion[:,:1]}
    full,current=m.observer_forecasts(fixture,np.stack([cycle,cycle]),null,'A',(0,),1)
    assert np.allclose(full,.75)
    assert np.array_equal(full,current)


def test_layout_policy_and_spatial_marker_contracts(world):
    m=api()
    barrier=m.build_world(world.legacy,'barrier1')
    first=m.evaluation_bank(world,m.movement_maps(world,8101),'A',2000010,sampling='primitive')
    second=m.evaluation_bank(barrier,m.movement_maps(barrier,8101),'A',2000010,sampling='primitive')
    assert np.array_equal(world.states[first['states'][:,0]],barrier.states[second['states'][:,0]])
    assert np.array_equal(first['motion'][:,:,5:9],second['motion'][:,:,5:9])
    cue_world=m.build_world(world.legacy,'cues')
    maps=m.movement_maps(cue_world,8101)
    up=m.make_bank(cue_world,maps,'A',2000020,cue='visibility_up')
    down=m.make_bank(cue_world,maps,'A',2000020,cue='visibility_down')
    uniform=m.make_bank(cue_world,maps,'A',2000020,cue='visibility_uniform')
    assert np.array_equal(up['mask'],down['mask'])
    assert np.array_equal(up['obs']*up['mask'],down['obs']*down['mask'])
    assert np.allclose((up['obs']+down['obs'])/2,uniform['obs'],atol=1e-7)


def test_challenge_banks_have_available_and_impossible_prediction_controls(world):
    m=api()
    views=np.repeat(np.array([0.,.5,0.,1.],dtype=np.float32)[:,None],147,axis=1)
    cycle=np.array([1,2,3,0])
    next_states=np.repeat(cycle[:,None],4,axis=1)
    next_states[:,3]=np.arange(4)
    fixture=SimpleNamespace(legacy=world.legacy,states=np.zeros((4,3),dtype=np.int64),next=next_states,views=views)
    banks,oracles=m.predictive_challenges(fixture,np.stack([cycle,cycle]),'A',2100000)
    assert len(banks['positive']['obs'])>0
    negative=banks['impossible']
    assert np.array_equal(negative['obs'][0,:48],negative['obs'][1,:48])
    assert np.array_equal(negative['motion'][0,:48],negative['motion'][1,:48])
    assert np.allclose(oracles['impossible']['mean'][0,0],.75)
    assert np.allclose(oracles['impossible']['risk'][0],.0625)
