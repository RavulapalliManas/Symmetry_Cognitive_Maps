"""Focused cue-relocation contracts. Execute on the dedicated AWS worker."""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml


def api():
    assert importlib.util.find_spec('map_dynamics.cue_relocation') is not None, 'Cue relocation runner is missing'
    from map_dynamics import cue_relocation
    return cue_relocation


@pytest.fixture(scope='module')
def legacy():
    from map_dynamics.legacy import LegacyModules
    return LegacyModules(Path(os.environ['MAP_DYNAMICS_LEGACY_ROOT']))


def test_relocation_preserves_transitions_and_yoked_motion(legacy):
    m = api()
    source = m.build_world(legacy, 'distinct')
    target = m.build_world(legacy, 'relocated')
    assert np.array_equal(source.states, target.states)
    assert np.array_equal(source.next, target.next)
    assert not np.array_equal(source.views, target.views)
    assert sorted(source.markers.values()) == sorted(target.markers.values())
    assert set(source.markers).isdisjoint(target.markers)
    maps = m.movement_maps(source, 8101)
    a = m.make_bank(source, maps, 'A', 6100000)
    b = m.make_bank(target, maps, 'A', 6100000)
    assert np.array_equal(a['states'], b['states'])
    assert np.array_equal(a['motion'], b['motion'])
    assert np.array_equal(a['obs'], source.views[a['states']])
    assert np.array_equal(b['obs'], target.views[b['states']])
    assert np.array_equal(a['obs'] * a['stable_mask'], b['obs'] * b['stable_mask'])
    assert 0 < a['stable_mask'].mean() < 1


def test_scoring_recovers_planted_error_and_preserves_empty_stratum():
    m = api()
    target = np.zeros((2, 1, 2, 147), dtype=np.float32)
    mask = np.ones_like(target)
    assert m.score_arrays(target, target, mask)['future_RGB_MSE'] == 0
    assert m.score_arrays(target + 1, target, mask)['future_RGB_MSE'] == 1
    assert m.score_arrays(target + 1, target, mask)['stable_scene_MSE'] == 1
    absent = m.score_arrays(target, target, np.zeros_like(mask))
    assert absent['stable_scene_MSE'] is None
    assert absent['stable_scene_values'] == 0


def test_local_control_and_inherited_adaptation_update(legacy):
    m = api()
    world = m.build_world(legacy, 'distinct')
    bank = m.make_bank(world, m.movement_maps(world, 8101), 'A', 6100000)
    batch = {k: torch.from_numpy(bank[k][:2]) for k in ('obs', 'motion', 'mask')}
    for family in ('rnn', 'reset'):
        model = m.Predictor(legacy, family, 8, 71)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        optimizer.zero_grad(set_to_none=True)
        m.loss_for(model, batch, 5, 'prediction').backward()
        optimizer.step()
        assert any(not torch.equal(v, before[k]) for k, v in model.state_dict().items())
        cloned = m.Predictor(legacy, family, 8, 71)
        cloned.load_state_dict(model.state_dict(), strict=True)
        first, _ = cloned.forecast(batch['obs'], batch['motion'], (15,), 5)
        altered = batch['obs'].clone()
        altered[:, :15] = 9
        altered[:, 16:] = -9
        second, _ = cloned.forecast(altered, batch['motion'], (15,), 5)
        if family == 'reset':
            assert torch.equal(first, second)


def test_preparation_writes_render_and_resolved_contract(tmp_path):
    m = api()
    config = yaml.safe_load(Path('configs/protocols/cue_relocation_A10G.yaml').read_text())
    output = tmp_path/'preparation'
    m.prepare(Path('.'), output, config)
    record = json.loads((output/'preparation.json').read_text())
    assert record['config'] == config
    assert record['testing_opened'] is False
    assert (output/'arenas.png').is_file()
    assert len(record['cases']) == len({c['id'] for c in record['cases']})
    assert record['worlds']['distinct']['transition_sha256'] == record['worlds']['relocated']['transition_sha256']

