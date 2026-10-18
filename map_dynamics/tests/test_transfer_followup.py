"""Transfer correction contracts. Execute on the approved AWS host."""
import importlib.util
import os
from pathlib import Path

import pytest
import torch
import numpy as np


def api():
    assert importlib.util.find_spec('map_dynamics.transfer_followup') is not None, 'Transfer correction is missing'
    from map_dynamics import transfer_followup
    return transfer_followup


@pytest.fixture(scope='module')
def legacy():
    from map_dynamics.legacy import LegacyModules
    return LegacyModules(Path(os.environ['MAP_DYNAMICS_LEGACY_ROOT']))


def test_head_gradient_and_step_preserve_native_core(legacy):
    m = api()
    model = m.CorrectedPredictor(legacy, 'rnn', 8, 41)
    model.freeze_core()
    head = {id(p) for p in model.native.outlayer.parameters()}
    assert head == {id(p) for p in model.parameters() if p.requires_grad}
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    obs = torch.linspace(0, 1, 2*64*147).reshape(2, 64, 147)
    motion = torch.zeros(2, 64, 10)
    prediction, _ = model.forecast(obs, motion, (15,), 2)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=.001)
    optimizer.zero_grad(set_to_none=True)
    (prediction-.25).square().mean().backward()
    assert all(p.grad is None for p in model.parameters() if id(p) not in head)
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in model.parameters() if id(p) in head)
    optimizer.step()
    changed = {id(p) for name, p in model.named_parameters() if not torch.equal(p, before[name])}
    assert changed and changed <= head


def test_parent_weights_load_under_parent_contract_without_changing_file(legacy, tmp_path):
    m = api()
    parent = {'id': 'P4_fixture', 'family': 'rnn', 'width': 8, 'seed': 41,
              'horizon': 5, 'epochs': 1, 'world': 'base', 'regime': 'A'}
    model = m.CorrectedPredictor(legacy, 'rnn', 8, 41)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    path = tmp_path/'parent.pt'
    m.save_checkpoint(path, model, optimizer, parent, epoch=1)
    before = path.read_bytes()
    restored = m.CorrectedPredictor(legacy, 'rnn', 8, 99)
    provenance = m.load_parent_weights(path, restored, parent)
    assert path.read_bytes() == before
    assert provenance['parent_case'] == parent
    assert provenance['parent_epoch'] == 1
    assert all(torch.equal(v, restored.state_dict()[key]) for key, v in model.state_dict().items())
    with pytest.raises(ValueError, match='parent contract'):
        m.load_parent_weights(path, restored, {**parent, 'horizon': 1})


def test_crossdevice_initial_gate_rejects_changed_inputs_or_forecasts(tmp_path):
    m = api()
    arrays = {'prediction': np.zeros((2, 1, 2, 147), dtype=np.float32),
              'target': np.ones((2, 1, 2, 147), dtype=np.float32),
              'mask': np.ones((2, 1, 2, 147), dtype=np.float32),
              'repeat': np.ones((2, 1, 2, 147), dtype=np.float32),
              'activity': np.zeros((2, 1, 8), dtype=np.float32),
              'draw': np.arange(2)}
    reference, corrected = tmp_path/'source.npz', tmp_path/'corrected.npz'
    np.savez(reference, **arrays)
    np.savez(corrected, **arrays)
    assert m.check_initial_compatibility(corrected, reference)['status'] == 'compatible'
    np.savez(corrected, **{**arrays, 'target': arrays['target']+1})
    with pytest.raises(ValueError, match='data contract'):
        m.check_initial_compatibility(corrected, reference)
    np.savez(corrected, **{**arrays, 'prediction': arrays['prediction']+.01})
    with pytest.raises(ValueError, match='forecast or activity'):
        m.check_initial_compatibility(corrected, reference)
