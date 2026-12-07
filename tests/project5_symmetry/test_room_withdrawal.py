"""Checkpoint continuation tests. Synthetic paths here are tests, not scientific data."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from project5_symmetry.experiments import run_round3_train as r3
from project5_symmetry.experiments import train_room_withdrawal as withdrawal
from utils.Architectures import prnn_state_dict


def test_disabled_report_has_no_recurrent_or_head_gradient():
    hidden = torch.randn(1, 4, 3, requires_grad=True)
    head = torch.nn.Linear(3, 2)
    pred = torch.randn(1, 4, 2, requires_grad=True)
    total, prediction, report = withdrawal.continuation_loss(
        pred, torch.zeros_like(pred), head(hidden), torch.tensor([[0, 1, -1, 0]]), 0.0)
    total.backward()
    assert torch.equal(total, prediction)
    assert not report.requires_grad
    assert hidden.grad is None and head.weight.grad is None
    assert pred.grad is not None


def test_enabled_report_supplies_gradient_and_excludes_corridor():
    logits = torch.tensor([[[2., -2.], [-2., 2.], [100., -100.]]], requires_grad=True)
    room = torch.tensor([[0, 1, -1]])
    pred = torch.zeros(1, requires_grad=True)
    total, _, report = withdrawal.continuation_loss(pred, pred.detach(), logits, room, 1.0)
    expected = torch.nn.functional.cross_entropy(logits[room >= 0], room[room >= 0])
    assert torch.equal(report, expected)
    total.backward()
    assert torch.equal(logits.grad[0, 2], torch.zeros(2))
    assert logits.grad[0, :2].abs().sum() > 0


def test_reset_optimizer_has_no_inherited_accumulators():
    net = r3.build('roomaux', 20)
    old = r3.make_optimizer(net, 1)
    sum(p.sum() for p in net.parameters()).backward()
    old.step()
    assert old.state
    new = withdrawal.reset_optimizer(net, 1)
    assert not new.state
    assert [g['lr'] for g in old.param_groups] == [g['lr'] for g in new.param_groups]


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def protocol(tmp_path):
    pair = {'seed': 20}
    for label, arm in [('prediction', 'base_tr'), ('reported', 'roomaux')]:
        net = r3.build(arm, 20)
        meta = r3.meta_for(arm, 20, 1, 200, 100, 'test_fixture')
        path = tmp_path / f'{label}.pt'
        torch.save({'model': prnn_state_dict(net.core), 'room_readout': net.head.state_dict(),
                    'meta': meta, 'step': 'final'}, path)
        pair[label] = {'path': str(path), 'sha256': _sha(path), 'source_revision': 'fixture-only',
                       'source_updates': 100}
    splits = {}
    rng = np.random.default_rng(1)
    for split in ('train', 'validation', 'test'):
        directory = tmp_path / split
        directory.mkdir()
        # Physical labels come from position, never from arbitrary sensory cues.
        pos = np.tile(np.array([[10, 3]], dtype=np.int32), (201, 1))
        act = np.zeros((200, 5), np.float32)
        act[:, 1] = 1
        path = directory / 'traj_00000.npz'
        np.savez(path, obs=rng.random((201, 147), dtype=np.float32), act_enc=act, pos=pos)
        splits[split] = {'directory': str(directory), 'files': [{'name': path.name, 'sha256': _sha(path)}],
                         'generation_seed': {'train': 101, 'validation': 102, 'test': 103}[split]}
    manifest = {'schema': 'room_withdrawal_v1', 'environment': 'compartment/translation',
                'source_revision': 'fixture-only', 'source_training_sha256': ['0' * 64],
                'splits': splits, 'pairs': [pair]}
    path = tmp_path / 'protocol.json'
    path.write_text(json.dumps(manifest))
    return path, manifest


def test_missing_checkpoint_fails_without_initialization(protocol):
    _, manifest = protocol
    spec = dict(manifest['pairs'][0]['prediction'], path='/missing/parent.pt')
    with pytest.raises(FileNotFoundError):
        withdrawal.load_parent(spec, 20, False)


def test_parent_contract_rejects_cue_or_wrong_training_objective(protocol):
    _, manifest = protocol
    spec = manifest['pairs'][0]['reported']
    ck = torch.load(spec['path'], weights_only=False)
    ck['meta']['room_weight'] = 0.0
    torch.save(ck, spec['path'])
    spec['sha256'] = _sha(Path(spec['path']))
    with pytest.raises(ValueError, match='room_weight'):
        withdrawal.load_parent(spec, 20, True)


def test_fresh_splits_are_disjoint_from_parent_training(protocol):
    _, manifest = protocol
    manifest['source_training_sha256'] = [manifest['splits']['test']['files'][0]['sha256']]
    with pytest.raises(ValueError, match='overlap'):
        withdrawal.validate_protocol(manifest, 2 * 1024 ** 3)


def test_pair_stream_is_identical(protocol):
    _, manifest = protocol
    store = r3.LeanStore(manifest['splits']['train']['directory'], 'translation')
    observed = []
    for _ in range(3):
        withdrawal.reset_stream(20)
        obs, act, room = store.batch(1)
        observed.append((obs, act, room, *r3.draw_noise(None, 1, 200, 32, torch.device('cpu'))))
    assert all(torch.equal(a, b) for a, b in zip(observed[0], observed[1]))
    assert all(torch.equal(a, b) for a, b in zip(observed[0], observed[2]))


def test_one_update_writes_all_arms_parent_and_optimizer(protocol, tmp_path):
    path, manifest = protocol
    args = argparse.Namespace(protocol=str(path), out=str(tmp_path / 'output'), updates=1,
                              batch_size=1, threads=1, max_mem_gb=2., stop_epoch=time.time() + 120,
                              save_every=1)
    assert withdrawal.run(args) == 0
    status = json.loads((tmp_path / 'output/status.json').read_text())
    assert [r['status'] for r in status['arms']] == ['completed'] * 3
    for arm in ('P_to_P', 'R_to_P', 'R_to_R'):
        ck = torch.load(tmp_path / 'output' / arm / 'seed_20/ckpt_final.pt', weights_only=False)
        assert ck['continuation_updates'] == 1
        assert ck['optimizer']['state'] and 'torch' in ck['rng']
        assert ck['parent']['source_updates'] == 100
        assert ck['meta']['room_weight'] == (1.0 if arm == 'R_to_R' else 0.0)
        assert (tmp_path / 'output' / arm / 'seed_20/evaluation.jsonl').is_file()
        initial = torch.load(tmp_path / 'output' / arm / 'seed_20/ckpt_0.pt', weights_only=False)
        parent_label = 'prediction' if arm == 'P_to_P' else 'reported'
        parent = torch.load(manifest['pairs'][0][parent_label]['path'], weights_only=False)
        assert all(torch.equal(initial['model'][key], value) for key, value in parent['model'].items())
        assert any(not torch.equal(ck['model'][key], value) for key, value in initial['model'].items())
