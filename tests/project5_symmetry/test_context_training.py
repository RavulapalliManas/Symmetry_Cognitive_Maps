"""Focused contracts for the cue-aware predictive RNN pilot. Run on AWS."""
import copy
import csv
import json

import numpy as np
import pytest
import torch

from project5_symmetry.experiments import context_reuse as cr
from project5_symmetry.experiments import train_context_reuse as tr
from project5_symmetry.training import ensemble as ens


@pytest.fixture(scope='module')
def data():
    return cr.prepare(n_train=4, n_test=2, steps=8, seed=11)


def batch(data, noise_std=0):
    return tr.make_batch(data, [0], batch_size=2, step=3, hidden_size=8, k=2,
                         noise_std=noise_std, device='cpu')


def test_batches_exclude_heldout_paths_and_match_all_arms(data):
    for step in range(5):
        b = tr.make_batch(data, [0, 1], 3, step, hidden_size=8, k=2, device='cpu')
        selected = b['episode_ids']
        assert cr.split_masks(data)['train'][selected].all()
        for seed_index in range(2):
            start = 3 * seed_index
            for key in ('obs', 'act', 'targets', 'state', 'noise_main', 'noise_roll'):
                assert torch.equal(b[key][start], b[key][start + 1])
                assert torch.equal(b[key][start], b[key][start + 2])
        np.testing.assert_array_equal(selected, tr.batch_indices(data, [0, 1], 3, step))


def test_cues_are_intact_and_task_labels_use_current_hidden_time(data):
    b = batch(data)
    net = tr.build(seed=0, hidden_size=8, k=2, trunc=8)
    assert net.core.droplayer.p == 0
    assert torch.all(b['obs'][:, :, 0, -2:].sum(-1) == 1)
    assert torch.all(b['obs'][:, :, 1:, -2:] == 0)
    args = [b[key][0] for key in ('obs', 'act', 'state', 'noise_main', 'noise_roll')]
    pred, hidden, target, task = net(*args)
    assert pred.shape == target.shape == (2, 3, 6, 147)
    assert hidden.shape == (2, 6, 8)
    for horizon in range(3):
        torch.testing.assert_close(target[:, horizon], args[0][:, horizon:horizon + 6, :147])
    labels = b['targets'][0].clone()
    selector = torch.tensor([0., 1.])
    total, (_, auxiliary) = tr.loss_terms(pred, target, task, labels, selector, torch.tensor(1.))
    expected = torch.nn.functional.mse_loss(task[:, 1:, 0], labels[:, 1:6, 1])
    torch.testing.assert_close(auxiliary, expected)
    labels[:, 6:] += 1000
    changed, _ = tr.loss_terms(pred, target, task, labels, selector, torch.tensor(1.))
    assert torch.equal(total, changed)


def test_zero_auxiliary_weight_preserves_pixel_gradient(data):
    b = batch(data)
    net = tr.build(seed=0, hidden_size=8, k=2, trunc=8)
    pred, _, target, task = net(*(b[key][0] for key in
                                ('obs', 'act', 'state', 'noise_main', 'noise_roll')))
    total, _ = tr.loss_terms(pred, target, task, b['targets'][0], torch.tensor([1., 0.]), torch.tensor(0.))
    expected = torch.nn.functional.mse_loss(pred, target)
    ga = torch.autograd.grad(total, net.core.W, retain_graph=True)[0]
    gb = torch.autograd.grad(expected, net.core.W)[0]
    assert torch.equal(ga, gb)


def test_vmap_matches_separate_loss_gradient_and_rmsprop_step(data):
    b = batch(data)
    nets = [tr.build(seed=0, hidden_size=8, k=2, trunc=8) for _ in tr.ARMS]
    separate = copy.deepcopy(nets)
    params, buffers, base = tr.stack_ensemble(nets, b)
    selectors, weights = tr.arm_controls([0], 1., 'cpu')
    grads, (values, _) = tr.make_grad_fn(base, buffers)(params, b['obs'], b['act'], b['targets'],
                                                      selectors, weights, b['state'],
                                                      b['noise_main'], b['noise_roll'])
    opt = tr.make_optimizer(params, 2)
    clipped = {name: grads[name].clone() for name in tr.TRAINABLE}
    ens.clip_per_slice(clipped, keys=tr.TRAINABLE)
    ens.apply_grads(params, clipped, keys=tr.TRAINABLE)
    opt.step()
    for i, net in enumerate(separate):
        pred, _, target, task = net(*(b[key][i] for key in
                                    ('obs', 'act', 'state', 'noise_main', 'noise_roll')))
        total, _ = tr.loss_terms(pred, target, task, b['targets'][i], selectors[i], weights[i])
        torch.testing.assert_close(values[i], total)
        total.backward()
        for name, parameter in net.named_parameters():
            if name in tr.TRAINABLE:
                torch.testing.assert_close(grads[name][i], parameter.grad, rtol=2e-5, atol=2e-7)
        separate_params = dict(net.named_parameters())
        opt_single = ens.single_rmsprop(net.core, 2)
        opt_single.add_param_group(dict(params=list(net.task_head.parameters()),
                                       lr=ens.GLOBAL_LR * 8 ** -.5, weight_decay=0.))
        torch.nn.utils.clip_grad_norm_([separate_params[key] for key in tr.TRAINABLE], 1.)
        opt_single.step()
        for name in tr.TRAINABLE:
            torch.testing.assert_close(params[name][i], separate_params[name], rtol=2e-5, atol=2e-7)


def test_checkpoint_restore_and_terminal_export_alignment(data, tmp_path):
    net = tr.build(seed=0, hidden_size=8, k=2, trunc=8)
    meta = dict(obs_size=149, act_size=5, hidden_size=8, k=2, trunc=8, dropout_p=0.,
                hidden_init_sigma=.1, arm='conflict', seed=0, task_weight=1.,
                arch='CueTaskPRNN', data_sha256=cr.data_digest(data))
    path = tmp_path / 'checkpoint.pt'
    tr.save_checkpoint(path, net, meta, step=0, status='init')
    restored, payload = tr.load_checkpoint(path)
    assert payload['meta']['obs_size'] == 149
    hidden = tr.full_hidden(restored, data, batch_size=3)
    assert hidden.shape == (len(data['obs']), 9, 8)
    obs = torch.tensor(data['obs'])
    act = torch.tensor(data['act_enc'])
    terminal = torch.zeros(len(obs), 1, 5)
    terminal[:, 0, 1:] = torch.nn.functional.one_hot(torch.tensor(data['heading'][:, -1]).long(), 4)
    with torch.no_grad():
        expected = net.core._forward_main_trajectory(obs, torch.cat((act, terminal), 1),
                                                    state=torch.zeros(len(obs), 8))
    np.testing.assert_allclose(hidden, expected.numpy(), rtol=2e-5, atol=2e-7)
    export_path = tmp_path / 'hidden.npz'
    tr.export_hidden(restored, data, export_path)
    np.testing.assert_array_equal(cr.load_representation(export_path, data), hidden)
    payload['meta']['obs_size'] = 147
    with pytest.raises(ValueError, match='149'):
        tr.load_checkpoint(payload)


def test_tiny_bounded_train_writes_finite_logs_and_initial_final_snapshots(tmp_path):
    out = tmp_path / 'train'
    tr.main(['train', '--out', str(out), '--device', 'cpu', '--seeds', '0',
             '--hidden-size', '8', '--k', '2', '--steps', '8', '--batch-size', '2',
             '--n-train', '4', '--n-test', '2', '--n-steps', '3', '--checkpoint-every', '2',
             '--max-seconds', '60', '--max-mem-mb', '128', '--noise-std', '0'])
    status = json.loads((out / 'status.json').read_text())
    assert status['status'] == 'completed'
    with (out / 'train_log.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows and all(np.isfinite(float(row['loss'])) for row in rows)
    for arm in tr.ARMS:
        assert (out / arm / 'seed_00' / 'ckpt_0.pt').exists()
        assert (out / arm / 'seed_00' / 'ckpt_2.pt').exists()
        assert (out / arm / 'seed_00' / 'ckpt_final.pt').exists()


def test_fixed_batch_diagnostic_improves_without_claiming_convergence(data):
    b = batch(data)
    net = tr.build(seed=0, hidden_size=8, k=2, trunc=8)
    opt = ens.single_rmsprop(net.core, 2)
    values = []
    for step in range(5):
        pred, _, target, _ = net(*(b[key][0] for key in
                                  ('obs', 'act', 'state', 'noise_main', 'noise_roll')))
        loss = torch.nn.functional.mse_loss(pred, target)
        values.append(float(loss.detach()))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.core.parameters(), 1.)
        opt.step()
    assert np.isfinite(values).all()
    assert values[-1] < values[0]


def test_resource_limit_rejects_before_data_generation(tmp_path):
    with pytest.raises(ValueError, match='memory'):
        tr.main(['train', '--out', str(tmp_path / 'too-big'), '--device', 'cpu',
                 '--hidden-size', '100000', '--max-mem-mb', '1'])


@pytest.mark.parametrize(('device_arg', 'expected_index'), [('cuda', 1), ('cuda:3', 3)])
def test_cuda_allocator_receives_resolved_index_without_gpu(monkeypatch, tmp_path, device_arg, expected_index):
    from types import SimpleNamespace

    selected = []
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: selected.append(1) or 1)
    monkeypatch.setattr(torch.cuda, 'get_device_properties',
                        lambda device: SimpleNamespace(name='NVIDIA L4', total_memory=24 * 1024 ** 3))

    def allocator(fraction, device):
        assert device == torch.device('cuda', expected_index)
        raise RuntimeError('allocator reached with explicit device index')

    monkeypatch.setattr(torch.cuda, 'set_per_process_memory_fraction', allocator)
    with pytest.raises(RuntimeError, match='allocator reached with explicit device index'):
        tr.main(['train', '--out', str(tmp_path / 'mocked-cuda'), '--device', device_arg])
    assert selected == ([1] if device_arg == 'cuda' else [])
