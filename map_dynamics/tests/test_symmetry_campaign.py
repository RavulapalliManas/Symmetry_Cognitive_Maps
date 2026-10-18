"""Focused runner checks: fixed comparisons, causal targets and resumable updates."""
import importlib
import json
import shutil

import numpy as np
import pytest
import torch


def api():
    assert importlib.util.find_spec('map_dynamics.symmetry_campaign'), 'Campaign runner is missing'
    return importlib.import_module('map_dynamics.symmetry_campaign')


def protocol():
    return {'world': {'n_rooms': 4, 'side': 3, 'steps': 9, 'seed': 43},
            'conditions': [{'name': 'transient', 'odor': 'transient', 'social': 'none'}],
            'families': ['gru'], 'widths': [8], 'objectives': ['prediction', 'shared', 'context'],
            'seeds': [0, 1], 'training': {'steps': 3, 'batch_size': 4, 'lr': .001,
            'n_train_paths': 4, 'n_test_paths': 3, 'snapshot_steps': [0, 1, 3],
            'noise_std': .01, 'max_mem_mb': 256, 'analysis_paths': 3}}


def test_fixed_factorial_has_unique_runs_and_paired_data_seeds():
    jobs = api().make_runs(protocol())
    assert len(jobs) == 6
    assert len({j['run_id'] for j in jobs}) == len(jobs)
    for seed in (0, 1):
        paired = [j for j in jobs if j['seed'] == seed]
        assert len({j['data_seed'] for j in paired}) == 1
        assert {j['objective'] for j in paired} == {'prediction', 'shared', 'context'}
    bad = protocol()
    bad['conditions'].append(dict(bad['conditions'][0]))
    with pytest.raises(ValueError, match='duplicate'):
        api().make_runs(bad)


def test_targets_are_current_state_and_predictions_are_next_observation():
    data = {'obs': np.arange(2*5*3, dtype=np.float32).reshape(2, 5, 3),
            'actions': np.zeros((2, 5, 4), np.float32),
            'target': np.arange(2*5*5, dtype=np.float32).reshape(2, 5, 5)}
    x, prediction, task = api().tensor_data(data, 'context', 'cpu')
    np.testing.assert_array_equal(x[:, :, :3].numpy(), data['obs'][:, :-1])
    np.testing.assert_array_equal(prediction.numpy(), data['obs'][:, 1:])
    np.testing.assert_array_equal(task.numpy(), data['target'][:, :-1, 1:])
    _, _, shared = api().tensor_data(data, 'shared', 'cpu')
    np.testing.assert_array_equal(shared.numpy(), np.repeat(data['target'][:, :-1, :1], 4, axis=-1))


def test_small_training_exports_activity_and_optimizer_rng_then_resumes(tmp_path, monkeypatch):
    runner = api()
    config = protocol()
    job = runner.make_runs(config)[0]
    first = runner.run_one(config, job, tmp_path / 'first', device='cpu', stop_step=1)
    assert first['status'] == 'paused'
    checkpoint = tmp_path / 'first' / 'checkpoint.pt'
    saved = torch.load(checkpoint, weights_only=False)
    assert set(saved) >= {'model', 'optimizer', 'generator_state', 'step', 'job', 'protocol'}
    assert saved['step'] == 1
    torch.manual_seed(99999)
    resumed = runner.run_one(config, job, tmp_path / 'first', device='cpu', resume=True)
    restored = torch.load(checkpoint, weights_only=False)
    torch.testing.assert_close(restored['torch_rng'], saved['torch_rng'], rtol=0, atol=0)
    direct = runner.run_one(config, job, tmp_path / 'direct', device='cpu')
    assert resumed['status'] == direct['status'] == 'completed'
    a = torch.load(checkpoint, weights_only=False)
    b = torch.load(tmp_path / 'direct' / 'checkpoint.pt', weights_only=False)
    for key in a['model']:
        torch.testing.assert_close(a['model'][key], b['model'][key], rtol=0, atol=0)
    wider = {**job, 'width': 16, 'run_id': job['run_id'].replace('h8', 'h16')}
    runner.run_one(config, wider, tmp_path / 'wider', device='cpu')
    c = torch.load(tmp_path / 'wider' / 'checkpoint.pt', weights_only=False)
    torch.testing.assert_close(b['generator_state'], c['generator_state'], rtol=0, atol=0)
    for step in (0, 1, 3):
        path = tmp_path / 'first' / f'population_{step:06d}.npz'
        assert path.is_file()
        with np.load(path, allow_pickle=False) as population:
            assert population['hidden'].shape[:2] == population['room'].shape
            assert set(population['split']) == {'train', 'test'}
            fit = population['path_id'][population['split'] == 'train']
            test = population['path_id'][population['split'] == 'test']
            assert not set(fit) & set(test)
    config['analysis'] = {'max_points': 32, 'max_fit_points': 64, 'max_map_points': 64,
                          'n_shuffles': 1, 'start_t': 4, 'workers': 1}
    analysis_run = tmp_path / 'analysis' / 'runs' / job['run_id']
    analysis_run.mkdir(parents=True)
    shutil.copy(tmp_path / 'first' / 'population_000003.npz', analysis_run)
    original_load = np.load
    activity_loads = []
    def counted_load(path, *args, **kwargs):
        activity_loads.append(str(path))
        return original_load(path, *args, **kwargs)
    monkeypatch.setattr(np, 'load', counted_load)
    summary = runner.analyze_all(tmp_path / 'analysis', config)
    assert len(activity_loads) == 1
    monkeypatch.setattr(np, 'load', original_load)
    assert len(summary) == 1
    assert summary[0]['n_paths'] == 3
    assert summary[0]['trained_head_mse'] is None  # Prediction-only task head is untrained.
    assert (analysis_run / 'population_000003' / 'time_control' / 'population_topology.json').is_file()
    second_run = tmp_path / 'parallel' / 'runs' / job['run_id']
    second_run.mkdir(parents=True)
    shutil.copy(tmp_path / 'first' / 'population_000003.npz', second_run)
    shutil.copy(tmp_path / 'first' / 'population_000001.npz', second_run)
    config['analysis']['workers'] = 1
    serial = runner.analyze_all(tmp_path / 'parallel', config)
    config['analysis']['workers'] = 2
    parallel = runner.analyze_all(tmp_path / 'parallel', config)
    assert serial == parallel
    execution = json.loads((tmp_path / 'parallel' / 'analysis_execution.json').read_text())
    assert execution['workers'] == 2
    references = tmp_path / 'references'
    runner.reference_banks(config, [job], references)
    assert (references / 'references' / 'transient_s0' / 'history_reference.npz').is_file()
    with pytest.raises(FileExistsError):
        runner.run_one(config, job, tmp_path / 'direct', device='cpu')


def test_time_control_fits_training_episodes_and_removes_a_time_only_circle():
    angle = np.arange(16) * 2*np.pi/16
    circle = np.stack([np.cos(angle), np.sin(angle)], axis=-1)
    hidden = np.broadcast_to(circle, (8, 16, 2)).copy()
    split = np.array(['train']*4 + ['test']*4)
    residual, fitted = api().remove_time_mean(hidden, split)
    np.testing.assert_allclose(residual, 0, atol=1e-15)
    changed = hidden.copy()
    changed[4:] *= 100
    _, other = api().remove_time_mean(changed, split)
    np.testing.assert_array_equal(fitted, other)


def test_analysis_concurrency_rejects_an_unbounded_worker_plan(tmp_path):
    with pytest.raises(ValueError, match='workers'):
        api().analyze_all(tmp_path, {'analysis': {'workers': 4}})
