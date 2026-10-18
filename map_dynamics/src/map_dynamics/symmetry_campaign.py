"""Bounded, resumable symmetry experiments and population recordings on AWS.

One job owns each output directory. Resident dataset bound: E*T*(D+A+K)*4
bytes per device copy. Activation allowance: B*T*H*4*96 bytes plus attention
workspace B*heads*T*T*4*layers*4. Reject plans above max_mem_mb before transfer.
Population export streams batches into one capped host array; no model bank.
The external managed worker enforces host/CUDA/time/dollar limits and S3 sync.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from .multisensory_world import describe, generate, symmetry_audit, exact_history_reference
from .symmetry_models import build_model, loss_terms


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def remove_time_mean(hidden, split):
    """Remove the training mean at each sequence position from every episode."""
    mean = hidden[np.asarray(split) == 'train'].mean(axis=0)
    return hidden - mean[None], mean


def make_runs(protocol):
    """Enumerate predeclared contrasts, with no test-score selection."""
    rows = protocol.get('comparisons', [protocol])
    jobs, identities = [], set()
    for row in rows:
        conditions = row.get('conditions', protocol.get('conditions', []))
        if len({c['name'] for c in conditions}) != len(conditions):
            raise ValueError('duplicate condition name')
        axes = [conditions, row.get('families', protocol.get('families', [])),
                row.get('widths', protocol.get('widths', [])),
                row.get('objectives', protocol.get('objectives', [])), protocol['seeds']]
        for condition, family, width, objective, seed in itertools.product(*axes):
            identity = (condition['name'], family, width, objective, seed)
            if identity in identities:
                raise ValueError(f'duplicate run: {identity}')
            identities.add(identity)
            if objective not in ('prediction', 'shared', 'context'):
                raise ValueError('unknown objective')
            jobs.append(dict(run_id=f"{condition['name']}_{family}_h{width}_{objective}_s{seed}",
                             condition=condition, family=family, width=width, objective=objective,
                             seed=seed, data_seed=int(protocol['world'].get('seed', 0)) + seed))
    if not jobs:
        raise ValueError('empty experiment schedule')
    return jobs


def tensor_data(data, objective, device):
    """State t sees obs[t], arrival action[t]; prediction target is obs[t+1]."""
    x = np.concatenate((data['obs'][:, :-1], data['actions'][:, :-1]), axis=-1)
    target = data['target'][:, :-1, 1:]
    if objective == 'shared':
        target = np.repeat(data['target'][:, :-1, :1], target.shape[-1], axis=-1)
    return tuple(torch.as_tensor(v, device=device) for v in (x, data['obs'][:, 1:], target))


def world_config(protocol, job, n_paths, topology=None):
    return {**protocol['world'], **job['condition'], 'seed': job['data_seed'],
            'n_paths': n_paths, **({'topology': topology} if topology else {})}


def selected(data, n_paths):
    ids = np.unique(data['path_id'])[:n_paths]
    return np.flatnonzero(np.isin(data['path_id'], ids))


@torch.no_grad()
def record_population(model, fit, test, protocol, path, job, step, device):
    """Record fixed train/test paths; analyst labels enter only this artifact."""
    count = int(protocol['training'].get('analysis_paths', 32))
    parts, values = [], {key: [] for key in ('room', 'local_rc', 'heading', 'path_id', 'target', 'obs', 'layout_id')}
    predictions, tasks, next_obs = [], [], []
    split = []
    was_training = model.training
    model.eval()
    for name, data in (('train', fit), ('test', test)):
        ids = selected(data, count)
        x, _, _ = tensor_data(data, job['objective'], 'cpu')
        hidden = np.empty((len(ids), x.shape[1], job['width']), np.float32)
        prediction = np.empty((len(ids), x.shape[1], 32), np.float32)
        task = np.empty((len(ids), x.shape[1], fit['target'].shape[-1]-1), np.float32)
        for start in range(0, len(ids), 64):
            batch_ids = ids[start:start + 64]
            outputs = model(x[batch_ids].to(device))
            for destination, value in zip((prediction, task, hidden), outputs):
                destination[start:start + len(batch_ids)] = value.float().cpu().numpy()
        parts.append(hidden)
        predictions.append(prediction)
        tasks.append(task)
        next_obs.append(data['obs'][ids, 1:])
        for key in values:
            value = data[key][ids]
            values[key].append(value[:, :-1] if value.ndim > 1 else value)
        split.extend([name] * len(ids))
    arrays = {key: np.concatenate(value) for key, value in values.items()}
    arrays.update(hidden=np.concatenate(parts), split=np.asarray(split), optimizer_step=np.asarray(step),
                  prediction=np.concatenate(predictions), task_output=np.concatenate(tasks), next_obs=np.concatenate(next_obs),
                  job_json=np.asarray(json.dumps(job, sort_keys=True)),
                  population_definition=np.asarray(model.architecture_spec(arrays['room'].shape[1])['population']))
    np.savez_compressed(path, **arrays)
    model.train(was_training)


def checkpoint(path, model, optimizer, generator, noise_generator, step, job, protocol):
    temporary = path.with_suffix('.tmp')
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                    generator_state=generator.get_state(), noise_generator_state=noise_generator.get_state(), step=step, job=job, protocol=protocol,
                    torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                    source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                   (Path(__file__), Path(__file__).with_name('symmetry_models.py'),
                                    Path(__file__).with_name('multisensory_world.py'))}), temporary)
    os.replace(temporary, path)


def run_one(protocol, job, out, device='cuda', stop_step=None, resume=False, deadline=None):
    out = Path(out)
    if out.exists() and not resume:
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    train = protocol['training']
    fit = generate(world_config(protocol, job, train['n_train_paths']), 'train')
    test = generate(world_config(protocol, job, train['n_test_paths']), 'test')
    config = dict(family=job['family'], width=job['width'], layers=train.get('layers', 1),
                  heads=4, noise_std=train.get('noise_std', 0.))
    batch, length, width = train['batch_size'], fit['obs'].shape[1]-1, job['width']
    data_bytes = 3 * sum(v.nbytes for v in fit.values() if isinstance(v, np.ndarray))
    planned = data_bytes + batch*length*width*4*96 + batch*4*length*length*4*config['layers']*4
    if planned > train.get('max_mem_mb', 4096) * 1024**2:
        raise ValueError(f'planned tensors {planned} exceed memory cap')
    model = build_model(config, fit['obs'].shape[-1] + fit['actions'].shape[-1],
                        fit['obs'].shape[-1], fit['target'].shape[-1]-1, job['seed']).to(device)
    x, y, task = tensor_data(fit, job['objective'], device)
    optimizer = torch.optim.Adam(model.parameters(), lr=train['lr'], fused=torch.device(device).type == 'cuda')
    generator = torch.Generator(device=device).manual_seed(700001 + job['seed'])
    noise_generator = torch.Generator(device=device).manual_seed(800001 + job['seed'])
    first, path = 0, out / 'checkpoint.pt'
    if resume:
        saved = torch.load(path, map_location=device, weights_only=False)
        if saved['job'] != job or saved['protocol'] != protocol:
            raise ValueError('resume configuration differs from checkpoint')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        generator.set_state(saved['generator_state'].cpu())
        noise_generator.set_state(saved['noise_generator_state'].cpu())
        torch.set_rng_state(saved['torch_rng'].cpu())
        np.random.set_state(saved['numpy_rng'])
        if saved['cuda_rng']:
            torch.cuda.set_rng_state_all([state.cpu() for state in saved['cuda_rng']])
        first = saved['step']
    write_json(out / 'configuration.json', dict(job=job, protocol=protocol, world=describe(world_config(
        protocol, job, train['n_train_paths'])), architecture=model.architecture_spec(length),
        planned_tensor_bytes=planned, population_is_complete_memory=model.architecture_spec(length)['population_is_complete_memory']))
    final = int(train['steps'])
    snapshots = set(train['snapshot_steps']) | {final}
    if first == 0:
        checkpoint(path, model, optimizer, generator, noise_generator, 0, job, protocol)
        record_population(model, fit, test, protocol, out / 'population_000000.npz', job, 0, device)
    loss_start = int(train.get('loss_start_t', 1))
    started = time.monotonic()
    step = first
    status = 'completed'
    with (out / 'training.csv').open('a' if resume else 'w', newline='') as stream:
        log = csv.DictWriter(stream, fieldnames=['step', 'prediction', 'task', 'activity', 'total', 'elapsed_seconds'])
        if not resume:
            log.writeheader()
        for step in range(first + 1, final + 1):
            if deadline is not None and time.time() >= deadline - 60:
                step -= 1
                status = 'censored_deadline'
                break
            ids = torch.randint(len(x), (batch,), generator=generator, device=device)
            noise = torch.randn((batch, length, width), generator=noise_generator, device=device) * config['noise_std']
            optimizer.zero_grad(set_to_none=True)
            outputs = model(x[ids], noise=noise)
            terms = loss_terms(tuple(v[:, loss_start:] for v in outputs), y[ids, loss_start:],
                               task[ids, loss_start:], 0. if job['objective'] == 'prediction' else 1.,
                               train.get('activity_weight', 0.))
            if not torch.isfinite(terms['total']):
                raise FloatingPointError('nonfinite training loss')
            terms['total'].backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            if not torch.isfinite(norm):
                raise FloatingPointError('nonfinite gradient')
            optimizer.step()
            if step == first + 1 or step % train.get('log_every', 100) == 0:
                log.writerow(dict(step=step, **{k: float(v.detach()) for k, v in terms.items()},
                                  elapsed_seconds=time.monotonic()-started))
                stream.flush()
            if step in snapshots or step == stop_step:
                checkpoint(path, model, optimizer, generator, noise_generator, step, job, protocol)
                record_population(model, fit, test, protocol, out / f'population_{step:06d}.npz', job, step, device)
            if step == stop_step and step < final:
                status = 'paused'
                break
    checkpoint(path, model, optimizer, generator, noise_generator, step, job, protocol)
    if status == 'completed' and protocol.get('transfer', {}).get('topology'):
        transfer = generate(world_config(protocol, job, train['analysis_paths'], protocol['transfer']['topology']), 'transfer')
        record_population(model, fit, transfer, protocol, out / f'transfer_{step:06d}.npz', job, step, device)
    result = dict(status=status, step=step, planned_steps=final, run_id=job['run_id'],
                  elapsed_seconds=time.monotonic()-started,
                  peak_cuda_bytes=torch.cuda.max_memory_allocated() if torch.device(device).type == 'cuda' else 0)
    write_json(out / 'status.json', result)
    return result


def score_population(path, output, data=None):
    """Identical train-only ridge for all objectives; write one row per path."""
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    if data is None:
        with np.load(path, allow_pickle=False) as saved:
            data = {key: saved[key] for key in saved.files}
    fit, test = data['split'] == 'train', data['split'] == 'test'
    start = 4
    hidden = data['hidden'][:, start:]
    target = data['target'][:, start:, 1:]
    objective = json.loads(str(data['job_json'].item()))['objective']
    head_target = (np.repeat(data['target'][:, start:, :1], target.shape[-1], axis=-1)
                   if objective == 'shared' else target)
    h = hidden.shape[-1]
    scaler = StandardScaler().fit(hidden[fit].reshape(-1, h))
    readout = Ridge(alpha=1., solver='svd').fit(scaler.transform(hidden[fit].reshape(-1, h)),
                                              target[fit].reshape(-1, target.shape[-1]))
    prediction = readout.predict(scaler.transform(hidden[test].reshape(-1, h))).reshape(target[test].shape)
    current = data['obs'][:, start:]
    input_scaler = StandardScaler().fit(current[fit].reshape(-1, current.shape[-1]))
    input_readout = Ridge(alpha=1., solver='svd').fit(
        input_scaler.transform(current[fit].reshape(-1, current.shape[-1])), target[fit].reshape(-1, target.shape[-1]))
    input_prediction = input_readout.predict(input_scaler.transform(current[test].reshape(-1, current.shape[-1]))).reshape(target[test].shape)
    rows = []
    for i, episode in enumerate(np.flatnonzero(test)):
        error = np.square(prediction[i]-target[episode]).mean()
        local = data['target'][episode, start:, :1] / target.shape[-1]
        rows.append(dict(path_id=int(data['path_id'][episode]), episode=int(episode), mse=float(error),
                         context_blind_mse=float(np.square(local-target[episode]).mean()),
                         current_input_mse=float(np.square(input_prediction[i]-target[episode]).mean()),
                         trained_head_mse=(float(np.square(data['task_output'][episode, start:]-head_target[episode]).mean())
                                           if objective != 'prediction' else None),
                         n_time_rows=len(prediction[i])))
    with Path(output).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return dict(mse=float(np.square(prediction-target[test]).mean()),
                n_paths=int(len(np.unique(data['path_id'][test]))), n_time_rows=int(target[test].shape[0]*target.shape[1]),
                context_blind_mse=float(np.mean([r['context_blind_mse'] for r in rows])),
                current_input_mse=float(np.mean([r['current_input_mse'] for r in rows])),
                trained_head_mse=(float(np.mean([r['trained_head_mse'] for r in rows])) if objective != 'prediction' else None),
                trained_head_objective=objective,
                prediction_mse=float(np.square(data['prediction'][test, start:]-data['next_obs'][test, start:]).mean()),
                repeat_frame_mse=float(np.square(data['obs'][test, start:]-data['next_obs'][test, start:]).mean()),
                ridge_alpha=1., start_t=start)


def _analyze_recording(arguments):
    """One worker owns one recording and its complete output directory."""
    from .population_topology import analyze_population
    path, analysis = arguments
    path = Path(path)
    destination = path.parent / path.stem
    destination.mkdir(exist_ok=True)
    with np.load(path, allow_pickle=False) as saved:
        data = {key: saved[key] for key in saved.files}
    hidden = data['hidden']
    job = json.loads(str(data['job_json'].item()))
    result = analyze_population(hidden, data, {**analysis, 'output_dir': str(destination)})
    residual, time_mean = remove_time_mean(hidden, data['split'])
    time_output = destination / 'time_control'
    time_result = analyze_population(residual, data, {**analysis, 'output_dir': str(time_output)})
    np.save(time_output / 'training_time_mean.npy', time_mean)
    task_score = score_population(path, destination / 'task_per_path.csv', data=data)
    write_json(destination / 'task_score.json', task_score)
    return dict(run_id=job['run_id'], step=int(data['optimizer_step']), **task_score,
                bank='transfer' if path.name.startswith('transfer') else 'heldout_paths',
                room_accuracy=result['decoding']['room']['balanced_accuracy'],
                h1_lifetime=result['topology']['h1']['longest_lifetime'],
                time_control_h1=time_result['topology']['h1']['longest_lifetime'])


def analyze_all(root, config):
    """Stream independent recordings through at most three CPU workers.

    Each worker holds one recording and <=2GiB of declared analysis arrays.
    Three array budgets plus 4GiB for runtimes fit below the worker's external
    12GiB cgroup limit. Only file paths and small summary rows cross processes.
    Spawn avoids inheriting a CUDA context; each output has one writer.
    """
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    root = Path(root)
    analysis = config.get('analysis', {})
    workers = analysis.get('workers', 3)
    if type(workers) is not int or not 1 <= workers <= 3:
        raise ValueError('analysis workers must be between one and three')
    array_cap = analysis.get('max_memory_bytes', 2*1024**3)
    if array_cap > 2*1024**3:
        raise ValueError('analysis array memory cap cannot exceed 2GiB per worker')
    paths = sorted(list(root.glob('runs/*/population_*.npz')) + list(root.glob('runs/*/transfer_*.npz')))
    write_json(root / 'analysis_execution.json', dict(workers=workers, n_recordings=len(paths),
        aggregate_array_budget_bytes=workers*array_cap, host_service_memory_cap_bytes=12*1024**3,
        resident_recordings_per_worker=1, process_start_method='spawn',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    rows = []
    work = [(str(path), analysis) for path in paths]
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) if workers > 1 else None
    try:
        results = pool.map(_analyze_recording, work) if pool else map(_analyze_recording, work)
        for row in results:
            rows.append(row)
            write_json(root / 'analysis_summary.json', rows)
            print(json.dumps(row), flush=True)
    finally:
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)
    write_json(root / 'analysis_summary.json', rows)
    return rows


def benchmark_batch(protocol, out, device):
    """Choose one common batch by aggregate throughput, without testing scores."""
    results = []
    length = protocol['world']['steps']-1
    for batch in protocol['training']['benchmark_batches']:
        for family in ('rnn', 'gru', 'transformer'):
            model = build_model(dict(family=family, width=128, layers=1, heads=4), 36, 32,
                                protocol['world']['n_rooms'], 0).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=.001, fused=True)
            x = torch.zeros(batch, length, 36, device=device)
            target = torch.zeros(batch, length, 32, device=device)
            task = torch.zeros(batch, length, protocol['world']['n_rooms'], device=device)
            noise = torch.zeros(batch, length, 128, device=device)
            torch.cuda.reset_peak_memory_stats()
            for update in range(25):
                if update == 5:
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                loss_terms(model(x, noise=noise), target, task, 1., 0.)['total'].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
            torch.cuda.synchronize()
            seconds = (time.perf_counter()-start)/20
            results.append(dict(batch_size=batch, family=family, seconds_per_update=seconds,
                                examples_per_second=batch/seconds, peak_bytes=torch.cuda.max_memory_allocated()))
            del model, optimizer, x, target, task, noise
            torch.cuda.empty_cache()
    candidates = protocol['training']['benchmark_batches']
    chosen = max(candidates, key=lambda b: b/sum(r['seconds_per_update'] for r in results if r['batch_size'] == b))
    write_json(Path(out)/'gpu_benchmark.json', dict(results=results, selected_batch=chosen,
        selection='maximum aggregate examples/second across all three families; five warmup, twenty timed updates',
        torch_version=torch.__version__, cuda_version=torch.version.cuda, gpu=torch.cuda.get_device_name()))
    return chosen


def reference_banks(protocol, jobs, out):
    """Save available-history references once per condition and data seed."""
    seen = set()
    for job in jobs:
        key = (job['condition']['name'], job['data_seed'])
        if key in seen:
            continue
        seen.add(key)
        path = Path(out)/'references'/f'{key[0]}_s{job["seed"]}'
        path.mkdir(parents=True, exist_ok=False)
        config = world_config(protocol, job, protocol['training']['analysis_paths'])
        write_json(path/'symmetry_audit.json', symmetry_audit(config))
        data = generate(config, 'test')
        np.savez_compressed(path/'test_bank.npz', **{k: v for k, v in data.items() if isinstance(v, np.ndarray)})
        if config.get('social', 'none') == 'none':
            reference = exact_history_reference(data, config)
            np.savez_compressed(path/'history_reference.npz', **{k: v for k, v in reference.items() if isinstance(v, np.ndarray)})
            write_json(path/'history_contract.json', {k: v for k, v in reference.items() if not isinstance(v, np.ndarray)})
        else:
            write_json(path/'history_contract.json', {'status': 'joint_other_agent_Bayes_reference_not_implemented',
                'boundary': 'Do not assert that the fixed agent resolves complete room identity.'})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('train', 'analyze', 'describe'))
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--max-seconds', type=float, default=3600)
    args = parser.parse_args()
    protocol = yaml.safe_load(args.config.read_text())
    if args.seeds is not None and args.seeds != protocol['seeds']:
        raise ValueError('runner seeds differ from frozen protocol')
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = make_runs(protocol)
    if args.command == 'describe':
        write_json(args.out / 'schedule.json', jobs)
        print(json.dumps(dict(n_runs=len(jobs), protocol=protocol)))
    elif args.command == 'analyze':
        analyze_all(args.out, protocol)
    else:
        device = torch.device(args.device)
        if device.type == 'cuda':
            if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name():
                raise RuntimeError('campaign requires the authorized NVIDIA L4')
            torch.cuda.set_per_process_memory_fraction((20*1024**3)/torch.cuda.get_device_properties(0).total_memory,
                                                       device=torch.device('cuda', 0))
            torch.backends.cudnn.benchmark = False
            torch.set_float32_matmul_precision('high')
        deadline = time.time() + args.max_seconds
        write_json(args.out / 'registered_protocol.json', protocol)
        if device.type == 'cuda' and protocol['training'].get('benchmark_batches'):
            protocol['training']['batch_size'] = benchmark_batch(protocol, args.out, args.device)
        write_json(args.out / 'protocol.json', protocol)
        write_json(args.out / 'schedule.json', jobs)
        reference_banks(protocol, jobs, args.out)
        results = []
        for job in jobs:
            if time.time() >= deadline-120:
                results.append(dict(run_id=job['run_id'], status='not_started_deadline'))
                continue
            disk_bytes = sum(p.stat().st_size for p in args.out.rglob('*') if p.is_file())
            if disk_bytes > 24*1024**3:
                results.append(dict(run_id=job['run_id'], status='not_started_disk_cap'))
                continue
            result = run_one(protocol, job, args.out / 'runs' / job['run_id'], args.device, deadline=deadline)
            results.append(result)
            write_json(args.out / 'campaign_status.json', results)
            print(json.dumps(result), flush=True)
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        write_json(args.out / 'campaign_status.json', results)


if __name__ == '__main__':
    main()
