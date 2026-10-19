"""Run the torus-anchoring study on one GPU host; analysis runs beside training.

Training uses the GPU; two CPU processes analyze finished jobs (BLAS threads 1).
New jobs stop `--train-stop-seconds` before the deadline so analysis and the
archive finish inside the allocation. Every job ends as completed, failed,
censored or unstarted in status.jsonl; nothing is retried.

    python scripts/run_torus_study.py --protocol configs/protocols/torus_anchoring_A10G.yaml \
        --output /data/torus --deadline-epoch <unix> [--profile]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def analyze_job(output, job_id, layout, source_layout, group, shuffles, min_shift, objects='s1'):
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    import torch
    from map_dynamics.legacy import LegacyModules
    from map_dynamics.torus_study import analyze, build_world
    torch.set_num_threads(1)
    legacy = LegacyModules(ROOT / 'legacy_reference')
    job_dir = Path(output) / 'jobs' / job_id
    destination = Path(output) / 'analysis' / job_id
    destination.mkdir(parents=True, exist_ok=True)
    worlds = {layout: build_world(legacy, layout, group, objects)}
    files = sorted(job_dir.glob('checkpoint_*.npz'))
    if (job_dir / 'return_source.npz').exists():
        worlds[source_layout] = build_world(legacy, source_layout, group, objects)
        files.append(job_dir / 'return_source.npz')
    rows = []
    for path in files:
        data = np.load(path)
        recording = {'activity': data['activity'], 'states': data['states'], 'loss': float(data['loss']),
                     'phase': data['phase'] if data['phase'].size else None}
        world = worlds[source_layout if path.name == 'return_source.npz' else layout]
        rng = np.random.default_rng(int(hashlib.sha256((job_id + path.name).encode()).hexdigest()[:8], 16))
        summary, maps = analyze(world, recording, rng, place_shuffles=shuffles, min_shift=min_shift)
        summary.update(job=job_id, file=path.name, layout=world.layout)
        np.save(destination / (path.stem + '_maps.npy'), maps.astype(np.float16))
        rows.append(summary)
    (destination / 'summary.json').write_text(json.dumps(rows, indent=2) + '\n')
    return job_id


_WORKER = {}


def train_job(protocol, output, job, device, deadline):
    """Train one job in a spawned worker; legacy modules and worlds are cached per process."""
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    import torch
    from map_dynamics.legacy import LegacyModules
    from map_dynamics.torus_study import build_world, run_job, world_key
    torch.set_num_threads(1)
    if 'legacy' not in _WORKER:
        _WORKER['legacy'] = LegacyModules(ROOT / 'legacy_reference')
        _WORKER['config'] = yaml.safe_load(Path(protocol).read_text())
        _WORKER['worlds'] = {}
    legacy, config, worlds = _WORKER['legacy'], _WORKER['config'], _WORKER['worlds']
    needed = [world_key(job)] + ([(job.get('objects', 's1'), config['source'])] if job['phase'] == 'transfer' else [])
    for objects, layout in needed:
        if (objects, layout) not in worlds:
            worlds[(objects, layout)] = build_world(legacy, layout, config['group'], objects)
    try:
        return run_job(legacy, config, job, worlds, output, device, deadline)
    finally:
        torch.cuda.empty_cache() if device == 'cuda' else None


def profile_worker(protocol, device, epochs, barrier):
    """Train `epochs` epochs of one width-matched source model; return wall seconds after the barrier."""
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    import torch
    from map_dynamics.legacy import LegacyModules
    from map_dynamics.torus_study import PriorPredictor, build_world, make_bank, policy, train_epoch
    torch.set_num_threads(1)
    config = yaml.safe_load(Path(protocol).read_text())
    legacy = LegacyModules(ROOT / 'legacy_reference')
    condition = (config.get('conditions') or [{}])[0]
    world = build_world(legacy, config['source'], config['group'], condition.get('objects', 's1'))
    model = PriorPredictor(legacy, 'none', config['width'], 0, config['horizon'],
                           future=condition.get('future', 'withheld')).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    banks = [make_bank(world, policy(legacy), 99 + e, frames=config['frames']) for e in range(epochs)]
    train_epoch(model, optimizer, banks[0], config['training']['batch_size'], tuple(config['anchors']), 0)  # warm-up
    barrier.wait()
    start = time.monotonic()
    for e, bank in enumerate(banks):
        train_epoch(model, optimizer, bank, config['training']['batch_size'], tuple(config['anchors']), e)
    torch.cuda.synchronize() if device == 'cuda' else None
    return time.monotonic() - start


def profile_concurrency(protocol, device, counts, epochs=3):
    """Aggregate epochs per second when `n` jobs train at once on one GPU, for each n in counts."""
    import multiprocessing
    context = multiprocessing.get_context('spawn')
    rows = []
    for n in counts:
        with context.Manager() as manager:
            barrier = manager.Barrier(n)
            with ProcessPoolExecutor(max_workers=n, mp_context=context) as workers:
                seconds = list(workers.map(profile_worker, [protocol] * n, [device] * n, [epochs] * n, [barrier] * n))
        rows.append({'workers': n, 'seconds': seconds, 'epochs_per_second': n * epochs / max(seconds)})
        print(json.dumps(rows[-1]), flush=True)
    return rows


def profile_ensemble(legacy, config, world, device, sizes, epochs=3):
    """Aggregate epochs per second for ensembles of each size, one world, the first condition's mode."""
    import torch
    from map_dynamics.ensemble_training import Ensemble, TrajectorySampler, train_epoch as ensemble_epoch
    from map_dynamics.torus_study import PriorPredictor, policy
    condition = (config.get('conditions') or [{}])[0]
    rows = []
    for K in sizes:
        models = [PriorPredictor(legacy, 'none', config['width'], k, config['horizon'],
                                 future=condition.get('future', 'withheld')).to(device) for k in range(K)]
        ensemble = Ensemble(models, ['full'] * K, config['anchors'], 1e-3)
        sampler = TrajectorySampler([world] * K, policy(legacy), device)
        generator = torch.Generator(device=device).manual_seed(0)
        ensemble_epoch(ensemble, sampler, config['frames'], config['training']['batch_size'], generator)  # warm-up
        torch.cuda.synchronize() if device == 'cuda' else None
        start = time.monotonic()
        for _ in range(epochs):
            ensemble_epoch(ensemble, sampler, config['frames'], config['training']['batch_size'], generator)
        torch.cuda.synchronize() if device == 'cuda' else None
        seconds = time.monotonic() - start
        rows.append({'ensemble': K, 'seconds': seconds, 'epochs_per_second': K * epochs / seconds,
                     'peak_cuda_bytes': torch.cuda.max_memory_allocated() if device == 'cuda' else None})
        print(json.dumps(rows[-1]), flush=True)
        del models, ensemble, sampler
        torch.cuda.empty_cache() if device == 'cuda' else None
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--deadline-epoch', type=float, required=True)
    parser.add_argument('--train-stop-seconds', type=float, default=2400)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--profile', action='store_true', help='Time two epochs of one source job and exit')
    parser.add_argument('--conditions', nargs='*', help='Run only these condition tags, e.g. none-m00 none-m50')
    parser.add_argument('--min-free-gb', type=float, default=15.0)
    parser.add_argument('--workers', type=int, default=1,
                        help='jobs trained at once on the one GPU; a job starts only after its parent completed')
    parser.add_argument('--profile-workers', type=int, nargs='*', default=[],
                        help='with --profile, also measure throughput at these worker counts')
    parser.add_argument('--ensemble', type=int, default=0,
                        help='train up to this many jobs of one rollout mode as one batched ensemble')
    parser.add_argument('--profile-ensemble', type=int, nargs='*', default=[],
                        help='with --profile, also measure ensemble throughput at these sizes')
    args = parser.parse_args()
    import torch
    from map_dynamics.legacy import LegacyModules
    from map_dynamics.topology_arenas import single_view_entropy
    from map_dynamics.torus_study import (build_world, jobs, make_bank, policy, PriorPredictor,
                                          run_job, train_epoch)
    config = yaml.safe_load(args.protocol.read_text())
    legacy = LegacyModules(ROOT / 'legacy_reference')
    args.output.mkdir(parents=True, exist_ok=True)
    layouts = [config['source']] + [t for t in config['targets'] if t != config['source']]
    planned = jobs(config)
    if args.conditions:
        planned = [j for j in planned
                   if j.get('tag', f"{j.get('objects', 's1')}-m{int(round(100 * j.get('mask', 0.0))):02d}") in args.conditions]
        if not planned:
            raise ValueError(f'No jobs match conditions {args.conditions}')
    object_conditions = sorted({job.get('objects', 's1') for job in planned})
    worlds = {(o, name): build_world(legacy, name, config['group'], o) for o in object_conditions for name in layouts}
    ambiguity = {f'{o}|{name}': {'states': len(w.states),
                                 'mean_single_view_entropy_bits': float(single_view_entropy(w.views).mean())}
                 for (o, name), w in worlds.items()}
    (args.output / 'view_ambiguity.json').write_text(json.dumps(ambiguity, indent=2) + '\n')
    if args.profile:
        world = worlds[(object_conditions[0], config['source'])]
        model = PriorPredictor(legacy, 'torus', config['width'], 0, config['horizon']).to(args.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        timings = []
        for epoch in range(2):
            bank = make_bank(world, policy(legacy), 99 + epoch, frames=config['frames'])
            start = time.monotonic()
            train_epoch(model, optimizer, bank, config['training']['batch_size'], tuple(config['anchors']), epoch)
            torch.cuda.synchronize() if args.device == 'cuda' else None
            timings.append(time.monotonic() - start)
        report = {'seconds_per_epoch': timings, 'states': len(world.states),
                  'peak_cuda_bytes': torch.cuda.max_memory_allocated() if args.device == 'cuda' else None}
        if args.profile_workers:
            report['concurrency'] = profile_concurrency(str(args.protocol), args.device, args.profile_workers)
        if args.profile_ensemble:
            report['ensemble'] = profile_ensemble(legacy, config, world, args.device, args.profile_ensemble)
        (args.output / 'profile.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report), flush=True)
        return
    manifest = {'protocol': str(args.protocol), 'protocol_sha256': file_sha(args.protocol),
                'source_sha256': {str(p.relative_to(ROOT)): file_sha(p)
                                  for p in sorted((ROOT / 'src').rglob('*.py'))},
                'deadline_epoch': args.deadline_epoch, 'jobs': planned,
                'view_ambiguity': ambiguity}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    status_path = args.output / 'status.jsonl'
    finished = {}

    def log(row):
        finished[row['id']] = row['status']
        row['free_gb'] = round(shutil.disk_usage(args.output).free / 2**30, 2)
        with status_path.open('a') as handle:
            handle.write(json.dumps(row) + '\n')
            handle.flush()
            os.fsync(handle.fileno())

    evaluation = config['evaluation']
    pool = ProcessPoolExecutor(max_workers=2)
    pending = []

    def analyze_later(job):
        pending.append(pool.submit(analyze_job, str(args.output), job['id'], job['layout'],
                                   config['source'], config['group'],
                                   evaluation['place_shuffles'], evaluation['place_min_shift'],
                                   job.get('objects', 's1')))

    if args.ensemble > 0:
        from map_dynamics.ensemble_training import groups, run_group
        waiting = list(planned)
        job_deadline = args.deadline_epoch - args.train_stop_seconds + 600
        while waiting:
            ready = []
            for job in list(waiting):
                parent = job['parent']
                if parent is not None and parent not in finished:
                    continue
                waiting.remove(job)
                if parent is not None and finished[parent] != 'completed':
                    log({'id': job['id'], 'status': 'unstarted', 'reason': f'parent {parent} not completed'})
                elif time.time() >= args.deadline_epoch - args.train_stop_seconds:
                    log({'id': job['id'], 'status': 'unstarted', 'reason': 'training stop before deadline'})
                else:
                    ready.append(job)
            if not ready:
                if waiting:
                    raise RuntimeError('Jobs wait on parents that never ran')
                break
            for number, group in enumerate(groups(ready, args.ensemble)):
                if time.time() >= args.deadline_epoch - args.train_stop_seconds:
                    for job in group:
                        log({'id': job['id'], 'status': 'unstarted', 'reason': 'training stop before deadline'})
                    continue
                seed = config['training']['bank_seed'] + 7919 * (len(finished) + number)
                try:
                    for row in run_group(legacy, config, group, worlds, args.output, args.device, job_deadline, seed):
                        log(row)
                        print(json.dumps(row), flush=True)
                    for job in group:
                        analyze_later(job)
                except TimeoutError as exc:
                    for job in group:
                        log({'id': job['id'], 'status': 'censored', 'reason': str(exc)})
                except Exception as exc:
                    for job in group:
                        log({'id': job['id'], 'status': 'failed', 'error': repr(exc), 'traceback': traceback.format_exc()})
                finally:
                    torch.cuda.empty_cache() if args.device == 'cuda' else None
    elif args.workers > 1:
        import multiprocessing
        from concurrent.futures import FIRST_COMPLETED, wait
        trainers = ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn'))
        waiting, running = list(planned), {}
        job_deadline = args.deadline_epoch - args.train_stop_seconds + 600
        while waiting or running:
            for job in list(waiting):
                if len(running) >= args.workers:
                    break
                parent = job['parent']
                if parent is not None and parent not in finished:
                    continue                                    # parent still running or queued
                waiting.remove(job)
                if parent is not None and finished[parent] != 'completed':
                    log({'id': job['id'], 'status': 'unstarted', 'reason': f'parent {parent} not completed'})
                elif time.time() >= args.deadline_epoch - args.train_stop_seconds:
                    log({'id': job['id'], 'status': 'unstarted', 'reason': 'training stop before deadline'})
                elif shutil.disk_usage(args.output).free / 2**30 < args.min_free_gb:
                    log({'id': job['id'], 'status': 'unstarted', 'reason': f'free disk below {args.min_free_gb} GB'})
                else:
                    running[trainers.submit(train_job, str(args.protocol), str(args.output), job,
                                            args.device, job_deadline)] = job
            if not running:
                continue
            done, _ = wait(list(running), return_when=FIRST_COMPLETED)
            for future in done:
                job = running.pop(future)
                try:
                    result = future.result()
                    log(result)
                    print(json.dumps(result), flush=True)
                    analyze_later(job)
                except TimeoutError as exc:
                    log({'id': job['id'], 'status': 'censored', 'reason': str(exc)})
                except Exception as exc:
                    log({'id': job['id'], 'status': 'failed', 'error': repr(exc),
                         'traceback': ''.join(traceback.format_exception(exc))})
        trainers.shutdown()
    else:
        for job in planned:
            if time.time() >= args.deadline_epoch - args.train_stop_seconds:
                log({'id': job['id'], 'status': 'unstarted', 'reason': 'training stop before deadline'})
                continue
            if shutil.disk_usage(args.output).free / 2**30 < args.min_free_gb:
                log({'id': job['id'], 'status': 'unstarted', 'reason': f'free disk below {args.min_free_gb} GB'})
                continue
            if job['parent'] is not None and finished.get(job['parent']) != 'completed':
                log({'id': job['id'], 'status': 'unstarted', 'reason': f"parent {job['parent']} not completed"})
                continue
            try:
                result = run_job(legacy, config, job, worlds, args.output, args.device,
                                 args.deadline_epoch - args.train_stop_seconds + 600)
                log(result)
                print(json.dumps(result), flush=True)
                analyze_later(job)
            except TimeoutError as exc:
                log({'id': job['id'], 'status': 'censored', 'reason': str(exc)})
            except Exception as exc:
                log({'id': job['id'], 'status': 'failed', 'error': repr(exc), 'traceback': traceback.format_exc()})
            finally:
                torch.cuda.empty_cache() if args.device == 'cuda' else None
    for future in pending:
        remaining = args.deadline_epoch - 600 - time.time()
        try:
            future.result(timeout=max(remaining, 1))
        except Exception as exc:
            with (args.output / 'analysis_errors.jsonl').open('a') as handle:
                handle.write(json.dumps({'error': repr(exc)}) + '\n')
    cancelled = sum(not f.done() for f in pending)
    pool.shutdown(wait=False, cancel_futures=True)
    (args.output / 'analysis_cancelled.json').write_text(json.dumps({'not_finished': cancelled}) + '\n')
    counts = {}
    for status in finished.values():
        counts[status] = counts.get(status, 0) + 1
    (args.output / 'denominator.json').write_text(json.dumps(
        {'planned': len(planned), 'by_status': counts}, indent=2) + '\n')
    print(json.dumps({'planned': len(planned), 'by_status': counts}), flush=True)


if __name__ == '__main__':
    main()
