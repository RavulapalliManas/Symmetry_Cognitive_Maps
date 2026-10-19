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
    if True:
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
                pending.append(pool.submit(analyze_job, str(args.output), job['id'], job['layout'],
                                           config['source'], config['group'],
                                           evaluation['place_shuffles'], evaluation['place_min_shift'],
                                           job.get('objects', 's1')))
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
