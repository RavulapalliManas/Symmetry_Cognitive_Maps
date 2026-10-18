"""Recount the frozen multisensory campaign on AWS, without refitting estimators.

Four I/O workers each load one recording. At most 256*63*(128+32*3+4)*8
bytes per recording, plus compressed inputs and arithmetic temporaries, is
below 128 MiB per worker. Run with MemoryMax=2G and RuntimeMaxSec=900.
Only the parent writes outputs. Frames and paired rooms are not replicates.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import io
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import fmean
import time
from urllib.request import Request, urlopen

import numpy as np


def mean_range(values):
    values = list(values)
    if not values:
        return dict(n=0, mean=None, minimum=None, maximum=None, values=[])
    if not all(math.isfinite(v) for v in values):
        raise ValueError('Nonfinite aggregate input')
    return dict(n=len(values), mean=fmean(values), minimum=min(values),
                maximum=max(values), values=values)


def longest(diagram):
    return max((d-b for b, d in diagram if d is not None and math.isfinite(d)), default=0.)


def contrasts(groups, metrics):
    """All available one-factor contrasts, plus training and transfer contrasts."""
    result = []
    axes = ['condition', 'family', 'width', 'objective', 'step', 'bank']
    for axis in axes:
        other = [name for name in axes if name != axis]
        strata = defaultdict(list)
        for group in groups:
            strata[tuple(group[name] for name in other)].append(group)
        for fixed, members in sorted(strata.items()):
            for left, right in combinations(sorted(members, key=lambda g: g[axis]), 2):
                a = {row['seed']: row for row in left['rows']}
                b = {row['seed']: row for row in right['rows']}
                seeds = sorted(set(a) & set(b))
                differences = {}
                for metric in metrics:
                    valid = [s for s in seeds if a[s][metric] is not None and b[s][metric] is not None]
                    differences[metric] = dict(seeds=valid, **mean_range(b[s][metric]-a[s][metric] for s in valid))
                result.append(dict(axis=axis, fixed=dict(zip(other, fixed)), left=left[axis], right=right[axis],
                                   paired_seeds=seeds, missing_left_seeds=sorted(set(b)-set(a)),
                                   missing_right_seeds=sorted(set(a)-set(b)), right_minus_left=differences))
    return result


def self_check():
    assert mean_range([1., 2., 3.])['mean'] == 2.
    assert longest([[0., None], [.2, .7], [.1, .2]]) == .7-.2
    base = dict(condition='x', family='rnn', width=1, objective='context', step=0, bank='heldout_paths')
    a = dict(base, rows=[dict(seed=s, value=float(s)) for s in [0, 1, 2]])
    b = dict(base, step=1, rows=[dict(seed=s, value=float(s)+2.) for s in [2, 0, 1]])
    assert contrasts([a, b], ['value'])[0]['right_minus_left']['value']['values'] == [2., 2., 2.]
    b['rows'] = [dict(seed=s, value=float(s)) for s in [2, 0, 1]]
    assert contrasts([a, b], ['value'])[0]['right_minus_left']['value']['values'] == [0., 0., 0.]
    print('Planted mean, paired-seed difference, null difference and persistence checks passed', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True)
    parser.add_argument('--transport-manifest', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--stop-epoch', required=True, type=int)
    args = parser.parse_args()
    self_check()
    if time.time() >= args.stop_epoch:
        raise RuntimeError('Original campaign deadline reached')
    prefix = args.archive.removeprefix('s3://').rstrip('/').split('/', 1)[1]
    transport = json.loads(args.transport_manifest.read_text())
    if transport['archive'] != args.archive:
        raise ValueError('Transport manifest points to another campaign')
    sources = {}

    def raw(relative):
        if time.time() >= args.stop_epoch:
            raise RuntimeError('Original campaign deadline reached')
        with urlopen(transport['get'][relative], timeout=30) as response:
            if int(response.headers['Content-Length']) > 32*1024**2:
                raise ValueError('Input object exceeds the fixed 32MiB transport bound')
            body = response.read(32*1024**2+1)
        if len(body) > 32*1024**2:
            raise ValueError('Input object exceeds the fixed 32MiB transport bound')
        sources[relative] = dict(sha256=hashlib.sha256(body).hexdigest(), bytes=len(body))
        return body

    def load(relative):
        return json.loads(raw(relative))

    args.out.mkdir(parents=True, exist_ok=False)
    def save(name, value):
        body = (json.dumps(value, indent=2, allow_nan=False)+'\n').encode()
        (args.out/name).write_bytes(body)
        request = Request(transport['put'][name], data=body, method='PUT', headers={'Content-Type':'application/json'})
        with urlopen(request, timeout=30) as response:
            if response.status != 200:
                raise ValueError('Archive upload did not return HTTP200')

    schedule = load('artifacts/train/schedule.json')
    protocol = load('artifacts/train/protocol.json')
    statuses = load('artifacts/train/campaign_status.json')
    summary = load('artifacts/train/analysis_summary.json')
    exits = {name: int(raw('artifacts/'+name).strip()) for name in
             ['train.exit_code', 'evaluation-0.exit_code', 'original_exit_code',
              'periodic_sync_failed', 'final_sync_exit_code', 'exit_code']}
    if any(exits.values()):
        save('archive_exit_failure.json', exits)
        raise ValueError('A campaign stage or archive operation failed')
    jobs = {job['run_id']: job for job in schedule}
    if len(jobs) != len(schedule) or len(schedule) != 219:
        raise ValueError('Schedule identities disagree with the authorized campaign')
    status = {row['run_id']: row for row in statuses}
    counts = Counter(status.get(name, {}).get('status', 'not_started') for name in jobs)
    inventory = transport['inventory']
    expected, missing = [], []
    for name in jobs:
        directory = 'artifacts/train/runs/'+name+'/'
        recordings = [f'population_{step:06d}' for step in protocol['training']['snapshot_steps']]
        recordings += [f"transfer_{protocol['training']['steps']:06d}"]
        if status.get(name, {}).get('status') == 'completed':
            for leaf in ['checkpoint.pt', 'configuration.json', 'status.json']:
                if inventory.get(directory+leaf, 0) == 0:
                    missing.append(directory+leaf)
            for recording in recordings:
                expected.append((name, recording))
                for leaf in [recording+'.npz', recording+'/task_per_path.csv', recording+'/task_score.json',
                             recording+'/population_topology.json', recording+'/population_arrays.npz',
                             recording+'/time_control/population_topology.json',
                             recording+'/time_control/population_arrays.npz', recording+'/time_control/training_time_mean.npy']:
                    if inventory.get(directory+leaf, 0) == 0:
                        missing.append(directory+leaf)
    coverage = dict(registered=len(jobs), status_counts=dict(counts), unexpected_status_ids=sorted(set(status)-set(jobs)),
                    expected_recordings=len(expected), summary_rows=len(summary), missing_artifacts=missing,
                    exit_codes=exits, boundary='Object coverage is separate from numerical agreement.')
    save('coverage.json', coverage)
    indexed = {(r['run_id'], ('transfer' if r['bank']=='transfer' else 'population')+f"_{r['step']:06d}"): r for r in summary}
    if missing or set(indexed) != set(expected) or len(indexed) != len(summary):
        raise ValueError('Incomplete or duplicate population analysis')

    def one(item):
        name, recording = item
        directory = 'artifacts/train/runs/'+name+'/'+recording
        stored = indexed[item]
        job = jobs[name]
        population = load(directory+'/population_topology.json')
        controlled = load(directory+'/time_control/population_topology.json')
        path_rows = list(csv.DictReader(io.StringIO(raw(directory+'/task_per_path.csv').decode())))
        scores = {k: fmean(float(r[k]) for r in path_rows) if path_rows[0][k] else None
                  for k in ['mse', 'context_blind_mse', 'current_input_mse', 'trained_head_mse']}
        differences = []
        def agree(field, actual, expected):
            if (actual is None) != (expected is None) or (actual is not None and not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-8)):
                differences.append(dict(field=field, recomputed=actual, stored=expected))
        for field, value in scores.items():
            agree(field, value, stored[field])
        with np.load(io.BytesIO(raw(directory+'.npz')), allow_pickle=False) as data:
            if json.loads(str(data['job_json'].item())) != job or int(data['optimizer_step']) != stored['step']:
                raise ValueError('Recording identity mismatch')
            for key in ['hidden', 'prediction', 'task_output', 'obs', 'next_obs', 'target']:
                if not np.isfinite(data[key]).all():
                    raise ValueError('Nonfinite recording array: '+key)
            testing = data['split']=='test'
            paths = data['path_id']
            if set(paths[testing]) & set(paths[~testing]):
                raise ValueError('A path crosses the fitting boundary')
            start = stored['start_t']
            prediction = data['prediction'][testing, start:].astype(np.float64)
            target = data['next_obs'][testing, start:].astype(np.float64)
            scores['prediction_mse'] = float(np.square(prediction-target).mean())
            scores['repeat_frame_mse'] = float(np.square(data['obs'][testing, start:].astype(np.float64)-target).mean())
            for field in ['prediction_mse', 'repeat_frame_mse']:
                agree(field, scores[field], stored[field])
            if job['objective'] != 'prediction':
                target = data['target'][testing, start:, 1:].astype(np.float64)
                if job['objective'] == 'shared':
                    target = np.repeat(data['target'][testing, start:, :1], target.shape[-1], axis=-1).astype(np.float64)
                actual = float(np.square(data['task_output'][testing, start:].astype(np.float64)-target).mean())
                agree('raw_trained_head_mse', actual, scores['trained_head_mse'])
                scores['trained_head_mse'] = actual
            n_paths = len(np.unique(paths[testing]))
            n_time_rows = int(testing.sum())*(data['hidden'].shape[1]-start)
            if n_paths != stored['n_paths'] or n_time_rows != stored['n_time_rows']:
                raise ValueError('Scored path or frame denominator mismatch')
        for label, report in [('original', population), ('time_control', controlled)]:
            with np.load(io.BytesIO(raw(directory+('/time_control' if label=='time_control' else '')+'/population_arrays.npz')), allow_pickle=False) as arrays:
                if not np.isfinite(arrays['sample_activity']).all() or not np.isfinite(arrays['topology_cloud']).all():
                    raise ValueError('Nonfinite population sample')
                agree(label+'_diagram', longest(arrays['observed_h1'].tolist()), report['topology']['h1']['longest_lifetime'])
            agree(label+'_lifetime', longest(report['topology']['diagrams'][1]), report['topology']['h1']['longest_lifetime'])
        row = dict(run_id=name, condition=job['condition']['name'], family=job['family'], width=job['width'],
                   objective=job['objective'], seed=job['seed'], step=stored['step'], bank=stored['bank'],
                   n_test_paths=n_paths, n_time_rows=n_time_rows, **scores)
        row.update(room_accuracy=population['decoding']['room']['balanced_accuracy'],
                   room_chance=population['decoding']['room']['constant_baseline_balanced_accuracy'],
                   room_path_null_mean=fmean(population['decoding']['room']['path_block_label_null_accuracy']),
                   h1=longest(population['topology']['diagrams'][1]),
                   h1_null_mean=fmean(population['topology']['null']['longest_h1']),
                   time_h1=longest(controlled['topology']['diagrams'][1]),
                   time_h1_null_mean=fmean(controlled['topology']['null']['longest_h1']),
                   participation_ratio=population['participation_ratio']['raw_activity'],
                   matched_separation=population['paired_room_separation']['cross_validated_normalized_squared_distance'])
        row['h1_minus_null'] = row['h1']-row['h1_null_mean']
        row['time_h1_minus_null'] = row['time_h1']-row['time_h1_null_mean']
        row['mse_minus_current_input'] = row['mse']-row['current_input_mse']
        row['mse_minus_context_blind'] = row['mse']-row['context_blind_mse']
        return row, differences

    rows, mismatches = [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for item, (row, difference) in zip(expected, pool.map(one, expected)):
            rows.append(row)
            mismatches.extend(dict(run_id=item[0], recording=item[1], **entry) for entry in difference)
            if len(rows)%100 == 0:
                print(json.dumps(dict(recordings_verified=len(rows), mismatches=len(mismatches))), flush=True)
    save('recordings.json', rows)
    save('mismatches.json', mismatches)
    metrics = [k for k in rows[0] if k not in ['run_id', 'condition', 'family', 'width', 'objective', 'seed', 'step', 'bank', 'n_test_paths', 'n_time_rows']]
    grouping = ['condition', 'family', 'width', 'objective', 'step', 'bank']
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in grouping)].append(row)
    groups = []
    for key, members in sorted(grouped.items()):
        members.sort(key=lambda r: r['seed'])
        seeds = [r['seed'] for r in members]
        if len(seeds) != len(set(seeds)):
            raise ValueError('Duplicate network seed within a comparison')
        groups.append(dict(zip(grouping, key), seeds=seeds, n_seeds=len(seeds),
                           metrics={m:mean_range(r[m] for r in members if r[m] is not None) for m in metrics}, rows=members))
    save('groups.json', groups)
    save('paired_contrasts.json', contrasts(groups, metrics))
    save('provenance.json', dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                               inputs=sources, source_archive=prefix+'/source.tgz',
                               analysis_amendment=prefix+'/artifacts/performance/analysis_amendment.json'))
    report = dict(complete=not mismatches and not missing, timestamp_utc=datetime.now(timezone.utc).isoformat(),
                  coverage=coverage, verified_recordings=len(rows), mismatches=len(mismatches),
                  groups=len(groups), independent_seeds=sorted({r['seed'] for r in rows}),
                  inference_unit='paired network seed; frames, rooms and checkpoints are dependent',
                  boundary='Raw head/prediction errors and path-row readout means are recounted. Ridge fits and persistence estimators are not rerun. No model or metric selection.',
                  transfer_boundary='The model and training-fitted ridge remain frozen; geometry and trajectory distribution change together.',
                  hypotheses_supported=False)
    save('recount.json', report)
    print(json.dumps(report, indent=2), flush=True)
    if mismatches:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
