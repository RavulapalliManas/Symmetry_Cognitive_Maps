"""Diagnose saved forecasts on AWS without training or selecting checkpoints.

Four readers hold at most 32 MiB compressed input each. Per reader, candidate
observations use 128 episodes * 59 times * 4 actions * 32 channels * 8 bytes,
below 8 MiB. Other arrays and arithmetic stay below 128 MiB per reader.
Run with MemoryMax=2G, CPUQuota=100%, RuntimeMaxSec=900 and the original deadline.
The full-state conditional mean is privileged analyst information, not an agent.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import io
import json
from pathlib import Path
from statistics import fmean
import time
from urllib.request import Request, urlopen

import numpy as np


PROBABILITIES = np.array([.15, .15, .65, .05])
CHANNELS = {'all': (0, 32), 'vision': (0, 27), 'odor': (27, 29), 'other': (29, 32)}


def decomposition(prediction, target, conditional_mean, conditional_variance, current):
    """MSE = realized oracle MSE + squared deviation - 2 * residual alignment."""
    delta, residual = prediction-conditional_mean, target-conditional_mean
    result = dict(model_mse=float(np.square(prediction-target).mean()),
                  repeat_mse=float(np.square(current-target).mean()),
                  oracle_realized_mse=float(np.square(residual).mean()),
                  oracle_expected_mse=float(conditional_variance.mean()),
                  deviation_mse=float(np.square(delta).mean()),
                  residual_alignment=float((delta*residual).mean()))
    reconstructed = result['oracle_realized_mse']+result['deviation_mse']-2*result['residual_alignment']
    if not np.isclose(result['model_mse'], reconstructed, rtol=1e-10, atol=1e-12):
        raise ValueError('Squared-error decomposition failed')
    return result


def self_check():
    target = np.array([-1., 1.])
    zero, one = np.zeros(2), np.ones(2)
    copied = decomposition(target, target, zero, one, zero)
    null = decomposition(zero, target, zero, one, zero)
    opposite = decomposition(-target, target, zero, one, zero)
    assert copied['model_mse'] == 0. and copied['residual_alignment'] == 1.
    assert null['model_mse'] == 1. and null['residual_alignment'] == 0.
    assert opposite['model_mse'] == 4. and opposite['residual_alignment'] == -1.
    assert np.isclose(PROBABILITIES.sum(), 1.)
    print('Planted fitted, null and opposite residual controls passed', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--transport', required=True, type=Path)
    parser.add_argument('--recordings', required=True, type=Path)
    parser.add_argument('--world-source', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--stop-epoch', required=True, type=int)
    args = parser.parse_args()
    self_check()
    transport = json.loads(args.transport.read_text())
    args.out.mkdir(exist_ok=False)
    spec = importlib.util.spec_from_file_location('frozen_world', args.world_source)
    world = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(world)
    if 'p=(.15, .15, .65, .05)' not in args.world_source.read_text():
        raise ValueError('Declared movement law differs from inspected source')
    hashes = {}

    def raw(name):
        if time.time() >= args.stop_epoch:
            raise RuntimeError('Original campaign deadline reached')
        with urlopen(transport['get'][name], timeout=30) as response:
            body = response.read(32*1024**2+1)
        if len(body) > 32*1024**2:
            raise ValueError('Input exceeds 32MiB bound')
        hashes[name] = hashlib.sha256(body).hexdigest()
        return body

    protocol = json.loads(raw('artifacts/train/protocol.json'))
    schedule = json.loads(raw('artifacts/train/schedule.json'))
    jobs = {r['run_id']: r for r in schedule}
    records = [r for r in json.loads(args.recordings.read_text()) if r['bank'] == 'heldout_paths']
    expected = {(name, step) for name in jobs for step in protocol['training']['snapshot_steps']}
    if {(r['run_id'], r['step']) for r in records} != expected or len(records) != len(expected):
        raise ValueError('Saved stage coverage differs from registered schedule')
    start = protocol['training']['loss_start_t']
    if start < protocol['world']['cue_duration'] or protocol['world']['noise_std'] != 0.:
        raise ValueError('Oracle requires scored postcue rows and noiseless sensors')
    configs, tables = {}, {}
    for job in jobs.values():
        name = job['condition']['name']
        if name not in configs:
            configs[name] = world._config({**protocol['world'], **job['condition']})
            tables[name] = world.tables({**configs[name], 'social': 'none'}, time=start+1)

    def one(row):
        job = jobs[row['run_id']]
        c, table = configs[row['condition']], tables[row['condition']]
        side = c['side']
        name = f"artifacts/train/runs/{row['run_id']}/population_{row['step']:06d}.npz"
        with np.load(io.BytesIO(raw(name)), allow_pickle=False) as data:
            if json.loads(str(data['job_json'].item())) != job:
                raise ValueError('Recording identity differs from schedule')
            if not np.array_equal(data['obs'][:, 1:], data['next_obs'][:, :-1]):
                raise ValueError('Recorded observation alignment failed')
            output = {k: row[k] for k in ['run_id', 'condition', 'family', 'width', 'objective', 'seed', 'step']}
            for split in ['train', 'test']:
                mask = data['split'] == split
                room = data['room'][mask, start:]
                rc = data['local_rc'][mask, start:]
                heading = data['heading'][mask, start:]
                state = ((room*side+rc[..., 0])*side+rc[..., 1])*4+heading
                next_states = table['next'][state]
                candidates = table['obs'][next_states].astype(np.float64)
                paths = data['path_id'][mask]-world._SPLITS[split]*2**48-job['data_seed']*4096
                commands, phases = [], []
                for path in paths:
                    rng = np.random.default_rng([0, world._SPLITS[split], int(path), job['data_seed']])
                    rng.integers(side); rng.integers(side); rng.integers(4)
                    commands.append(rng.choice(4, c['steps']-1, p=PROBABILITIES)[start:])
                    phases.append(np.random.default_rng([1, world._SPLITS[split], int(path), job['data_seed']]).integers(len(world._perimeter(side))))
                if c['social'] != 'none':
                    times = np.arange(start+1, c['steps'])
                    positions = np.asarray(world._perimeter(side))[(np.asarray(phases)[:, None]+times) % len(world._perimeter(side))]
                    anchors = data['room'][mask, 0] if c['social'] == 'symmetric' else np.zeros(mask.sum(), dtype=int)
                    next_coordinates = table['states'][next_states]
                    visible = next_coordinates[..., 0] == anchors[:, None, None]
                    displacement = positions[:, :, None]-next_coordinates[..., 1:3]
                    directions = np.asarray(world._DIRECTIONS)
                    head = next_coordinates[..., 3]
                    candidates[..., 29] = visible
                    candidates[..., 30] = visible*(displacement*directions[head]).sum(-1)/(side-1)
                    candidates[..., 31] = visible*(displacement*directions[(head+1) % 4]).sum(-1)/(side-1)
                target = data['next_obs'][mask, start:].astype(np.float64)
                actual = np.take_along_axis(candidates, np.asarray(commands)[..., None, None], axis=2).squeeze(2)
                if not np.array_equal(actual, target):
                    raise ValueError('Physical oracle does not reproduce saved targets: '+name)
                mean = (candidates*PROBABILITIES[None, None, :, None]).sum(2)
                variance = (np.square(candidates-mean[:, :, None])*PROBABILITIES[None, None, :, None]).sum(2)
                prediction = data['prediction'][mask, start:].astype(np.float64)
                current = data['obs'][mask, start:].astype(np.float64)
                if not np.isfinite(prediction).all():
                    raise ValueError('Nonfinite forecast')
                output[split] = {channel: decomposition(*(v[..., a:b] for v in [prediction, target, mean, variance, current]))
                                 for channel, (a, b) in CHANNELS.items()}
                output[split]['n_paths'] = int(len(np.unique(paths)))
                output[split]['n_frames'] = int(target.shape[0]*target.shape[1])
            if not np.isclose(output['test']['all']['model_mse'], row['prediction_mse'], rtol=1e-6, atol=1e-8):
                raise ValueError('Prior recount disagrees')
        return output

    rows = []
    with (args.out/'seed_rows.jsonl').open('x') as stream, ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(one, records):
            rows.append(result)
            stream.write(json.dumps(result, allow_nan=False)+'\n')
            stream.flush()
            if len(rows) % 100 == 0:
                print(f'Recounted {len(rows)}/{len(records)} saved stages', flush=True)
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in ['condition', 'family', 'width', 'objective', 'step'])].append(row)
    groups = []
    for key, members in sorted(grouped.items()):
        group = dict(zip(['condition', 'family', 'width', 'objective', 'step'], key))
        group.update(seeds=sorted(r['seed'] for r in members), n_seeds=len(members))
        for split in ['train', 'test']:
            group[split] = {channel: {metric: fmean(r[split][channel][metric] for r in members)
                                     for metric in members[0][split][channel]} for channel in CHANNELS}
        groups.append(group)
    report = dict(status='complete',mode='exploratory_post_hoc_diagnosis', n_runs=len(jobs),
                  n_recordings=len(rows), groups=groups, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  world_source_sha256=hashlib.sha256(args.world_source.read_bytes()).hexdigest(),
                  input_sha256=hashes, original_stop_epoch=args.stop_epoch,
                  formula='model_mse = oracle_realized_mse + deviation_mse - 2*residual_alignment',
                  boundary='Full-state oracle is privileged, not an accessible-history baseline. Positive fitting-only residual alignment supports fitting sampled continuations, not a unique neural mechanism. No retraining or checkpoint selection.',
                  references=['https://www.stat.cmu.edu/~cshalizi/sml/21/lectures/02/lecture-02.html',
                              'https://scikit-learn.org/stable/modules/learning_curve.html'])
    (args.out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    for leaf in ['seed_rows.jsonl', 'report.json']:
        request = Request(transport['put'][leaf], data=(args.out/leaf).read_bytes(), method='PUT', headers={'Content-Type':'application/json'})
        with urlopen(request, timeout=30) as response:
            if response.status != 200:
                raise ValueError('Archive upload failed')
    print(json.dumps({k:report[k] for k in ['status', 'n_runs', 'n_recordings', 'source_sha256', 'world_source_sha256']}), flush=True)
    for group in groups:
        if group['condition'] == 'transient_odor' and group['width'] == 128 and group['objective'] == 'prediction':
            print(json.dumps({k:group[k] for k in ['family','step','n_seeds']} | {s:group[s]['all'] for s in ['train','test']}), flush=True)


if __name__ == '__main__':
    main()
