"""Recompute the archived pilot without retraining or refitting readouts.

Run on AWS. One network and one age file at a time. Only four 384-element
error arrays and the bank metadata are decoded from each population ZIP;
activity/noise arrays stay compressed. Small JSON inputs plus a 1GiB library
reserve fit the externally enforced MemoryMax=2GiB. One writer per output.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import tempfile

import numpy as np
from sklearn.metrics import accuracy_score, mean_squared_error


def classification(records):
    groups = defaultdict(list)
    seen = set()
    for row in records:
        key = tuple(row[k] for k in ('age', 'variant', 'family', 'query', 'context'))
        if key in seen:
            raise ValueError(f'Duplicate prediction: {key}')
        seen.add(key)
        groups[row['variant'], row['age']].append(row)
    return [{"variant": variant, "age": age, "n_trials": len(rows),
             "n_families": len({r['family'] for r in rows}),
             "accuracy": float(accuracy_score([r['target'] for r in rows], [r['prediction'] for r in rows]))}
            for (variant, age), rows in sorted(groups.items())]


def spatial_scores(records):
    return {kind: float(mean_squared_error([r['target'] for r in records if r['kind'] == kind],
                                           [r['prediction'] for r in records if r['kind'] == kind]))
            for kind in ('within', 'cross')}


def calibrate():
    rows = [dict(age=4, variant='control', family=i, query=0, context=i % 2,
                 target=i % 2, prediction=i % 2) for i in range(4)]
    assert classification(rows)[0]['accuracy'] == 1.
    for row in rows:
        row['prediction'] = 0
    assert classification(rows)[0]['accuracy'] == .5
    errors = [dict(kind=k, target=[0., 0.], prediction=[0., 0.]) for k in ('within', 'cross')]
    assert spatial_scores(errors) == {'within': 0., 'cross': 0.}
    errors[1]['prediction'] = [2., 4.]
    assert spatial_scores(errors) == {'within': 0., 'cross': 10.}
    try:
        classification(rows + rows[:1])
    except ValueError:
        pass
    else:
        raise AssertionError('Duplicate predictions were accepted')
    return 'positive, negative and duplicate controls passed'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-root', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.archive_root.rstrip('/')
    args.output.mkdir(parents=True, exist_ok=False)
    bucket, prefix = root.removeprefix('s3://').split('/', 1)

    def aws(*parts):
        return subprocess.run(['aws', *parts, '--region', 'us-east-1'],
                              capture_output=True, check=True, timeout=90).stdout

    inventory = json.loads(aws('s3api', 'list-objects-v2', '--bucket', bucket, '--prefix', prefix + '/'))
    objects = {r['Key'][len(prefix)+1:]: r for r in inventory['Contents']}
    used = {}

    def fetch(key, path=None):
        used[key] = objects[key]
        if path is None:
            return aws('s3', 'cp', root + '/' + key, '-', '--only-show-errors')
        aws('s3', 'cp', root + '/' + key, str(path), '--only-show-errors')

    summary = json.loads(fetch('summary.json'))
    report = dict(calibration=calibrate(), source=root, original_status=summary['status'],
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  planned_networks=len(summary['rows']), training=[], networks=[], missing=[], mismatches=[])

    def save():
        (args.output/'analysis.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        (args.output/'input_manifest.json').write_text(json.dumps(used, indent=2)+'\n')

    def compare(path, measured, recorded):
        if not math.isclose(measured, recorded, rel_tol=1e-6, abs_tol=1e-8):
            report['mismatches'].append(dict(path=path, measured=measured, recorded=recorded))

    for planned in summary['rows']:
        name = planned['name']
        updates = [json.loads(r) for r in fetch(name+'/metrics.jsonl').splitlines()]
        report['training'].append(dict(name=name, n_rows=len(updates), last_update=updates[-1]['update'],
                                       endpoint_checkpoint_present=name+'/checkpoint_001200.pt' in objects))
        base = name + '/final_testing/'
        required = [base+k for k in ('predictions.jsonl', 'spatial.json', 'current_input_spatial.json', 'summary.json')]
        missing = [k for k in required if k not in objects]
        if missing:
            report['missing'].append(dict(name=name, files=missing))
            continue
        stored = json.loads(fetch(base+'summary.json'))
        prediction_rows = [json.loads(r) for r in fetch(base+'predictions.jsonl').splitlines()]
        scores = classification(prediction_rows)
        for score in scores:
            expected = next(r for r in stored['rows'] if r['cue_age_at_response'] == score['age'])
            assert score['n_trials'] == expected['n_trials'] and score['n_families'] == expected['n_families']
            compare(f"{name}/{score['variant']}/age{score['age']}", score['accuracy'], expected[score['variant']])
        values = defaultdict(list)
        for score in scores:
            values[score['variant']].append(score['accuracy'])
        network = dict(name=name, arm=planned['arm']['id'], seed=planned['pair_seed'], classification=scores,
                       macro_accuracy={k: statistics.mean(v) for k, v in values.items()}, spatial={})
        for filename in ('spatial.json', 'current_input_spatial.json'):
            spatial = json.loads(fetch(base+filename))
            measured = spatial_scores(spatial['predictions'])
            for kind in measured:
                compare(name+'/'+filename+'/'+kind, measured[kind], spatial[kind+'_context_coordinate_MSE'])
            network['spatial'][filename] = measured
        network['sensory'] = []
        with tempfile.TemporaryDirectory() as temporary:
            bank, population = Path(temporary)/'bank.npz', Path(temporary)/'population.npz'
            for row in stored['rows']:
                age = row['cue_age_at_response']
                fetch(base+f'bank_age_{age}.npz', bank)
                fetch(base+f'population_age_{age}.npz', population)
                with np.load(bank, allow_pickle=False) as data:
                    testing = data['roles'] == 'testing'
                errors = {}
                with np.load(population, allow_pickle=False) as data:
                    for metric in ('raw_RGB_MSE', 'arena_RGB_MSE', 'repeat_raw_RGB_MSE', 'repeat_arena_RGB_MSE'):
                        errors[metric] = float(np.mean(data[metric][testing], dtype=np.float64))
                        compare(f'{name}/{metric}/age{age}', errors[metric], row[metric])
                network['sensory'].append(dict(age=age, n_trials=int(testing.sum()), **errors))
                bank.unlink()
                population.unlink()
        report['networks'].append(network)
        save()
        print(json.dumps(dict(network=name, scored=len(report['networks']), mismatches=len(report['mismatches']))), flush=True)
    report['initial_baseline_summaries'] = [k for k in objects if k.startswith('initial_baseline') and k.endswith('/summary.json')]
    report['arms'] = {}
    for arm in sorted({r['arm'] for r in report['networks']}):
        networks = [r for r in report['networks'] if r['arm'] == arm]
        metrics = sorted(set.intersection(*[set(r['macro_accuracy']) for r in networks]))
        report['arms'][arm] = dict(n_networks=len(networks), seeds=[r['seed'] for r in networks],
            accuracy={k: dict(mean=statistics.mean(r['macro_accuracy'][k] for r in networks),
                             per_seed={str(r['seed']): r['macro_accuracy'][k] for r in networks}) for k in metrics},
            spatial_cross_per_seed={str(r['seed']): r['spatial']['spatial.json']['cross'] for r in networks},
            arena_prediction_per_seed={str(r['seed']): statistics.mean(a['arena_RGB_MSE'] for a in r['sensory']) for r in networks})
    report['paired_context_contrasts'] = {}
    by_name = {r['name']: r for r in report['networks']}
    for objective in ('joint', 'task'):
        report['paired_context_contrasts'][objective] = {
            str(seed): by_name[f'{objective}_context__seed{seed}']['macro_accuracy']['pooled_context']
                       - by_name[f'{objective}_shared__seed{seed}']['macro_accuracy']['pooled_context']
            for seed in summary['config']['design']['initialization_seeds']
            if all(f'{objective}_{rule}__seed{seed}' in by_name for rule in ('shared', 'context'))}
    report['status'] = 'recomputed_available_artifacts'
    report['complete_campaign_evidence'] = len(report['networks']) == report['planned_networks'] and bool(report['initial_baseline_summaries'])
    save()
    print(json.dumps({k:v for k,v in report.items() if k in ('status','planned_networks','arms','paired_context_contrasts','initial_baseline_summaries','missing','mismatches')}), flush=True)
    if report['mismatches']:
        raise SystemExit('Recomputed scores disagree with archived scores; see analysis.json')


if __name__ == '__main__':
    main()
