"""Independent raw recount on the existing bounded AWS CPU host.

One withdrawal batch uses 8 x 5 x 32 x 147 x 4 bytes per forecast array.
One 500-unit network and one <=128-path held-out store are resident. Native
pair NPZs stream individually. The managed caller enforces MemoryMax=2G and
CPUQuota=200%; this script checks RSS and stops within 1800 seconds.
No training, refitted decoder, animal mechanism, or attractor claim is made.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(name, '2')
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    temporary = Path(path).with_suffix('.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def tick(deadline):
    if time.time() >= deadline:
        raise TimeoutError('Original bounded recount deadline reached')
    rss = int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
    if rss > 2*1024**3:
        raise MemoryError('Recount RSS exceeds 2 GiB')


def verify_close(actual, recorded, label):
    if not np.isclose(actual, recorded, atol=1e-7, rtol=1e-5):
        raise ValueError(f'{label}: raw={actual!r}, recorded={recorded!r}')


def native_scores(prediction, correct, donor, intact):
    p, c, d = (np.asarray(a, dtype=np.float64) for a in (prediction, correct, donor))
    if p.ndim != 4 or c.shape != d.shape or p.shape[-2:] != c.shape:
        raise ValueError('Native prediction/target shapes differ')
    if not all(np.isfinite(a).all() for a in (p, c, d)):
        raise ValueError('Nonfinite native values')
    lc, ld = np.mean((p-c)**2, axis=-1), np.mean((p-d)**2, axis=-1)
    pref = ld-lc
    return {'loss_correct': lc, 'loss_donor': ld, 'signed_preference': pref,
            'shift_from_intact': pref-pref[:, intact:intact+1],
            'target_gap': np.mean((c-d)**2, axis=-1)}


def calibrate():
    c, d = np.zeros((2, 3)), np.full((2, 3), 2.)
    p = np.stack([c, d, (c+d)/2])[None]
    score = native_scores(p, c, d, 0)
    np.testing.assert_array_equal(score['signed_preference'][0, :, 0], [4, -4, 0])
    np.testing.assert_array_equal(score['shift_from_intact'][0, :, 0], [0, -8, -4])
    np.testing.assert_array_equal(native_scores(p, c, c, 0)['signed_preference'], 0)
    try:
        verify_close(0., 1., 'planted corrupted score')
    except ValueError:
        return {'signed_preference': 'positive_negative_midpoint_equal_target_pass',
                'corrupted_score': 'rejected', 'scoring': 'independent float64 squared error'}
    raise AssertionError('Corrupt score was accepted')


def recount_native(root, out, deadline):
    summary = read(root/'summary.json')
    rows = [dict(row, recount_status='notstarted') for row in summary['networks']]
    declared = read(root/'config.json')['manifest']
    if {r['id'] for r in rows} != {r['id'] for r in declared}:
        raise ValueError('Native manifest denominator changed')
    write(out/'native.json', {'registered': len(rows), 'rows': rows})
    for row in rows:
        tick(deadline)
        if row['status'] not in ('analyzed', 'assay_unidentifiable'):
            row['recount_status'] = 'source_'+row['status']
            continue
        folder = root/row['id']
        files = sorted(folder.glob('pair_*.npz'))
        if len(files) != row['scored_counts'].get('pairs_scored', 0) or not (folder/'records.jsonl').exists():
            row['recount_status'] = 'missing_raw_artifacts'
            continue
        stats, record_count, raw_hashes = {}, 0, {}
        with (folder/'records.jsonl').open() as stream:
            for pair, path in enumerate(files):
                tick(deadline)
                if path.stem != f'pair_{pair:05d}':
                    raise ValueError('Native pair-file index is missing or reordered')
                raw_hashes[path.name] = sha(path)
                with np.load(path, allow_pickle=False) as raw:
                    modes, interventions = raw['modes'].tolist(), raw['interventions'].tolist()
                    scores = native_scores(raw['predictions'], raw['correct'], raw['donor'], interventions.index('intact'))
                    for mi, mode in enumerate(modes):
                        for ii, intervention in enumerate(interventions):
                            for h in range(len(raw['correct'])):
                                record = json.loads(next(stream))
                                identity = (record['network'], record['seed'], record['stage'], record['condition'],
                                            record['pair'], record['rollout'], record['intervention'], record['horizon'])
                                if identity != (row['id'], row['seed'], row['stage'], row['condition'], pair, mode, intervention, h+1):
                                    raise ValueError('Native raw/JSONL ordering or identity mismatch')
                                for metric, values in scores.items():
                                    actual = float(values[h] if metric == 'target_gap' else values[mi, ii, h])
                                    if not np.isclose(actual, record[metric], atol=1e-12, rtol=1e-10):
                                        raise ValueError(f'Native {row["id"]}/{pair}/{metric} mismatch')
                                key = f'{mode}/{intervention}/h{h+1}/'+('different' if scores['target_gap'][h] > 0 else 'equal')
                                item = stats.setdefault(key, {'n_pairs': 0, 'preference_sum': 0., 'shift_sum': 0.})
                                item['n_pairs'] += 1
                                item['preference_sum'] += float(scores['signed_preference'][mi, ii, h])
                                item['shift_sum'] += float(scores['shift_from_intact'][mi, ii, h])
                                record_count += 1
            if stream.read().strip():
                raise ValueError('Native records remain without raw pairs')
        if set(stats) != set(row['statistics']):
            raise ValueError('Native aggregate keys differ')
        for key, values in stats.items():
            values['mean_preference'] = values['preference_sum']/values['n_pairs']
            values['mean_shift'] = values['shift_sum']/values['n_pairs']
            for metric, actual in values.items():
                verify_close(actual, row['statistics'][key][metric], key+'/'+metric)
        row.update(recount_status='verified', raw_records=record_count, recomputed_statistics=stats,
                   source_records_sha256=sha(folder/'records.jsonl'), raw_pair_sha256=raw_hashes)
        write(out/'native.json', {'registered': len(rows), 'rows': rows})
    comparisons = []
    lookup = {(r['seed'], r['condition'], r['stage']): r for r in rows}
    for seed in sorted({r['seed'] for r in rows}):
        cells = [lookup.get((seed, arm, stage)) for arm in ('base_tr', 'roomaux') for stage in ('initial', 'final')]
        if not all(c and c['recount_status'] == 'verified' for c in cells):
            comparisons.append({'seed': seed, 'status': 'incomplete', 'reason': 'missing verified arm or stage'})
            continue
        common = set.intersection(*(set(c['recomputed_statistics']) for c in cells))
        available = set.union(*(set(c['recomputed_statistics']) for c in cells))
        for key in sorted(available):
            if key.startswith('native_masked/'):
                if key not in common:
                    comparisons.append({'seed': seed, 'status': 'incomplete_metric', 'metric': key})
                    continue
                values = [c['recomputed_statistics'][key]['mean_preference'] for c in cells]
                shifts = [c['recomputed_statistics'][key]['mean_shift'] for c in cells]
                comparisons.append({'seed': seed, 'status': 'verified', 'metric': key,
                    'P_initial': values[0], 'P_final': values[1], 'R_initial': values[2], 'R_final': values[3],
                    'R_minus_P_final': values[3]-values[1],
                    'R_minus_P_change': (values[3]-values[2])-(values[1]-values[0]),
                    'P_initial_shift': shifts[0], 'P_final_shift': shifts[1],
                    'R_initial_shift': shifts[2], 'R_final_shift': shifts[3],
                    'R_minus_P_shift_final': shifts[3]-shifts[1],
                    'R_minus_P_shift_change': (shifts[3]-shifts[2])-(shifts[1]-shifts[0])})
    result = {'registered': len(rows), 'source_summary_sha256': sha(root/'summary.json'),
              'source_config_sha256': sha(root/'config.json'),
              'status_counts': dict(Counter(r['recount_status'] for r in rows)),
              'rows': rows, 'seed_comparisons': comparisons,
              'verified_raw_fields': ['loss_correct', 'loss_donor', 'signed_preference', 'shift_from_intact', 'target_gap'],
              'not_independently_recomputed': ['state_displacement', 'negative_state_fraction', 'observer_certainty'],
              'boundary': 'Pair-weighted within each network. Independent seed is the replicate; initial stages and paths are repeated measurements.'}
    write(out/'native.json', result)
    return result


def recount_withdrawal(root, out, deadline):
    import torch
    from project5_symmetry.experiments import run_round3_train as r3
    from utils.Architectures import load_prnn_state_dict
    torch.set_num_threads(2)
    protocol, config, source_status = read(root/'protocol.json'), read(root/'config.json'), read(root/'status.json')
    rows = [dict(row, recount_status='notstarted', evaluations=[]) for row in source_status['arms']]
    batch = config['batch_size']
    for split in ('validation', 'test'):
        for record in protocol['splits'][split]['files']:
            tick(deadline)
            if sha(Path(protocol['splits'][split]['directory'])/record['name']) != record['sha256']:
                raise ValueError('Withdrawal held-out split hash differs')
    write(out/'withdrawal.json', {'registered': len(rows), 'rows': rows})
    for row in rows:
        tick(deadline)
        folder = root/row['arm']/f'seed_{row["seed"]:02d}'
        if not (folder/'evaluation.jsonl').exists():
            row['recount_status'] = 'missing_evaluation_'+row['status']
            continue
        recorded = [json.loads(line) for line in (folder/'evaluation.jsonl').read_text().splitlines()]
        for endpoint, tag in ((0, '0'), (config['updates'], 'final')):
            checkpoint = folder/f'ckpt_{tag}.pt'
            expected = [item for item in recorded if item['update'] == endpoint]
            if not checkpoint.exists() or not expected:
                row['evaluations'].append({'update': endpoint, 'status': 'missing_checkpoint_or_evaluation'})
                continue
            tick(deadline)
            ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
            if ck['continuation_updates'] != endpoint or ck['config']['seed'] != row['seed'] or ck['config']['arm'] != row['arm']:
                raise ValueError('Withdrawal checkpoint identity differs')
            net = r3.build('base_tr' if row['arm'] == 'P_to_P' else 'roomaux', row['seed'])
            load_prnn_state_dict(net.core, ck['model'], strict=True)
            net.head.load_state_dict(ck['room_readout'], strict=True)
            net.eval()
            for split in ('validation', 'test'):
                original = [item for item in expected if item['split'] == split]
                if len(original) != 1:
                    row['evaluations'].append({'update': endpoint, 'split': split, 'status': 'missing_or_duplicate_evaluation'})
                    continue
                info = protocol['splits'][split]
                store = r3.LeanStore(info['directory'], 'translation')
                destination = out/f'{row["arm"]}_s{row["seed"]}_{endpoint}_{split}'
                destination.mkdir()
                sse = repeat_sse = ce = 0.
                count = room_count = correct = 0
                rooms = [0, 0]
                with torch.inference_mode(), torch.random.fork_rng(devices=[]), (destination/'batches.jsonl').open('w') as stream:
                    torch.manual_seed(920000+int(info['generation_seed']))
                    for start in range(0, store.n, batch):
                        tick(deadline)
                        stop = min(start+batch, store.n)
                        obs, act, room = store.obs_u8[start:stop].float()/255., store.act[start:stop].float(), store.room[start:stop]
                        state, nm, nr, anchors = r3.draw_noise(None, stop-start, 200, 32, torch.device('cpu'))
                        pred, target, logits = net(obs, act, anchors, state, nm.zero_(), nr.zero_())
                        p, t, l, labels = pred.numpy(), target.numpy(), logits.numpy(), room.numpy()
                        repeat = obs[:, anchors].unsqueeze(1).expand_as(target).numpy()
                        error = float(np.sum((p.astype(np.float64)-t)**2))
                        rep_error = float(np.sum((repeat.astype(np.float64)-t)**2))
                        valid = labels >= 0
                        z, y = l[valid].astype(np.float64), labels[valid]
                        if len(y):
                            maximum = z.max(axis=1)
                            ce += float(np.sum(maximum+np.log(np.exp(z-maximum[:, None]).sum(axis=1))-z[np.arange(len(y)), y]))
                            correct += int(np.sum(z.argmax(axis=1) == y))
                        room_count += len(y)
                        rooms = [rooms[i]+int(np.sum(labels == i)) for i in (0, 1)]
                        sse += error
                        repeat_sse += rep_error
                        count += p.size
                        stream.write(json.dumps({'first_path': start, 'paths': stop-start, 'prediction_values': p.size,
                            'prediction_sse_float64': error, 'repeat_sse_float64': rep_error,
                            'prediction_sha256': array_sha(p), 'target_sha256': array_sha(t),
                            'logits_sha256': array_sha(l), 'anchor_sha256': array_sha(anchors.numpy())})+'\n')
                        if start == 0:
                            np.savez_compressed(destination/'first_batch.npz', prediction=p, target=t, logits=l,
                                                room=labels, anchors=anchors.numpy(), repeat=repeat)
                result = {'prediction_mse': sse/count, 'repeat_observation_mse': repeat_sse/count,
                    'prediction_values': count, 'paths': store.n, 'room_steps': room_count, 'room_counts': rooms,
                    'fixed_head_ce': ce/room_count if room_count else None,
                    'fixed_head_accuracy': correct/room_count if room_count else None}
                for metric, value in result.items():
                    if metric == 'room_counts':
                        if value != original[0][metric]:
                            raise ValueError('Withdrawal room counts differ')
                    elif value is not None:
                        verify_close(value, original[0][metric], 'withdrawal/'+metric)
                row['evaluations'].append(result | {'update': endpoint, 'split': split, 'status': 'verified',
                    'checkpoint_sha256': sha(checkpoint), 'raw_directory': destination.name,
                    'head_is_refitted': False, 'P_head_never_room_supervised': row['arm'] == 'P_to_P'})
                del store, pred, target, logits, p, t, l
            del net, ck
        row['recount_status'] = ('verified' if len(row['evaluations']) == 4 and
            all(item['status'] == 'verified' for item in row['evaluations']) else 'incomplete')
        write(out/'withdrawal.json', {'registered': len(rows), 'rows': rows})
    comparisons = []
    for pair in protocol['pairs']:
        seed = pair['seed']
        cells = [next(r for r in rows if r['seed'] == seed and r['arm'] == arm) for arm in ('P_to_P', 'R_to_P', 'R_to_R')]
        comparison = {'seed': seed, 'status': 'incomplete'}
        if all(row['recount_status'] == 'verified' for row in cells):
            values = [{e['update']: e for e in row['evaluations'] if e['split'] == 'test'} for row in cells]
            end = config['updates']
            comparison = {'seed': seed, 'status': 'verified', 'fixed_updates': end,
                'P_to_P_initial': values[0][0]['prediction_mse'], 'P_to_P_final': values[0][end]['prediction_mse'],
                'R_to_P_initial': values[1][0]['prediction_mse'], 'R_to_P_final': values[1][end]['prediction_mse'],
                'R_to_R_final': values[2][end]['prediction_mse'],
                'R_to_P_minus_P_to_P_final': values[1][end]['prediction_mse']-values[0][end]['prediction_mse'],
                'R_to_P_minus_P_to_P_change': (values[1][end]['prediction_mse']-values[1][0]['prediction_mse'])-
                                            (values[0][end]['prediction_mse']-values[0][0]['prediction_mse'])}
        comparisons.append(comparison)
    result = {'registered': len(rows), 'rows': rows, 'paired_seed_comparisons': comparisons,
        'boundary': 'Fixed heads are not refitted room decoding. The P head is untrained. No observer-conditioned retention or memory-duration claim.'}
    write(out/'withdrawal.json', result)
    return result


def forecast_score(path):
    with np.load(path, allow_pickle=False) as raw:
        p, t, w = raw['prediction'].astype(np.float64), raw['target'], raw['mask']
        if not np.isfinite(p).all() or np.any(w.sum(axis=(0, 1, 3)) <= 0):
            raise ValueError('Invalid forecast or scoring mask')
        return ((p-t)**2*w).sum(axis=(0, 1, 3))/w.sum(axis=(0, 1, 3))


def recount_transfer(root, out, deadline):
    matrix, summary, comparators = read(root/'matrix.json'), read(root/'summary.json'), read(root/'comparator_manifest.json')
    lookup = {r['case']['id']: r for r in summary['rows']}
    rows = []
    write(out/'transfer.json', {'corrected_registered': len(matrix), 'source_rows': summary['rows'],
          'complete_P7_denominator': comparators['complete_P7_denominator'],
          'original_rows': comparators['original_rows'], 'recount_status': 'started'})
    for case in matrix:
        tick(deadline)
        row = dict(lookup[case['id']], recount_status='source_'+lookup[case['id']]['status'])
        rows.append(row)
        if row['status'] != 'complete':
            continue
        folder = root/case['id']
        curves, scores = [], {}
        required = [folder/name for name in ('initial.pt', 'final.pt', 'testing_A.npz', 'testing_B.npz', 'curve.json')]
        if not all(path.exists() for path in required):
            row['recount_status'] = 'missing_raw_artifacts'
            continue
        for regime in ('A', 'B'):
            values = forecast_score(folder/f'testing_{regime}.npz')
            if not np.allclose(values, row['evaluation'][regime]['future_RGB_MSE_by_offset'], atol=1e-7, rtol=1e-5):
                raise ValueError('Transfer final raw score mismatch')
            scores[regime] = {'MSE': float(values.mean()), 'MSE_by_offset': values.tolist()}
        for point in read(folder/'curve.json'):
            curve = {'epoch': point['epoch'], 'MSE': {}}
            for regime in ('A', 'B'):
                values = forecast_score(folder/point['evaluation'][regime]['raw'])
                if not np.allclose(values, point['evaluation'][regime]['future_RGB_MSE_by_offset'], atol=1e-7, rtol=1e-5):
                    raise ValueError('Transfer curve raw score mismatch')
                curve['MSE'][regime] = float(values.mean())
            curves.append(curve)
        times = [point['epoch'] for point in curves]
        errors = [np.mean(list(point['MSE'].values())) for point in curves]
        row.update(recount_status='verified', recomputed_evaluation=scores, curves=curves,
                   common_adaptation_average_MSE=float(np.trapezoid(errors, times)/(times[-1]-times[0])))
    merged = {row['case']['id']: row for row in comparators['reused_comparator_rows']}
    merged.update({row['case']['id']: row for row in rows})
    if len(merged) != comparators['complete_P7_denominator']:
        raise ValueError('Complete P7 denominator differs')
    contrasts = []
    for head in rows:
        if head['recount_status'] != 'verified':
            continue
        c = head['case']
        for mode in ('full', 'scratch'):
            matches = [r for r in merged.values() if r['case']['world'] == c['world'] and
                r['case']['seed'] == c['seed'] and r['case']['family'] == c['family'] and r['case']['mode'] == mode]
            if len(matches) == 1 and matches[0]['status'] == 'complete':
                comparator = matches[0]
                contrasts.append({'seed': c['seed'], 'world': c['world'], 'comparison': 'head_minus_'+mode,
                    'difference_adaptation_average_MSE': head['common_adaptation_average_MSE']-comparator['common_adaptation_average_MSE'],
                    'head': c['id'], 'comparator': comparator['case']['id']})
    result = {'corrected_registered': len(matrix), 'corrected_rows': rows,
        'complete_P7_denominator': len(merged), 'original_rows': comparators['original_rows'],
        'all_P7_rows': list(merged.values()), 'paired_seed_comparisons': contrasts,
        'boundary': 'Corrected heads are independently recounted. Comparator values reuse the original raw-verified recount; their initial failures remain in original_rows.'}
    write(out/'transfer.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Directory containing native, withdrawal and transfer')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stop-epoch', type=float, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    deadline = min(args.stop_epoch, time.time()+1800)
    outcome = {'deadline_epoch': deadline, 'source_sha256': sha(__file__), 'branches': {}}
    write(args.out/'status.json', outcome)
    try:
        outcome['calibration'] = calibrate()
        write(args.out/'calibration.json', outcome['calibration'])
        for name, method in (('native', recount_native), ('withdrawal', recount_withdrawal), ('transfer', recount_transfer)):
            tick(deadline)
            result = method(args.root/name, args.out, deadline)
            outcome['branches'][name] = {'status': 'recounted', 'artifact': name+'.json'}
            write(args.out/'status.json', outcome)
        outcome['status'] = 'recounted_with_source_statuses_preserved'
        write(args.out/'status.json', outcome)
        return 0
    except Exception as exc:
        outcome.update(status='failed', error=type(exc).__name__+': '+str(exc))
        write(args.out/'status.json', outcome)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
