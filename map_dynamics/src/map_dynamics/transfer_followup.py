"""Correct failed P7 head adaptation without modifying the frozen campaign.

One 1296 x 64 x 157 x 4 byte bank is about 52 MiB. One model and one
minibatch are live; the caller must enforce a 2 GiB memory limit and a wall
deadline. This CPU runner resets Adam, transfers weights only, and records the
source device/version. It is not exact continuation of the source optimizer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from map_dynamics.legacy import LegacyModules
from map_dynamics.predictive_expansion import (
    Predictor, build_world, evaluate, evaluation_bank, movement_maps,
    save_checkpoint, train_epochs,
)
from map_dynamics.replay import write_json


class CorrectedPredictor(Predictor):
    def freeze_core(self):
        """Freeze by parameter identity, including the native W_out alias."""
        self.requires_grad_(False)
        output = self.native.outlayer if hasattr(self, 'native') else self.head
        output.requires_grad_(True)
        return self


def load_parent_weights(path, model, parent_case):
    """Load a fixed endpoint under its own protocol, without optimizer reuse."""
    path = Path(path)
    saved = torch.load(path, weights_only=True, map_location='cpu')
    if (saved['schema_version'] != 1 or saved['protocol'] != parent_case
            or saved['epoch'] != parent_case['epochs']):
        raise ValueError('Checkpoint differs from the frozen parent contract')
    if (model.family != parent_case['family'] or model.width != parent_case['width']
            or not 1 <= parent_case['horizon'] <= 15):
        raise ValueError('Model differs from the frozen parent contract')
    model.load_state_dict(saved['model'], strict=True)
    return {'parent_case': parent_case, 'parent_epoch': saved['epoch'],
            'parent_checkpoint_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'source_device': saved['device'], 'source_torch_version': saved['torch_version'],
            'load_device': 'cpu', 'optimizer': 'new Adam, lr=0.001',
            'continuation': 'weights_only_transfer_not_optimizer_continuation'}


def check_initial_compatibility(corrected, source):
    """Require identical evaluation data and fixed CPU/CUDA output tolerances."""
    with np.load(corrected, allow_pickle=False) as new, np.load(source, allow_pickle=False) as old:
        for key in ('target', 'mask', 'repeat', 'draw'):
            if not np.array_equal(new[key], old[key]):
                raise ValueError('Initial evaluation data contract differs: '+key)
        differences = {}
        for key in ('prediction', 'activity'):
            if (new[key].shape != old[key].shape or not np.isfinite(new[key]).all()
                    or not np.isfinite(old[key]).all()
                    or not np.allclose(new[key], old[key], atol=1e-6, rtol=1e-5)):
                raise ValueError('Initial forecast or activity is not cross-device compatible: '+key)
            differences[key] = float(np.max(np.abs(new[key]-old[key])))
    return {'status': 'compatible', 'absolute_tolerance': 1e-6, 'relative_tolerance': 1e-5,
            'maximum_absolute_differences': differences, 'source': str(source)}


def run(source, output, legacy, *, deadline):
    """Run every failed head arm once and reference every other P7 arm.

    The source must be a full downloaded campaign archive, including its raw
    recount. Output must not exist. No source file is modified or retried.
    All data seeds, update budgets, width and horizon remain the frozen P7
    values. Existing valid comparators are reused, never selected by score.
    """
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source in output.parents:
        raise ValueError('Correction output must be outside the immutable source')
    if time.time() >= deadline-300:
        raise TimeoutError('Bounded host deadline leaves no training interval')
    matrix = json.loads((source/'matrix.json').read_text())
    config = json.loads((source/'config.json').read_text())
    resolved = json.loads((source/'resolved.json').read_text())
    recount = json.loads((source/'recount.json').read_text())
    if recount['missing'] or recount['mismatches']:
        raise ValueError('Source raw recount is not clean')
    batch = resolved['batch']
    transfer = [case for case in matrix if case['experiment'] == 'P7']
    original_rows = {row['case']['id']: row for row in recount['rows']}
    selected = [case for case in transfer if case['mode'] == 'head']
    if not selected or any(original_rows[c['id']]['status'] != 'failed' for c in selected):
        raise ValueError('Only the complete frozen set of failed head arms can be corrected')
    output.mkdir(parents=True, exist_ok=False)
    source_files = [Path(__file__), Path(__file__).with_name('predictive_expansion.py')]
    manifest = {'files': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
                'legacy': legacy.fingerprint(),
                'source_campaign': str(source), 'torch': str(torch.__version__),
                'uv_lock_sha256': hashlib.sha256((Path(__file__).parents[2]/'uv.lock').read_bytes()).hexdigest()}
    write_json(output/'source_manifest.json', manifest)
    source_hash = hashlib.sha256((output/'source_manifest.json').read_bytes()).hexdigest()
    corrected = [{**case, 'original_source_manifest_sha256': case['source_manifest_sha256'],
                  'source_manifest_sha256': source_hash,
                  'correction': 'explicit_output_module_freeze_v1'} for case in selected]
    write_json(output/'matrix.json', corrected)
    write_json(output/'config.json', config)
    write_json(output/'resolved.json', {'batch': batch, 'device': 'cpu', 'deadline_epoch': deadline,
               'selection': 'All failed head arms, fixed before corrected training; no score selection.',
               'boundary': 'Exploratory software correction after the original failures and results.'})
    comparators = [original_rows[case['id']] for case in transfer if case['mode'] != 'head']
    write_json(output/'comparator_manifest.json', {
        'complete_P7_denominator': len(transfer), 'new_head_arms': len(corrected),
        'source_campaign': str(source), 'original_rows': [original_rows[c['id']] for c in transfer],
        'reused_comparator_rows': comparators,
        'source_recount_sha256': hashlib.sha256((source/'recount.json').read_bytes()).hexdigest(),
        'replicate_unit': 'paired network seed; branches and paths are repeated measurements'})
    rows = {case['id']: {'case': case, 'status': 'not_started'} for case in corrected}

    def record():
        write_json(output/'progress.json', {'rows': list(rows.values()),
                   'timestamp_epoch': time.time(), 'deadline_epoch': deadline,
                   'expected_jobs': len(corrected), 'source_P7_jobs': len(transfer)})

    record()
    for case in corrected:
        if time.time() >= deadline-300:
            break
        destination = output/case['id']
        destination.mkdir()
        row = rows[case['id']]
        row['status'] = 'started'
        write_json(destination/'case.json', case)
        model = optimizer = world = banks = None
        try:
            parent = next(c for c in matrix if c['experiment'] == 'P4'
                          and c['world'] == 'base' and c['regime'] == case['regime']
                          and c['seed'] == case['seed'] and c['family'] == case['family']
                          and c['width'] == case['width'] and c['horizon'] == case['horizon'])
            parent_result = json.loads((source/parent['id']/'result.json').read_text())
            if parent_result['status'] != 'complete':
                row.update(status='blocked_parent', parent=parent['id'])
                continue
            model = CorrectedPredictor(legacy, parent['family'], parent['width'], parent['seed'])
            row['parent'] = parent['id']
            row['initialization'] = load_parent_weights(source/parent['id']/'final.pt', model, parent)
            model.freeze_core()
            trainable = [p for p in model.parameters() if p.requires_grad]
            if not trainable:
                raise ValueError('Corrected head has no trainable parameter')
            optimizer = torch.optim.Adam(trainable, lr=.001)
            row['trainable_names'] = [name for name, p in model.named_parameters() if p.requires_grad]
            row['parameters'] = sum(p.numel() for p in model.parameters())
            row['trainable_parameters'] = sum(p.numel() for p in trainable)
            save_checkpoint(destination/'initial.pt', model, optimizer, case, epoch=0)
            world = build_world(legacy, case['world'])
            maps = movement_maps(world, 8101)
            banks = {regime: evaluation_bank(world, maps, regime,
                     5000000+(0 if regime == 'A' else 10000), sampling=case['sampling'])
                     for regime in ('A', 'B')}
            curve = []

            def curve_sample(epoch):
                scores = {regime: evaluate(model, bank, case['horizon'],
                          destination/f'curve_{epoch:03d}_{regime}.npz', batch_size=batch)
                          for regime, bank in banks.items()}
                curve.append({'epoch': epoch, 'evaluation': scores})
                write_json(destination/'curve.json', curve)

            curve_sample(0)
            row['initial_compatibility'] = {regime: check_initial_compatibility(
                destination/f'curve_000_{regime}.npz', source/case['id']/f'curve_000_{regime}.npz')
                for regime in ('A', 'B')}
            write_json(destination/'initial_compatibility.json', row['initial_compatibility'])
            row['training'] = train_epochs(model, optimizer, world, maps, case, batch,
                                          config, destination, deadline, callback=curve_sample)
            save_checkpoint(destination/'final.pt', model, optimizer, case, epoch=case['epochs'])
            row['evaluation'] = {regime: evaluate(model, bank, case['horizon'],
                                destination/f'testing_{regime}.npz', batch_size=batch)
                                for regime, bank in banks.items()}
            row.update(status='complete', completed_epoch=time.time())
        except TimeoutError as exc:
            row.update(status='deadline_censored', error=str(exc))
            break
        except Exception as exc:
            row.update(status='failed', error=type(exc).__name__+': '+str(exc))
            # Preserve a source defect and stop. Do not repeat it across arms.
            break
        finally:
            write_json(destination/'result.json', row)
            del model, optimizer, world, banks
            record()
    summary = {'status': 'complete' if all(r['status'] == 'complete' for r in rows.values()) else 'incomplete',
               'expected_jobs': len(corrected), 'rows': list(rows.values()),
               'completed_jobs': sum(r['status'] == 'complete' for r in rows.values()),
               'source_P7_jobs': len(transfer), 'source_comparator_jobs': len(comparators)}
    write_json(output/'summary.json', summary)
    record()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--legacy-root', type=Path, required=True)
    parser.add_argument('--deadline-epoch', type=float, required=True)
    args = parser.parse_args()
    result = run(args.source, args.output, LegacyModules(args.legacy_root), deadline=args.deadline_epoch)
    raise SystemExit(0 if result['status'] == 'complete' else 2)


if __name__ == '__main__':
    main()
