"""Prepare fresh connected-room banks on the approved AWS CPU host.

One trajectory uses 201 x 147 x 4 bytes = 118188 bytes of observations.
Write one trajectory before generating the next. Hash original members directly
from the tar stream; never load the original training bank. No model is trained.
The managed caller enforces MemoryMax=2G, CPUQuota=200%, and a fixed deadline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.environments.compartment_arenas import make_compartment_env
from project5_symmetry.environments.generate_trajectories import collect_trajectory


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare(inputs, output, source_root):
    inputs, output, source_root = Path(inputs), Path(output), Path(source_root)
    output.mkdir(parents=True, exist_ok=False)
    original = inputs/'round3'
    training_hashes = []
    with tarfile.open(original/'data.tar') as archive:
        for member in archive:
            if member.isfile() and member.name.startswith('data/compartment/translation/traj_'):
                with archive.extractfile(member) as stream:
                    training_hashes.append(hashlib.file_digest(stream, 'sha256').hexdigest())
    if not training_hashes:
        raise ValueError('Original translation training bank is missing')
    required = ('utils/Architectures.py', 'utils/thetaRNN.py',
                'project5_symmetry/environments/compartment_arenas.py',
                'project5_symmetry/environments/generate_trajectories.py',
                'project5_symmetry/experiments/run_round3_train.py')
    compatibility = {}
    with tarfile.open(original/'source.tar') as archive:
        for name in required:
            with archive.extractfile('src/'+name) as stream:
                old_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
            compatibility[name] = {'archived': old_hash, 'current': digest(source_root/name)}
    (output/'source_compatibility.json').write_text(json.dumps(compatibility, indent=2)+'\n')
    if any(row['archived'] != row['current'] for row in compatibility.values()):
        raise ValueError('Runtime differs from archived training source; inspect before continuation')
    revision = 'sha256:'+digest(original/'source.tar')
    pairs, native = [], []
    for seed in range(20, 26):
        pair = {'seed': seed}
        for label, arm in (('prediction', 'base_tr'), ('reported', 'roomaux')):
            checkpoint = original/arm/f'seed_{seed}'/'ckpt_final.pt'
            pair[label] = {'path': str(checkpoint), 'sha256': digest(checkpoint),
                           'source_revision': revision, 'source_updates': 80000}
            for stage, tag in (('initial', '0'), ('final', 'final')):
                path = original/arm/f'seed_{seed}'/f'ckpt_{tag}.pt'
                native.append({'id': f'{arm}_s{seed}_{stage}', 'checkpoint': str(path),
                               'condition': arm, 'seed': seed, 'mode': 'translation',
                               'stage': stage, 'sha256': digest(path), 'source_revision': revision})
        pairs.append(pair)
    splits = {}
    hashes = set(training_hashes)
    for name, seed, count in (('train', 79101, 512), ('validation', 79102, 128), ('test', 79103, 128)):
        directory = output/name
        directory.mkdir()
        rng = np.random.default_rng(seed)
        env = make_compartment_env('translation', F=7, seed=0)
        files = []
        try:
            for index in range(count):
                trajectory = collect_trajectory(env, 200, rng=rng)
                path = directory/f'traj_{index:05d}.npz'
                np.savez_compressed(path, **trajectory)
                value = digest(path)
                if value in hashes:
                    raise ValueError('A new trajectory duplicates an original or another split')
                hashes.add(value)
                files.append({'name': path.name, 'sha256': value})
        finally:
            env.close()
        splits[name] = {'directory': str(directory), 'generation_seed': seed, 'files': files}
    protocol = {'schema': 'room_withdrawal_v1', 'environment': 'compartment/translation',
                'source_revision': revision, 'pairs': pairs, 'splits': splits,
                'source_training_sha256': training_hashes,
                'boundary': 'Optimizer-reset continuation; original RNG/optimizer state was not saved.'}
    (output/'withdrawal.json').write_text(json.dumps(protocol, indent=2)+'\n')
    (output/'native.json').write_text(json.dumps(native, indent=2)+'\n')
    result = {'source_revision': revision, 'original_training_files': len(training_hashes),
              'paired_parent_seeds': [row['seed'] for row in pairs], 'native_rows': len(native),
              'split_paths': {name: len(row['files']) for name, row in splits.items()},
              'source_compatibility': 'identical', 'hash_overlap': False}
    (output/'preparation.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.inputs, args.output, args.source_root)
