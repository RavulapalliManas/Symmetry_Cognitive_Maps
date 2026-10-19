"""Fidelity pilot analysis: network error against exact observers, echo-state null, darkness decode.

Reads a downloaded run (jobs/<id>/job.json, checkpoint_*.npz, weights_*.pt and
analysis/<id>/summary.json) and writes fidelity.json to --results, which must be new
and outside the checkout. Per job and checkpoint: E_network (the recorded evaluation
loss), the exact observer errors on the same bank and future mode (E_current,
E_history, windowed at 4, 8, 16 frames), the residual E_network - E_history, the
map-use index U, and the place-unit count. For jobs with saved weights at the listed
checkpoints: the darkness probe (darkness_probe), which decodes position from the
rollout states that run on a zero view plus movement.

    python scripts/fidelity_analysis.py --output /tmp/fidelity_v4/output --results /tmp/fidelity_v4/results

Memory: one evaluation bank (256 x 64 x 157 x 4 bytes: 10 MB), one activity tensor
(256 x 64 x 500 x 4 bytes: 33 MB), observer beliefs 256 x 1296 x 8 bytes (2.7 MB).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
DARK_WINDOWS = (4, 8, 16)


def ridge_decode(features_fit, target_fit, features_test, alpha=1.0):
    X = np.concatenate([features_fit, np.ones((len(features_fit), 1))], 1)
    beta = np.linalg.solve(np.einsum('ni,nj->ij', X, X) + alpha * np.eye(X.shape[1]), np.einsum('ni,nt->it', X, target_fit))
    Xt = np.concatenate([features_test, np.ones((len(features_test), 1))], 1)
    return np.einsum('ni,it->nt', Xt, beta)


def cell_decode_error(features_fit, xy_fit, features_test, xy_test, cells):
    """Population-vector decoder: ridge onto a one-hot of the cell, argmax, error in cells."""
    index = {c: i for i, c in enumerate(cells)}
    onehot = np.zeros((len(xy_fit), len(cells)))
    onehot[np.arange(len(xy_fit)), [index[tuple(map(int, c))] for c in xy_fit]] = 1
    guess = np.asarray(cells, float)[ridge_decode(features_fit, onehot, features_test).argmax(1)]
    return float(np.sqrt(((guess - xy_test) ** 2).sum(1)).mean())


def darkness_probe(model, world, bank, anchors, K):
    """Position decoding from the rollout states, which run on a zero view plus movement.

    From each anchor the cell is stepped K times with a zero view and the movement of
    frame anchor + k, exactly as the trained rollout (_rollout_from_anchors). Steps
    beyond the training horizon are out of the trained range. (x, y) at frame anchor + k
    is decoded by a population-vector decoder (cell_decode_error) fitted on half the
    trajectories and tested on the other half: on the step-k states themselves
    (dark_own_decoder), or with the decoder of the lit states at every frame
    (dark_lit_decoder). 'lit' decodes the lit state at the same frame; 'shuffled' tests
    the dark decoder on permuted states; 'center_guess' always answers the mean position. The exact observer keeps position exactly in
    darkness here, because movement is deterministic and speed and heading are given.
    """
    obs = torch.from_numpy(bank['obs'])
    motion = torch.from_numpy(bank['motion'])
    n = len(obs)
    half = n // 2
    anchors = [a for a in anchors if a + K < obs.shape[1]]
    position = world.states[bank['states'], :2].astype(float)
    with torch.no_grad():
        lit, _ = model.forward_states(obs, motion)
        prior, _ = model.prior_state(obs, motion)
        signals = torch.cat([motion, prior], dim=-1)
        hidden = lit[:, anchors].reshape(-1, model.width)
        dark = []
        for k in range(1, K + 1):
            x = torch.cat([torch.zeros(len(hidden), 147), signals[:, [a + k for a in anchors]].reshape(len(hidden), -1)], -1)
            hidden, _ = model.native.rnn.cell(x, torch.zeros_like(hidden), (hidden, 0))
            dark.append(hidden.reshape(n, len(anchors), -1).numpy().astype(np.float64))
    lit = lit.numpy().astype(np.float64)
    width = lit.shape[-1]
    lit_fit, xy_lit_fit = lit[:half].reshape(-1, width), position[:half].reshape(-1, 2)
    center = xy_lit_fit.mean(0)
    rows = []
    for k in range(1, K + 1):
        frames = [a + k for a in anchors]
        xy_fit, xy_test = position[:half, frames].reshape(-1, 2), position[half:, frames].reshape(-1, 2)
        dark_fit, dark_test = dark[k - 1][:half].reshape(-1, width), dark[k - 1][half:].reshape(-1, width)
        lit_test = lit[half:, frames].reshape(-1, width)
        shuffled = dark_test[np.random.default_rng(k).permutation(len(dark_test))]
        errors = {'dark_own_decoder': cell_decode_error(dark_fit, xy_fit, dark_test, xy_test, world.cells),
                  'dark_lit_decoder': cell_decode_error(lit_fit, xy_lit_fit, dark_test, xy_test, world.cells),
                  'lit': cell_decode_error(lit_fit, xy_lit_fit, lit_test, xy_test, world.cells),
                  'shuffled': cell_decode_error(dark_fit, xy_fit, shuffled, xy_test, world.cells),
                  'center_guess': float(np.sqrt(((xy_test - center) ** 2).sum(1)).mean())}
        rows.append({'k': k, 'beyond_training_horizon': k > model.horizon, 'decode_error_cells': errors})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='downloaded run output directory')
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, default=ROOT / 'configs/protocols/fidelity_v4_L4.yaml')
    parser.add_argument('--dark-checkpoints', type=int, nargs='*', default=[0, 40])
    parser.add_argument('--dark-frames', type=int, default=10)
    parser.add_argument('--width', type=int, default=None, help='network width if the run overrode the protocol')
    args = parser.parse_args()
    if ROOT in args.results.resolve().parents:
        raise SystemExit('Write results outside the checkout')
    args.results.mkdir(parents=True, exist_ok=False)

    from map_dynamics.legacy import LegacyModules
    from map_dynamics.observer_bounds import forecasts, targets
    from map_dynamics.torus_study import PriorPredictor, build_world, evaluation_bank, policy

    config = yaml.safe_load(args.protocol.read_text())
    if args.width:
        config['width'] = args.width
    legacy = LegacyModules(ROOT / 'legacy_reference')
    probabilities = policy(legacy)
    anchors, horizon = config['anchors'], config['horizon']
    worlds, banks, observers = {}, {}, {}

    def observer(objects, future):
        key = (objects, future)
        if key not in observers:
            if objects not in worlds:
                worlds[objects] = build_world(legacy, config['source'], config['group'], objects)
                banks[objects] = evaluation_bank(worlds[objects], probabilities, config)
            world, bank = worlds[objects], banks[objects]
            target = targets(bank, anchors, horizon)
            full = forecasts(world, bank, anchors, horizon, probabilities, future=future)
            row = {name: float(((full[name][0] - target) ** 2).mean()) for name in ('history', 'current')}
            for w in DARK_WINDOWS:
                result = forecasts(world, bank, anchors, horizon, probabilities, future=future, window=w)
                row[f'window_{w}'] = float(((result['history'][0] - target) ** 2).mean())
            observers[key] = row
        return observers[key]

    records = []
    for folder in sorted((args.output / 'jobs').iterdir()):
        job = json.loads((folder / 'job.json').read_text())
        bounds = observer(job['objects'], job['future'])
        gap = bounds['current'] - bounds['history']
        summary_path = args.output / 'analysis' / job['id'] / 'summary.json'
        places = {r['file']: r for r in json.loads(summary_path.read_text())} if summary_path.exists() else {}
        checkpoints = []
        for path in sorted(folder.glob('checkpoint_*.npz')):
            epoch = int(path.stem.split('_')[1])
            loss = float(np.load(path)['loss'])
            row = {'epoch': epoch, 'E_network': loss, 'residual': loss - bounds['history'],
                   'U': (bounds['current'] - loss) / gap if job['future'] == 'given' else None,
                   'place_units': places.get(path.name, {}).get('place_units'),
                   'place_fraction': places.get(path.name, {}).get('place_fraction')}
            weights = folder / f'weights_{epoch:03d}.pt'
            if epoch in args.dark_checkpoints and weights.exists():
                model = PriorPredictor(legacy, job['prior'], config['width'], job['seed'], horizon, future=job['future'])
                model.load_state_dict(torch.load(weights, map_location='cpu'))
                model.eval()
                row['darkness'] = darkness_probe(model, worlds[job['objects']], banks[job['objects']],
                                                 anchors, args.dark_frames)
            checkpoints.append(row)
        records.append({'job': job['id'], 'objects': job['objects'], 'future': job['future'], 'train': job['train'],
                        'seed': job['seed'], 'observer': bounds, 'checkpoints': checkpoints})
        print(json.dumps({'job': job['id'], 'final': checkpoints[-1] if checkpoints else None}), flush=True)
    (args.results / 'fidelity.json').write_text(json.dumps(
        {'protocol': str(args.protocol), 'output': str(args.output), 'jobs': records}, indent=2) + '\n')


if __name__ == '__main__':
    main()
