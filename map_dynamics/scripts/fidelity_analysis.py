"""Fidelity pilot analysis: network error against exact observers, echo-state null, darkness decode.

Reads a downloaded run (jobs/<id>/job.json, checkpoint_*.npz, weights_*.pt and
analysis/<id>/summary.json) and writes fidelity.json to --results, which must be new
and outside the checkout. Per job and checkpoint: E_network (the recorded evaluation
loss), the exact observer errors on the same bank and future mode (E_current,
E_history, windowed at 4, 8, 16 frames), the residual E_network - E_history, the
map-use index U, and the place-unit count. For jobs with saved weights at the listed
checkpoints: the darkness probe, where the view is hidden for k = 1..K frames after
anchor 23 while movement continues; (x, y) is ridge-decoded from the hidden state at
frame 23 + k with a decoder fitted on lit frames of other trajectories, and the exact
observer's posterior entropy under the same dark window is reported beside it.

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
DARK_ANCHOR = 23
DARK_WINDOWS = (4, 8, 16)


def ridge_decode(features_fit, target_fit, features_test, alpha=1.0):
    X = np.concatenate([features_fit, np.ones((len(features_fit), 1))], 1)
    beta = np.linalg.solve(X.T @ X + alpha * np.eye(X.shape[1]), X.T @ target_fit)
    Xt = np.concatenate([features_test, np.ones((len(features_test), 1))], 1)
    return Xt @ beta


def darkness_probe(model, world, bank, probabilities, config, K):
    """Decoding error (cells) at frame DARK_ANCHOR + k with the view dark since the anchor, k = 1..K."""
    from map_dynamics.observer_bounds import forecasts
    obs = torch.from_numpy(bank['obs'])
    motion = torch.from_numpy(bank['motion'])
    n = len(obs)
    half = n // 2
    position = world.states[bank['states'], :2].astype(float)                      # (n, T, 2)
    with torch.no_grad():
        lit, _ = model.forward_states(obs, motion)
        dark_obs = obs.clone()
        dark_obs[:, DARK_ANCHOR + 1:DARK_ANCHOR + K + 1] = 0
        dark, _ = model.forward_states(dark_obs, motion)
    lit, dark = lit.numpy().astype(np.float64), dark.numpy().astype(np.float64)
    fit_x = lit[:half].reshape(-1, lit.shape[-1])
    fit_y = position[:half].reshape(-1, 2)
    visible = np.ones(bank['obs'].shape[:2], bool)
    visible[:, DARK_ANCHOR + 1:DARK_ANCHOR + K + 1] = False
    dark_bank = {**bank, 'visible': visible}
    frames = [DARK_ANCHOR + k for k in range(1, K + 1)]
    exact = forecasts(world, {k: v[half:] for k, v in dark_bank.items()}, frames, 1, probabilities,
                      future=model.future)
    rows = []
    for k, frame in enumerate(frames, start=1):
        truth = position[half:, frame]
        errors = {}
        for name, activity in (('lit', lit), ('dark', dark)):
            guess = ridge_decode(fit_x, fit_y, activity[half:, frame])
            errors[name] = float(np.sqrt(((guess - truth) ** 2).sum(1)).mean())
        shuffled = ridge_decode(fit_x, fit_y, activity[half:, frame][np.random.default_rng(k).permutation(half)])
        errors['shuffled'] = float(np.sqrt(((shuffled - truth) ** 2).sum(1)).mean())
        rows.append({'k': k, 'decode_error_cells': errors,
                     'exact_dark_entropy_bits': float(exact['history'][1][:, k - 1].mean())})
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
                                                 probabilities, config, args.dark_frames)
            checkpoints.append(row)
        records.append({'job': job['id'], 'objects': job['objects'], 'future': job['future'], 'train': job['train'],
                        'seed': job['seed'], 'observer': bounds, 'checkpoints': checkpoints})
        print(json.dumps({'job': job['id'], 'final': checkpoints[-1] if checkpoints else None}), flush=True)
    (args.results / 'fidelity.json').write_text(json.dumps(
        {'protocol': str(args.protocol), 'output': str(args.output), 'jobs': records}, indent=2) + '\n')


if __name__ == '__main__':
    main()
