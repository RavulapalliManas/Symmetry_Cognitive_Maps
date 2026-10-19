"""Fidelity pilot analysis: network error against exact observers, echo-state null, darkness decode.

Reads a downloaded run (jobs/<id>/job.json, checkpoint_*.npz, weights_*.pt and
analysis/<id>/summary.json) and writes fidelity.json to --results, which must be new
and outside the checkout. Per job and checkpoint: E_network (the recorded evaluation
loss), the exact observer errors on the same bank and future mode (E_current,
E_history, windowed at 4, 8, 16 frames), the residual E_network - E_history, the
map-use index U, and the place-unit count. For jobs with saved weights at the listed
checkpoints: the darkness probe (darkness_probe), which decodes position from the
rollout states that run on a zero view plus movement. The geometry probe (geometry_probe)
gives sRSA, isometry stresses against the room, its quotients and sham groups, and the loop
count (map_dynamics.map_geometry); it also runs once per bank on the masked views.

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


DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def mlp_classifier(features_fit, labels_fit, classes, epochs=30, seed=0):
    """One hidden layer of 256 ReLU units, cross-entropy, Adam 1e-3, batches of 512; standardized
    inputs. Linear and nearest-neighbour decoders missed position that this decoder finds (v4b
    empty arena: exact cell 0.21 against 0.06 for the readout-only network). Returns predict()."""
    torch.manual_seed(seed)
    X = torch.as_tensor(features_fit, dtype=torch.float32, device=DEVICE)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    X = (X - mu) / sd
    Y = torch.as_tensor(np.asarray(labels_fit), dtype=torch.long, device=DEVICE)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.ReLU(), torch.nn.Linear(256, classes)).to(DEVICE)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    generator = torch.Generator(device='cpu').manual_seed(seed)
    for _ in range(epochs):
        for index in torch.randperm(len(X), generator=generator).to(DEVICE).split(512):
            optimizer.zero_grad()
            torch.nn.functional.cross_entropy(net(X[index]), Y[index]).backward()
            optimizer.step()

    def predict(features):
        with torch.no_grad():
            Z = (torch.as_tensor(features, dtype=torch.float32, device=DEVICE) - mu) / sd
            return net(Z).argmax(1).cpu().numpy()
    return predict


def cell_index(cells, xy):
    index = {c: i for i, c in enumerate(cells)}
    return np.array([index[tuple(map(int, c))] for c in xy])


def cell_decode_error(features_fit, xy_fit, features_test, xy_test, cells, decoder='mlp'):
    """Decode the cell (argmax over cells) and return the mean error in cells.
    decoder='linear' is the population-vector decoder (ridge onto a one-hot of the cell)."""
    if decoder == 'linear':
        onehot = np.eye(len(cells))[cell_index(cells, xy_fit)]
        chosen = ridge_decode(features_fit, onehot, features_test).argmax(1)
    else:
        chosen = mlp_classifier(features_fit, cell_index(cells, xy_fit), len(cells))(features_test)
    guess = np.asarray(cells, float)[chosen]
    return float(np.sqrt(((guess - xy_test) ** 2).sum(1)).mean())


ROTATIONS = ((0, -1, 1, 0), (-1, 0, 0, -1), (0, 1, -1, 0))
MIRRORS = ((-1, 0, 0, 1), (1, 0, 0, -1), (0, 1, 1, 0), (0, -1, -1, 0))


def symmetry_probe(model, world, bank, burn_in=15, seed=0):
    """Fractions of MLP-decoded cells within 1 cell (L1) of the truth, of a rotation of the truth
    about the arena centre, or of a mirror image, each with a null from permuted truths."""
    obs = torch.from_numpy(bank['obs'] * bank['visible'][..., None])
    with torch.no_grad():
        activity, _ = model.forward_states(obs, torch.from_numpy(bank['motion']))
    activity = activity.numpy()[:, burn_in:]
    cells = np.asarray(world.cells, float)
    cell = world.cell_of_state[bank['states'][:, burn_in:]]
    half = len(activity) // 2
    width = activity.shape[-1]
    chosen = mlp_classifier(activity[:half].reshape(-1, width), cell[:half].ravel(), len(cells), seed=seed)(
        activity[half:].reshape(-1, width))
    guess, truth = cells[chosen], cells[cell[half:].ravel()]

    def fractions(target):
        q = target - 9.5
        near = lambda xy: np.abs(guess - xy).sum(1) <= 1
        image = lambda m: np.stack([m[0] * q[:, 0] + m[1] * q[:, 1], m[2] * q[:, 0] + m[3] * q[:, 1]], 1) + 9.5
        exact = near(target)
        rotated = np.any([near(image(m)) for m in ROTATIONS], 0) & ~exact
        mirrored = np.any([near(image(m)) for m in MIRRORS], 0) & ~exact & ~rotated
        return {'truth': float(exact.mean()), 'rotated_image': float(rotated.mean()), 'mirror_image': float(mirrored.mean())}

    observed = fractions(truth)
    null = fractions(truth[np.random.default_rng(seed).permutation(len(truth))])
    return {'observed': observed, 'permuted_null': null,
            'mean_error_cells': float(np.sqrt(((guess - truth) ** 2).sum(1)).mean())}


def geometry_probe(features, world, bank, burn_in=15):
    """sRSA over states and map_geometry over position means, from lit states after burn_in.
    features: (n, T, width) network states, or the masked views for the input baseline."""
    from map_dynamics.map_geometry import map_geometry, position_means, srsa
    features = np.asarray(features)[:, burn_in:]
    flat = features.reshape(-1, features.shape[-1])
    cell = world.cell_of_state[bank['states'][:, burn_in:]].ravel()
    cells = np.asarray(world.cells, float)
    means, keep = position_means(flat, cell, len(cells))
    out = map_geometry(means, cells[keep])
    out['srsa'] = srsa(flat, cells[cell])
    return out


def lit_states(model, bank):
    obs = torch.from_numpy(bank['obs'] * bank['visible'][..., None])
    with torch.no_grad():
        activity, _ = model.forward_states(obs, torch.from_numpy(bank['motion']))
    return activity.numpy()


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
    obs = torch.from_numpy(bank['obs'] * bank['visible'][..., None])     # the views the network was shown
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
    for k in [k for k in (1, 2, 5, 10) if k <= K]:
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


def network_windows(model, bank, anchors, windows):
    """Network forecast error with its history cut to w frames: the hidden state starts at zero
    at frame anchor - w, as the windowed observer starts from the marginal. None means full history."""
    from map_dynamics.torus_study import forecast_loss
    obs = torch.from_numpy(bank['obs'])
    motion = torch.from_numpy(bank['motion'])
    visible = torch.from_numpy(bank['visible'].astype(np.float32))
    out = {}
    with torch.no_grad():
        for w in windows:
            if w is None:
                out['full'] = float(forecast_loss(model, obs, motion, tuple(anchors), visible))
                continue
            losses = []
            for a in anchors:
                t0 = max(a - w, 0)
                frames = slice(t0, a + model.horizon + 1)
                losses.append(float(forecast_loss(model, obs[:, frames], motion[:, frames], (a - t0,), visible[:, frames])))
            out[str(w)] = float(np.mean(losses))
    return out


def _signals(world, states, actions, heading_shown):
    """Motion inputs (n, steps, 10) for a state path (n, steps + 1) and the actions between its states."""
    n, steps = actions.shape
    motion = np.zeros((n, steps, 10), np.float32)
    motion[:, :, 0] = np.abs(world.states[states[:, 1:], :2] - world.states[states[:, :-1], :2]).sum(-1)
    if heading_shown:
        motion[:, :, 1:5] = np.eye(4, dtype=np.float32)[world.states[states[:, 1:], 2]]
    motion[np.arange(n)[:, None], np.arange(steps)[None], 5 + actions] = 1
    return motion


def counterfactual_probe(model, world, bank, anchors, K, probabilities, heading_shown, seed=0):
    """Dark rollout on the movement of a different legal path from the same anchor state.

    A decoder fitted on true-path dark states (first half of trajectories) is applied to
    counterfactual dark states (second half). A path integrator's decoded position follows the
    counterfactual path; a code that ignores movement stays near the true path or the anchor.
    """
    obs = torch.from_numpy(bank['obs'] * bank['visible'][..., None])     # the views the network was shown
    motion = torch.from_numpy(bank['motion'])
    n = len(obs)
    half = n // 2
    anchors = [a for a in anchors if a + K < obs.shape[1]]
    rng = np.random.default_rng(seed)
    position = world.states[bank['states'], :2].astype(float)
    with torch.no_grad():
        lit, _ = model.forward_states(obs, motion)
    true_path = np.stack([bank['states'][:, a:a + K + 1] for a in anchors], 1).reshape(-1, K + 1)
    true_actions = np.stack([bank['motion'][:, a + 1:a + K + 1, 5:9].argmax(-1) for a in anchors], 1).reshape(-1, K)
    alt_actions = rng.choice(4, size=true_actions.shape, p=probabilities)
    alt_path = np.empty_like(true_path)
    alt_path[:, 0] = true_path[:, 0]
    for k in range(K):
        alt_path[:, k + 1] = world.next[alt_path[:, k], alt_actions[:, k]]

    def dark_states(path, actions):
        signals = torch.from_numpy(_signals(world, path, actions, heading_shown))
        hidden = lit[:, anchors].reshape(-1, model.width)
        out = []
        with torch.no_grad():
            for k in range(K):
                x = torch.cat([torch.zeros(len(hidden), 147), signals[:, k], torch.zeros(len(hidden), 8)], -1)
                hidden, _ = model.native.rnn.cell(x, torch.zeros_like(hidden), (hidden, 0))
                out.append(hidden.numpy().astype(np.float64))
        return out

    true_dark, alt_dark = dark_states(true_path, true_actions), dark_states(alt_path, alt_actions)
    rows_fit = np.arange(len(true_path)) < half * len(anchors)
    rows = []
    for k in [k for k in (1, 2, 5, 10) if k <= K]:
        xy_true = world.states[true_path[:, k], :2].astype(float)
        xy_alt = world.states[alt_path[:, k], :2].astype(float)
        predict = mlp_classifier(true_dark[k - 1][rows_fit], cell_index(world.cells, xy_true[rows_fit]), len(world.cells))
        guess = np.asarray(world.cells, float)[predict(alt_dark[k - 1][~rows_fit])]
        error = lambda xy: float(np.sqrt(((guess - xy[~rows_fit]) ** 2).sum(1)).mean())
        rows.append({'k': k, 'to_counterfactual_path': error(xy_alt), 'to_true_path': error(xy_true),
                     'path_separation': float(np.sqrt(((xy_alt - xy_true)[~rows_fit] ** 2).sum(1)).mean())})
    return rows


def heading_probe(model, bank, world, rotated_bank=None):
    """Heading decoding accuracy from lit states, and, for a rotated-card bank with the same
    state sequences, the fraction of decoded headings equal to true heading + r for r = 0..3."""
    def states(b):
        with torch.no_grad():
            activity, _ = model.forward_states(torch.from_numpy(b['obs'] * b['visible'][..., None]),
                                               torch.from_numpy(b['motion']))
        return activity.numpy().astype(np.float64)
    heading = world.states[bank['states'], 2]
    n = len(heading)
    half = n // 2
    lit = states(bank)
    width = lit.shape[-1]
    fit = lit[:half, 1:].reshape(-1, width)
    target = np.eye(4)[heading[:half, 1:].ravel()]
    decoded = ridge_decode(fit, target, lit[half:, 1:].reshape(-1, width)).argmax(1)
    truth = heading[half:, 1:].ravel()
    out = {'accuracy': float((decoded == truth).mean()), 'majority_baseline': float(np.bincount(truth).max() / len(truth))}
    if rotated_bank is not None:
        if not np.array_equal(rotated_bank['states'], bank['states']):
            raise ValueError('Rotation probe needs the same state sequences')
        rotated = states(rotated_bank)[half:, 1:].reshape(-1, width)
        decoded = ridge_decode(fit, target, rotated).argmax(1)
        out['rotated_card_offsets'] = {str(r): float((decoded == (truth + r) % 4).mean()) for r in range(4)}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='downloaded run output directory')
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, default=ROOT / 'configs/protocols/fidelity_v4_L4.yaml')
    parser.add_argument('--dark-checkpoints', type=int, nargs='*', default=[0, 40])
    parser.add_argument('--dark-frames', type=int, default=10)
    parser.add_argument('--width', type=int, default=None, help='network width if the run overrode the protocol')
    parser.add_argument('--probes', nargs='*', default=['darkness'],
                        help='darkness, windows, counterfactual, symmetry, heading (heading adds the card-rotation probe for card arms), '
                             'geometry (sRSA, isometry to the room and its quotients, loop count; also on the view input)')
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
    worlds, banks, observers, inputs = {}, {}, {}, {}

    def world_of(objects):
        if objects not in worlds:
            worlds[objects] = build_world(legacy, config['source'], config['group'], objects)
        return worlds[objects]

    def bank_of(objects, mask, heading):
        key = (objects, mask, heading)
        if key not in banks:
            banks[key] = evaluation_bank(world_of(objects), probabilities, config, mask, heading)
        return banks[key]

    def observer(objects, future, mask=0.0, heading='given'):
        key = (objects, future, mask, heading)
        if key not in observers:
            world, bank = world_of(objects), bank_of(objects, mask, heading)
            target = targets(bank, anchors, horizon)
            shown = heading == 'given'
            full = forecasts(world, bank, anchors, horizon, probabilities, future=future, heading=shown)
            row = {name: float(((full[name][0] - target) ** 2).mean()) for name in ('history', 'current')}
            for w in DARK_WINDOWS:
                result = forecasts(world, bank, anchors, horizon, probabilities, future=future, heading=shown, window=w)
                row[f'window_{w}'] = float(((result['history'][0] - target) ** 2).mean())
            observers[key] = row
        return observers[key]

    records = []
    for folder in sorted((args.output / 'jobs').iterdir()):
        job = json.loads((folder / 'job.json').read_text())
        mask, heading = job.get('mask', 0.0), job.get('heading', 'given')
        bounds = observer(job['objects'], job['future'], mask, heading)
        bank = bank_of(job['objects'], mask, heading)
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
                world = world_of(job['objects'])
                if 'darkness' in args.probes:
                    row['darkness'] = darkness_probe(model, world, bank, anchors, args.dark_frames)
                if 'windows' in args.probes:
                    row['network_windows'] = network_windows(model, bank, anchors, list(DARK_WINDOWS) + [0, 1, 2, None])
                if 'counterfactual' in args.probes:
                    row['counterfactual'] = counterfactual_probe(model, world, bank, anchors, args.dark_frames,
                                                                 probabilities, heading == 'given')
                if 'symmetry' in args.probes:
                    row['symmetry'] = symmetry_probe(model, world, bank)
                if 'geometry' in args.probes:
                    row['geometry'] = geometry_probe(lit_states(model, bank), world, bank)
                if 'heading' in args.probes:
                    rotated = bank_of('card_east', mask, heading) if job['objects'] == 'card' else None
                    row['heading'] = heading_probe(model, bank, world, rotated)
            checkpoints.append(row)
        record = {'job': job['id'], 'objects': job['objects'], 'future': job['future'], 'train': job['train'],
                  'mask': mask, 'heading': heading, 'seed': job['seed'], 'observer': bounds, 'checkpoints': checkpoints}
        if 'geometry' in args.probes:
            key = (job['objects'], mask, heading)
            if key not in inputs:
                inputs[key] = geometry_probe(bank['obs'] * bank['visible'][..., None], world_of(job['objects']), bank)
            record['input_geometry'] = inputs[key]
        records.append(record)
        print(json.dumps({'job': job['id'], 'final': checkpoints[-1] if checkpoints else None}), flush=True)
    (args.results / 'fidelity.json').write_text(json.dumps(
        {'protocol': str(args.protocol), 'output': str(args.output), 'jobs': records}, indent=2) + '\n')


if __name__ == '__main__':
    main()
