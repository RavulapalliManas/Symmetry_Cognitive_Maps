"""Fixed linear-accessibility analysis on the authorized AWS CPU host.

Fit first 64 fresh TRAIN paths; score all 128 fresh TEST paths. No validation,
hyperparameter selection or endpoint selection. Fit all eligible positive lags
together; report coarse lag bins. Network seeds, not time points, are replicates.

Peak retained hidden array: 64*200*500*4 = 25,600,000 bytes. A 16-path chunk
uses 16*200*500*4 = 6,400,000 bytes. Scaler/solver float64 workspaces reserve
four additional fitting arrays. Inputs: 192*200*152*4 = 23,347,200 bytes.
The reused filter allocates four n_world_states**2 float64 transition arrays;
their byte count is checked before constructing a filter.
Only one checkpoint loads. The managed service must enforce MemoryMax=2G;
RSS is checked against 2 GiB and the absolute deadline cannot be extended.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import warnings

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(name, '2')

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

PARENT_ROOT = Path(__file__).resolve().parents[2]
LEGACY_PACKAGES = ('utils', 'project5_symmetry')


def _is_legacy_key(name):
    return any(name == package or name.startswith(package + '.') for package in LEGACY_PACKAGES)


def _load_parent_analysis():
    """Import the parent-repository analysis code and leave the interpreter as found.

    The pinned tree in legacy_reference/ owns the same package names. Importing the
    parent copy must not bind or shadow those names in this interpreter, so the
    import runs against a private view of sys.path and sys.modules and every change
    it makes is undone before the captured objects are returned.
    """
    saved_path = list(sys.path)
    saved_modules = dict(sys.modules)
    for name in [key for key in saved_modules if _is_legacy_key(key)]:
        del sys.modules[name]
    sys.path.insert(0, str(PARENT_ROOT))
    try:
        # Legacy analysis modules disable global gradients at import. Contain that effect.
        with torch.set_grad_enabled(torch.is_grad_enabled()):
            from project5_symmetry.analysis.stage2_subspace import World, Net, h0_for, translation_maps
            from project5_symmetry.analysis.run_spectrum import model_from_checkpoint
            from project5_symmetry.analysis.teleport_jezek import Filter
        stage2_source = Path(sys.modules[World.__module__].__file__)
        teleport_source = Path(sys.modules[Filter.__module__].__file__)
    finally:
        sys.path[:] = saved_path
        for name in [key for key in sys.modules if key not in saved_modules]:
            del sys.modules[name]
        sys.modules.update(saved_modules)
    return SimpleNamespace(World=World, Net=Net, h0_for=h0_for, translation_maps=translation_maps,
                           Filter=Filter, model_from_checkpoint=model_from_checkpoint,
                           stage2_source=stage2_source, teleport_source=teleport_source)


PARENT_ANALYSIS = _load_parent_analysis()


def __getattr__(name):
    if name.startswith('_'):
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    try:
        return getattr(PARENT_ANALYSIS, name)
    except AttributeError:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}') from None


__all__ = ['World', 'Net', 'h0_for', 'translation_maps', 'Filter', 'model_from_checkpoint',
           'history_lags', 'lag_masks', 'permute_path_labels', 'fit_decoder', 'score_probabilities',
           'score_bins', 'load_bank', 'activity', 'fit_one', 'run', 'main', 'sha', 'write', 'tick',
           'HARD_STOP', 'ARMS', 'FIT_PATHS', 'TEST_PATHS', 'CHUNK_PATHS', 'STATE_CAP']

HARD_STOP = 1792338078
ARMS = ('P_to_P', 'R_to_P', 'R_to_R')
FIT_PATHS, TEST_PATHS, CHUNK_PATHS, STATE_CAP = 64, 128, 16, 20_000


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write(path, value):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def tick(deadline):
    if time.time() >= deadline:
        raise TimeoutError('Registered absolute decoder deadline reached')
    rss = int(Path('/proc/self/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')
    if rss > 2 * 1024 ** 3:
        raise MemoryError('Decoder RSS exceeds 2 GiB')


def history_lags(informative):
    lag = np.full(informative.shape, -1, dtype=np.int32)
    for p in range(len(informative)):
        last = None
        for t, value in enumerate(informative[p]):
            if value:
                last = t
            if last is not None:
                lag[p, t] = t - last
    return lag


def lag_masks(lag):
    return {'1-10': (lag >= 1) & (lag <= 10), '11-20': (lag >= 11) & (lag <= 20), '21+': lag >= 21}


def permute_path_labels(room, seed):
    if len(room) < 2:
        raise ValueError('Path-label permutation requires multiple paths')
    order = np.random.default_rng(seed).permutation(len(room))
    donor = np.empty(len(room), dtype=int)
    donor[order] = np.roll(order, 1)
    return room[donor].copy(), donor


def fit_decoder(x, y):
    if len(np.unique(y)) != 2:
        raise ValueError('Fitting requires both room labels')
    fit = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=1000,
                        random_state=74184, class_weight='balanced'))
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=2):
        warnings.simplefilter('always', ConvergenceWarning)
        fit.fit(x, y)
    return fit, not any(issubclass(w.category, ConvergenceWarning) for w in caught)


def score_probabilities(y, probabilities, paths):
    y, probabilities, paths = np.asarray(y), np.asarray(probabilities), np.asarray(paths)
    counts = [int((y == label).sum()) for label in (0, 1)]
    result = {'points': len(y), 'paths': len(np.unique(paths)), 'class_counts': counts,
              'balanced_accuracy': None, 'log_loss': None}
    if not len(y):
        return result
    if probabilities.shape != (len(y), 2) or not np.isfinite(probabilities).all():
        raise ValueError('Probability shape or finite-value failure')
    result['log_loss'] = float(log_loss(y, probabilities, labels=[0, 1]))
    if all(counts):
        result['balanced_accuracy'] = float(balanced_accuracy_score(y, probabilities.argmax(1)))
    return result


def score_bins(bank, probability, labels=None):
    labels = bank['room'] if labels is None else labels
    result = {}
    for name, mask in lag_masks(bank['lag']).items():
        selected = mask & bank['eligible'] & (labels >= 0)
        result[name] = score_probabilities(labels[selected], probability[selected], bank['path'][selected])
    return result


def load_bank(world, info, count, split, deadline):
    records = sorted(info['files'], key=lambda row: row['name'])[:count]
    if len(records) != count:
        raise ValueError(f'{split}: fewer than registered {count} paths')
    obs, motion, states = [], [], []
    for record in records:
        tick(deadline)
        path = Path(info['directory']) / record['name']
        if sha(path) != record['sha256']:
            raise ValueError(f'Fresh split hash mismatch: {path}')
        with np.load(path, allow_pickle=False) as z:
            st = world.state_ids(z['pos'], z['heading'])
            quantized = np.round(np.clip(z['obs'], 0., 1.) * 255.).astype(np.uint8).astype(np.float32) / 255.
            act = z['act_enc'].astype(np.float16).astype(np.float32)
            if quantized.shape != (201, 147) or act.shape != (200, 5):
                raise ValueError('Original 200-step sensory/movement schema differs')
            if not np.allclose(quantized, world.views[st], rtol=0., atol=1e-7):
                raise ValueError('Quantized observations differ from the enumerated physical world')
            if not np.array_equal(act[:, 1:], np.eye(4)[world.states[st[:-1], 2]]):
                raise ValueError('Heading channel differs from recorded physical state')
            for t, s in enumerate(st[:-1]):
                allowed = ((np.arange(4) == 2) == bool(act[t, 0]))
                if act[t, 0] not in (0., 1.) or not np.any(allowed & (world.next[s] == st[t + 1])):
                    raise ValueError('Recorded speed/transition is incompatible with the source walk')
            obs.append(quantized[:-1]); motion.append(act); states.append(st[:-1])
    obs, motion, states = np.stack(obs), np.stack(motion), np.stack(states)
    room = world.room[states]
    _, silent = PARENT_ANALYSIS.translation_maps(world)
    lag = history_lags(~silent[states])
    certainty = np.zeros(room.shape)
    observer = PARENT_ANALYSIS.Filter(world)
    for start in range(0, count, CHUNK_PATHS):
        tick(deadline)
        stop = start + CHUNK_PATHS
        posterior = observer.run(states[start:stop], motion[start:stop, :, 0] > .5, 0.)
        certainty[start:stop] = np.take_along_axis(posterior, np.maximum(room[start:stop], 0)[..., None], -1)[..., 0]
    eligible = (room >= 0) & (certainty >= .99) & (lag >= 1)
    return {'obs': obs, 'motion': motion, 'states': states, 'room': room, 'lag': lag, 'certainty': certainty,
            'eligible': eligible, 'path': np.broadcast_to(np.arange(count)[:, None], room.shape),
            'input': np.concatenate([obs, motion], axis=-1), 'records': records,
            'h0_seed_offset': 0 if split == 'train' else 100_000}


@torch.no_grad()
def activity(net, bank, start, stop):
    initial = torch.cat([PARENT_ANALYSIS.h0_for(1, 74184 + bank['h0_seed_offset'] + p) for p in range(start, stop)])
    return net.run(torch.from_numpy(bank['obs'][start:stop]), torch.from_numpy(bank['motion'][start:stop]), initial)


def fit_one(x, bank, labels):
    mask = bank['eligible'] & (labels >= 0)
    if mask.sum() > STATE_CAP:
        raise ValueError('Registered training-state cap exceeded')
    info = {'points': int(mask.sum()), 'paths': len(np.unique(bank['path'][mask])),
            'class_counts': [int((labels[mask] == label).sum()) for label in (0, 1)]}
    if not all(info['class_counts']):
        return None, info | {'status': 'insufficient_fitting_classes'}
    fitted, converged = fit_decoder(x[mask], labels[mask])
    return fitted, info | {'status': 'fitted' if converged else 'nonconverged',
                          'iterations': fitted[-1].n_iter_.tolist()}


def run(withdrawal, out, stop_epoch):
    started = time.time()
    if not math.isfinite(stop_epoch):
        raise ValueError('A finite absolute deadline is required')
    deadline = min(stop_epoch, HARD_STOP, started + 1800)
    withdrawal, out = Path(withdrawal), Path(out)
    out.mkdir(parents=True, exist_ok=False)
    source = json.loads((withdrawal / 'status.json').read_text())
    protocol = json.loads((withdrawal / 'protocol.json').read_text())
    expected = {(pair['seed'], arm) for pair in protocol['pairs'] for arm in ARMS}
    if {(row['seed'], row['arm']) for row in source['arms']} != expected or len(source['arms']) != len(expected):
        raise ValueError('Withdrawal source denominator differs from registered pairs/arms')
    rows = [dict(seed=row['seed'], arm=row['arm'], source_status=row['status'], stage=stage, status='notstarted')
            for row in source['arms'] for stage in ('0', 'final')]
    result = {'registered_arm_stages': len(rows), 'rows': rows, 'stop_epoch': deadline,
              'replicate_unit': 'paired network seed; points and paths are not network replicates'}
    write(out / 'status.json', result)
    config = {'fit_paths': FIT_PATHS, 'test_paths': TEST_PATHS, 'chunk_paths': CHUNK_PATHS,
              'state_cap': STATE_CAP, 'decoder': {'C': 1., 'max_iter': 1000, 'random_state': 74184,
              'class_weight': 'balanced', 'scaler_fit': 'training_only'},
              'null_seeds': {'train': 74185, 'test': 74186},
              'h0': 'U(0,.1), seed 74184+splitoffset+pathindex; splitoffset train0/test100000',
              'lag': 'steps since last non-silent translation-twin-distinguishing input; lag0 excluded',
              'observer': 'exact uniform-start history reference, eps0, actual-room posterior>=.99',
              'prior_audit': 'collect_trajectory samples passable position and heading independently/uniformly; World enumerates their product',
              'conditioning': 'view_t, heading_t, previous forward-action bit; current forward bit is iid and does not inform latent state',
              'limitations': 'Linear accessibility, not information absence or causal memory use. Coarse bins have no p-values.',
              'source_protocol_sha256': sha(withdrawal / 'protocol.json'), 'source_status_sha256': sha(withdrawal / 'status.json'),
              'sklearn_version': sklearn.__version__, 'torch_version': torch.__version__,
              'source_sha256': {str(p): sha(p) for p in (Path(__file__), PARENT_ANALYSIS.stage2_source,
                                                       PARENT_ANALYSIS.teleport_source)}}
    write(out / 'config.json', config)
    torch.set_num_threads(2)
    active = None
    try:
        tick(deadline)
        world = PARENT_ANALYSIS.World('translation')
        filter_bytes = 4 * len(world.states) ** 2 * 8
        estimated_bytes = (768 * 1024 ** 2 + FIT_PATHS * 200 * 500 * (4 + 4 * 8)
                           + (FIT_PATHS + TEST_PATHS) * 200 * 152 * 4
                           + CHUNK_PATHS * 200 * 500 * 4 + filter_bytes)
        if estimated_bytes >= 2 * 1024 ** 3:
            raise MemoryError('Declared arrays and runtime reserve exceed 2 GiB before filter allocation')
        result['resource_estimate'] = {'world_states': len(world.states), 'filter_bytes': filter_bytes,
                                       'estimated_peak_bytes': estimated_bytes, 'hard_service_cap_bytes': 2 * 1024 ** 3}
        train = load_bank(world, protocol['splits']['train'], FIT_PATHS, 'train', deadline)
        test = load_bank(world, protocol['splits']['test'], TEST_PATHS, 'test', deadline)
        train_hashes = {row['sha256'] for row in train['records']}
        test_hashes = {row['sha256'] for row in test['records']}
        if train_hashes & test_hashes or (train_hashes | test_hashes) & set(protocol['source_training_sha256']):
            raise ValueError('Fitting/test paths overlap each other or original training')
        train_null, train_order = permute_path_labels(train['room'], 74185)
        test_null, test_order = permute_path_labels(test['room'], 74186)
        write(out / 'split_manifest.json', {'train': train['records'], 'test': test['records'],
              'null_train_donors': train_order.tolist(), 'null_test_donors': test_order.tolist()})
        for row in rows:
            active = row
            tick(deadline)
            path = withdrawal / row['arm'] / f'seed_{row["seed"]:02d}' / f'ckpt_{row["stage"]}.pt'
            if not path.is_file() or (row['stage'] == 'final' and row['source_status'] != 'completed'):
                row['status'] = 'missing_checkpoint' if not path.is_file() else 'source_not_completed'
                write(out / 'status.json', result)
                continue
            row['status'] = 'running'
            write(out / 'status.json', result)
            ck = torch.load(path, map_location='cpu', weights_only=False)
            expected_meta = {'mode': 'translation', 'hidden_size': 500, 'hidden_init_sigma': .1,
                             'obs_size': 147, 'k': 5, 'trunc': 200, 'dropout_p': .15,
                             'seed': row['seed'], 'arm': row['arm']}
            if any(ck['meta'].get(key) != value for key, value in expected_meta.items()):
                raise ValueError('Checkpoint differs from registered physical world/state/seed contract')
            source_arm = next(item for item in source['arms'] if item['seed'] == row['seed'] and item['arm'] == row['arm'])
            expected_updates = 0 if row['stage'] == '0' else source_arm['updates']
            if ck['continuation_updates'] != expected_updates:
                raise ValueError('Checkpoint continuation count differs from its registered stage')
            model = PARENT_ANALYSIS.model_from_checkpoint(ck, torch.device('cpu')).eval()
            net = PARENT_ANALYSIS.Net(model)
            hidden = np.empty((FIT_PATHS, 200, 500), np.float32)
            for start in range(0, FIT_PATHS, CHUNK_PATHS):
                tick(deadline)
                hidden[start:start + CHUNK_PATHS] = activity(net, train, start, start + CHUNK_PATHS).numpy()
            fits, fit_info = {}, {}
            for name, x, labels in (('hidden', hidden, train['room']), ('current_input', train['input'], train['room']),
                                    ('hidden_path_null', hidden, train_null), ('current_input_path_null', train['input'], train_null)):
                tick(deadline)
                fits[name], fit_info[name] = fit_one(x, train, labels)
            probability = {name: np.full((*test['room'].shape, 2), np.nan) for name in fits}
            probability['fixed_head'] = np.empty((*test['room'].shape, 2))
            for start in range(0, TEST_PATHS, CHUNK_PATHS):
                tick(deadline)
                stop = start + CHUNK_PATHS
                h = activity(net, test, start, stop)
                for name, fit in fits.items():
                    if fit is not None:
                        x = h.numpy() if name.startswith('hidden') else test['input'][start:stop]
                        probability[name][start:stop] = fit.predict_proba(x.reshape(-1, x.shape[-1])).reshape(CHUNK_PATHS, 200, 2)
                with torch.no_grad():
                    logits = torch.nn.functional.linear(h, ck['room_readout']['weight'], ck['room_readout']['bias'])
                    probability['fixed_head'][start:stop] = logits.softmax(-1).numpy()
            metrics = {name: score_bins(test, p, test_null if name.endswith('path_null') else None)
                       for name, p in probability.items() if name == 'fixed_head' or fits[name] is not None}
            folder = out / f'{row["arm"]}_seed{row["seed"]}_{row["stage"]}'
            folder.mkdir()
            np.savez_compressed(folder / 'test_predictions.npz', **probability, room=test['room'], null_room=test_null,
                                path=test['path'], lag=test['lag'], eligible=test['eligible'], certainty=test['certainty'])
            coefficients = {}
            for name, fit in fits.items():
                if fit is not None:
                    for field, value in (('mean', fit[0].mean_), ('scale', fit[0].scale_),
                                         ('coefficient', fit[-1].coef_), ('intercept', fit[-1].intercept_)):
                        coefficients[f'{name}_{field}'] = value
            np.savez_compressed(folder / 'train_fitted_decoders.npz', **coefficients)
            row.update(status='analyzed', checkpoint=str(path), checkpoint_sha256=sha(path),
                       continuation_updates=ck['continuation_updates'], fitting=fit_info, metrics=metrics,
                       fixed_head=('untrained_source_head' if row['arm'] == 'P_to_P' else
                                   'maintained_supervised_head' if row['arm'] == 'R_to_R' and row['stage'] == 'final'
                                   else 'supervised_parent_head'),
                       outputs=str(folder), elapsed_seconds=time.time() - started)
            write(out / 'status.json', result)
            del hidden, h, net, model, ck, fits, probability, coefficients
        result['finished_epoch'] = time.time()
        write(out / 'status.json', result)
        return 0
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
        if active is not None and active['status'] in ('notstarted', 'running'):
            active.update(status='censored' if isinstance(exc, TimeoutError) else 'failed', error=result['error'])
        write(out / 'status.json', result)
        print(result['error'], flush=True)
        return 2 if isinstance(exc, TimeoutError) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--withdrawal', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stop-epoch', type=float, required=True)
    args = parser.parse_args()
    return run(args.withdrawal, args.out, args.stop_epoch)


if __name__ == '__main__':
    raise SystemExit(main())
