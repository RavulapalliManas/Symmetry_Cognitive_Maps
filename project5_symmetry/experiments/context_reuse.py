"""Cue-conditioned transfer on matched paths in the existing translated-room world.

Shared task: report a local goal field. Conflict task: reverse its sign under
the other initial cue. Each path occurs in both rooms under both cues. The cue
occupies two additional observation channels at t=0, then disappears. It is
not a room label. All reported predictions start at t=1. Room-A training paths
and room-B transfer paths are disjoint; room-A held-out paths control for a
general failure to decode. A single fitted readout handles both cue values.

This prepares task data and fits frozen-code readouts. It does not train a
recurrent network or demonstrate modular latent primitives. The retained-cue
oracle has privileged local coordinates and exact cue memory; its success is
a task validation, not evidence of learned context retention. Context-blind
codes can transfer the shared field but cannot solve opposite paired targets.

Peak numerical storage is bounded before allocation: episodes x (T+1) x
(149 x 4 + 64) x 3 bytes for generation; evaluation additionally reserves
episodes x (T+1) x units x 8 x 8 bytes plus 4 x units^2 x 8 bytes.
The default array cap is 512 MiB. Interpreter/library memory is excluded.
Raw prediction rows stream to CSV. Use AWS for generation and evaluation.

Inspiration: https://arxiv.org/html/2105.14108v2 (not a MoLaP replication).
Readout convention: analysis/c1_group_transfer.py, with train-only scaling.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

TASKS = ('shared', 'conflict')
SOURCES = ('https://arxiv.org/html/2105.14108v2',
           'https://scikit-learn.org/stable/common_pitfalls.html',
           'https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html')


def _bound(n_bytes, max_mem_mb):
    if max_mem_mb <= 0 or n_bytes > max_mem_mb * 1024 ** 2:
        raise ValueError(f'planned array memory {n_bytes} bytes exceeds {max_mem_mb} MiB')


def prepare(n_train=32, n_test=16, steps=64, seed=0, max_mem_mb=512):
    """Generate independent local paths, then cross physical room and cue.

    Proposed actions follow the existing paper probabilities. A forward action
    that would leave the room becomes STOP in both copies, keeping this assay
    confined to identical local views. No paths are selected by task score.
    """
    if min(n_train, n_test, steps) < 1 or seed < 0:
        raise ValueError('path counts and steps must be positive; seed must be nonnegative')
    n = 4 * (n_train + n_test)
    _bound(n * (steps + 1) * (149 * 4 + 64) * 3, max_mem_mb)
    from project7_retention.worlds import BASE_SIDE, geometry, make_env
    from project5_symmetry.environments.arena import PAPER_ACTION_PROBS
    from project5_symmetry.environments.generate_trajectories import _encode_speed_hd

    data = dict(obs=np.zeros((n, steps + 1, 149), np.float32),
                act_enc=np.empty((n, steps, 5), np.float32),
                actions=np.empty((n, steps), np.int8),
                local_rc=np.empty((n, steps + 1, 2), np.int32),
                heading=np.empty((n, steps + 1), np.int8),
                episode_id=np.arange(n), path_id=np.repeat(np.arange(n // 4), 4),
                room=np.tile(np.repeat([0, 1], 2), n // 4),
                context=np.tile([0, 1], n // 2),
                is_train_path=np.repeat(np.arange(n // 4) < n_train, 4),
                seed=np.array(seed), max_mem_mb=np.array(max_mem_mb))
    env = make_env(BASE_SIDE)
    inner, geom = env.unwrapped, geometry(BASE_SIDE)
    # MiniGrid headings: east, south, west, north, in (row, column).
    drdc = ((0, 1), (1, 0), (0, -1), (-1, 0))
    try:
        for path in range(n // 4):
            rng = np.random.default_rng([seed, path])
            start = rng.integers(BASE_SIDE, size=2)
            heading = int(rng.integers(4))
            proposed = rng.choice(4, size=steps, p=PAPER_ACTION_PROBS[:4])
            for room in (0, 1):
                origin = np.array(geom['a0' if room == 0 else 'b0'])
                env.reset(seed=seed)
                inner.agent_pos = (origin + start)[::-1].copy()
                inner.agent_dir = heading
                first = 4 * path + 2 * room
                for t in range(steps + 1):
                    rc = np.asarray(inner.agent_pos)[::-1] - origin
                    view = env.observation(inner.gen_obs())['image'].reshape(-1) / 255.0
                    data['obs'][first:first + 2, t, :147] = view
                    data['local_rc'][first:first + 2, t] = rc
                    data['heading'][first:first + 2, t] = inner.agent_dir
                    if t == steps:
                        break
                    action = int(proposed[t])
                    if action == 2:
                        nxt = rc + drdc[inner.agent_dir]
                        if np.any(nxt < 0) or np.any(nxt >= BASE_SIDE):
                            action = 3
                    data['actions'][first:first + 2, t] = action
                    env.step(action)
                enc = _encode_speed_hd(data['actions'][first], data['heading'][first])
                data['act_enc'][first:first + 2] = enc
                for cue in (0, 1):
                    data['obs'][first + cue, 0, 147 + cue] = 1
            a, b = 4 * path, 4 * path + 2
            for key in ('local_rc', 'heading', 'actions', 'act_enc'):
                if not np.array_equal(data[key][a], data[key][b]):
                    raise ValueError(f'paired rooms have unmatched {key}')
            if not np.array_equal(data['obs'][a, :, :147], data['obs'][b, :, :147]):
                raise ValueError('paired rooms have unmatched pixel histories')
    finally:
        env.close()
    return data


def agent_inputs(data):
    """Agent input includes the initial cue. Analyst labels never enter it."""
    return data['obs'], data['act_enc']


def target_values(data):
    """Fixed local goal at (1, 1), width 2; cue 1 reverses the conflict field."""
    goal = np.exp(-np.square(data['local_rc'] - np.array([1, 1])).sum(-1) / 8.0)
    # Use the supplied cue, never analyst context or physical room identity.
    sign = data['obs'][:, 0, -2] - data['obs'][:, 0, -1]
    return np.stack((goal, goal * sign[:, None]), axis=-1)


def oracle_codes(data):
    """Privileged local field with or without perfect memory of the observed cue."""
    targets = target_values(data)
    return {'context_blind': targets[..., :1], 'retained_context_oracle': targets}


def split_masks(data):
    training = data['is_train_path']
    return {'train': training & (data['room'] == 0),
            'within': ~training & (data['room'] == 0),
            'transfer': ~training & (data['room'] == 1)}


def data_digest(data):
    h = hashlib.sha256()
    for key in ('obs', 'act_enc', 'episode_id', 'path_id', 'room', 'is_train_path'):
        value = np.ascontiguousarray(data[key])
        h.update(key.encode())
        h.update(str((value.shape, value.dtype.str)).encode())
        h.update(value.tobytes())
    return h.hexdigest()


def load_representation(path, data, max_mem_mb=512):
    """Load hidden[E,T+1,D] with matching episode_id and data_sha256 fields.

    Hidden states must come from agent inputs in this file, with no resets after
    the cue, no test-label fitting, and no appended analyst labels. Alignment is
    checked here; how the representation was obtained remains a caller claim.
    """
    with zipfile.ZipFile(path) as archive:
        _bound(8 * sum(info.file_size for info in archive.infolist()), max_mem_mb)
    with np.load(path, allow_pickle=False) as saved:
        if not np.array_equal(saved['episode_id'], data['episode_id']):
            raise ValueError('representation episode_id order differs from paired data')
        if str(saved['data_sha256'].item()) != data_digest(data):
            raise ValueError('representation data_sha256 differs from paired input manifest')
        hidden = saved['hidden']
    if hidden.ndim != 3 or hidden.shape[:2] != data['obs'].shape[:2]:
        raise ValueError('hidden must have shape (episodes, steps+1, units)')
    if hidden.shape[-1] < 1 or not np.isfinite(hidden).all():
        raise ValueError('hidden must have nonempty finite features')
    return hidden


def evaluate(data, codes, alpha=1.0, targets=None, raw_rows=None, max_mem_mb=512):
    """Train-only standardized ridge; raw_rows optionally receives each row.

    raw_rows is a callable, or a list for focused tests. All code/task pairs use
    the same masks and times; neither test scores nor labels select a readout.
    """
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError('alpha must be finite and positive')
    targets = target_values(data) if targets is None else targets
    masks, rows = split_masks(data), []
    train = masks['train']
    for name, hidden in codes.items():
        if hidden.ndim != 3 or hidden.shape[:2] != data['obs'].shape[:2]:
            raise ValueError('code must have shape (episodes, steps+1, units)')
        e, t, d = hidden.shape
        base_bytes = sum(v.nbytes for v in data.values())
        _bound(base_bytes + e * t * d * 8 * 8 + 4 * d * d * 8, max_mem_mb)
        xtrain = np.asarray(hidden[train, 1:], dtype=np.float64).reshape(-1, d)
        scaler = StandardScaler().fit(xtrain)
        xtrain = scaler.transform(xtrain)
        for task_id, task in enumerate(TASKS):
            ytrain = targets[train, 1:, task_id].reshape(-1)
            readout = Ridge(alpha=alpha, solver='svd').fit(xtrain, ytrain)
            mean = float(ytrain.mean())
            for split in ('within', 'transfer'):
                ids = np.flatnonzero(masks[split])
                x = np.asarray(hidden[ids, 1:], dtype=np.float64).reshape(-1, d)
                y = targets[ids, 1:, task_id].reshape(-1)
                pred = readout.predict(scaler.transform(x))
                rows.append(dict(code=name, task=task, split=split, seed=int(data['seed']),
                                 n=len(y), n_paths=len(np.unique(data['path_id'][ids])),
                                 mse=float(np.square(pred - y).mean()),
                                 train_mean_mse=float(np.square(mean - y).mean())))
                if raw_rows is not None:
                    emit = raw_rows if callable(raw_rows) else raw_rows.append
                    for index, (target, prediction) in enumerate(zip(y, pred)):
                        episode = int(ids[index // (t - 1)])
                        emit(dict(code=name, task=task, split=split, seed=int(data['seed']),
                                  episode_id=episode, path_id=int(data['path_id'][episode]),
                                  room=int(data['room'][episode]), context=int(data['context'][episode]),
                                  lag=1 + index % (t - 1), target=float(target),
                                  prediction=float(prediction), train_mean=mean))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--n-train', type=int, default=32)
    prep.add_argument('--n-test', type=int, default=16)
    prep.add_argument('--steps', type=int, default=64)
    prep.add_argument('--seed', type=int, default=0)
    score = sub.add_parser('evaluate')
    score.add_argument('--data', required=True, type=Path)
    score.add_argument('--representation', type=Path)
    score.add_argument('--alpha', type=float, default=1.0)
    for command in (prep, score):
        command.add_argument('--out', required=True, type=Path)
        command.add_argument('--max-mem-mb', type=int, default=512)
    args = parser.parse_args(argv)
    # A new directory gives this run one writer and preserves previous attempts.
    args.out.mkdir(parents=True, exist_ok=False)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  sources=SOURCES, selection='all generated paths; all post-cue steps; fixed ridge alpha',
                  boundary='frozen-code readout assay; no recurrent training or causal circuit claim')
    if args.command == 'prepare':
        data = prepare(args.n_train, args.n_test, args.steps, args.seed, args.max_mem_mb)
        np.savez_compressed(args.out / 'paired.npz', **data)
    else:
        with zipfile.ZipFile(args.data) as archive:
            _bound(3 * sum(info.file_size for info in archive.infolist()), args.max_mem_mb)
        with np.load(args.data, allow_pickle=False) as saved:
            data = {key: saved[key] for key in saved.files}
        codes = oracle_codes(data)
        if args.representation:
            codes['provided_hidden'] = load_representation(args.representation, data, args.max_mem_mb)
        with (args.out / 'raw_rows.csv').open('w', newline='') as stream:
            fields = ('code', 'task', 'split', 'seed', 'episode_id', 'path_id', 'room', 'context',
                      'lag', 'target', 'prediction', 'train_mean')
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            rows = evaluate(data, codes, args.alpha, raw_rows=writer.writerow, max_mem_mb=args.max_mem_mb)
        with (args.out / 'summary.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        config['prediction'] = 'shared code transfers; conflict needs a retained cue and local code'
        config['failure_condition'] = ('provided hidden fails if transfer MSE is not below train-mean MSE; '
                                       'conflict utility also requires improvement over context-blind MSE')
        config['seed'] = int(data['seed'])
    config['data_sha256'] = data_digest(data)
    config['n_episodes'] = len(data['episode_id'])
    config['input_channels'] = {'observation': 149, 'action': 5, 'initial_cue': 2}
    (args.out / 'config.json').write_text(json.dumps(config, indent=2, sort_keys=True) + '\n')
    print(f'{args.command}: wrote {args.out}', flush=True)


if __name__ == '__main__':
    main()
