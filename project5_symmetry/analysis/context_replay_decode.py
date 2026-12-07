"""Calibrated candidate decoding for cue-conditioned, room-ambiguous replay.

Ridge fits local coordinates and heading on room-A training paths. A radius
uses the maximum residual over disjoint calibration paths, without a formal
coverage guarantee. Held-out paths measure point and whole-path coverage.
Every local candidate expands into both physical rooms. Cue retention uses a
separate readout; a cue never identifies the physical room in this dataset.

Replay feeds predicted pixels into the existing core, with both appended cue
inputs clamped to zero. This is not zero-view/noise/adaptation replay. A hidden
state has no offline ground-truth location. Graph inconsistency remains
conditional on candidate coverage, including after a wake coverage pass.

Peak array budget: E x (T+1) x H x 8 x 8 bytes, plus 4 x H^2 x 8 bytes
for fitting, and n_local x T x 8 bytes for one decoded path. Raw outcomes
stream per replay. The explicit array cap excludes interpreter/library memory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

from project5_symmetry.experiments.context_reuse import _bound, data_digest
from project5_symmetry.experiments.replay_context import check_sequence, prepare_control


def split_paths(data, seed=0):
    """Keep training, calibration, and test paths disjoint across both rooms."""
    paths = np.asarray(data['path_id'])
    train_paths = set(paths[data['is_train_path']].tolist())
    heldout = np.array(sorted(set(paths.tolist()) - train_paths))
    if len(heldout) < 2:
        raise ValueError('at least two held-out path IDs are required')
    np.random.default_rng(seed).shuffle(heldout)
    calibration, test = np.array_split(heldout, 2)
    room_a = np.asarray(data['room']) == 0
    return {'train': np.isin(paths, list(train_paths)) & room_a,
            'calibration': np.isin(paths, calibration) & room_a,
            'test': np.isin(paths, test) & room_a,
            'transfer': np.isin(paths, test) & ~room_a}


def _features(states, scale):
    states = np.asarray(states)
    return np.concatenate([states[..., :2] / scale, np.eye(4)[states[..., 2].astype(int)]], -1)


def fit_decoder(data, hidden, split, local_states, alpha=1.):
    """Fit local state and retained cue readouts without physical-room targets."""
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    if alpha <= 0 or not np.isfinite(alpha):
        raise ValueError('alpha must be positive and finite')
    path_sets = [set(data['path_id'][split[k]].tolist()) for k in ('train', 'calibration', 'test')]
    if any(not s for s in path_sets) or any(path_sets[i] & path_sets[j]
                                          for i in range(3) for j in range(i)):
        raise ValueError('training, calibration, and test paths must be nonempty and disjoint')
    h = np.asarray(hidden, dtype=np.float64)
    if h.ndim != 3 or h.shape[:2] != data['local_rc'].shape[:2] or not np.isfinite(h).all():
        raise ValueError('hidden states must align with finite episode-by-time features')
    scale = max(1., float(np.max(local_states[:, :2])))
    states = np.concatenate([data['local_rc'], data['heading'][..., None]], -1)
    targets = _features(states, scale)
    x = h[split['train'], 1:].reshape(-1, h.shape[-1])
    scaler = StandardScaler().fit(x)
    ridge = Ridge(alpha=alpha, solver='svd').fit(scaler.transform(x), targets[split['train'], 1:].reshape(-1, 6))
    # The label is the observed initial cue, never data['room'] or data['context'].
    cue = data['obs'][:, 0, 148] - data['obs'][:, 0, 147]
    cue_targets = np.broadcast_to(cue[:, None], h.shape[:2])
    cue_ridge = Ridge(alpha=alpha, solver='svd').fit(scaler.transform(x), cue_targets[split['train'], 1:].reshape(-1))
    cal = h[split['calibration'], 1:]
    predicted = ridge.predict(scaler.transform(cal.reshape(-1, h.shape[-1]))).reshape(*cal.shape[:2], 6)
    residual = np.linalg.norm(predicted - targets[split['calibration'], 1:], axis=-1)
    radius = float(residual.max()) + 32 * np.finfo(float).eps
    return {'scaler': scaler, 'ridge': ridge, 'cue_ridge': cue_ridge, 'radius': radius,
            'local_states': np.asarray(local_states), 'state_features': _features(local_states, scale),
            'metadata': {'fit_path_ids': sorted(path_sets[0]), 'calibration_path_ids': sorted(path_sets[1]),
                         'test_path_ids': sorted(path_sets[2]), 'alpha': alpha,
                         'n_fit_points': len(x), 'n_calibration_episodes': len(cal),
                         'n_calibration_path_ids': len(path_sets[1]),
                         'radius_rule': 'maximum whole-path calibration residual; no formal guarantee',
                         'targets': 'local row, local column, heading; cue fitted separately',
                         'physical_room_target': False}}


def candidate_local(decoder, hidden):
    """Return all states inside the fixed radius; empty sets use all states.

    This fallback prevents empty decoder output from proving impossibility.
    The full-state baseline remains necessary because nonempty sets can exclude
    the correct state. Wake coverage does not guarantee offline coverage.
    """
    prediction = decoder['ridge'].predict(decoder['scaler'].transform(np.asarray(hidden, dtype=np.float64)))
    rows = []
    for value in prediction:
        distance = np.linalg.norm(decoder['state_features'] - value, axis=1)
        selected = np.flatnonzero(distance <= decoder['radius']).tolist()
        rows.append(selected or list(range(len(distance))))
    return rows


def expand_candidates(candidates, physical_nodes):
    return [sorted({node for state in row for node in physical_nodes[int(state)]}) for row in candidates]


def coverage_report(candidates, truth):
    """Count point coverage, complete-path coverage, and local-state coverage."""
    if len(candidates) != len(truth):
        raise ValueError('candidate paths and truth paths differ')
    points, covered, paths = 0, 0, 0
    by_state = {}
    for rows, labels in zip(candidates, truth):
        if len(rows) != len(labels):
            raise ValueError('candidate and truth time axes differ')
        hits = [int(label) in row for row, label in zip(rows, labels)]
        points += len(hits)
        covered += sum(hits)
        paths += int(all(hits))
        for label, hit in zip(labels, hits):
            item = by_state.setdefault(str(int(label)), {'n': 0, 'covered': 0})
            item['n'] += 1
            item['covered'] += int(hit)
    if not points or not candidates:
        raise ValueError('coverage requires nonempty paths')
    return {'n_points': points, 'n_covered_points': covered, 'point_coverage': covered / points,
            'n_paths': len(candidates), 'n_covered_paths': paths, 'full_path_coverage': paths / len(candidates),
            'by_local_state': by_state}


def interpretation_status(coverage, min_point_coverage=.95, min_full_path_coverage=.90):
    if (coverage['point_coverage'] < min_point_coverage
            or coverage['full_path_coverage'] < min_full_path_coverage):
        return 'withheld_candidate_coverage_failure'
    return 'conditional_graph_consistency_only; offline_candidate_coverage_unknown'


def cue_clamped_rollout(core, h0, actions, *, supplied_views=None, max_steps=256):
    """Existing recurrence, predicted pixels, and zero post-cue task channels."""
    import torch
    from project5_symmetry.analysis.run_replay import _cell_params, _layernorm
    if actions.ndim != 2 or not 1 <= len(actions) <= max_steps or core.W_out.shape[0] != 149:
        raise ValueError('requires 149 observation channels and bounded nonempty actions')
    if supplied_views is not None and supplied_views.shape != (len(actions), 149):
        raise ValueError('supplied views must align with actions')
    weight_in, weight_rec, bias, weight_out = _cell_params(core)
    hidden, states, views = h0, [], []
    with torch.no_grad():
        for t, action in enumerate(actions):
            view = (torch.sigmoid(hidden @ weight_out.t()) if supplied_views is None
                    else supplied_views[t]).clone()
            view[147:] = 0
            hidden = torch.relu(_layernorm(torch.cat([view, action]) @ weight_in.t()
                                           + hidden @ weight_rec.t()) + bias)
            states.append(hidden)
            views.append(view)
    return {'hidden': torch.stack(states), 'inputs': torch.stack(views),
            'mode': 'predictive_pixel_feedback_cue_clamped'}


def _world():
    """Reuse the full existing physical graph; candidates cover room interiors."""
    from project7_retention.worlds import BASE_SIDE, geometry
    bundle = prepare_control(steps=2, seed=0, world_name='translation')
    geom = geometry(BASE_SIDE)
    local_states = np.array([(r, c, h) for r in range(BASE_SIDE)
                             for c in range(BASE_SIDE) for h in range(4)])
    lookup = {tuple(v): key for key, v in bundle['states_col_row_heading'].items()}
    nodes = {}
    for i, (r, c, h) in enumerate(local_states):
        nodes[i] = [lookup[(int(c + geom[room][1]), int(r + geom[room][0]), int(h))]
                    for room in ('a0', 'b0')]
    return bundle, local_states, nodes


def run(data, hidden, model, out, *, seed=0, n_replays=8, replay_steps=16,
        alpha=1., max_mem_mb=2048, device='cpu', min_point_coverage=.95,
        min_full_path_coverage=.90):
    """Write fitted readouts, held-out coverage, and streamed candidate outcomes."""
    import torch
    if min(n_replays, replay_steps) < 1 or replay_steps < 2 or replay_steps > 64:
        raise ValueError('positive replay count and 2..64 replay steps are required')
    e, t, d = hidden.shape
    _bound(sum(v.nbytes for v in data.values()) + e * t * d * 8 * 8 + 4 * d * d * 8,
           max_mem_mb)
    if not 0 < min_point_coverage <= 1 or not 0 < min_full_path_coverage <= 1:
        raise ValueError('coverage thresholds must be in(0,1]')
    bundle, states, nodes = _world()
    split = split_paths(data, seed)
    decoder = fit_decoder(data, hidden, split, states, alpha)
    state_index = {tuple(v): i for i, v in enumerate(states)}
    true_ids = np.array([[state_index[tuple([*rc, int(h)])] for rc, h in zip(path, headings)]
                         for path, headings in zip(data['local_rc'], data['heading'])])
    reports, cue_reports = {}, {}
    for name in ('calibration', 'test', 'transfer'):
        ids = np.flatnonzero(split[name])
        candidates = [candidate_local(decoder, hidden[i, 1:]) for i in ids]
        report = coverage_report(candidates, true_ids[ids, 1:])
        report['n_distinct_path_ids'] = len(np.unique(data['path_id'][ids]))
        report['path_denominator'] = 'cue-variant episodes; paired cues share a path ID'
        report['no_signal_baseline'] = coverage_report(
            [[list(range(len(states))) for _ in range(t - 1)] for _ in ids], true_ids[ids, 1:])
        reports[name] = report
        x = np.asarray(hidden[ids, 1:], dtype=np.float64).reshape(-1, d)
        cue_prediction = decoder['cue_ridge'].predict(decoder['scaler'].transform(x)) > 0
        cue_truth = np.repeat(data['obs'][ids, 0, 148] > 0, t - 1)
        train_cue = data['obs'][split['train'], 0, 148] > 0
        majority = bool(train_cue.mean() > .5)
        cue_reports[name] = {'n': len(cue_truth), 'correct': int((cue_prediction == cue_truth).sum()),
                             'train_majority_correct': int((cue_truth == majority).sum()),
                             'meaning': 'retained rule cue; not physical room identity'}
    status = interpretation_status(reports['test'], min_point_coverage, min_full_path_coverage)
    if any(interpretation_status(reports[name], min_point_coverage, min_full_path_coverage).startswith('withheld')
           for name in ('calibration', 'transfer')):
        status = 'withheld_candidate_coverage_failure'
    rng = np.random.default_rng(seed)
    test_episodes = np.flatnonzero(split['test'])
    length = min(replay_steps, t - 2)
    if length < 2:
        raise ValueError('at least three observations are required for anchored replay')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / 'decoder.npz', mean=decoder['scaler'].mean_,
                        scale=decoder['scaler'].scale_, coef=decoder['ridge'].coef_,
                        intercept=decoder['ridge'].intercept_, radius=decoder['radius'],
                        local_states=states, cue_coef=decoder['cue_ridge'].coef_,
                        cue_intercept=decoder['cue_ridge'].intercept_)
    with (out / 'wake_coverage_rows.jsonl').open('w') as stream:
        for split_name in ('calibration', 'test', 'transfer'):
            for episode in np.flatnonzero(split[split_name]):
                cue_values = decoder['cue_ridge'].predict(
                    decoder['scaler'].transform(np.asarray(hidden[episode, 1:], dtype=np.float64)))
                record = {'split': split_name, 'episode_id': int(data['episode_id'][episode]),
                          'path_id': int(data['path_id'][episode]), 'steps': list(range(1, t)),
                          'true_local_state_ids': true_ids[episode, 1:].tolist(),
                          'candidate_local_ids': candidate_local(decoder, hidden[episode, 1:]),
                          'rulecue_target': int(data['obs'][episode, 0, 148] > 0),
                          'rulecue_predictions': cue_values.tolist()}
                stream.write(json.dumps(record) + '\n')
    with (out / 'replay_rows.jsonl').open('w') as stream:
        for replicate in range(n_replays):
            episode = int(rng.choice(test_episodes))
            anchor = int(rng.integers(1, t - length))
            actions = data['act_enc'][episode, anchor:anchor + length - 1]
            future_actions = data['act_enc'][episode, anchor + 1:anchor + length]
            # Use actual controlled inputs; do not infer actions from analyst state labels.
            if len(future_actions) != length - 1:
                raise ValueError('replay anchor would require an unavailable outgoing action')
            queries = [f"{int(a[0])}:{int(np.argmax(a[1:]))}" for a in actions]
            state = torch.as_tensor(hidden[episode, anchor], dtype=torch.float32, device=device)
            generated = cue_clamped_rollout(model.core, state,
                torch.as_tensor(future_actions, dtype=torch.float32, device=device))
            offline_hidden = np.concatenate([hidden[episode, anchor:anchor + 1],
                                             generated['hidden'].cpu().numpy()])
            wake_hidden = hidden[episode, anchor:anchor + length]
            wake = candidate_local(decoder, wake_hidden)
            permutation = rng.permutation(length)
            sequences = {'wake': wake, 'shuffled_wake': [wake[i] for i in permutation],
                         'offline': candidate_local(decoder, offline_hidden),
                         'no_signal': [list(range(len(states))) for _ in range(length)]}
            for name, local in sequences.items():
                physical = expand_candidates(local, nodes)
                outcome = check_sequence(physical, queries, bundle['graph'], bundle['orbit'])
                row = {'replicate': replicate, 'condition': name, 'episode_id': int(data['episode_id'][episode]),
                       'path_id': int(data['path_id'][episode]), 'anchor_step': anchor,
                       'queries': queries, 'candidate_local_ids': local, 'candidate_physical_nodes': physical,
                       'outcome': outcome, 'interpretation_status': status,
                       'mode': generated['mode'], 'shuffle_permutation': permutation.tolist(),
                       'scope': 'supplied graph consistency conditional on candidate coverage'}
                if name == 'offline' and outcome['full_graph']['status'] == 'impossible':
                    row['interpretation'] = 'candidate_graph_inconsistency; not proven physical impossibility'
                stream.write(json.dumps(row) + '\n')
    summary = {'decoder': decoder['metadata'], 'radius': decoder['radius'], 'coverage': reports,
               'rulecue': cue_reports, 'interpretation_status': status,
               'min_point_coverage': min_point_coverage, 'min_full_path_coverage': min_full_path_coverage,
               'n_replays': n_replays, 'replay_steps': length, 'seed': seed,
               'data_sha256': data_digest(data), 'mode': 'predictive_pixel_feedback_cue_clamped',
               'physical_room_decodable': False,
               'room_evidence': 'paired room histories are identical; all candidates retain both rooms',
               'offline_coverage': 'unknown; waking calibration cannot validate offline locations',
               'independent_context_protocol': 'new observed room-specific cue or identified junction history; '
                   'train on separate paths and validate room decoding before supplying context evidence',
               'alignment': 'h_t consumes obs_t and act_t; edge t->t+1 uses act_t; generated update uses act_(t+1)',
               'graph': {'states': bundle['states_col_row_heading'], 'adjacency': bundle['graph'],
                         'orbit': bundle['orbit'], 'local_to_physical': nodes}}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cpu', choices=('cpu', 'cuda'))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--n-replays', type=int, default=8)
    parser.add_argument('--replay-steps', type=int, default=16)
    parser.add_argument('--alpha', type=float, default=1.)
    parser.add_argument('--max-mem-mb', type=int, default=2048)
    parser.add_argument('--min-point-coverage', type=float, default=.95)
    parser.add_argument('--min-full-path-coverage', type=float, default=.90)
    args = parser.parse_args(argv)
    with zipfile.ZipFile(args.data) as archive:
        _bound(3 * sum(info.file_size for info in archive.infolist()) + 2 * args.checkpoint.stat().st_size,
               args.max_mem_mb)
    with np.load(args.data, allow_pickle=False) as saved:
        data = {key: saved[key] for key in saved.files}
    from project5_symmetry.experiments.train_context_reuse import load_checkpoint, full_hidden
    model, checkpoint = load_checkpoint(args.checkpoint, device=args.device)
    if checkpoint['meta']['data_sha256'] != data_digest(data):
        raise ValueError('checkpoint data digest differs from supplied waking data')
    hidden = full_hidden(model, data, device=args.device, max_mem_mb=args.max_mem_mb)
    summary = run(data, hidden, model, args.out, seed=args.seed, n_replays=args.n_replays,
                  replay_steps=args.replay_steps, alpha=args.alpha, max_mem_mb=args.max_mem_mb,
                  device=args.device, min_point_coverage=args.min_point_coverage,
                  min_full_path_coverage=args.min_full_path_coverage)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  checkpoint_meta=checkpoint['meta'], data_sha256=summary['data_sha256'])
    (args.out / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    print(f"wrote {args.out}: {summary['interpretation_status']}")


if __name__ == '__main__':
    main()
