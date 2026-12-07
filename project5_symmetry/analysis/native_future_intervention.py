"""Frozen connected-room state substitutions scored through the native predictor.

Run on an authorized AWS CPU host, never on the Mac. Example:
  python -m project5_symmetry.analysis.native_future_intervention \
    --manifest networks.json --out native_future --n-paths 64 --steps 300

Manifest: a JSON list of {id, checkpoint, condition, seed, mode, stage}.
`stage` is initial or final; checkpoints are trusted project pRNN_th artifacts
with `model` and full `meta` fields. Missing checkpoints remain in the denominator.
No initialization is inferred or regenerated from a final checkpoint.

Fresh banks use the existing World and training-policy walk, with uniform starts.
The exact observer uses only the presented history. Fit paths and test paths are
disjoint. Future queries use the test path's primitive actions and require exact
equality of ALL supplied movement inputs for the two physical continuations.
Horizons stop at the checkpoint's trained k; no test-based horizon selection.

The primary native_masked mode reproduces Net.rollout: future views are ZERO,
not fed back. Teacher-forced reconstruction supplies the observation being scored
(an oracle reconstruction control); prediction_feedback is an off-objective
generation diagnostic. Neither secondary mode is called a native forecast.

Peak arrays: n_states x hidden_width x 4 bytes, plus twice that for input/state
workspaces, 4 x world_states**2 x 8 bytes for the reused exact filter, and
max_pairs x hidden_width x 4 bytes for fit differences. Default 20,000 x 500 x 4
= 40 MB for retained states. Conservative array estimate must fit --max-mem-mib;
the parent managed runner must also cap process RSS (imports are not this estimate).
One checkpoint and one pair's predictions are held at a time. Raw pair outputs
are written before the next pair, without retaining a model ensemble in memory.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import traceback

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '2')

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# These legacy modules disable gradients at import. Contain that side effect so
# importing or calling this evaluation module cannot disable a later trainer.
with torch.set_grad_enabled(torch.is_grad_enabled()):
    from project5_symmetry.analysis.run_spectrum import model_from_checkpoint
    from project5_symmetry.analysis.stage2_subspace import Net, World, h0_for
    from project5_symmetry.analysis.teleport_jezek import Filter, walk

MODES = ('native_masked', 'teacher_forced_reconstruction', 'prediction_feedback')


def signed_preference(prediction, correct, donor):
    """Donor-target MSE minus correct-target MSE, separately for each horizon."""
    prediction, correct, donor = (np.asarray(x, dtype=np.float64) for x in (prediction, correct, donor))
    if prediction.shape != correct.shape or correct.shape != donor.shape:
        raise ValueError('prediction and target shapes must match')
    if not all(np.isfinite(x).all() for x in (prediction, correct, donor)):
        raise ValueError('prediction and targets must be finite')
    return np.square(prediction - donor).mean(-1) - np.square(prediction - correct).mean(-1)


def paired_future(world, correct, donor, actions):
    """k+1 actions produce k targets and k shifted future movement inputs."""
    actions = np.asarray(actions, dtype=int)
    if actions.ndim != 1 or len(actions) < 2 or not np.isin(actions, np.arange(4)).all():
        raise ValueError('actions must contain at least two legal primitives')
    paths = []
    for start in (correct, donor):
        states = [int(start)]
        for action in actions:
            states.append(int(world.next[states[-1], action]))
        paths.append(np.asarray(states))
    enc = [world.act_enc(states, actions) for states in paths]
    return dict(states_correct=paths[0], states_donor=paths[1],
                targets_correct=world.views[paths[0][1:-1]],
                targets_donor=world.views[paths[1][1:-1]],
                motion=enc[0][1:], common_motion=bool(np.array_equal(enc[0], enc[1])))


def rollout(net, hidden, motion, target, mode):
    """Keep legacy masked rollout distinct from reconstruction and feedback."""
    if mode == 'native_masked':
        return net.rollout(hidden, motion)
    if mode not in MODES:
        raise ValueError(f'unknown rollout mode {mode!r}')
    predictions = []
    previous = net.model.outlayer(hidden)
    for step in range(motion.shape[1]):
        view = target[:, step] if mode == 'teacher_forced_reconstruction' else previous
        hidden = net.cell(torch.cat([view, motion[:, step]], -1) @ net.Wih.T, hidden)
        previous = net.model.outlayer(hidden)
        predictions.append(previous)
    return torch.stack(predictions, 1)


def inventory(manifest):
    """Count every registered network without inferring an absent artifact."""
    rows, identifiers = [], set()
    for item in manifest:
        if set(('id', 'checkpoint', 'condition', 'seed', 'mode', 'stage')) - item.keys():
            raise ValueError('manifest requires id/checkpoint/condition/seed/mode/stage')
        if item['id'] in identifiers:
            raise ValueError(f'duplicate network id: {item["id"]}')
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', item['id']):
            raise ValueError('network id must be a safe filename')
        if item['stage'] not in ('initial', 'final') or item['mode'] not in ('translation', 'rotation'):
            raise ValueError('unsupported stage or environment mode')
        identifiers.add(item['id'])
        rows.append(dict(item, status='notstarted' if Path(item['checkpoint']).is_file() else 'missing_checkpoint'))
    if not rows:
        raise ValueError('empty manifest')
    return rows


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def make_bank(world, args):
    rng = np.random.default_rng(args.bank_seed)
    states, actions = [], []
    for _ in range(args.n_paths):
        path, act = walk(world, int(rng.integers(len(world.states))), args.steps, rng)
        states.append(path)
        actions.append(act)
    states, actions = np.asarray(states), np.asarray(actions)
    enc = np.stack([world.act_enc(s, a) for s, a in zip(states, actions)])
    observer = Filter(world)
    posterior = observer.run(states[:, :-1], actions == 2, 0.)
    room = world.room[states[:, :-1]]
    certainty = np.take_along_axis(posterior, np.maximum(room, 0)[..., None], axis=-1)[..., 0]
    eligible = (room >= 0) & (certainty >= .99)
    eligible[:, :args.min_history] = False
    return dict(states=states, actions=actions, motion=enc, certainty=certainty, eligible=eligible)


def recent_identical_inputs(world, bank, p, t, q, u):
    count = 0
    for lag in range(min(t, u) + 1):
        a, b = bank['states'][p, t - lag], bank['states'][q, u - lag]
        if not (np.array_equal(world.views[a], world.views[b])
                and np.array_equal(bank['motion'][p, t - lag], bank['motion'][q, u - lag])):
            break
        count += 1
    return count


def matched_pairs(world, bank, paths, k, min_window=1):
    """Census of matched-current-input, identified-history twin donors."""
    lookup = {}
    for p in paths:
        for t in np.flatnonzero(bank['eligible'][p]):
            key = (int(bank['states'][p, t]), tuple(bank['motion'][p, t]))
            lookup.setdefault(key, []).append((int(p), int(t)))
    pairs, counts = [], Counter()
    for p in paths:
        for t in range(bank['actions'].shape[1]):
            counts['anchors_total'] += 1
            if t + k >= bank['actions'].shape[1]:
                counts['future_unavailable'] += 1
                continue
            if not bank['eligible'][p, t]:
                counts['history_or_room_ineligible'] += 1
                continue
            state = int(bank['states'][p, t])
            twin = int(world.twin[state])
            motion = tuple(bank['motion'][p, t])
            candidates = [x for x in lookup.get((twin, motion), []) if x[0] != p]
            if not candidates:
                counts['no_identified_twin_donor'] += 1
                continue
            candidates = [x for x in candidates
                          if recent_identical_inputs(world, bank, p, t, x[0], x[1]) >= min_window]
            if not candidates:
                counts['no_donor_with_matching_recent_window'] += 1
                continue
            q, u = candidates[0]  # fixed path order; never selected by model output
            query = paired_future(world, state, twin, bank['actions'][p, t:t + k + 1])
            if not query['common_motion']:
                counts['future_movement_mismatch'] += 1
                continue
            if not np.array_equal(world.views[state], world.views[twin]):
                counts['anchor_view_mismatch'] += 1
                continue
            same = [x for x in lookup.get((state, motion), []) if x[0] != p
                    and recent_identical_inputs(world, bank, p, t, x[0], x[1]) >= min_window]
            pairs.append((int(p), t, q, u, same[0] if same else None))
            counts['matched_pairs'] += 1
    return pairs, dict(counts)


def substitutions(hidden, donor, same, basis, rng):
    """Whole-state baseline, then explicitly hybrid candidate/control states."""
    result = dict(intact=hidden, whole_twin=donor)
    if same is not None:
        result['whole_same'] = same
    if basis is not None:
        displacement = ((donor - hidden) @ basis) @ basis.T
        result['candidate_twin'] = hidden + displacement
        if same is not None:
            result['candidate_same'] = hidden + ((same - hidden) @ basis) @ basis.T
        random = torch.as_tensor(rng.standard_normal(hidden.shape), dtype=hidden.dtype)
        random -= (random @ basis) @ basis.T
        norm = random.norm()
        if norm > 1e-12:
            result['random_displacement_matched'] = hidden + random * (displacement.norm() / norm)
        full = donor - hidden
        if full.norm() > 1e-12:
            result['whole_twin_displacement_matched'] = hidden + full * (displacement.norm() / full.norm())
    return result


def stratified_pairs(world, bank, pairs, k, limit):
    """Round-robin room x equal/different-future strata, using no model outputs."""
    groups = {f'room{room}/{future}': [] for room in (0, 1) for future in ('different', 'equal')}
    for pair in pairs:
        p, t, q, u, _ = pair
        query = paired_future(world, int(bank['states'][p, t]), int(bank['states'][q, u]),
                              bank['actions'][p, t:t + k + 1])
        future = 'equal' if np.array_equal(query['targets_correct'], query['targets_donor']) else 'different'
        groups[f'room{int(world.room[bank["states"][p, t]])}/{future}'].append(pair)
    selected, counts = [], {name: dict(available=len(items), selected=0) for name, items in groups.items()}
    for index in range(max((len(items) for items in groups.values()), default=0)):
        for name, items in groups.items():
            if index < len(items) and len(selected) < limit:
                selected.append(items[index])
                counts[name]['selected'] += 1
        if len(selected) == limit:
            break
    return selected, counts


@torch.inference_mode()
def analyze_network(row, world, bank, args):
    checkpoint = torch.load(row['checkpoint'], map_location='cpu', weights_only=False)
    meta = checkpoint['meta']
    if meta.get('mode') != row['mode'] or meta.get('seed') != row['seed']:
        raise ValueError('manifest mode/seed differs from checkpoint metadata')
    if row['stage'] == 'initial' and checkpoint.get('step') != 0:
        raise ValueError('initialization control requires an explicit step=0 checkpoint')
    if row['stage'] == 'final' and checkpoint.get('step') in (0, '0'):
        raise ValueError('step=0 checkpoint cannot be labeled final')
    if meta['obs_size'] != 147 or meta.get('pred_offset', 0) != 0 or meta.get('hd_mode', 'full') != 'full':
        raise ValueError('requires original connected-room full-heading, pred_offset=0 checkpoints')
    model = model_from_checkpoint(checkpoint, torch.device('cpu'))
    net = Net(model)
    width, k = int(meta['hidden_size']), int(meta['k'])
    estimate = 3 * args.n_paths * args.steps * width * 4 + 4 * len(world.states)**2 * 8
    estimate += args.n_paths * (args.steps + 1) * 152 * 4 + args.max_pairs * width * 16
    if estimate > args.max_mem_mib * 1024**2:
        raise MemoryError(f'array estimate {estimate} bytes exceeds configured cap')
    if args.steps <= k + args.min_history:
        raise ValueError('bank too short for checkpoint horizon and required history')
    initial = h0_for(args.n_paths, args.bank_seed + 1, width, meta.get('hidden_init_sigma', .1))
    hidden = torch.empty(args.n_paths, args.steps, width)
    replica_error = 0.
    for first in range(0, args.n_paths, 16):
        last = min(first + 16, args.n_paths)
        obs = torch.from_numpy(world.views[bank['states'][first:last, :-1]])
        motion = torch.from_numpy(bank['motion'][first:last])
        hidden[first:last] = net.run(obs, motion, initial[first:last])
        if first == 0:
            reference = model._forward_main_trajectory(obs, motion, state=initial[first:last])
            replica_error = float((reference - hidden[first:last]).abs().max())
            if replica_error >= 1e-5:
                raise AssertionError(f'legacy replica mismatch {replica_error}')
    fit, fit_counts = matched_pairs(world, bank, range(args.n_fit), k, args.min_match_window)
    pairs, test_counts = matched_pairs(world, bank, range(args.n_fit, args.n_paths), k, args.min_match_window)
    selected_pairs, pair_strata = stratified_pairs(world, bank, pairs, k, args.max_pairs)
    basis = None
    if fit:
        difference = torch.stack([hidden[p, t] - hidden[q, u] for p, t, q, u, _ in fit[:args.max_pairs]])
        _, values, vectors = torch.linalg.svd(difference, full_matrices=False)
        if float(values.square().sum()) > 1e-12:
            cumulative = values.square().cumsum(0) / values.square().sum()
            rank = int(torch.searchsorted(cumulative, .95)) + 1
            basis = vectors[:rank].T
    out = args.out / row['id']
    out.mkdir()
    if basis is not None:
        np.save(out / 'candidate_basis.npy', basis.numpy())
    rng = np.random.default_rng(args.bank_seed + 2)
    statistics, denominators = {}, Counter()
    with (out / 'records.jsonl').open('w') as stream:
        for pair_id, (p, t, q, u, same) in enumerate(selected_pairs):
            query = paired_future(world, int(bank['states'][p, t]), int(bank['states'][q, u]),
                                  bank['actions'][p, t:t + k + 1])
            recent_match = recent_identical_inputs(world, bank, p, t, q, u)
            correct, donor = query['targets_correct'], query['targets_donor']
            gap = np.square(correct.astype(float) - donor).mean(-1)
            denominators['pairs_scored'] += 1
            denominators['pairs_with_different_future'] += int(np.any(gap > 0))
            if same is None:
                denominators['same_room_control_missing'] += 1
            states = substitutions(hidden[p, t][None], hidden[q, u][None],
                                   hidden[same[0], same[1]][None] if same else None, basis, rng)
            predictions = []
            for mode in MODES:
                mode_predictions, baseline = [], None
                for condition, state in states.items():
                    pred = rollout(net, state, torch.from_numpy(query['motion'])[None],
                                   torch.from_numpy(correct)[None], mode)[0].numpy()
                    mode_predictions.append(pred)
                    preference = signed_preference(pred, correct, donor)
                    if condition == 'intact':
                        baseline = preference
                    for h in range(k):
                        record = dict(network=row['id'], seed=row['seed'], stage=row['stage'],
                                      condition=row['condition'], pair=pair_id, path=p, anchor=t,
                                      donor_path=q, donor_anchor=u, same_room_donor=same,
                                      recent_identical_input_steps=recent_match,
                                      room=int(world.room[bank['states'][p, t]]),
                                      certainty=float(bank['certainty'][p, t]),
                                      donor_certainty=float(bank['certainty'][q, u]),
                                      rollout=mode, intervention=condition, horizon=h + 1,
                                      loss_correct=float(np.square(pred[h].astype(float) - correct[h]).mean()),
                                      loss_donor=float(np.square(pred[h].astype(float) - donor[h]).mean()),
                                      signed_preference=float(preference[h]),
                                      shift_from_intact=float(preference[h] - baseline[h]),
                                      target_gap=float(gap[h]),
                                      state_displacement=float((state - hidden[p, t]).norm()),
                                      negative_state_fraction=float((state < 0).float().mean()))
                        stream.write(json.dumps(record, allow_nan=False) + '\n')
                        key = f'{mode}/{condition}/h{h + 1}/' + ('different' if gap[h] > 0 else 'equal')
                        values = statistics.setdefault(key, dict(n_pairs=0, preference_sum=0., shift_sum=0.))
                        values['n_pairs'] += 1
                        values['preference_sum'] += record['signed_preference']
                        values['shift_sum'] += record['shift_from_intact']
                predictions.append(mode_predictions)
            np.savez_compressed(out / f'pair_{pair_id:05d}.npz', correct=correct, donor=donor,
                                motion=query['motion'], primitive_actions=bank['actions'][p, t:t + k + 1],
                                states_correct=query['states_correct'], states_donor=query['states_donor'],
                                predictions=np.asarray(predictions), modes=np.asarray(MODES),
                                interventions=np.asarray(list(states)))
            stream.flush()
    for values in statistics.values():
        values['mean_preference'] = values['preference_sum'] / values['n_pairs']
        values['mean_shift'] = values['shift_sum'] / values['n_pairs']
    result = dict(row, status='analyzed' if denominators['pairs_with_different_future'] else 'assay_unidentifiable',
                  horizon=k, checkpoint_sha256=file_hash(row['checkpoint']), checkpoint_meta=meta,
                  array_estimate_bytes=estimate, replica_error=replica_error,
                  candidate_rank=0 if basis is None else basis.shape[1], fit_counts=fit_counts,
                  test_counts=test_counts, scored_counts=dict(denominators),
                  pair_strata=pair_strata,
                  eligible_not_scored_cap=max(0, len(pairs) - args.max_pairs), statistics=statistics,
                  limitations=['Pairs are repeated measurements; independently trained seeds are replicate units.',
                               'Recent identical-input length obeys the configured minimum; it is not automatically a long-delay guarantee.',
                               'Whole-state effects do not localize room information.',
                               'Candidate hybrids can leave the state distribution; norm controls do not exclude this.',
                               'Future motion is supplied equally, unlike movement predictors withholding it.',
                               'Generated predictions do not establish in-vivo replay or attractors.'])
    (out / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--bank-seed', type=int, default=74183)
    parser.add_argument('--n-paths', type=int, default=64)
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--n-fit', type=int, default=32)
    parser.add_argument('--n-states', type=int, default=20000)
    parser.add_argument('--min-history', type=int, default=20)
    parser.add_argument('--min-match-window', type=int, default=1)
    parser.add_argument('--max-pairs', type=int, default=256)
    parser.add_argument('--max-mem-mib', type=int, default=512)
    parser.add_argument('--source-revision', default='not_recorded')
    args = parser.parse_args()
    if not 0 < args.n_fit < args.n_paths or args.n_paths * args.steps > args.n_states:
        parser.error('require disjoint fit/test paths and n_paths*steps <= n_states')
    if min(args.n_states, args.min_history, args.min_match_window, args.steps, args.max_pairs, args.max_mem_mib) <= 0:
        parser.error('resource and history limits must be positive')
    rows = inventory(json.loads(args.manifest.read_text()))
    args.out.mkdir(parents=True, exist_ok=False)
    source_files = [Path(__file__), Path(__file__).with_name('stage2_subspace.py'),
                    Path(__file__).with_name('teleport_jezek.py'), Path(__file__).with_name('run_spectrum.py'),
                    Path(__file__).parents[1] / 'environments/compartment_arenas.py',
                    Path(__file__).parents[1] / 'environments/arena.py',
                    Path(__file__).parents[2] / 'utils/Architectures.py',
                    Path(__file__).parents[2] / 'utils/thetaRNN.py']
    config = dict(vars(args), command=sys.argv, protocol='native_future_intervention_v1',
                  sources={str(path): file_hash(path) for path in source_files}, manifest=rows,
                  primary_mode='native_masked', horizon='checkpoint k, fixed before scoring',
                  selection='exact observer >=0.99 and equal complete movement inputs; test pairs round-robin across room x equal/different physical futures, path order within strata; no model-score selection')
    (args.out / 'config.json').write_text(json.dumps(config, indent=2, default=str) + '\n')
    initial_summary = dict(networks=rows, n_registered=len(rows), counts=dict(Counter(x['status'] for x in rows)))
    (args.out / 'summary.json').write_text(json.dumps(initial_summary, indent=2) + '\n')
    worlds, banks = {}, {}
    for mode in sorted({row['mode'] for row in rows if row['status'] == 'notstarted'}):
        worlds[mode] = World(mode)
        bank_estimate = args.n_paths * (args.steps + 1) * 64 + 4 * len(worlds[mode].states)**2 * 8
        if bank_estimate > args.max_mem_mib * 1024**2:
            raise MemoryError('bank and exact-filter arrays exceed configured cap')
        banks[mode] = make_bank(worlds[mode], args)
        np.savez_compressed(args.out / f'bank_{mode}.npz', **banks[mode])
    failed = False
    for index, row in enumerate(rows):
        if row['status'] != 'notstarted':
            continue
        try:
            rows[index] = analyze_network(row, worlds[row['mode']], banks[row['mode']], args)
        except Exception as error:
            row.update(status='failed', error=str(error), traceback=traceback.format_exc())
            failed = True
        summary = dict(networks=rows, n_registered=len(rows), counts=dict(Counter(x['status'] for x in rows)))
        (args.out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
        print(json.dumps(dict(network=row['id'], status=rows[index]['status'])), flush=True)
        if failed:
            break  # preserve source defects and every subsequent notstarted network
    summary = dict(networks=rows, n_registered=len(rows), counts=dict(Counter(x['status'] for x in rows)))
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(output=str(args.out), n_registered=len(rows), counts=summary['counts'])), flush=True)
    return 1 if failed or any(x['status'] == 'missing_checkpoint' for x in rows) else 0


if __name__ == '__main__':
    raise SystemExit(main())
