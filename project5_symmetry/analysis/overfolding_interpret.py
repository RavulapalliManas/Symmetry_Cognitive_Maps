"""Paired lag correction, nonlinear decoding and held-out anchor ablations.

Peak estimate: 4 * n_states * (hidden_size + 168) * 4 bytes for collection,
plus decoder copies and 256 * (k+1) * hidden_size * 4 bytes per rollout.
Default 40000 states, H=500: collection estimate 427520000 bytes; run under
MemoryMax=2G. One checkpoint per process; no accumulated hidden-state banks.
All results are exploratory. No hyperparameters are selected on test paths.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from project5_symmetry.analysis.overfolding import BINS, balanced_indices, collect, retention_rows, silent_lags
from project5_symmetry.analysis.run_spectrum import model_from_checkpoint
from project5_symmetry.environments.overfolding import Condition, Maze


def rendered_silence(maze):
    if maze.condition.mode != 'translation' or maze.condition.epsilon:
        raise ValueError('this analysis is scoped to the translated landmark pilot')
    quiet = np.zeros(len(maze.states), dtype=bool)
    for i, (r, c, h) in enumerate(maze.states):
        j = maze.index.get((r + 13 if r <= 11 else r - 13, c, h))
        if j is not None:
            quiet[i] = (np.allclose(maze.views[i], maze.views[j], rtol=0, atol=1e-10)
                        and np.array_equal(maze.heading_code[i], maze.heading_code[j]))
    return quiet


def corrected_lags(ids, paths, quiet):
    lag = np.full(len(ids), -1, dtype=int)
    for path in np.unique(paths):
        take = np.flatnonzero(paths == path)
        lag[take] = silent_lags(quiet[ids[take]])
    return lag


def decoder(kind):
    if kind == 'linear':
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    # Fixed complexity; disabling row-wise early stopping preserves path separation.
    return HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=7, max_depth=3,
                                          l2_regularization=1., early_stopping=False, random_state=0)


def room_basis(H, room, keys):
    differences = []
    for key in np.unique(keys):
        a, b = (keys == key) & (room == 0), (keys == key) & (room == 1)
        if min(a.sum(), b.sum()) >= 5:
            differences.append(H[a].mean(0) - H[b].mean(0))
    if not differences:
        return np.empty((H.shape[1], 0))
    _, s, vt = np.linalg.svd(np.asarray(differences), full_matrices=False)
    if np.sum(s*s) < 1e-12:
        return np.empty((H.shape[1], 0))
    rank = np.searchsorted(np.cumsum(s*s) / np.sum(s*s), .95) + 1
    return vt[:rank].T


def remove_subspace(H, Q, mean):
    return H - ((H-mean) @ Q) @ Q.T


def probability_bits(room, probability):
    """Held-out binary cross entropy in bits; retain worse-than-prior scores."""
    return float(log_loss(room, np.asarray(probability, dtype=float), labels=[0, 1]) / np.log(2))


def decoding_rows(d, seed, information=False):
    rng = np.random.default_rng(seed)
    result = []
    for lo, hi in BINS:
        ix = np.flatnonzero(d['silent'] & (d['room'] >= 0) & (d['ceiling'] >= .99)
                            & (d['lag'] >= lo) & (d['lag'] <= hi))
        if len(np.unique(d['paths'][ix])) < 5:
            result.append(dict(lo=lo, hi=hi, status='insufficient_paths', n_eligible=len(ix)))
            continue
        correct = {(kind, code): [] for kind in ('linear', 'nonlinear')
                   for code in ('H', 'memoryless', 'path_code')}
        losses = {key: [] for key in correct}
        selected = []
        for tr, te in GroupKFold(5).split(ix, d['room'][ix], d['paths'][ix]):
            tr, te = ix[tr], ix[te]
            tr = tr[balanced_indices(d['room'][tr], d['cells'][tr], rng)]
            te = te[balanced_indices(d['room'][te], d['cells'][te], rng)]
            if not len(tr) or not len(te):
                continue
            assert not set(d['paths'][tr]) & set(d['paths'][te])
            selected.extend(te)
            for (kind, code), scores in correct.items():
                model = decoder(kind).fit(d[code][tr], d['room'][tr])
                scores.extend(model.predict(d[code][te]) == d['room'][te])
                if information:
                    ce = probability_bits(d['room'][te], model.predict_proba(d[code][te])[:, 1])
                    losses[kind, code].append((len(te), ce))
        row = dict(lo=lo, hi=hi, n_eligible=len(ix), n_scored=len(selected),
                   status='ok' if selected else 'no_balanced_samples')
        if selected:
            row.update(B=float(d['ceiling'][selected].mean()), lag=float(d['lag'][selected].mean()),
                       n_paths=len(np.unique(d['paths'][selected])))
            for kind in ('linear', 'nonlinear'):
                R, F, P = [float(np.mean(correct[kind, code])) for code in ('H', 'memoryless', 'path_code')]
                row[kind] = dict(R=R, F=F, path_null=P, rho=(R-F)/(row['B']-F) if row['B'] > F else None)
                if information:
                    info = {}
                    for code in ('H', 'memoryless', 'path_code'):
                        counts, bits = np.asarray(losses[kind, code]).T
                        ce = float(np.average(bits, weights=counts))
                        info[code] = dict(cross_entropy_bits=ce, bits_above_balanced_prior=1-ce)
                    info['gain_over_memoryless_bits'] = info['memoryless']['cross_entropy_bits'] - info['H']['cross_entropy_bits']
                    row[kind]['information'] = info
        result.append(row)
        print(json.dumps(dict(stage='decoding_bin', lo=lo, n_scored=len(selected))), flush=True)
    return result


@torch.no_grad()
def rollout_errors(model, H, d, ix, offset, noise_std, seed):
    """Intervene once at each anchor; future action inputs and noise are matched."""
    values = []
    generator = torch.Generator().manual_seed(seed)
    for start in range(0, len(ix), 256):
        anchors = ix[start:start+256]
        sequence = anchors[:, None] + np.arange(model.k+1)
        act = torch.from_numpy(d['memoryless'][sequence, 147:].astype(np.float32))
        target = torch.from_numpy(d['memoryless'][sequence+offset, :147].astype(np.float32))
        h = torch.from_numpy(H[start:start+256].astype(np.float32))[:, None, :]
        noise = noise_std * torch.randn(len(anchors), model.k, 1, h.shape[-1], generator=generator)
        pred = model._rollout_from_anchors(h, act, torch.tensor([0]), noise_roll=noise)[:, :, 0]
        values.append((pred-target).square().mean(-1).numpy())
    return np.concatenate(values)


def matched_control(Q, covariance, rng):
    from project5_symmetry.analysis.stage2_subspace import random_equal_variance
    if Q.shape[1] == 0:
        return Q, None, False
    control, ratio, _ = random_equal_variance(Q, covariance, rng, tol=.10, tries=300)
    valid = (abs(ratio-1) <= .10 and
             np.allclose(control.T @ control, np.eye(Q.shape[1]), atol=1e-6) and
             np.max(np.abs(Q.T @ control)) < 1e-6)
    return control, ratio, bool(valid)


def interventions(d, ck, maze, seed, max_anchors, n_random, energy_matched=False):
    model = model_from_checkpoint(ck, torch.device('cpu'))
    k, offset = model.k, ck['meta'].get('pred_offset', 0)
    if offset < 0:
        raise ValueError('negative target offsets are outside this pilot protocol')
    ix = np.flatnonzero(d['silent'] & (d['room'] >= 0) & (d['ceiling'] >= .99) & (d['lag'] >= 0))
    ix = ix[ix+k+offset < len(d['H'])]
    ix = ix[d['paths'][ix] == d['paths'][ix+k+offset]]
    if len(np.unique(d['paths'][ix])) < 5:
        return [dict(status='insufficient_paths')]
    keys = d['cells']*4 + maze.states[d['state_ids'], 2]
    rng = np.random.default_rng(seed)
    results = []
    for fold, (tr, te) in enumerate(GroupKFold(5).split(ix, d['room'][ix], d['paths'][ix])):
        if energy_matched:
            # Keep sample selection independent of fitted rank and control draws.
            rng = np.random.default_rng(seed+fold)
        tr, te = ix[tr], ix[te]
        tr = tr[balanced_indices(d['room'][tr], keys[tr], rng)]
        # Select then rebalance within cell-heading after the cap; never use predictions.
        if len(te) > max_anchors:
            te = rng.choice(te, max_anchors, replace=False)
        te = te[balanced_indices(d['room'][te], keys[te], rng)]
        if not len(tr) or not len(te):
            results.append(dict(fold=fold, status='no_balanced_samples')); continue
        Q = room_basis(d['H'][tr], d['room'][tr], keys[tr])
        mean = d['H'][tr].mean(0)
        position = make_pipeline(StandardScaler(), Ridge(alpha=1.)).fit(d['H'][tr], d['local'][tr])
        room_probe = decoder('linear').fit(d['H'][tr], d['room'][tr])
        bases = [('intact', np.empty((d['H'].shape[1], 0))), ('room', Q)]
        for draw in range(n_random):
            random = np.linalg.qr(rng.normal(size=Q.shape))[0] if Q.shape[1] else Q
            bases.append((f'random_{draw}', random))
        matching = {}
        if energy_matched:
            centered = d['H'][tr].astype(float)-mean
            covariance = centered.T @ centered / len(tr)
            del centered
            for draw in range(n_random):
                control, ratio, valid = matched_control(Q, covariance, rng)
                name = f'matched_{draw}'
                matching[name] = dict(training_energy_ratio=ratio, energy_match_valid=valid)
                bases.append((name, control))
        baseline = None
        for name, basis in bases:
            altered = remove_subspace(d['H'][te], basis, mean)
            errors = rollout_errors(model, altered, d, te, offset, ck['meta'].get('noise_std', .03), seed+fold)
            if name == 'intact':
                baseline = errors
            target_ids = d['state_ids'][te[:, None]+np.arange(k+1)+offset]
            cue = maze.changed[target_ids]
            row = dict(fold=fold, intervention=name, rank=basis.shape[1], candidate_room_rank=Q.shape[1],
                       n_train=len(tr), n_test=len(te), n_test_paths=len(np.unique(d['paths'][te])),
                       prediction_loss=float(errors.mean()), delta_loss=float((errors-baseline).mean()),
                       position_r2=float(r2_score(d['local'][te], position.predict(altered))),
                       room_accuracy=float(room_probe.score(altered, d['room'][te])),
                       removed_energy=float(np.mean(np.sum((altered-d['H'][te])**2, axis=1))))
            row.update(matching.get(name, {}))
            for label, mask in (('cue', cue), ('other', ~cue)):
                row['n_targets_'+label] = int(mask.sum())
                row['delta_loss_'+label] = float((errors-baseline)[mask].mean()) if mask.any() else None
            results.append(row)
        print(json.dumps(dict(stage='intervention_fold', fold=fold, n_test=len(te), rank=Q.shape[1])), flush=True)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--n-states', type=int, default=40000)
    p.add_argument('--length', type=int, default=600)
    p.add_argument('--seed', type=int, default=100000)
    p.add_argument('--max-mem-gb', type=float, default=2.)
    p.add_argument('--max-anchors', type=int, default=1024)
    p.add_argument('--n-random', type=int, default=10)
    p.add_argument('--energy-matched', action='store_true')
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    torch.set_num_threads(2)
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    maze = Maze(Condition(**ck['meta']['overfolding']))
    d, ck = collect(a.checkpoint, maze, n_states=a.n_states, length=a.length, seed=a.seed,
                    max_mem_gb=a.max_mem_gb, include_state_ids=True)
    report = dict(protocol='pilot_interpret_v2' if a.energy_matched else 'pilot_interpret_v1', condition=maze.condition.name, step=ck['step'],
                  network_seed=ck['meta']['seed'], evaluation_seed=a.seed, n_states=len(d['H']),
                  n_paths=len(np.unique(d['paths'])), arguments=vars(a) | {'out': str(a.out)},
                  intervention='single anchor removal; matched rollout noise; original main-trajectory noise',
                  limits='candidate mean-difference subspace; random controls match rank, not removed energy; fixed position and room readouts')
    if a.energy_matched:
        report['limits'] += '; matched controls use training covariance only, 10% tolerance, failures retained and flagged; held-out energy can differ'
    def save():
        temp = a.out.with_suffix('.partial')
        temp.write_text(json.dumps(report, indent=2)+'\n')
        temp.replace(a.out)
    old_lag = d['lag'].copy()
    report['original_clock'] = retention_rows(**{key: d[key] for key in
        ('H', 'memoryless', 'path_code', 'room', 'cells', 'paths', 'lag', 'ceiling', 'silent')}, seed=a.seed)
    save()
    quiet = rendered_silence(maze)
    d['lag'] = corrected_lags(d['state_ids'], d['paths'], quiet)
    report['n_room_steps_clock_changed'] = int(((old_lag != d['lag']) & (d['room'] >= 0)).sum())
    report['corrected_clock'] = decoding_rows(d, a.seed)
    save()
    report['interventions'] = interventions(d, ck, maze, a.seed, a.max_anchors, a.n_random, a.energy_matched)
    report['complete'] = True
    save()
    print(json.dumps(dict(complete=True, output=str(a.out))), flush=True)


if __name__ == '__main__':
    main()
