"""Room retention, ideal-observer ceilings, nulls, and held-out collapse analysis.

Evaluation streams one path and one checkpoint at a time. Stored codes require
n_states*(hidden_size+147+5+16)*4 bytes; --max-mem-gb bounds this estimate with
a factor of four for decoder copies. Default n_states=40000, hidden_size=500:
4*40000*668*4 = 427520000 bytes. No claim is made for an unidentified plateau.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit
from scipy.special import expit
from scipy.stats import mannwhitneyu
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from project5_symmetry.environments.overfolding import Condition, Maze
from project5_symmetry.environments.compartment_arenas import SIZE

BINS = ((0, 2), (3, 5), (6, 10), (11, 20), (21, 40), (41, np.inf))


def silent_lags(silent):
    out = np.full(len(silent), -1, dtype=int)
    last = None
    for t, quiet in enumerate(silent):
        if not quiet:
            last = t
        if last is not None:
            out[t] = t-last
    return out


def fit_retention(lag, rho):
    x, y = np.asarray(lag, float), np.asarray(rho, float)
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]
    empty = dict(plateau=np.nan, rho0=np.nan, tau=np.nan, status='insufficient')
    if len(x) < 4 or len(np.unique(x)) < 4:
        return empty
    if np.ptp(y) < 1e-8:
        return dict(plateau=float(y.mean()), rho0=float(y.mean()), tau=np.nan, status='flat')
    def f(t, plateau, amplitude, log_tau):
        return plateau+amplitude*np.exp(-t/np.exp(log_tau))
    try:
        p, cov = curve_fit(f, x, y, p0=(y[-1], y[0]-y[-1], np.log(5)),
                           bounds=([-np.inf, -np.inf, np.log(.01)],
                                   [np.inf, np.inf, np.log(1e6)]), maxfev=20000)
    except (RuntimeError, ValueError):
        return empty | {'status': 'fit_failed'}
    tau = float(np.exp(p[2]))
    status = 'ok' if np.isfinite(cov).all() and tau < x.max() else 'unidentified_tail'
    return dict(plateau=float(p[0]), rho0=float(p[0]+p[1]), tau=tau, status=status)


def balanced_indices(room, cells, rng):
    keep = []
    for cell in np.unique(cells):
        a, b = [np.flatnonzero((cells == cell) & (room == r)) for r in (0, 1)]
        n = min(len(a), len(b))
        if n:
            keep.extend(rng.choice(a, n, replace=False))
            keep.extend(rng.choice(b, n, replace=False))
    return np.asarray(keep, dtype=int)


def retention_rows(H, memoryless, path_code, room, cells, paths, lag, ceiling, silent,
                   seed=0, min_ceiling=.99, n_splits=5):
    """Identical eligible rows and folds for network, memoryless and path nulls.

Balance local cells separately inside each training/test fold and lag bin.
Neither normalization nor decoder fitting sees held-out paths.
"""
    rng = np.random.default_rng(seed)
    rows = []
    for lo, hi in BINS:
        ix = np.flatnonzero(silent & (room >= 0) & (lag >= lo) & (lag <= hi)
                            & (ceiling >= min_ceiling))
        row = dict(lo=lo, hi=hi, n_eligible=len(ix), n_scored=0, n_paths=0,
                   lag=np.nan, B=np.nan, R=np.nan, F=np.nan, path_null=np.nan, rho=np.nan,
                   status='insufficient_paths')
        if len(np.unique(paths[ix])) < n_splits:
            rows.append(row); continue
        correct = [[], [], []]; selected = []
        for tr, te in GroupKFold(n_splits).split(ix, room[ix], paths[ix]):
            tr = ix[tr]; te = ix[te]
            tr = tr[balanced_indices(room[tr], cells[tr], rng)]
            te = te[balanced_indices(room[te], cells[te], rng)]
            if not len(tr) or not len(te):
                continue
            selected.extend(te)
            for out, code in zip(correct, (H, memoryless, path_code)):
                decoder = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
                decoder.fit(code[tr], room[tr])
                out.extend(decoder.predict(code[te]) == room[te])
        if selected:
            R, F, P = [float(np.mean(a)) for a in correct]
            B = float(ceiling[selected].mean())
            row.update(n_scored=len(selected), n_paths=len(np.unique(paths[selected])),
                       lag=float(lag[selected].mean()), B=B, R=R, F=F, path_null=P,
                       rho=(R-F)/(B-F) if B > F else np.nan,
                       status='ok' if B > F else 'invalid_normalizer')
        rows.append(row)
    return rows


def collect(checkpoint, maze, n_states=40000, length=600, seed=0, data=None,
            probe=False, max_mem_gb=2., noise_std=None, include_state_ids=False):
    import torch
    from project5_symmetry.analysis.run_spectrum import model_from_checkpoint
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    width = ck['meta']['hidden_size']
    if 4*n_states*(width+168)*4 > max_mem_gb*1e9:
        raise MemoryError('code/decoder estimate exceeds --max-mem-gb; reduce --n-states')
    model = model_from_checkpoint(ck, torch.device('cpu'))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    parts = {k: [] for k in ('H', 'memoryless', 'path_code', 'room', 'cells', 'paths',
                             'lag', 'ceiling', 'silent', 'local')}
    if include_state_ids:
        parts['state_ids'] = []
    files = sorted(Path(data).glob('traj_*.npz')) if data else None
    if files is not None and not files:
        raise FileNotFoundError(f'no trajectories under {data}')
    total, path_id = 0, 0
    loss_sums = np.zeros(2); loss_counts = np.zeros(2, dtype=int)
    with torch.no_grad():
        while total < n_states and (files is None or path_id < len(files)):
            if files is None:
                p = maze.sample(length, rng, probe=probe)
            else:
                with np.load(files[path_id]) as d:
                    p = {key: d[key].copy() for key in d.files}
                p['state'] = np.array([maze.index[(int(rc[1]), int(rc[0]), int(h))]
                                       for rc, h in zip(p['pos'], p['heading'])])
                from project5_symmetry.environments.hd_encodings import _matrix
                p['act_enc'][:, 1:] = _matrix(maze.condition.hd_mode).T[p['heading'][:-1]]
                # Legacy stores contain clean float views; noise is drawn afresh here.
                p['obs'] += rng.normal(0, maze.condition.sigma, p['obs'].shape).astype(np.float32)
                p['cue_on'] = np.full(len(p['obs']), maze.condition.epsilon > 0)
            obs = torch.from_numpy(p['obs']).unsqueeze(0)
            act = torch.from_numpy(p['act_enc']).unsqueeze(0)
            T = act.shape[1]
            ns = ck['meta'].get('noise_std', .03) if noise_std is None else noise_std
            noise = ns*torch.randn(1, T, width)
            state = torch.rand(1, width)*ck['meta'].get('hidden_init_sigma', .1)
            noise_roll = ns*torch.randn(1, model.k, T-model.k, width)
            pred, _, target = model(obs, act, state=state, noise_main=noise, noise_roll=noise_roll)
            # Obtain every causal state, including steps excluded as prediction anchors.
            h = model._forward_main_trajectory(obs, act, noise_main=noise, state=state)[0].numpy()
            count = min(len(h), n_states-total)
            ids = p['state'][:count]
            quiet = maze.silent[ids] & ~(p['cue_on'][:count] & (maze.condition.epsilon > 0))
            B = maze.filter(p['obs'][:count], p['act_enc'][:count], probe=probe)
            path_vector = rng.normal(size=16).astype(np.float32)
            fields = dict(H=h[:count], memoryless=np.column_stack([p['obs'][:count], p['act_enc'][:count]]),
                          path_code=np.broadcast_to(path_vector, (count, 16)), room=maze.room[ids],
                          cells=maze.local[ids, 0]*SIZE+maze.local[ids, 1], local=maze.local[ids],
                          paths=np.full(count, path_id), lag=silent_lags(quiet), ceiling=B, silent=quiet)
            if include_state_ids:
                fields['state_ids'] = ids
            for key in parts:
                parts[key].append(fields[key])
            errors = (pred-target).square().mean(-1)[0].numpy()
            anchors = np.arange(errors.shape[1])
            for j in range(errors.shape[0]):
                target_idx = anchors+j+ck['meta'].get('pred_offset', 0)
                affected = maze.changed[p['state'][target_idx]]
                if maze.condition.epsilon:
                    affected |= p['cue_on'][target_idx] & (maze.room[p['state'][target_idx]] == 1)
                for label in (0, 1):
                    take = affected == label
                    loss_sums[label] += errors[j, take].sum()
                    loss_counts[label] += take.sum()
            total += count; path_id += 1
    result = {key: np.concatenate(value) for key, value in parts.items()}
    result['loss'] = {f'loss_{name}': float(loss_sums[i]/loss_counts[i]) if loss_counts[i] else np.nan
                      for i, name in enumerate(('other', 'cue'))}
    result['loss'].update({f'n_targets_{name}': int(loss_counts[i]) for i, name in enumerate(('other', 'cue'))})
    result['loss']['prediction_loss'] = float(loss_sums.sum()/loss_counts.sum())
    return result, ck


def evaluate(checkpoint, maze, **kwargs):
    from project5_symmetry.environments.compartment_arenas import SIZE
    from project5_symmetry.analysis.run_compartments import repetition_index
    power_target = kwargs.pop('power_target', None)
    d, ck = collect(checkpoint, maze, **kwargs)
    seed = kwargs.get('seed', 0)
    rows = retention_rows(**{k: d[k] for k in ('H', 'memoryless', 'path_code', 'room', 'cells',
                                               'paths', 'lag', 'ceiling', 'silent')}, seed=seed)
    fit = fit_retention([r['lag'] for r in rows], [r['rho'] for r in rows])
    eligible = d['room'] >= 0
    H, local, room, paths = [d[k][eligible] for k in ('H', 'local', 'room', 'paths')]
    r2 = np.nan
    if len(np.unique(paths)) >= 5:
        predicted = np.empty_like(local, dtype=float)
        for tr, te in GroupKFold(5).split(H, room, paths):
            reg = make_pipeline(StandardScaler(), Ridge(alpha=1.))
            predicted[te] = reg.fit(H[tr], local[tr]).predict(H[te])
        r2 = float(r2_score(local, predicted))
    rep, _ = repetition_index(d['H'], d['room'], d['local'])
    # Full estimate plus the cross-half estimator from training_dynamics.spectral.
    maps = np.full((2, SIZE*SIZE, H.shape[1]), np.nan)
    cells = local[:, 0]*SIZE+local[:, 1]
    for r in (0, 1):
        for cell in range(SIZE*SIZE):
            take = (room == r) & (cells == cell)
            if take.any():
                maps[r, cell] = H[take].mean(0)
    valid = np.isfinite(maps).all((0, 2))
    matched = maps[:, valid]
    between = np.mean(np.square(matched[0]-matched[1]))/4 if valid.any() else np.nan
    variance = np.mean(np.square(matched-matched.mean((0, 1), keepdims=True))) if valid.any() else np.nan
    half = np.full((2, 2, SIZE*SIZE, H.shape[1]), np.nan)
    counts = np.zeros((2, 2, SIZE*SIZE), dtype=int)
    for part in (0, 1):
        for r in (0, 1):
            for cell in range(SIZE*SIZE):
                take = (room == r) & (cells == cell) & (paths % 2 == part)
                counts[part, r, cell] = take.sum()
                if take.any():
                    half[part, r, cell] = H[take].mean(0)
    complete = (counts.sum(0) >= 8).all(0) & (counts > 0).all((0, 1))
    cross_fraction = np.nan
    if complete.any():
        centered = half[:, :, complete]
        centered = centered-centered.mean((1, 2), keepdims=True)
        residual = centered-centered.mean(1, keepdims=True)
        denominator = (centered[0]*centered[1]).sum()
        if denominator > 0:
            cross_fraction = float((residual[0]*residual[1]).sum()/denominator)
    summary = dict(checkpoint=str(checkpoint), condition=maze.condition.name, dial=maze.condition.dial,
                   seed=ck['meta'].get('seed', seed), step=ck['step'], k=ck['meta']['k'],
                   hidden_size=ck['meta']['hidden_size'], trunc=ck['meta']['trunc'],
                   n_states=len(d['H']), n_paths=len(np.unique(d['paths'])),
                   n_high_ceiling=int(np.sum(eligible & (d['ceiling'] >= .99))),
                   probe=kwargs.get('probe', False),
                   ceiling_model='entry_schedule' if kwargs.get('probe', False) else 'training_likelihood',
                   block=ck['meta'].get('block', 'legacy'),
                   within_r2=r2, repetition=float(rep), between_room_fraction=cross_fraction,
                   between_room_fraction_full=between/variance if variance > 0 else np.nan,
                   n_cells_cross_half=int(2*complete.sum()),
                   **fit, **d['loss'])
    # Signal controls have no silent rows when the heading identifies the room.
    # Report their all-interior decoder separately; never pretend it is retention.
    overall = retention_rows(d['H'], d['memoryless'], d['path_code'], d['room'], d['cells'],
                             d['paths'], np.ones(len(d['H'])), d['ceiling'],
                             np.ones(len(d['H']), bool), seed=seed, min_ceiling=0.)[0]
    summary.update(room_accuracy_all=overall['R'], memoryless_accuracy_all=overall['F'],
                   n_room_scored_all=overall['n_scored'])
    if power_target is not None:
        summary['power'] = decoder_power(H, room, cells, paths, target=power_target, seed=seed)
    return rows, summary


def decoder_power(H, room, cells, paths, target=.55, bootstrap=1000, seed=0):
    """Label-noise power check; target assumes perfect original room information.

The interval resamples whole held-out paths. It does not treat time steps as
independent replicates. Report observed accuracy; the nominal target is not a result.
"""
    if not .5 < target <= 1:
        raise ValueError('power target must lie in (.5, 1]')
    rng = np.random.default_rng(seed)
    y = np.where(rng.random(len(room)) < 1-target, 1-room, room)
    scored, correct = [], []
    if len(np.unique(paths)) < 5:
        return dict(status='insufficient_paths')
    for tr, te in GroupKFold(5).split(H, y, paths):
        tr = tr[balanced_indices(y[tr], cells[tr], rng)]
        te = te[balanced_indices(y[te], cells[te], rng)]
        if not len(tr) or not len(te):
            continue
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        model.fit(H[tr], y[tr])
        correct.extend(model.predict(H[te]) == y[te]); scored.extend(te)
    if not scored:
        return dict(status='insufficient_balanced_states')
    correct = np.asarray(correct); groups = paths[scored]
    unique = np.unique(groups)
    sums = np.array([correct[groups == p].sum() for p in unique])
    counts = np.array([(groups == p).sum() for p in unique])
    resamples = []
    for _ in range(bootstrap):
        ix = rng.integers(len(unique), size=len(unique))
        resamples.append(sums[ix].sum()/counts[ix].sum())
    interval = np.quantile(resamples, [.025, .975])
    return dict(status='detected' if interval[0] > .5 else 'not_detected', target=target,
                accuracy=float(correct.mean()), interval=interval.tolist(),
                n_paths=len(unique), n_scored=len(correct))


def collapse(rows, permutations=1000, bootstrap=1000, seed=0):
    """Fit landmark only. Permute v at CONDITION level and refit the whole pipeline."""
    rows = [r for r in rows if r['dial'] in ('landmark', 'tint') and r['v'] > 0
            and np.isfinite(r['plateau']) and r.get('status', 'ok') in ('ok', 'flat')]
    settings = {(r['k'], r['hidden_size'], r['trunc']) for r in rows}
    if len(settings) != 1:
        raise ValueError('collapse requires one horizon/size/truncation setting per call')
    names = sorted({r['condition'] for r in rows})
    values = {}
    for r in rows:
        if r['condition'] in values and values[r['condition']] != r['v']:
            raise ValueError('v must be fixed across seeds in each condition')
        values[r['condition']] = r['v']
    if len({r['condition'] for r in rows if r['dial'] == 'landmark'}) < 3:
        raise ValueError('need at least three landmark conditions')
    landmark = [r for r in rows if r['dial'] == 'landmark']
    condition_means = [np.mean([r['plateau'] for r in landmark if r['condition'] == name])
                       for name in sorted({r['condition'] for r in landmark})]
    if np.ptp(condition_means) < 1e-8:
        constant = float(np.mean(condition_means))
        test = [r for r in rows if r['dial'] == 'tint']
        error = float(np.mean([abs(r['plateau']-constant) for r in test])) if test else np.nan
        return dict(status='unidentified_threshold', fit_type='constant', constant=constant,
                    mae=error, null_mae=[], permutation_p=np.nan, v_star=np.nan,
                    slope=np.nan, v_star_interval=[np.nan, np.nan], n_networks=len(rows), n_conditions=len(names))
    def model(x, midpoint, slope):
        return expit(slope*(x-midpoint))
    def fit(data, mapping):
        train = [r for r in data if r['dial'] == 'landmark']
        x = np.log([mapping[r['condition']] for r in train])
        y = np.array([r['plateau'] for r in train])
        p, _ = curve_fit(model, x, y, p0=(np.median(x), 1),
                         bounds=([-np.inf, 0], [np.inf, np.inf]), maxfev=20000)
        test = [r for r in data if r['dial'] == 'tint']
        error = np.mean([abs(r['plateau']-model(np.log(mapping[r['condition']]), *p)) for r in test]) if test else np.nan
        return p, float(error)
    rng = np.random.default_rng(seed)
    p, error = fit(rows, values)
    null = []
    for _ in range(permutations if any(r['dial'] == 'tint' for r in rows) else 0):
        shuffled = dict(zip(names, rng.permutation([values[n] for n in names])))
        null.append(fit(rows, shuffled)[1])
    mids = []
    for _ in range(bootstrap):
        sample = []
        for name in names:
            group = [r for r in rows if r['condition'] == name]
            sample.extend(group[i] for i in rng.integers(len(group), size=len(group)))
        mids.append(fit(sample, values)[0][0])
    min_log, max_log = np.log([min(values[r['condition']] for r in landmark),
                               max(values[r['condition']] for r in landmark)])
    identified = min_log < p[0] < max_log and min(condition_means) < .5 < max(condition_means)
    return dict(status='ok' if identified else 'unidentified_threshold', fit_type='logistic',
                mae=error, null_mae=null, permutation_p=(1+sum(e <= error for e in null))/(1+len(null)) if null else np.nan,
                v_star=float(np.exp(p[0])) if identified else np.nan,
                fitted_log_midpoint=float(p[0]), slope=float(p[1]),
                v_star_interval=np.exp(np.quantile(mids, [.025, .975])).tolist() if identified else [np.nan, np.nan],
                n_networks=len(rows), n_conditions=len(names))


def matched_pair(a, b, bootstrap=1000, seed=0):
    a, b = np.asarray(a), np.asarray(b)
    if not len(a) or not len(b) or not np.isfinite(np.r_[a, b]).all():
        raise ValueError('matched comparisons require finite per-network plateaus')
    rng = np.random.default_rng(seed)
    diffs = [rng.choice(a, len(a)).mean()-rng.choice(b, len(b)).mean() for _ in range(bootstrap)]
    # Exact rank distribution assumes no ties. Use permutation for ties.
    if len(np.unique(np.r_[a, b])) != len(a)+len(b):
        from scipy.stats import permutation_test
        p = permutation_test((a, b), lambda x, y: np.mean(x)-np.mean(y),
                             n_resamples=np.inf, alternative='two-sided').pvalue
        method = 'exact_permutation_mean'
    else:
        p = mannwhitneyu(a, b, alternative='two-sided', method='exact').pvalue
        method = 'exact_mann_whitney'
    return dict(difference=float(a.mean()-b.mean()), interval=np.quantile(diffs, [.025, .975]).tolist(),
                p=float(p), method=method, n_a=len(a), n_b=len(b))


def fit_development(steps, plateaus):
    x, y = np.asarray(steps, float), np.asarray(plateaus, float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    empty = dict(midpoint=np.nan, width=np.nan, status='no_transition')
    if len(x) < 6 or np.ptp(y) < 1e-6:
        return empty
    def curve(t, low, amplitude, midpoint, log_width):
        return low+amplitude*expit((t-midpoint)/np.exp(log_width))
    try:
        p, cov = curve_fit(curve, x, y, p0=(y.min(), np.ptp(y), np.median(x), np.log(np.ptp(x)/10)),
                           bounds=([-np.inf, 0, 0, np.log(1)],
                                   [np.inf, np.inf, np.inf, np.log(1e8)]), maxfev=20000)
    except (RuntimeError, ValueError):
        return empty | {'status': 'fit_failed'}
    status = 'ok' if x.min() < p[2] < x.max() and np.isfinite(cov).all() else 'censored'
    return dict(midpoint=float(p[2]), width=float(np.exp(p[3])), low=float(p[0]),
                amplitude=float(p[1]), status=status)


def summarize(summaries, values, permutations=1000, bootstrap=1000, seed=0, pairs=()):
    """Join enumerated v by setting; keep every failed/censored estimate in output."""
    mapping = {(v['condition']['name'], v['k']): v for v in values}
    final, development, controls = [], [], []
    groups = {}
    for row in summaries:
        if row.get('probe'):
            continue  # natural gaps define the confirmatory collapse
        key = (row['condition'], row['k'])
        if key in mapping:
            row = row | {name: mapping[key][name] for name in ('V', 'v')}
        if row.get('block') in ('capacity', 'unlearning', 'hidden_noise', 'signal'):
            controls.append(row)
            continue
        if row['step'] == 'final' and row.get('block', 'sweep') in ('sweep', 'horizon', 'size', 'truncation'):
            final.append(row)
        elif row['step'] != 'final' and row.get('block', 'sweep') == 'sweep':
            group = (row['condition'], row['seed'], row['k'], row['hidden_size'], row['trunc'])
            groups.setdefault(group, []).append(row)
    for key, group in groups.items():
        group.sort(key=lambda r: int(r['step']))
        fit = fit_development([int(r['step']) for r in group],
                              [r['plateau'] if r['status'] in ('ok', 'flat') else np.nan for r in group])
        development.append(dict(zip(('condition', 'seed', 'k', 'hidden_size', 'trunc'), key)) |
                           dict(v=group[0].get('v', np.nan), n_checkpoints=len(group), **fit))
    collapses = []
    settings = sorted({(r['k'], r['hidden_size'], r['trunc']) for r in final})
    for setting in settings:
        selected = [r for r in final if (r['k'], r['hidden_size'], r['trunc']) == setting and 'v' in r]
        try:
            result = collapse(selected, permutations, bootstrap, seed)
        except ValueError as error:
            result = dict(status='insufficient', reason=str(error))
        collapses.append(dict(setting=setting, **result))
    comparisons = []
    for a, b in pairs:
        for setting in settings:
            selected = [r for r in final if (r['k'], r['hidden_size'], r['trunc']) == setting
                        and r['status'] in ('ok', 'flat')]
            aa, bb = [[r for r in selected if r['condition'] == name] for name in (a, b)]
            if aa and bb:
                comparisons.append(dict(a=a, b=b, setting=setting, v_a=aa[0].get('v'), v_b=bb[0].get('v'),
                                        **matched_pair([r['plateau'] for r in aa], [r['plateau'] for r in bb], bootstrap, seed)))
    timing = []
    import statsmodels.api as sm
    for setting in settings:
        good = [r for r in development if (r['k'], r['hidden_size'], r['trunc']) == setting
                and r['status'] == 'ok' and r['v'] > 0 and np.isfinite(r['v'])]
        # Three conditions in the spec include a zero-value baseline. Do not invent
        # a slope interval if fewer than three positive values actually unfold.
        if len({r['v'] for r in good}) < 3:
            timing.append(dict(setting=setting, status='insufficient_positive_conditions', n=len(good)))
            continue
        x = sm.add_constant(np.log([r['v'] for r in good]))
        fit = sm.OLS(np.log([r['midpoint'] for r in good]), x).fit(cov_type='HC3')
        timing.append(dict(setting=setting, status='ok', slope=float(fit.params[1]),
                           interval=fit.conf_int()[1].tolist(), n=len(good)))
    return dict(networks=final, controls=controls, collapse=collapses, matched_pairs=comparisons,
                development=development, timing=timing)


def plot_retention(rows, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3.5), layout='constrained')
    for key, label in (('B', 'Ideal observer'), ('R', 'Network'), ('F', 'Memoryless')):
        ax.plot([r['lag'] for r in rows], [r[key] for r in rows], 'o-', label=label)
    ax.set(xlabel='Steps since last informative input', ylabel='Room accuracy')
    ax.legend(frameon=False)
    fig.savefig(output); plt.close(fig)


def plot_collapse(report, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(output) as pdf:
        for result in report['collapse']:
            setting = tuple(result['setting'])
            rows = [r for r in report['networks'] if (r['k'], r['hidden_size'], r['trunc']) == setting
                    and r.get('v', 0) > 0 and r['status'] in ('ok', 'flat')]
            fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout='constrained')
            for dial, marker in (('landmark', 'o'), ('tint', '^'), ('baseline', 's')):
                group = [r for r in rows if r['dial'] == dial]
                for ax, metric in zip(axes, ('plateau', 'tau')):
                    ax.scatter([r['v'] for r in group], [r[metric] for r in group], marker=marker, label=dial, alpha=.6)
            if result.get('fit_type') == 'logistic' and rows:
                xx = np.geomspace(min(r['v'] for r in rows), max(r['v'] for r in rows), 200)
                axes[0].plot(xx, expit(result['slope']*(np.log(xx)-result['fitted_log_midpoint'])), color='black')
            for ax, label in zip(axes, ('Retention plateau', 'Memory time constant (steps)')):
                ax.set(xscale='log', xlabel='Predictive value / baseline loss', ylabel=label)
            axes[0].legend(frameon=False)
            fig.suptitle(f'k={setting[0]}, hidden size={setting[1]}, truncation={setting[2]}')
            pdf.savefig(fig); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument('--checkpoint')
    source.add_argument('--summaries', nargs='+', help='per-checkpoint JSON files to aggregate')
    ap.add_argument('--out', required=True)
    ap.add_argument('--data', help='legacy float trajectory directory; otherwise fresh paths')
    ap.add_argument('--n-states', type=int, default=40000)
    ap.add_argument('--length', type=int, default=600)
    ap.add_argument('--max-mem-gb', type=float, default=2.)
    ap.add_argument('--seed', type=int, default=100000)
    ap.add_argument('--probe', action='store_true')
    ap.add_argument('--values', nargs='+', help='enumeration JSON files, with measured loss-floor normalization')
    ap.add_argument('--pair', nargs=2, action='append', default=[])
    ap.add_argument('--permutations', type=int, default=1000)
    ap.add_argument('--bootstrap', type=int, default=1000)
    ap.add_argument('--plot', action='store_true')
    ap.add_argument('--power-target', type=float, help='label-noise decoder check; use on the rotated positive control')
    a = ap.parse_args()
    if a.probe and a.data:
        ap.error('--probe requires generated paths; --data has no entry-triggered cue schedule')
    if a.summaries:
        if not a.values:
            ap.error('--summaries requires --values')
        values = [v for file in a.values for v in json.loads(Path(file).read_text())]
        report = summarize([json.loads(Path(file).read_text()) for file in a.summaries], values,
                           a.permutations, a.bootstrap, a.seed, a.pair)
        with Path(a.out).open('x') as f:
            json.dump(report, f, indent=2)
        if a.plot:
            plot_collapse(report, Path(a.out).with_suffix('.pdf'))
        return
    import torch
    torch.set_num_threads(2)
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    meta = ck['meta']
    config = meta.get('overfolding')
    if config is None:
        config = dict(name=meta.get('store', meta.get('mode', 'legacy')), mode=meta['mode'],
                      dial='tint' if meta.get('tint', 0.) else 'baseline',
                      hd_mode=meta.get('hd_mode', 'full'), epsilon=meta.get('tint', 0.),
                      q=float(meta.get('tint', 0.) > 0), sigma=meta.get('sigma', 0.))
    maze = Maze(Condition(**config))
    rows, summary = evaluate(a.checkpoint, maze, n_states=a.n_states, length=a.length,
                             seed=a.seed, data=a.data, probe=a.probe, max_mem_gb=a.max_mem_gb,
                             power_target=a.power_target)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    with out.with_suffix('.json').open('x') as f:
        json.dump(summary, f, indent=2)
    if a.plot:
        plot_retention(rows, out.with_suffix('.pdf'))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
