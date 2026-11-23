#!/usr/bin/env python3
"""The information sheet of one world (master spec Part 4.10), written before any training.

    sheet(world, n, T, seed, obs_batches)  -> dict
    write(doc, out)                         -> out/info_sheets/<spec_hash>.json (never overwritten)

The sheet is JSON only. The PDF of Part 4.10 is not built.

Contents, per world (one policy: the paper's random walk, `policies.RandomWalk`):

  distinctions   named: every registry latent. derived: `derived.derive` at windows m = 1 and
                 m = 4 (aliased pairs, h, bisimulation, the partition, the pair tables of every
                 named latent, the twin-pair check that the quotient test reads). The
                 predictively equivalent aliased pairs are counted there (h = -1).
  quantities     per distinction (named and derived_m1, derived_m4):
                   bound (oracle.run; the filter of derived.trace must give the same number),
                   within-twin bound and chance, mi_within and mi_total (nats), value per k,
                   delays at the payoff onsets of value[1] and value[5] under both lags
                   (named: the oracle's forward lags; derived: the retrospective lags of
                   derived.py; `side` and `last_room` get both), precision (named:
                   oracle.precision d' per channel; every latent: the fraction of steps whose
                   information field exceeds KL_EVENT per channel).
  fields         iota per channel and psi_k (k = 1 and the training horizon 5) mapped onto the
                 cells (mean over visits), and psi_5 against the primary lag.
  movement       action and turning frequencies, displacement per step, time near walls,
                 coverage over time, stop rate. Scan rate and home-base strength: not built.
  scene          not built (correlation length, predictable fraction, place discriminability,
                 contrast kurtosis, stability fraction).
  flags          information without value, value without information (thresholds below),
                 policy leakage, target leakage (cue channels declared as targets),
                 predictable fraction outside the band and a manipulation that moved a held
                 quantity: not built.

Thresholds (fixed before any training, recorded in every sheet):
  INFO_MIN       information is present when the mean within-twin bound minus the within-twin
                 chance, over steps whose twin class holds two or more values, is >= 0.01.
  VALUE_ABS_MIN  value is near zero when the mean V5 is <= 1e-12 (the oracle's payoff-event eps).
  VALUE_REL_MIN  secondary: V5 / V5(position) <= 1e-3, reported next to the primary flag.
  LEAK_MAX       policy leakage when the mean I(A_t; S_t | H_t) exceeds 1e-9 nats.

Peak memory: the oracle batch (pomdp_quantities.batch_size, bounded by --max-mem-gb) plus the
filter of derived.trace (chunk x N x 8 bytes per array, about 12 arrays, and the retrospective
filters, at most `max_rows` x N x 8 bytes; `max_rows` is set from --max-mem-gb), plus
oracle.precision (pairs x D x 8 bytes x 3: 0.74 GB for `position` in an 18 x 18 arena).

usage: info_sheet.py --factory project7_retention.pomdp.layouts:make --param family=rooms
           --param mode=translation --n 500 --T 200 --seed 0 --out DIR --tag rooms_translation
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project7_retention import provenance  # noqa: E402
from project7_retention.analysis.pomdp_quantities import batch_size, parse_value  # noqa: E402
from project7_retention.policies import RandomWalk  # noqa: E402
from project7_retention.pomdp import derived, oracle  # noqa: E402

KS = (1, 2, 4, 5, 8, 16)
HORIZON = 5                      # the training horizon of the networks
PAYOFF_KS = (1, HORIZON)
INFO_MIN = 0.01
VALUE_ABS_MIN = 1e-12
VALUE_REL_MIN = 1e-3
LEAK_MAX = 1e-9
RETRO_NAMED = ('side', 'last_room')   # named latents that also get the retrospective lags
LAG_BINS = 64
PRECISION_MAX_PAIRS = 10_000_000
NOT_BUILT = 'not built'
KEEP = ('bound', 'lag_moved', 'lag_discriminating', 'next_payoff')


def _jsonable(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return str(x)


def _mean(x, mask=None) -> dict:
    x = np.asarray(x, float)
    if mask is not None:
        x = x[mask]
    x = x[np.isfinite(x)]
    return dict(mean=float(x.mean()) if x.size else float('nan'), n=int(x.size))


# ---------------------------------------------------------------- oracle and filter, in batches
def _sub(obs, sl):
    return {k: v[sl] for k, v in obs.items()}


def compute(world, n, T, seed, obs_batches='quantities', max_mem_gb=2.0, ks=KS, d_max=derived.D_MAX,
            trace_chunk=16, timing=None, n_retro=None):
    """Derivation, oracle and filter for one world. obs_batches: 'quantities' observes paths in
    the batches of pomdp_quantities.py (so the named rows equal its tables, noise included);
    'single' observes all paths at once with batch 0, as lagged.quantities and
    matched.quantities do. n_retro: the retrospective lags and fields are computed on the first
    n_retro paths only (default all); every other quantity uses all n paths."""
    n_retro = n if n_retro is None else min(n, int(n_retro))
    timing = {} if timing is None else timing
    policy = RandomWalk()
    probs = policy.p[:world.A]
    if policy.p[world.A:].any():
        raise ValueError('the random walk takes an action the world does not have')
    t0 = time.time()
    d1 = derived.derive(world, probs, T, 1)
    d4 = derived.derive(world, probs, T, 4, alias1=d1.alias, named=False)
    inputs_cls = derived.bisimulation(world, probs, derived.emission_code(world, derived.channel_names(world, True)))
    timing['derive_s'] = round(time.time() - t0, 1)
    lats = {lat.name: lat for lat in (derived.derived_latent(d1, 'derived_m1'), derived.derived_latent(d4, 'derived_m4'))}
    W = derived.with_latents(world, lats)
    names = list(world.latents) + list(lats)
    states, actions = world.sample_paths(policy, n, T, seed)
    mem = max_mem_gb * 2 ** 30
    obatch = batch_size(world, T, ks, mem) if obs_batches == 'quantities' else n
    # memory: half the budget for one oracle batch; 15 % for the retrospective rows, which the
    # propagation step copies about three times. The first queue of 2026-11-19 used 1.0 and 0.5 and
    # peaked at 4.3 GB on the cue-lag worlds; neither share changes a number (paths are independent).
    run_batch = max(1, min(obatch, batch_size(W, T, ks, 0.5 * mem)))
    max_rows = int(max(300, 0.15 * mem // (8 * world.N)))
    parts, tparts = [], []
    t1 = time.time()
    for b, lo in enumerate(range(0, n, obatch)):
        osl = slice(lo, min(lo + obatch, n))
        obs = W.observe(states[osl], actions[osl], seed, batch=b if obs_batches == 'quantities' else 0)
        m = osl.stop - osl.start
        cuts = sorted({0, m} | set(range(0, m, run_batch)) | ({n_retro - lo} if 0 < n_retro - lo < m else set()))
        for rlo, rhi in zip(cuts[:-1], cuts[1:]):
            sl = slice(rlo, rhi)
            o = _sub(obs, sl)
            S = states[osl][sl]
            res = oracle.run(W, probs, S, o, latents=names, ks=ks, chunk=max(1, min(500, int(25e6 // (8 * W.N)))))
            onsets = {nm: oracle._onsets(res[nm], 1, 1e-12) for nm in lats}
            retro = lo + rlo < n_retro
            specs = {nm: derived.spec_of(W, nm, retro=retro and nm in RETRO_NAMED) for nm in world.latents}
            specs.update({nm: derived.spec_of(W, nm, retro=retro, field='retro' if retro else 'none') for nm in lats})
            tr = derived.trace(W, probs, S, o, specs, onsets, chunk=trace_chunk, d_max=d_max, max_rows=max_rows)
            parts.append({nm: {**{k: res[nm][k] for k in KEEP}, 'value': res[nm]['value'],
                               'lag_moved_eps': res[nm]['lag_moved_eps'], 'true': res[nm]['true']} for nm in names})
            tparts.append(tr)
            del res, o
        del obs
    timing['oracle_and_trace_s'] = round(time.time() - t1, 1)
    res = {nm: {**{k: np.concatenate([p[nm][k] for p in parts]) for k in KEEP + ('true',)},
                'value': {k: np.concatenate([p[nm]['value'][k] for p in parts]) for k in ks},
                'lag_moved_eps': {e: np.concatenate([p[nm]['lag_moved_eps'][e] for p in parts])
                                  for e in parts[0][nm]['lag_moved_eps']},
                'kl_eps': np.array(oracle.KL_EPS)} for nm in names}
    tr = {nm: {k: (np.concatenate([p['latents'][nm][k] for p in tparts]) if k != 'iota'
                   else {c: np.concatenate([p['latents'][nm]['iota'][c] for p in tparts]) for c in tparts[0]['channels']})
               for k in tparts[0]['latents'][nm]} for nm in names}
    stats = dict(max_rows=max(p['stats']['max_rows'] for p in tparts), cap_drops=sum(p['stats']['cap_drops'] for p in tparts),
                 chunk=tparts[0]['stats']['chunk'], max_rows_allowed=max_rows,
                 censored_steps={nm: sum(p['stats']['censored_steps'][nm] for p in tparts) for nm in names})
    leak = np.concatenate([p['leakage'] for p in tparts])
    return dict(world=W, base_world=world, probs=probs, policy=policy, states=states, actions=actions, d1=d1, d4=d4,
                inputs_rounds=inputs_cls, lats=lats, res=res, trace=tr, trace_stats=stats, leakage=leak,
                channels=tparts[0]['channels'], obs_batch=obatch, run_batch=run_batch, timing=timing, n_retro=n_retro)


# ---------------------------------------------------------------- summaries
def _retro_result(res, tr, name, k):
    """A result dict whose lags are the retrospective ones, for oracle.delay_table, on the first k
    paths (those with retrospective filters)."""
    r = {f: (v[:k] if isinstance(v, np.ndarray) and v.ndim == 2 else v) for f, v in res[name].items()}
    r['value'] = {kk: v[:k] for kk, v in res[name]['value'].items()}
    r['lag_moved'] = tr[name]['lag_primary'][:k]
    r['lag_moved_eps'] = {oracle.KL_EPS[0]: tr[name]['lag_primary'][:k]}
    r['lag_discriminating'] = tr[name]['lag_secondary'][:k]
    return {name: r}


def _delays(result, name) -> dict:
    out = {}
    for k in PAYOFF_KS:
        out[f'payoff_k{k}'] = dict(oracle.delay_table(result, name, k),
                                   lag_disagreement=oracle.lag_disagreement(result, name, k))
    return out


def _cells(world, states, field):
    """[col, row, n_visits, mean] per visited cell."""
    cell = world.pose[states][..., :2].reshape(-1, 2)
    v = np.asarray(field, float).reshape(-1)
    key = cell[:, 0].astype(np.int64) * 10_000 + cell[:, 1]
    u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    s = np.bincount(inv.ravel(), weights=v, minlength=len(u))
    return [[int(k // 10_000), int(k % 10_000), int(c), float(x / c)] for k, c, x in zip(u, cnt, s)]


def _by_lag(lag, field):
    lag = np.asarray(lag).reshape(-1)
    v = np.asarray(field, float).reshape(-1)
    out = []
    for lo, hi, lab in [(-2, -2, 'censored'), (-1, -1, 'none')] + [(i, i, str(i)) for i in range(LAG_BINS)] + \
                       [(LAG_BINS, 10 ** 9, f'>={LAG_BINS}')]:
        m = (lag >= lo) & (lag <= hi)
        if m.any():
            out.append([lab, int(m.sum()), float(v[m].mean())])
    return out


def summarise(c) -> dict:
    W, res, tr, states = c['world'], c['res'], c['trace'], c['states']
    named = list(c['base_world'].latents)
    quantities, fields = {}, {}
    for name in list(res):
        r, t = res[name], tr[name]
        lat = W.latents[name]
        derived_name = name in c['lats']
        twin = t['twin_step']
        q = dict(kind='derived' if derived_name else 'named', K=lat.K, dynamics=lat.dynamics,
                 bound=_mean(r['bound']), bound_filter=_mean(t['bound']),
                 bound_filter_max_abs_diff=float(np.abs(r['bound'] - t['bound']).max()) if not derived_name else None,
                 within_bound=_mean(t['within_bound'], twin), within_chance=_mean(t['within_chance'], twin),
                 mi_within=_mean(t['mi_within'], twin), mi_total=_mean(t['mi_total']),
                 n_twin_steps=int(twin.sum()),
                 value={str(k): _mean(v) for k, v in r['value'].items()})
        if derived_name:
            # the global-class bound of the filter is the derived bound; oracle.run scores the local label
            q['bound'] = q['bound_filter']
            q['bound_local_label_oracle'] = _mean(r['bound'])
            q['delay_retrospective'] = _delays(_retro_result(res, tr, name, c['n_retro']), name)
            q['delay_forward_oracle'] = dict(
                note='forward lags of oracle.run inside alias groups; -1 at every step by construction',
                n_steps_with_forward_event=int(((r['lag_moved'] == 0) | (r['lag_discriminating'] == 0)).sum()))
        else:
            q['delay'] = _delays(res, name)
            if name in RETRO_NAMED:
                q['delay_retrospective'] = _delays(_retro_result(res, tr, name, c['n_retro']), name)
                kr = c['n_retro']
                for lag, fw in (('primary', 'lag_moved'), ('secondary', 'lag_discriminating')):
                    a, f = t[f'lag_{lag}'][:kr], r[fw][:kr]
                    both = (a >= 0) & (f >= 0)
                    q[f'retro_vs_forward_{lag}'] = dict(n_both=int(both.sum()), n_paths=kr,
                                                        frac_equal=float((a[both] == f[both]).mean()) if both.any() else float('nan'),
                                                        n_retro_only=int(((a >= 0) & (f < 0)).sum()),
                                                        n_forward_only=int(((a < 0) & (f >= 0)).sum()))
        k = c['n_retro'] if derived_name else len(states)       # paths that carry the field
        frac = {ch: dict(all_steps=float((t['iota'][ch][:k] > derived.KL_EVENT).mean()),
                         twin_steps=float((t['iota'][ch][:k][twin[:k]] > derived.KL_EVENT).mean())
                         if twin[:k].any() else float('nan'), n_paths=k)
                for ch in c['channels']}
        q['precision'] = dict(frac_informative=frac, threshold_nats=derived.KL_EVENT,
                              field_rule='retrospective' if derived_name else 'forward')
        if derived_name:
            q['precision']['dprime'] = ('not defined at the aliased step: every input channel has equal means '
                                        'inside an alias group (d\' = 0 by construction)')
        else:
            lat = c['base_world'].latents[name]
            n_pairs = int(sum(m * (m - 1) // 2 for m in np.bincount(lat.base)))
            q['precision']['dprime'] = (oracle.precision(c['base_world'], name) if n_pairs <= PRECISION_MAX_PAIRS else
                                        f'not computed: {n_pairs} twin pairs exceed {PRECISION_MAX_PAIRS} '
                                        '(oracle.precision keeps 8 bytes per pair and channel)')
        retro_lag = derived_name or name in RETRO_NAMED
        kl = c['n_retro'] if retro_lag else len(states)
        lag_p = t['lag_primary'] if retro_lag else r['lag_moved']
        fields[name] = dict(
            iota={ch: _cells(W, states[:k], t['iota'][ch][:k]) for ch in c['channels']},
            iota_all=_cells(W, states[:k], t['iota_all'][:k]),
            n_paths_iota=k,
            psi={str(kk): _cells(W, states, r['value'][kk]) for kk in PAYOFF_KS},
            psi5_by_primary_lag=_by_lag(lag_p[:kl], r['value'][HORIZON][:kl]), n_paths_by_lag=kl,
            columns=dict(cells='[col, row, n_visits, mean]', by_lag='[lag, n_steps, mean]'),
            rule='retrospective (at the next payoff onset)' if derived_name else 'forward')
        quantities[name] = q
    return dict(quantities=quantities, fields=fields, named=named)


def flags(c, quantities) -> dict:
    W = c['base_world']
    pos_v5 = quantities['position']['value'][str(HORIZON)]['mean'] if 'position' in quantities else float('nan')
    per = {}
    for name, q in quantities.items():
        info = q['within_bound']['mean'] - q['within_chance']['mean'] if q['n_twin_steps'] else 0.0
        v5 = q['value'][str(HORIZON)]['mean']
        has_info = bool(np.isfinite(info) and info >= INFO_MIN)
        zero = bool(v5 <= VALUE_ABS_MIN)
        rel = v5 / pos_v5 if pos_v5 and np.isfinite(pos_v5) else float('nan')
        per[name] = dict(information=float(info), v5=float(v5), v5_over_position=float(rel),
                         information_without_value=has_info and zero,
                         value_without_information=(not has_info) and (not zero),
                         information_without_value_relative=has_info and bool(rel <= VALUE_REL_MIN),
                         value_without_information_relative=(not has_info) and bool(rel > VALUE_REL_MIN))
    leak = c['leakage']
    cues = {}
    for fam in ('matched', 'lagged'):
        if fam in W.params:
            cues = dict(family=fam, predict_cues=bool(W.params[fam].get('predict_cues')))
    return dict(per_distinction=per,
                policy_leakage=dict(flag=bool(leak.mean() > LEAK_MAX), mean_nats=float(leak.mean()),
                                    max_nats=float(leak.max()), n=int(leak.size),
                                    quantity='I(A_t; S_t | H_t), an upper bound on I(A_t; Y_t | H_t) for every hidden variable Y'),
                target_leakage=dict(flag=bool(cues.get('predict_cues', False)),
                                    predicted_channels=derived.channel_names(W),
                                    input_only_channels=sorted(set(derived.channel_names(W, True)) - set(derived.channel_names(W))),
                                    note='a flagged world is the declared secondary run of decision D2' if cues.get('predict_cues') else ''),
                predictable_fraction_outside_band=NOT_BUILT,
                manipulation_moved_held_quantity=NOT_BUILT,
                thresholds=dict(INFO_MIN=INFO_MIN, VALUE_ABS_MIN=VALUE_ABS_MIN, VALUE_REL_MIN=VALUE_REL_MIN,
                                LEAK_MAX=LEAK_MAX, horizon=HORIZON))


def movement(world, states, actions) -> dict:
    pose = world.pose
    T = actions.shape[1]
    cells = {(int(a), int(b)) for a, b in pose[:, :2]}
    cell_of = pose[states][..., :2]
    head = pose[states][..., 2]
    moved = (cell_of[:, 1:] != cell_of[:, :-1]).any(-1)
    turn = (head[:, 1:] - head[:, :-1]) % 4
    near = np.array([any((c + dc, r + dr) not in cells for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)))
                     for c, r in pose[:, :2]])
    key = cell_of[..., 0].astype(np.int64) * 10_000 + cell_of[..., 1]
    n_cells = len(cells)
    marks = [t for t in (10, 20, 50, 100, 200, 500, 1000) if t <= T]
    cov = {}
    for t in marks:
        cov[str(t)] = float(np.mean([len(np.unique(k[:t + 1])) for k in key]) / n_cells)
    return dict(actions={a: float((actions == i).mean()) for i, a in enumerate(world.actions)},
                displacement_per_step={'0': float(1 - moved.mean()), '1': float(moved.mean())},
                turning={'none': float((turn == 0).mean()), 'right': float((turn == 1).mean()),
                         'left': float((turn == 3).mean()), 'reverse': float((turn == 2).mean())},
                time_near_walls=float(near[states].mean()),
                coverage_over_time=dict(cells=n_cells, mean_fraction_visited_by_step=cov),
                stop_rate=float((actions == world.actions.index('stop')).mean()) if 'stop' in world.actions else float('nan'),
                scan_rate=NOT_BUILT, home_base_strength=NOT_BUILT, n_paths=int(states.shape[0]), T=int(T),
                units='one step = one action of the gridworld; one cell per forward move')


def _partition_doc(d, named=True) -> dict:
    return dict(m=d.m, settings=d.settings, pairs=d.pairs,
                bisimulation={k: v for k, v in d.bisim.items() if k != 'rounds'}, variants=d.variants,
                named_pair_tables=d.named if named else None)


def sheet(world, n, T, seed, obs_batches='quantities', max_mem_gb=2.0, d_max=derived.D_MAX, tag='',
          n_retro=None) -> dict:
    timing = {}
    t0 = time.time()
    c = compute(world, n, T, seed, obs_batches, max_mem_gb, d_max=d_max, timing=timing, n_retro=n_retro)
    s = summarise(c)
    fl = flags(c, s['quantities'])
    tp = derived.twin_pair_check(world, c['d1'], c['inputs_rounds']['rounds'][-1])
    tp4 = derived.twin_pair_check(world, c['d4'], c['inputs_rounds']['rounds'][-1])
    timing['total_s'] = round(time.time() - t0, 1)
    return dict(
        tag=tag, world=world.name, spec_hash=world.spec_hash(), params=world.params, N=world.N,
        policy=dict(name=c['policy'].name, probs=c['probs'].tolist()), n=n, T=T, seed=seed, ks=list(KS),
        obs_batches=obs_batches, obs_batch_size=c['obs_batch'], run_batch_size=c['run_batch'], n_retro=c['n_retro'],
        settings=dict(eps=derived.EPS, h_max=derived.H_MAX, n_proj=derived.N_PROJ, kl_event=derived.KL_EVENT,
                      tv_tol=derived.TV_TOL, d_max=d_max, converged=derived.CONVERGED, horizon=HORIZON),
        distinctions=dict(
            named={nm: dict(K=lat.K, values=list(map(str, lat.values)), dynamics=lat.dynamics, note=lat.note)
                   for nm, lat in world.latents.items()},
            derived=dict(m1=_partition_doc(c['d1']), m4=_partition_doc(c['d4'], named=False)),
            predictively_equivalent=dict(m1=c['d1'].pairs['n_equivalent'], m4=c['d4'].pairs['n_equivalent'],
                                         note='aliased pairs with no difference in predicted observations through h_max'),
            twin_pair_check=dict(m1=tp, m4=tp4)),
        quantities=s['quantities'], fields=s['fields'], movement=movement(world, c['states'], c['actions']),
        scene={k: NOT_BUILT for k in ('correlation_length', 'predictable_fraction', 'place_discriminability',
                                      'contrast_kurtosis', 'dark_light_balance', 'stability_fraction')},
        task_value=NOT_BUILT, flags=fl, trace_stats=c['trace_stats'], timing=timing, pdf=NOT_BUILT)


def write(doc, out) -> Path:
    path = Path(out).expanduser() / 'info_sheets' / f'{doc["spec_hash"]}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'x') as f:
        json.dump(doc, f, default=_jsonable, allow_nan=True)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--factory', required=True)
    ap.add_argument('--param', action='append', default=[], metavar='KEY=VALUE')
    ap.add_argument('--n', type=int, default=500)
    ap.add_argument('--T', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--obs-batches', choices=('quantities', 'single'), default='quantities')
    ap.add_argument('--max-mem-gb', type=float, default=2.0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag', required=True)
    a = ap.parse_args(argv)
    module, function = a.factory.split(':')
    params = dict((p.split('=', 1)[0], parse_value(p.split('=', 1)[1])) for p in a.param)
    world = getattr(importlib.import_module(module), function)(**params)
    doc = sheet(world, a.n, a.T, a.seed, a.obs_batches, a.max_mem_gb, tag=a.tag)
    doc['manifest'] = provenance.manifest(vars(a))
    doc['script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print(write(doc, a.out))


if __name__ == '__main__':
    main()
