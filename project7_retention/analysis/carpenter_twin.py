#!/usr/bin/env python3
"""Carpenter et al. 2015 twin on existing networks: the between-compartment rate-map correlation across training
(registration: project7_retention/predictions/T_carpenter_twin.json). Design source: CITATION_PROVENANCE.md, entry
"History-dependent remapping and acquired distinctions: source check (added 2026-11-21)", Carpenter subsection.

Measure (Carpenter et al. 2015, Supplemental "Correlations": Pearson r of the firing rates in equivalent bins of the
two compartments' rate maps; bins unvisited in either compartment dropped):
  bins      twins.aligned_bins(world, 'room'): bin b of room A and of room B is one twin class of the `room` latent
            (same local cell); 36 bins per room at side 6. The corridor is excluded, as in the paper.
  rate map  heading-balanced: the rate of a cell is the mean of its per-heading mean activations
            (unit_battery.balanced; without the balance, heading-biased visits leak into the map).
  r         per unit, Pearson r over the bins visited in both rooms (twins.pearson_rows convention: 0 for a
            constant row, such units are excluded below).
  units     primary 'active': units whose peak over both rooms' maps is >= twins.MIN_ACTIVE (0.1) x the 95th
            percentile of unit peaks (rule v2 of twins.repetition_index) and whose map varies in both rooms.
            Secondary 'place': active units whose Skaggs information on the room bins exceeds the 95th percentile
            pooled over all units and N_SHUF circular shifts of the activity (each shift >= MIN_SHIFT steps) against
            cell and heading (the convention of unit_battery.classify, place score only).
  network   median r over the included units; also the mean, the floored repetition index (Spiers rule,
            twins.repetition_index, threshold 0.1) and a shuffled-unit null (unit a in room A against unit
            a + 1 in room B).
Paths: repchange.run_paths (random walk, key (bridge.HELDOUT_STREAM,), never a training stream), N_PATHS x T
steps from the world's own start; hidden states from repchange.hidden_many with torch seed 0.

Stages:
  planted   known-answer runs on synthetic populations over real world states (the tests in
            tests/project7_retention/test_carpenter_twin.py) and the oracle-posterior population of the two M6
            worlds (twins.model_rates 'bayes' units), written to <out>/planted.json
  measure   one JSON line per (network, checkpoint) to <out>/<tag>.jsonl; done lines are skipped
  summary   the registered verdict from the jsonl files

Peak memory per job: hidden states N_PATHS x (T - k) x 500 x 4 B (400 x 195 x 500 x 4 = 156 MB) for one checkpoint,
one shifted copy for the place null (156 MB), the per-(cell, heading) sums (154 x 4 x 500 x 8 = 2.5 MB), torch
about 0.4 GB: under 1 GB. One checkpoint at a time. Run with 4 BLAS threads and nice 19.

    python -m project7_retention.analysis.carpenter_twin planted --out DIR
    python -m project7_retention.analysis.carpenter_twin measure --experiment M6 --runs RUN [RUN ...] --tag T --out DIR
    python -m project7_retention.analysis.carpenter_twin summary --out DIR
"""
from __future__ import annotations

import argparse
import json
import os
import re
import resource
import time
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import numpy as np

from project7_retention.analysis import twins
from project7_retention.analysis.unit_battery import balanced, skaggs_tc

N_PATHS = 400
T = 200
N_SHUF = 100
MIN_SHIFT = 200
PCT = 95.0
REPO = Path(__file__).resolve().parents[2]


# ================================================================ measure on one population
def room_maps(H, states, world, bins):
    """(maps (U, 2, B) heading-balanced, NaN where a bin is unvisited; occupancy (2, B)) for flat H (n, U) at
    flat `states` (n,)."""
    cell = world.latents['position'].label[states]
    hd = world.pose[states, 2]
    C = world.latents['position'].K
    place, occ, _ = balanced(H, cell, hd, C)                     # (C, U), (C,)
    maps = np.stack([place[bins[k]].T for k in range(bins.shape[0])], 1)
    return maps, np.stack([occ[bins[k]] for k in range(bins.shape[0])])


def between_r(maps):
    """Per unit Pearson r between room A and room B over bins finite in both, and a validity mask (the map
    varies in both rooms over those bins)."""
    a, b = maps[:, 0], maps[:, 1]
    ok = np.isfinite(a).all(0) & np.isfinite(b).all(0)
    a, b = a[:, ok], b[:, ok]
    valid = (a.std(1) > 0) & (b.std(1) > 0)
    return twins.pearson_rows(a, b), valid, int(ok.sum())


def active_units(maps, valid, min_active=twins.MIN_ACTIVE):
    peak = np.nanmax(maps.reshape(maps.shape[0], -1), 1)
    ref = np.percentile(peak, 95)
    return valid & (peak >= min_active * ref) if ref > 0 else np.zeros_like(valid)


def place_units(H, states, world, bins, active, seed=0):
    """Active units whose Skaggs information on the room bins beats the pooled 95th percentile of N_SHUF
    circular shifts. H is shifted to be non-negative per unit, as unit_battery.classify does."""
    H = np.asarray(H, float)
    H = H - H.min(0)
    room = np.isin(world.latents['position'].label[states], bins.ravel())

    def score(X):
        m, occ = room_maps(X[room], states[room], world, bins)
        flat = m.reshape(m.shape[0], -1)
        o = occ.ravel()
        seen = np.isfinite(flat).all(0) & (o > 0)
        return skaggs_tc(flat[:, seen].T, o[seen] / o[seen].sum())
    obs = score(H)
    rng = np.random.default_rng(seed)
    null = [score(np.roll(H, int(s), axis=0)) for s in rng.integers(MIN_SHIFT, len(H) - MIN_SHIFT, size=N_SHUF)]
    thr = float(np.nanpercentile(np.concatenate(null), PCT))
    return active & (obs > thr), thr


def population_value(H, states, world, bins, place=True, seed=0):
    """The registered network value and its companions for flat hidden states H (n, U) at flat states (n,)."""
    inroom = np.isin(world.latents['position'].label[states], bins.ravel())
    maps, occ = room_maps(H[inroom], states[inroom], world, bins)
    r, valid, n_bins = between_r(maps)
    act = active_units(maps, valid)
    perm = np.roll(np.arange(maps.shape[0]), 1)
    shuf, vshuf, _ = between_r(np.stack([maps[:, 0], maps[perm, 1]], 1))
    out = dict(n_units=int(maps.shape[0]), n_bins=n_bins, n_valid=int(valid.sum()), n_active=int(act.sum()),
               median_r_active=float(np.median(r[act])) if act.any() else float('nan'),
               mean_r_active=float(r[act].mean()) if act.any() else float('nan'),
               median_r_valid=float(np.median(r[valid])) if valid.any() else float('nan'),
               median_r_shuffle_active=float(np.median(shuf[act & vshuf])) if (act & vshuf).any() else float('nan'),
               min_visits_per_bin=int(occ.min()), room_steps=int(inroom.sum()))
    filled = np.nan_to_num(maps)
    out['repetition_floored'] = twins.repetition_index(filled, twins.THRESHOLD)['ordered']
    if place:
        pl, thr = place_units(H, states, world, bins, act, seed)
        out.update(n_place=int(pl.sum()), place_threshold=thr,
                   median_r_place=float(np.median(r[pl])) if pl.any() else float('nan'))
    out['_r'] = r
    out['_active'] = act
    return out


# ================================================================ networks
def checkpoints(run: Path) -> list:
    steps = sorted(int(m.group(1)) for f in os.listdir(run) if (m := re.fullmatch(r'ckpt_(\d+)\.pt', f)))
    return steps


def measure_run(exp: str, run: Path, out_file: Path, done: set, beat=None):
    from project7_retention.analysis.audit import repchange as rc
    run = Path(run)
    core, _, cfg = rc.load_core(run, 0)
    world = rc.world_for(exp, cfg, REPO)
    bins = twins.aligned_bins(world, 'room')
    st, ac = rc.run_paths(world, cfg.get('policy', 'random_walk'), N_PATHS, T)
    steps = checkpoints(run) + (['final'] if (run / 'ckpt_final.pt').exists() else [])
    for step in steps:
        key = (str(run), str(step))
        if key in done:
            continue
        t0 = time.time()
        core, _, _ = rc.load_core(run, step)
        H = rc.hidden_many([core], world, st, ac, 0)[0]
        Tl = H.shape[1]
        S = st[:, :Tl].ravel()
        v = population_value(H.reshape(-1, H.shape[-1]), S, world, bins)
        v.pop('_r'), v.pop('_active')
        row = dict(experiment=exp, world=cfg['world'], spec_hash=world.spec_hash(), seed=int(cfg['seed']),
                   config_hash=cfg.get('config_hash'), run=str(run), step=step, n_paths=N_PATHS, T=T, **v,
                   seconds=round(time.time() - t0, 1),
                   peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        with open(out_file, 'a') as f:
            f.write(json.dumps(row) + '\n')
        del H, core
        if beat:
            beat(f'{run.name} {step}')


# ================================================================ planted
def synthetic_maps(world, bins, U, kind, rng, noise=0.05, mix=0.0):
    """(U, C) per-cell rates of a synthetic population: room A gets smooth random fields; room B gets the same
    fields ('local'), independent fields ('independent'), a mixture (1 - mix) local + mix independent ('drift'),
    or the same fields x gain + offset ('gain'). Cells outside the rooms get random rates."""
    C = world.latents['position'].K
    pos = np.array(world.latents['position'].values, float)
    B = bins.shape[1]
    xy = pos[bins[0]]

    def fields():
        c = xy[rng.integers(B, size=U)]
        w = rng.uniform(1.0, 2.5, size=U)
        d2 = ((xy[None, :, :] - c[:, None, :]) ** 2).sum(-1)
        return np.exp(-d2 / (2 * w[:, None] ** 2))
    fa = fields()
    if kind == 'local':
        fb = fa
    elif kind == 'independent':
        fb = fields()
    elif kind == 'drift':
        fb = (1 - mix) * fa + mix * fields()
    elif kind == 'gain':
        fb = fa * rng.uniform(0.3, 3.0, size=(U, 1)) + rng.uniform(0.0, 1.0, size=(U, 1))
    else:
        raise ValueError(kind)
    R = rng.uniform(0, 1, size=(U, C))
    R[:, bins[0]] = fa
    R[:, bins[1]] = fb
    return R


def synthetic_hidden(world, R, states, rng, noise=0.05):
    cell = world.latents['position'].label[states]
    return (R[:, cell].T + noise * rng.standard_normal((len(states), R.shape[0]))).astype(np.float32)


def oracle_population(world, n=200, T_=200, seed=0):
    """Bayes posterior units (one per cell, twins.model_rates) of the world under the random walk; the
    between-room r per unit on the aligned bins and the room bound inside the rooms."""
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import oracle
    from project7_retention.pomdp.calibrate import WALK
    bins = twins.aligned_bins(world, 'room')
    states, actions = world.sample_paths(RandomWalk(), n, T_, seed)
    obs = world.observe(states, actions, seed)
    res = oracle.run(world, WALK, states, obs, latents=['position', 'room'], ks=(1,), chunk=50)
    lab = world.latents['room'].label[states]
    inside = lab < 2
    bound = float(res['room']['bound'][inside].mean())
    cell = world.latents['position'].label
    C = world.latents['position'].K
    flat = cell[states].ravel()
    count = np.bincount(flat, minlength=C).astype(float)
    post = res['position']['post'].reshape(-1, C)
    rate = np.stack([np.bincount(flat, weights=post[:, j], minlength=C) for j in range(C)], 1) / np.maximum(count, 1)[:, None]
    units = bins[0]                                  # posterior units of room A's cells
    maps = np.stack([rate[bins[k]][:, units].T for k in range(2)], 1)
    r, valid, _ = between_r(maps)
    return dict(world=world.name, spec_hash=world.spec_hash(), n_paths=n, T=T_, seed=seed,
                room_bound_inside=bound, n_inside=int(inside.sum()), n_units=int(len(units)),
                n_valid=int(valid.sum()), median_r_valid=float(np.median(r[valid])) if valid.any() else float('nan'))


def stage_planted(a):
    from project7_retention.training import bridge
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = json.load(open(REPO / 'project7_retention' / 'predictions' / 'M6.json'))
    res = {}
    for tag in ('matched_junction', 'matched_none'):
        w = bridge.world_from_entry(d['entries'][tag]['document'])
        res[tag] = oracle_population(w)
        print(tag, res[tag], flush=True)
    rng = np.random.default_rng(0)
    w = bridge.world_from_entry(d['entries']['matched_junction']['document'])
    bins = twins.aligned_bins(w, 'room')
    from project7_retention.policies import RandomWalk
    st, _ = w.sample_paths(RandomWalk(), 100, T, 1)
    S = st.ravel()
    syn = {}
    for kind in ('local', 'independent', 'gain'):
        v = population_value(synthetic_hidden(w, synthetic_maps(w, bins, 200, kind, rng), S, rng), S, w, bins, place=False)
        syn[kind] = {k: v[k] for k in ('median_r_active', 'n_active', 'median_r_shuffle_active')}
    drift = []
    for i, mix in enumerate(np.linspace(0, 1, 20)):
        v = population_value(synthetic_hidden(w, synthetic_maps(w, bins, 200, 'drift', rng, mix=mix), S, rng), S, w,
                             bins, place=False)
        drift.append(v['median_r_active'])
    from scipy.stats import spearmanr
    syn['drift'] = dict(values=drift, spearman_rho=float(spearmanr(np.arange(20), drift).statistic))
    json.dump(dict(oracle_population=res, synthetic=syn), open(out / 'planted.json', 'w'), indent=1)
    print(json.dumps(syn, indent=1))


# ================================================================ summary (registered verdict)
def load_rows(out: Path):
    rows = []
    for f in sorted(out.glob('*.jsonl')):
        rows += [json.loads(x) for x in open(f)]
    return rows


def stage_summary(a):
    from scipy import stats
    out = Path(a.out)
    rows = load_rows(out)
    final = {}
    traj = {}
    for r in rows:
        key = (r['world'], r['seed'])
        if r['step'] == 'final':
            final[key] = r
        else:
            traj.setdefault(key, []).append((int(r['step']), r['median_r_active']))
    res = dict(per_network={}, verdict={})
    for key, t in sorted(traj.items()):
        t.sort()
        steps, vals = zip(*t)
        ok = np.isfinite(vals)
        rho = stats.spearmanr(np.array(steps)[ok], np.array(vals)[ok]).statistic if ok.sum() > 2 else float('nan')
        res['per_network'][f'{key[0]}_s{key[1]}'] = dict(steps=list(steps), median_r_active=list(vals),
                                                        spearman_rho=float(rho),
                                                        final=final.get(key, {}).get('median_r_active'))
    seeds = sorted({s for (w, s) in final if w == 'matched_junction'} & {s for (w, s) in final if w == 'matched_none'})
    if seeds:
        dj = np.array([final[('matched_junction', s)]['median_r_active'] for s in seeds])
        dn = np.array([final[('matched_none', s)]['median_r_active'] for s in seeds])
        diff = dj - dn
        n = len(diff)
        m, se = diff.mean(), diff.std(ddof=1) / np.sqrt(n) if n > 1 else float('nan')
        tq = stats.t.ppf(0.975, n - 1) if n > 1 else float('nan')
        walsh = [(diff[i] + diff[j]) / 2 for i in range(n) for j in range(i, n)]
        n_below = int((diff < 0).sum())
        res['verdict'] = dict(
            seeds=seeds, r_junction=dj.tolist(), r_none=dn.tolist(), diff=diff.tolist(), n_pairs=n,
            n_junction_below_none=n_below, sign_test_p_one_sided=float(stats.binomtest(n_below, n, 0.5,
                                                                                         alternative='greater').pvalue),
            mean_diff=float(m), mean_diff_ci95=[float(m - tq * se), float(m + tq * se)],
            hodges_lehmann=float(np.median(walsh)),
            rho_junction=[res['per_network'].get(f'matched_junction_s{s}', {}).get('spearman_rho') for s in seeds],
            rho_none=[res['per_network'].get(f'matched_none_s{s}', {}).get('spearman_rho') for s in seeds],
            primary_pass=bool(n_below == n == 5),
            rule='pass when r_junction < r_none at the final checkpoint in all 5 seed pairs (one-sided sign test p = 1/32)')
    json.dump(res, open(out / 'summary.json', 'w'), indent=1)
    print(json.dumps(res['verdict'], indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='stage', required=True)
    p = sub.add_parser('planted')
    p.add_argument('--out', required=True)
    p = sub.add_parser('measure')
    p.add_argument('--experiment', required=True)
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--tag', required=True)
    p.add_argument('--out', required=True)
    p = sub.add_parser('summary')
    p.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    if a.stage == 'planted':
        stage_planted(a)
    elif a.stage == 'measure':
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        f = out / f'{a.tag}.jsonl'
        done = {(r['run'], str(r['step'])) for r in (json.loads(x) for x in open(f))} if f.exists() else set()
        hb = out / f'{a.tag}.heartbeat'
        for run in a.runs:
            measure_run(a.experiment, Path(run), f, done,
                        beat=lambda s: hb.write_text(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) + ' ' + s))
        (out / f'DONE_{a.tag}').write_text('done\n')
    else:
        stage_summary(a)


if __name__ == '__main__':
    main()
