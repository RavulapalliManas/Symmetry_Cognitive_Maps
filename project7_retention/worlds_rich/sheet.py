#!/usr/bin/env python3
"""Oracle sheet of the rich world's target distinctions, and the pair table that shows which rule terms differ.

Inputs: one or more oracle-quantities files of the trainer world, written by analysis/pomdp_quantities.py
(unchanged), each for a subset of the targets (the targets param), so that a large run can be split by memory:
    pomdp_quantities.py --factory project7_retention.worlds_rich.world:make_rich --param file=NAME
        --param sha256=SHA --param dprime=none [--param targets=...] --n 200 --T 200 --seed 0 --ks 1 5 --payoff-k 5
        --out DIR --tag TAG
Each file's world is rebuilt (make_rich with its params; its spec_hash must match) and must name the same export
file, sha256 and dprime. A target may appear in one file only. The energies use the world with all their targets.

Per target (the rule's terms, T_timing_fig456 and EXPERIMENT_LEDGER section 38):
  V1, V5            oracle value[1], value[5], mean over all (path, step)
  bound             oracle bound, mean over all (path, step)
  delay             secondary lag (lag_discriminating) at the payoff onsets of value[5] (payoff_k 5): mean and
                    median; also the primary lag (KL, 0.01 nats) and the value[1] onsets, reported beside it
  d'                oracle.precision of the vision channel between twin states: median over pairs with d' > 0
  input_energy      total variance of the vision columns as the network receives them (bridge.encode, noise
                    included), summed over dimensions: input_audit.column_stats total_var
  dist_energy       distinguishing-component energy: input_audit.column_stats cue_energy, the cross-fitted
                    residual class-mean energy per class of the target latent (repchange.latent_arrays,
                    path halves even / odd); also cue_vfrac and cue_dim
  dist_energy_exact the population value of dist_energy with every class kept (amendment, 22 Nov 2026, after
                    card_rooms_v2: at 200 paths over 19 rooms the sampled estimator kept 0 to 4 classes for the door
                    and mixed targets, so its value was not an estimate of anything). With noise-free views each twin
                    class is one state with one view, its residual class mean is +-(row_a - row_b) / 2, and the
                    estimator's limit is the mean over all twin pose pairs of |row_a - row_b|^2 / 4 (unweighted,
                    as the sampled estimator weights kept classes equally). Computed from the vision table; for a
                    noisy world it is the noise-free class-mean energy. The pair rules below use this column.
  G0                not computed here: it needs a network at initialisation (timing.g0_measures)
Held-out paths for the energies: bridge.paths(world, n, T, (HELDOUT_STREAM,)), encoded with obs_seed
HELDOUT_STREAM in batches of 50, as input_audit.py does.

Pair rules, fixed in this file before any sheet was computed (22 Nov 2026):
  matched    ratio of the larger to the smaller value <= MATCH (1.25); for the delay the ratio is taken on
             1 + delay (the scale log2(1 + delay) of the registered tests)
  different  that ratio >= DIFFER (2.0)
  kind A     dist_energy_exact matched (dist_energy until the amendment above), and V5 or delay different: "matched energy, different delay or value"
  kind B     delay matched, and dist_energy different: "matched delay, different energy"
All pairs are listed with their ratios; a pair can be of both kinds or of neither.
Within one world every target has the same input energy, so input energy is matched in every pair by design.

Peak memory: the encoded vision of n x (T + 1) steps as float64, n = 200: 200 x 201 x 960 x 8 = 309 MB, plus
np.unique's sorted copy in column_stats (about the same): under 1 GB.

CLI: sheet.py --quantities FILE.json [FILE.json ...] --n 200 --T 200 --out DIR --tag TAG   (refuses to overwrite)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import resource
from pathlib import Path

import numpy as np

MATCH, DIFFER = 1.25, 2.0


def ratio(a: float, b: float) -> float:
    lo, hi = sorted((float(a), float(b)))
    return hi / lo if lo > 0 else float('inf')


def energies(world, names, n: int, T: int) -> dict:
    from project7_retention.analysis.audit import input_audit as ia
    from project7_retention.analysis.audit import repchange as rc
    from project7_retention.training import bridge
    lay = bridge.layout(world)
    if [c.name for c in lay.obs] != ['vision'] or lay.obs[0].kind != 'float':
        raise ValueError(f'expected one float vision block, got {lay.describe()["obs"]}')
    st, ac = bridge.paths(world, n, T, (bridge.HELDOUT_STREAM,))
    parts = [bridge.encode(world, lay, st[lo:lo + 50], ac[lo:lo + 50], bridge.HELDOUT_STREAM, b)['extra']
             for b, lo in enumerate(range(0, n, 50))]
    X = np.concatenate(parts)[:, :T].reshape(-1, lay.obs_dim).astype(np.float64)
    S = st[:, :T].ravel()
    path = np.repeat(np.arange(n), T)
    out = {}
    for name in names:
        cls, g, nc = rc.latent_arrays(world, name, S)
        out[name] = ia.column_stats(X, cls, g, path, nc)
    return out


def exact_energy(world, name) -> tuple:
    """(mean over twin pose pairs of |mean_a - mean_b|^2 / 4 of the vision table, number of pairs)."""
    lat, m = world.latents[name], world.channels['vision'].mean()
    order = np.lexsort((lat.label, lat.base))
    b = lat.base[order]
    first = np.flatnonzero(np.r_[True, b[1:] != b[:-1]])
    size = np.diff(np.r_[first, len(b)])
    pairs = first[size == 2]
    if np.any(size > 2):
        raise ValueError(f'{name}: a twin class with more than two states')
    s0, s1 = order[pairs], order[pairs + 1]
    return float((((m[s0] - m[s1]) ** 2).sum(1) / 4).mean()), int(len(pairs))


def sheet(qfiles, n: int, T: int) -> dict:
    from project7_retention.worlds_rich.world import make_rich
    qs, owner = [], {}
    for qfile in qfiles:
        q = json.loads(Path(qfile).read_text())
        p = dict(q['params'])
        p.pop('family')
        w = make_rich(**p)
        if w.spec_hash() != q['spec_hash']:
            raise ValueError(f'{qfile}: spec_hash {q["spec_hash"]} differs from the rebuilt world {w.spec_hash()}')
        for name in p['targets']:
            if name in owner:
                raise ValueError(f'{name} appears in {owner[name]} and {qfile}')
            owner[name] = len(qs)
        qs.append((qfile, q, p))
        del w
    base = {k: v for k, v in qs[0][2].items() if k != 'targets'}
    if any({k: v for k, v in p.items() if k != 'targets'} != base for _, _, p in qs):
        raise ValueError('the quantities files describe different exports or noise levels')
    names = list(owner)
    world = make_rich(**dict(base, targets=names))
    en = energies(world, names, n, T)
    rows = []
    for name in names:
        qfile, q, _ = qs[owner[name]]
        s, e = q['latents'][name], en[name]
        dk5 = s['delay_payoff_k5']
        rows.append(dict(
            target=name, rooms=world.latents[name].values, oracle_paths=q['n_paths'],
            V1=s['value']['1']['mean'], V5=s['value']['5']['mean'],
            bound=s['bound']['mean'], maxpost=s['maxpost']['mean'],
            delay_mean=dk5['discriminating']['mean'], delay_median=dk5['discriminating']['median'],
            delay_n=dk5['discriminating']['n'], delay_n_onsets=dk5['discriminating']['n_onsets'],
            delay_primary_mean=dk5['moved']['mean'], delay_primary_median=dk5['moved']['median'],
            delay_k1_mean=s['delay']['discriminating']['mean'], delay_k1_median=s['delay']['discriminating']['median'],
            dprime_median=s['precision']['vision']['median_positive'],
            dprime_frac_positive=s['precision']['vision']['frac_positive'],
            input_energy=e['total_var'], dist_energy=e.get('cue_energy', float('nan')),
            dist_vfrac=e.get('cue_vfrac', float('nan')), dist_dim=e.get('cue_dim', float('nan')),
            dist_classes=e.get('n_classes', 0), dist_energy_exact=exact_energy(world, name)[0],
            dist_pairs=exact_energy(world, name)[1], G0='not computed'))
    by = {r['target']: r for r in rows}
    pairs = []
    for a, b in itertools.combinations(names, 2):
        ra, rb = by[a], by[b]
        re = ratio(ra['dist_energy_exact'], rb['dist_energy_exact'])
        rv = ratio(ra['V5'], rb['V5'])
        rd = ratio(1 + ra['delay_mean'], 1 + rb['delay_mean'])
        kinds = []
        if re <= MATCH and (rv >= DIFFER or rd >= DIFFER):
            kinds.append('A: matched energy, different delay or value')
        if rd <= MATCH and re >= DIFFER:
            kinds.append('B: matched delay, different energy')
        pairs.append(dict(a=a, b=b, energy_ratio=re, energy_ratio_sampled=ratio(ra['dist_energy'], rb['dist_energy']),
                          V5_ratio=rv, delay_ratio_1p=rd,
                          bound_diff=abs(ra['bound'] - rb['bound']), kinds=kinds))
    return dict(quantities={str(f): dict(sha256=hashlib.sha256(Path(f).read_bytes()).hexdigest(), spec_hash=q['spec_hash'],
                                         params=q['params'], n_paths=q['n_paths'], T=q['T']) for f, q, _ in qs},
                energy_world_spec_hash=world.spec_hash(),
                energy_paths=n, energy_T=T, rules=dict(MATCH=MATCH, DIFFER=DIFFER), targets=rows, pairs=pairs,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--quantities', type=Path, nargs='+', required=True)
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--T', type=int, default=200)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--tag', required=True)
    a = ap.parse_args(argv)
    files = [a.out / f'{a.tag}.json', a.out / f'{a.tag}.csv', a.out / f'{a.tag}_pairs.csv']
    if any(f.exists() for f in files):
        raise FileExistsError(f'{files}: a sheet is never overwritten')
    doc = sheet(a.quantities, a.n, a.T)
    a.out.mkdir(parents=True, exist_ok=True)
    with open(files[0], 'x') as f:
        json.dump(doc, f, indent=1, default=str)
    for path, rows in ((files[1], doc['targets']), (files[2], doc['pairs'])):
        with open(path, 'x', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    for r in doc['targets']:
        print({k: (f'{v:.4g}' if isinstance(v, float) else v) for k, v in r.items()})
    for r in doc['pairs']:
        print({k: (f'{v:.3g}' if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == '__main__':
    main()
