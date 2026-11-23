#!/usr/bin/env python3
"""Does current-input visibility of the latent predict final in-range status across worlds? (parent, 22 Nov 2026;
exploratory on the original seeds; a candidate for T_timing_endstate_cohort amendment 6.) Rules fixed before the
full-path readouts were computed; the reduced-path readouts of A2 and Y3 wall had already been reported.

Predictor per world: the input-only k = 1 readout of the latent from the current observation columns (input_control.py
--ks 1 --full-paths --variants obs): detected (S >= L, S > 0) and log10 S* (S* = max(S, L)).
Outcome per world: the fraction of networks in the calibrated range (timing_cohort amendment-1 indicator, floor from all
rows of the analysis set).
Counts against (fixed before computing):
  1. world-level Spearman rho of input log10 S* against the in-range fraction <= 0, or one-sided permutation p >= 0.05
     (20,000 permutations, seed 0);
  2. the pair: the input readout does not separate A2 from Y3/Y3b2 wall when their world-level input log10 S* ranges
     overlap (max over wall worlds >= min over A2 worlds);
  3. reported counterexamples: worlds whose input readout is not detected but >= 80% of networks end in range, and worlds
     whose input readout is detected but no network ends in range.
Also reported: the per-family table (sense families of timing_inherit.families), and the mean in-range fraction of
detected against undetected worlds with a one-sided permutation p.
CLI: input_link.py original --input FILES --strength-rows DIR --clean-rows DIR --out FILE.json
     input_link.py cohort --input FILES --rows DIR --out FILE.json
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from project7_retention.analysis.audit import timing as tm
from project7_retention.analysis.audit import timing_cohort as tco
from project7_retention.analysis.audit import timing_inherit as ti

N_PERM = 20_000


def link(rows, inp) -> dict:
    from scipy.stats import spearmanr
    P = tm.predictors()
    fam = ti.families()
    below, _, _, w = tco._below_arrays(rows)
    w = np.array(w)
    inr = 1 - below
    wl = sorted(v for v in set(w) if v in inp)
    s = {v: inp[v]['input']['obs_k1'] for v in wl}
    det = np.array([bool(not s[v]['below_limit'] and s[v]['S'] > 0) for v in wl])
    xs = np.array([tco._log(s[v]['S_star']) for v in wl])
    iw = np.array([inr[w == v].mean() for v in wl])
    rho = float(spearmanr(xs, iw)[0])
    rng = np.random.default_rng(0)
    null = np.array([spearmanr(rng.permutation(xs), iw)[0] for _ in range(N_PERM)])
    p = float((np.sum(null >= rho - 1e-12) + 1) / (N_PERM + 1))
    diff = float(iw[det].mean() - iw[~det].mean()) if det.any() and (~det).any() else float('nan')
    nd = [float(iw[k].mean() - iw[~k].mean()) for k in (rng.permutation(det) for _ in range(N_PERM))] if det.any() and (~det).any() else []
    p_det = float((np.sum(np.array(nd) >= diff - 1e-12) + 1) / (len(nd) + 1)) if nd else float('nan')
    a2 = [i for i, v in enumerate(wl) if fam[v] == 'A2']
    wall = [i for i, v in enumerate(wl) if fam[v] == 'wall' and inp[v]['experiment'] in ('Y3', 'Y3b2')]
    pair = dict(A2=dict(n_worlds=len(a2), input_log10_S_star=[round(float(xs[i]), 3) for i in a2],
                        detected=int(det[a2].sum()), in_range_fraction=[round(float(iw[i]), 2) for i in a2]),
                wall=dict(n_worlds=len(wall), input_log10_S_star=[round(float(xs[i]), 3) for i in wall],
                          detected=int(det[wall].sum()), in_range_fraction=[round(float(iw[i]), 2) for i in wall]))
    if a2 and wall:
        pair['overlap'] = bool(xs[wall].max() >= xs[a2].min())
        pair['gap_log10'] = float(xs[a2].min() - xs[wall].max())
        pair['separates'] = not pair['overlap']
    table = {}
    for f in sorted({fam[v] for v in wl}):
        k = [i for i, v in enumerate(wl) if fam[v] == f]
        table[f] = dict(n_worlds=len(k), input_detected=int(det[k].sum()),
                        input_log10_S_star_range=[round(float(xs[k].min()), 2), round(float(xs[k].max()), 2)],
                        in_range_networks=int(sum(inr[w == wl[i]].sum() for i in k)),
                        networks=int(sum((w == wl[i]).sum() for i in k)))
    counter = dict(undetected_but_in_range=[wl[i] for i in range(len(wl)) if not det[i] and iw[i] >= 0.8],
                   detected_but_none_in_range=[wl[i] for i in range(len(wl)) if det[i] and iw[i] == 0])
    against = []
    if rho <= 0 or p >= 0.05:
        against.append('world-level relation absent (criterion 1)')
    if pair.get('overlap'):
        against.append('does not separate A2 from Y3 wall (criterion 2)')
    return dict(n_worlds=len(wl), n_networks=int(np.isin(w, wl).sum()),
                world_table={v: dict(family=fam[v], experiment=inp[v]['experiment'], delay=P[v]['delay'],
                                     input_log10_S_star=float(xs[i]), input_detected=bool(det[i]),
                                     in_range_fraction=float(iw[i]), n_paths=inp[v]['n_paths']) for i, v in enumerate(wl)},
                family_table=table, spearman=dict(rho=rho, p_one_sided_perm=p, n_worlds=len(wl)),
                detected_vs_not=dict(n_detected=int(det.sum()), n_undetected=int((~det).sum()), mean_diff=diff,
                                     p_one_sided_perm=p_det),
                pair_A2_vs_wall=pair, counterexamples=counter,
                verdict=('against: ' + '; '.join(against)) if against else 'not against on criteria 1 and 2')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='stage', required=True)
    s = sub.add_parser('original')
    s.add_argument('--input', nargs='+', type=Path, required=True)
    s.add_argument('--strength-rows', type=Path, required=True)
    s.add_argument('--clean-rows', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    s = sub.add_parser('cohort')
    s.add_argument('--input', nargs='+', type=Path, required=True)
    s.add_argument('--rows', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    inp = {json.loads(l)['world']: json.loads(l) for f in a.input for l in open(f)}
    if a.stage == 'original':
        strength = [json.loads(l) for f in sorted(glob.glob(str(a.strength_rows / 'strength_*.jsonl'))) for l in open(f)]
        clean = {json.loads(l)['run']: json.loads(l) for f in glob.glob(str(a.clean_rows / 'clean_*.jsonl')) for l in open(f)}
        rows = [dict(world=r['world'], experiment=r['experiment'], real=r['real'], planted=clean[r['run']]['planted'])
                for r in strength if r['run'] in clean]
        res = dict(label='EXPLORATORY: original seeds (input visibility after the value-frequency result)', result=link(rows, inp))
    else:
        tco.check_frozen()
        rows = [json.loads(l) for f in sorted(glob.glob(str(a.rows / 'strength_*.jsonl'))) for l in open(f)]
        res = dict(label='T_timing_endstate_cohort amendment 6', result=link(rows, inp))
    with open(a.out, 'x') as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps({k: v for k, v in res['result'].items() if k != 'world_table'}, indent=1, default=float))


if __name__ == '__main__':
    main()
