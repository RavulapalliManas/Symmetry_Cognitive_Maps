#!/usr/bin/env python3
"""Inheritance from initialisation (parent request, 22 Nov 2026, after the A3 counterexample to "must hold").
Candidate: training keeps latent codes the untrained network already carries and rarely builds a new one.

Outcome per network: final below-range status (timing_cohort amendment-1 indicator: below the detection limit, or
log10 S* below the lowest pooled clean-plant reference median; floor from all rows).
Predictor s0: the network's own step-0 code strength, raw log10 S*_0 (timing_strength.strength of the step-0 states
against themselves; stored as 'step0' by timing_clean and timing_cohort).
Cue family (fixed before computing): the oracle sense for Y3, Y3b2 and S2 worlds (floor, odour, wall, vision, touch);
A1, A2 and A3 each their own family. 8 levels; dummies against the first level in sorted order.
Models (logistic): M1 below ~ s0; M2 below ~ s0 + log2(1 + delay); M3 below ~ s0 + family; M0 below ~ family.
Intervals: Firth estimate and 95% profile penalised-likelihood interval of the s0 coefficient (not clustered); the
world-clustered Wald interval where the unpenalised fit exists (separation is recorded otherwise).
Stated before computing: inheritance predicts a negative s0 coefficient (a stronger step-0 code, less often below range).
Counts against inheritance: in M3 the Firth 95% interval of the s0 coefficient includes 0 (s0 adds nothing once family
is in the model). Also reported: the penalised likelihood-ratio of M3 against M0 (1 df), and the 2 x 2 table of step-0
above or below its limit against final in range or below range.
CLI: timing_inherit.py original --strength-rows DIR --clean-rows DIR --out FILE.json        (exploratory)
     timing_inherit.py cohort --rows DIR --out FILE.json                                     (amendment 4)
Peak memory: the per-network rows (a few hundred), under 0.2 GB.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np

from project7_retention.analysis.audit import timing as tm
from project7_retention.analysis.audit import timing_cohort as tco

PRED = Path('project7_retention/predictions')


def families() -> dict:
    out = {}
    for exp in ('Y3', 'Y3b2', 'S2'):
        for w, e in json.load(open(PRED / f'{exp}.json'))['entries'].items():
            out[w] = e['oracle'].get('sense')
    for exp in ('A1', 'A2', 'A3'):
        for w in json.load(open(PRED / f'{exp}.json'))['entries']:
            out[w] = exp
    return out


def _wald_cluster(y, X, worlds, j):
    import statsmodels.api as sm
    gid = {w: i for i, w in enumerate(sorted(set(worlds)))}
    try:
        fit = sm.GLM(y, X, family=sm.families.Binomial()).fit(cov_type='cluster',
                                                              cov_kwds=dict(groups=np.array([gid[w] for w in worlds])))
        ci = fit.conf_int()[j]
        if not np.isfinite(fit.params).all() or abs(fit.params[j]) > 50:
            return dict(note='unpenalised fit diverges (separation)')
        return dict(coef=float(fit.params[j]), ci95=[float(ci[0]), float(ci[1])])
    except Exception as e:
        return dict(note=f'not computable: {type(e).__name__}: {e}')


def inheritance(rows) -> dict:
    """rows: dict(world, experiment, real, planted, step0)."""
    P = tm.predictors()
    fam_of = families()
    below, d, x, worlds = tco._below_arrays(rows)
    meas = [r for r in rows if r['real']['S'] == r['real']['S']]
    s0 = np.array([tco._log(r['step0']['S_star']) for r in meas])
    s0_det = np.array([not r['step0']['below_limit'] for r in meas])
    ok = np.isfinite(s0)
    below, x, s0, s0_det = below[ok], x[ok], s0[ok], s0_det[ok]
    worlds = [w for w, k in zip(worlds, ok) if k]
    fam = [fam_of[w] for w in worlds]
    levels = sorted(set(fam))
    F = np.array([[f == lv for lv in levels[1:]] for f in fam], float)
    one = np.ones(len(s0))
    designs = dict(M1_s0=np.column_stack([one, s0]), M2_s0_delay=np.column_stack([one, s0, x]),
                   M3_s0_family=np.column_stack([one, s0, F]))
    out = dict(n=int(len(s0)), n_not_measurable_or_no_step0=int((~ok).sum() + len(rows) - len(meas)),
               n_worlds=len(set(worlds)), families=levels,
               family_counts={lv: dict(n=int(sum(f == lv for f in fam)),
                                       below=int(sum(b for b, f in zip(below, fam) if f == lv))) for lv in levels},
               table_step0_vs_final={'step0_above_limit': dict(final_in_range=int(((s0_det) & (below == 0)).sum()),
                                                               final_below=int(((s0_det) & (below == 1)).sum())),
                                     'step0_below_limit': dict(final_in_range=int(((~s0_det) & (below == 0)).sum()),
                                                               final_below=int(((~s0_det) & (below == 1)).sum()))},
               models={})
    for name, X in designs.items():
        b, ci = tco.firth_profile_ci(below.astype(float), X, j=1)
        out['models'][name] = dict(s0_firth=b, s0_profile_ci95=ci, s0_wald_cluster=_wald_cluster(below, X, worlds, 1))
        if name == 'M2_s0_delay':
            bd, cid = tco.firth_profile_ci(below.astype(float), X, j=2)
            out['models'][name].update(delay_firth=bd, delay_profile_ci95=cid)
    _, pl3 = tco.firth_fit(below.astype(float), designs['M3_s0_family'])
    _, pl0 = tco.firth_fit(below.astype(float), np.column_stack([one, F]))
    from scipy.stats import chi2
    lr = 2 * (pl3 - pl0)
    out['penalised_lr_s0_given_family'] = dict(lr=float(lr), p=float(chi2.sf(max(lr, 0), 1)))
    ci3 = out['models']['M3_s0_family']['s0_profile_ci95']
    out['outcome'] = ('against inheritance: s0 adds nothing once family is in the model (interval includes 0)'
                      if ci3[0] <= 0 <= ci3[1] else
                      'consistent with inheritance: a stronger step-0 code goes with less final below-range status '
                      'within family' if ci3[1] < 0 else
                      'opposite to inheritance: a stronger step-0 code goes with more final below-range status within family')
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='stage', required=True)
    s = sub.add_parser('original')
    s.add_argument('--strength-rows', type=Path, required=True)
    s.add_argument('--clean-rows', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    s = sub.add_parser('cohort')
    s.add_argument('--rows', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise FileExistsError(a.out)
    if a.stage == 'original':
        strength = [json.loads(l) for f in sorted(glob.glob(str(a.strength_rows / 'strength_*.jsonl'))) for l in open(f)]
        clean = {json.loads(l)['run']: json.loads(l) for f in sorted(glob.glob(str(a.clean_rows / 'clean_*.jsonl')))
                 for l in open(f)}
        rows = [dict(world=r['world'], experiment=r['experiment'], real=r['real'], planted=clean[r['run']]['planted'],
                     step0=clean[r['run']]['step0']) for r in strength if r['run'] in clean]
        res = dict(label='EXPLORATORY: original seeds; inheritance candidate proposed after the A3 counterexample '
                         '(parent, 22 Nov 2026)', result=inheritance(rows))
    else:
        tco.check_frozen()
        rows = [json.loads(l) for f in sorted(glob.glob(str(a.rows / 'strength_*.jsonl'))) for l in open(f)]
        res = dict(label='T_timing_endstate_cohort_amendment4 (secondary)', result=inheritance(rows))
    with open(a.out, 'x') as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps(res, default=float)[:3500])


if __name__ == '__main__':
    main()
