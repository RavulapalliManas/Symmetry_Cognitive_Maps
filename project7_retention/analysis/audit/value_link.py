#!/usr/bin/env python3
"""Does a predictive map keep a distinction in proportion to how often it changes predicted observations? (parent,
ledger "Test 3 scored", 22 Nov 2026; T_timing_endstate_cohort amendment 5 on the cohort, exploratory on the original
seeds). Rules fixed before any value-frequency number was computed.

Predictor per world: x = log10 frac5 (value_frac.py: fraction of steps with oracle V_5 > 1e-12; a world with frac5 = 0
takes 1 / steps). Beside it: log10 mag5 (conditional magnitude) and log10 V1 (the registered "value" predictor, mean V_1).
Outcomes: per network final log10 S* (timing_strength S* = max(S, L): left-censored at the detection limit) and in-range
status (timing_cohort amendment-1 indicator, floor from all rows of the analysis set); per world the median log10 S* and
the in-range fraction.
Primary: world-level Spearman rho of x against the world median log10 S*; one-sided permutation p over worlds (20,000,
seed 0), predicted rho > 0. Beside it: network-level OLS log10 S* ~ x with world-clustered SE (slope and 95% CI), and the
Spearman of x against the world in-range fraction.
Secondary: network-level OLS log10 S* ~ x + cue family (timing_inherit.families), world-clustered SE. Counts against the
candidate: the 95% interval of the x coefficient includes 0 once family is in. Not informative: family explains more
than 90% of the world-level variance of x (R^2 of x on family dummies), reported instead of "against".
Also reported: OLS log10 S* ~ x + log10 mag5 (frequency against magnitude), and the Spearman of log10 V1.
Amendment 5 (written after the exploratory original-seed result; T_timing_endstate_cohort_amendment5.json):
  primary_inrange  world-level Spearman of x against the world in-range fraction; one-sided permutation p (20,000, seed 0).
                   Reason: S* = max(S, L) gives a below-limit network its detection limit, which is high in S2 (the
                   lowest-frequency worlds); on the original seeds this alone turned the family-adjusted S* slope negative.
  above_limit      the S* regressions over above-limit networks only (S >= L, S > 0).
  family2          family = experiment x sense (S2 its own family), beside the sense coding; the guard applies to each.
  matched_check    descriptive: worlds of different families with frac5 within 0.05 of each other and their in-range
                   fractions (a frequency account predicts similar fractions).
CLI: value_link.py original --vfrac FILES --strength-rows DIR --clean-rows DIR --out FILE.json   (exploratory)
     value_link.py cohort --vfrac FILES --rows DIR --out FILE.json                               (amendment 5)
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
from project7_retention.analysis.audit import timing_inherit as ti

N_PERM = 20_000
R2_GUARD = 0.9


def link(rows, vfrac) -> dict:
    """rows: dict(world, experiment, real, planted); vfrac: world -> value_frac row."""
    import statsmodels.api as sm
    from scipy.stats import spearmanr
    P = tm.predictors()
    fam_of = ti.families()
    below, _, _, worlds_m = tco._below_arrays(rows)
    meas = [r for r in rows if r['real']['S'] == r['real']['S']]
    use = [i for i, r in enumerate(meas) if r['world'] in vfrac]
    y = np.array([tco._log(meas[i]['real']['S_star']) for i in use])
    inr = 1 - below[use]
    w = np.array([meas[i]['world'] for i in use])
    lx = {wv: math.log10(max(vfrac[wv]['frac5'], 1 / vfrac[wv]['steps'])) for wv in set(w)}
    lm = {wv: math.log10(vfrac[wv]['mag5']) if vfrac[wv]['mag5'] > 0 else float('nan') for wv in set(w)}
    x = np.array([lx[v] for v in w])
    wl = sorted(set(w))
    xw = np.array([lx[v] for v in wl])
    yw = np.array([np.median(y[w == v]) for v in wl])
    iw = np.array([inr[w == v].mean() for v in wl])
    rho = float(spearmanr(xw, yw)[0])
    rng = np.random.default_rng(0)
    null = np.array([spearmanr(rng.permutation(xw), yw)[0] for _ in range(N_PERM)])
    gid = np.array([wl.index(v) for v in w])

    def ols(X):
        f = sm.OLS(y, sm.add_constant(X)).fit(cov_type='cluster', cov_kwds=dict(groups=gid))
        ci = f.conf_int()[1]
        return dict(coef=float(f.params[1]), ci95=[float(ci[0]), float(ci[1])], n=int(len(y)), clusters=len(wl))
    fams = sorted({fam_of[v] for v in wl})
    Fw = np.array([[fam_of[v] == f for f in fams[1:]] for v in wl], float)
    Fn = np.array([[fam_of[v] == f for f in fams[1:]] for v in w], float)
    A = np.column_stack([np.ones(len(wl)), Fw])
    res_x = xw - A @ np.linalg.lstsq(A, xw, rcond=None)[0]
    r2 = float(1 - res_x.var() / xw.var()) if xw.var() > 0 else float('nan')
    sec = ols(np.column_stack([x, Fn]))
    if r2 > R2_GUARD:
        verdict = f'not informative: family explains {r2:.3f} of the world-level variance of log10 frac5'
    elif sec['ci95'][0] <= 0 <= sec['ci95'][1]:
        verdict = 'against the candidate: no relation once family is in the model'
    else:
        verdict = 'frac5 relates to final strength within family' + (' (positive)' if sec['coef'] > 0 else ' (negative)')
    v1w = np.array([math.log10(P[v]['value']) if P.get(v, {}).get('value') else float('nan') for v in wl])
    ok = np.isfinite(v1w)
    mag_ok = np.isfinite([lm[v] for v in w])
    out = dict(n_networks=int(len(y)), n_worlds=len(wl), families=fams,
               world_table={v: dict(family=fam_of[v], delay=P[v]['delay'], frac5=vfrac[v]['frac5'], mag5=vfrac[v]['mag5'],
                                    V1=P[v]['value'], median_log10_S=float(yw[i]), in_range_fraction=float(iw[i]),
                                    n=int((w == v).sum())) for i, v in enumerate(wl)},
               primary=dict(spearman_rho=rho, p_one_sided_perm=float((np.sum(null >= rho - 1e-12) + 1) / (N_PERM + 1)),
                            n_worlds=len(wl)),
               ols_network=ols(x[:, None]),
               spearman_in_range_fraction=float(spearmanr(xw, iw)[0]),
               secondary_family=dict(sec, family_r2_of_x=r2, verdict=verdict),
               frequency_vs_magnitude=(ols(np.column_stack([x[mag_ok], np.array([lm[v] for v in w])[mag_ok]]))
                                       if mag_ok.all() else dict(note='a world has mag5 = 0')),
               spearman_log10_V1=float(spearmanr(xw[ok], yw[ok])[0]) if ok.sum() > 2 else None,
               spearman_frac5_vs_V1=float(spearmanr(xw[ok], v1w[ok])[0]) if ok.sum() > 2 else None)
    if mag_ok.all():
        out['frequency_vs_magnitude']['mag_coef_note'] = 'coef and ci95 are of log10 frac5 with log10 mag5 in the model'
    # amendment 5 additions
    rho_i = float(spearmanr(xw, iw)[0])
    null_i = np.array([spearmanr(rng.permutation(xw), iw)[0] for _ in range(N_PERM)])
    out['primary_inrange'] = dict(spearman_rho=rho_i, p_one_sided_perm=float((np.sum(null_i >= rho_i - 1e-12) + 1) / (N_PERM + 1)),
                                  n_worlds=len(wl), confirmed=bool(rho_i > 0 and (np.sum(null_i >= rho_i - 1e-12) + 1) / (N_PERM + 1) < 0.05))
    det = np.array([not meas[i]['real']['below_limit'] and meas[i]['real']['S'] > 0 for i in use])

    def ols_k(k, X):
        g_ = np.array([sorted(set(w[k])).index(v) for v in w[k]])
        f = sm.OLS(y[k], sm.add_constant(X[k])).fit(cov_type='cluster', cov_kwds=dict(groups=g_))
        ci = f.conf_int()[1]
        return dict(coef=float(f.params[1]), ci95=[float(ci[0]), float(ci[1])], n=int(k.sum()), clusters=len(set(w[k])))
    exp_of = {meas[i]['world']: meas[i]['experiment'] for i in use}
    fam2 = {v: (exp_of[v] + ':' + fam_of[v]) if exp_of[v] in ('Y3', 'Y3b2', 'S2') else fam_of[v] for v in wl}
    fams2 = sorted(set(fam2.values()))
    F2w = np.array([[fam2[v] == f for f in fams2[1:]] for v in wl], float)
    F2n = np.array([[fam2[v] == f for f in fams2[1:]] for v in w], float)
    A2 = np.column_stack([np.ones(len(wl)), F2w])
    r2b = float(1 - (xw - A2 @ np.linalg.lstsq(A2, xw, rcond=None)[0]).var() / xw.var()) if xw.var() > 0 else float('nan')

    def verdict_of(sec_, r2_):
        if r2_ > R2_GUARD:
            return f'not informative: family explains {r2_:.3f} of the world-level variance of log10 frac5'
        if sec_['ci95'][0] <= 0 <= sec_['ci95'][1]:
            return 'against the candidate: no relation once family is in the model'
        return 'frac5 relates to final strength within family' + (' (positive)' if sec_['coef'] > 0 else ' (negative)')
    ab_sense = ols_k(det, np.column_stack([x, Fn]))
    ab_f2 = ols_k(det, np.column_stack([x, F2n]))
    out['above_limit'] = dict(no_family=ols_k(det, x[:, None]),
                              family_sense=dict(ab_sense, verdict=verdict_of(ab_sense, r2)),
                              family_experiment_sense=dict(ab_f2, family_r2_of_x=r2b, verdict=verdict_of(ab_f2, r2b)))
    all_f2 = ols(np.column_stack([x, F2n]))
    out['secondary_family_experiment_sense'] = dict(all_f2, family_r2_of_x=r2b, families=fams2, verdict=verdict_of(all_f2, r2b))
    pairs = []
    for i, a_ in enumerate(wl):
        for b_ in wl[i + 1:]:
            if fam2[a_] != fam2[b_] and abs(vfrac[a_]['frac5'] - vfrac[b_]['frac5']) <= 0.05:
                pairs.append((a_, b_, round(vfrac[a_]['frac5'], 3), round(vfrac[b_]['frac5'], 3),
                              round(float(iw[i]), 2), round(float(iw[wl.index(b_)]), 2)))
    out['matched_check'] = dict(n_pairs=len(pairs), max_in_range_gap=max((abs(p_[4] - p_[5]) for p_ in pairs), default=None),
                                pairs_with_gap_ge_0_5=[p_ for p_ in pairs if abs(p_[4] - p_[5]) >= 0.5][:40])
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='stage', required=True)
    s = sub.add_parser('original')
    s.add_argument('--vfrac', nargs='+', type=Path, required=True)
    s.add_argument('--strength-rows', type=Path, required=True)
    s.add_argument('--clean-rows', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    s = sub.add_parser('cohort')
    s.add_argument('--vfrac', nargs='+', type=Path, required=True)
    s.add_argument('--rows', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    vfrac = {json.loads(l)['world']: json.loads(l) for f in a.vfrac for l in open(f)}
    if a.stage == 'original':
        strength = [json.loads(l) for f in sorted(glob.glob(str(a.strength_rows / 'strength_*.jsonl'))) for l in open(f)]
        clean = {json.loads(l)['run']: json.loads(l) for f in glob.glob(str(a.clean_rows / 'clean_*.jsonl')) for l in open(f)}
        rows = [dict(world=r['world'], experiment=r['experiment'], real=r['real'], planted=clean[r['run']]['planted'])
                for r in strength if r['run'] in clean]
        res = dict(label='EXPLORATORY: original seeds (value-frequency candidate after Test 3)', result=link(rows, vfrac))
    else:
        tco.check_frozen()
        rows = [json.loads(l) for f in sorted(glob.glob(str(a.rows / 'strength_*.jsonl'))) for l in open(f)]
        res = dict(label='T_timing_endstate_cohort amendment 5', result=link(rows, vfrac))
    with open(a.out, 'x') as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps({k: v for k, v in res['result'].items() if k != 'world_table'}, indent=1, default=float))


if __name__ == '__main__':
    main()
