#!/usr/bin/env python3
"""EXPLORATORY sensitivity of the registered delay results (parent request, 21 November 2026, after the registered
tests were run and reported): the figure 4 per-figure delay tau and the pooled Cox delay coefficient
(timing.stage_test's data, scales and model) under three world sets:
  all            as registered (must reproduce test.json)
  no_S2          S2 worlds removed (every S2 network is "never")
  finite_median  only worlds whose world-median split time is finite
tau: Kendall tau-b of log2(1 + delay) against the world-median split time (censored worlds tied last), one-sided
permutation p (20,000 permutations, direction +), 95% percentile bootstrap interval over worlds (5,000 resamples).
Cox: standardised bound, G0, value, delay; acquired = event, never = censored; clock log10(updates + 1); robust
covariance clustered by world; the delay coefficient and its 95% interval. Not a registered test.
Peak memory: the split table (under 0.2 GB).
CLI: timing_sens.py --split FILE --out FILE
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

from project7_retention.analysis.audit import timing as tm


def tau_block(med, P):
    use = [m for m in med if P[m['world']].get('delay') is not None]
    if len(use) < 4:
        return dict(n_worlds=len(use), note='fewer than 4 worlds')
    x = np.array([tm.scale('delay', P[m['world']]['delay']) for m in use])
    y = np.array([m['median'] for m in use])
    t, p = tm.perm_tau(list(x), list(y), 1)
    rng = np.random.default_rng(1)
    boot = []
    for _ in range(5000):
        i = rng.integers(0, len(x), len(x))
        if len(np.unique(x[i])) > 1 and len(np.unique(y[i])) > 1:
            boot.append(kendalltau(x[i], y[i])[0])
    return dict(n_worlds=len(use), n_finite=int(np.isfinite(y).sum()), tau=t, p_one_sided=p,
                ci95_bootstrap=[float(np.nanpercentile(boot, 2.5)), float(np.nanpercentile(boot, 97.5))])


def cox_block(rows, P, keep_worlds):
    from statsmodels.duration.hazard_regression import PHReg
    data = [r for r in rows if r['figure'] in ('fig4', 'fig6') and r['cls'] in ('acquired', 'never')
            and r['world'] in keep_worlds and P[r['world']]['all_defined'] and float(r['G0']) > 0]
    if len(data) < 10 or sum(r['cls'] == 'acquired' for r in data) < 5:
        return dict(n_networks=len(data), note='too few networks or events')
    tr = [tm.transform(P[r['world']], float(r['G0'])) for r in data]
    X = np.array([[t[k] for k in ('bound', 'G0', 'value', 'delay')] for t in tr])
    X = (X - X.mean(0)) / X.std(0)
    dur = np.log10(np.array([float(r['split']) if r['cls'] == 'acquired' else float(r['end']) for r in data]) + 1)
    ev = np.array([r['cls'] == 'acquired' for r in data], int)
    wid = {w: i for i, w in enumerate(sorted({r['world'] for r in data}))}
    fit = PHReg(dur, X, status=ev).fit(groups=np.array([wid[r['world']] for r in data]))
    ci = fit.conf_int()
    return dict(n_networks=len(data), events=int(ev.sum()), n_worlds=len(wid), delay_coef=float(fit.params[3]),
                delay_ci95=[float(ci[3][0]), float(ci[3][1])], converged=bool(np.isfinite(fit.params).all()))


def main():
    import csv
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    rows = list(csv.DictReader(open(a.split)))
    P = tm.predictors()
    med = tm.world_medians(rows)
    finite = {m['world'] for m in med if math.isfinite(m['median'])}
    s2 = {w for w in P if w.startswith('s2_')}
    allw = {r['world'] for r in rows}
    sets = dict(all=allw, no_S2=allw - s2, finite_median=finite)
    res = dict(label='EXPLORATORY: requested after the registered results were reported; not a registered test', variants={})
    for name, ws in sets.items():
        res['variants'][name] = dict(
            fig4_delay_tau=tau_block([m for m in med if m['figure'] == 'fig4' and m['world'] in ws], P),
            pooled_cox_delay=cox_block(rows, P, ws))
    with open(a.out, 'x') as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps(res, default=float))


if __name__ == '__main__':
    main()
