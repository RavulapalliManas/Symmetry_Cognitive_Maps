#!/usr/bin/env python3
"""Causal inheritance test (registration predictions/T_inherit_gain.json): analysis of the trained gain networks.

Per network (world w, init gain g, seed s): step-0 measurable M = the step-0 code above its detection limit
(timing_strength.strength of the ckpt_0 states against themselves: S0 >= L0 and S0 > 0); s0 = log10 S*0.
Co-primary outcomes (continuous): final log10 S* (the final states against step 0, timing_cohort.strength_network) and
final F (weights/latch.py F_first at the final checkpoint).
Co-primary test, per outcome: the statistic sum over worlds of (mean at gain 0.5 - mean at gain 2.0); its null by exact
enumeration of every within-world reassignment of the gain labels between the two arms (gain-1.0 networks not used);
one-sided p = P(statistic >= observed). Prediction (inheritance): both outcomes higher at gain 0.5.
Secondary (no gain confound): gain-1.0 networks only; statistic sum over worlds holding both groups of (mean of M = 1 -
mean of M = 0); exact enumeration of within-world reassignments of M; one-sided p.
Mediator: OLS y ~ s0 + world over all networks; slope and a within-world permutation p (10,000 draws, seed 0).
CLI: inherit_gain.py analyze --rows FILE.jsonl --out FILE.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

OUTCOMES = ('log10_S_final', 'F_final')


def measurable(s) -> bool:
    return bool(not s['below_limit'] and s['S'] > 0)


def _log(v):
    return math.log10(v) if v is not None and v == v and v > 0 else float('nan')


def stratified_exact_diff(y, grp, strata):
    """sum over strata of mean(y | grp = 1) - mean(y | grp = 0); exact null over within-stratum reassignments of grp
    (strata lacking either group are skipped). Returns (observed, one-sided p, number of reassignments)."""
    y, grp, strata = np.asarray(y, float), np.asarray(grp, int), np.asarray(strata)
    per = []
    obs = 0.0
    for s in sorted(set(strata)):
        k = np.flatnonzero(strata == s)
        n1 = int(grp[k].sum())
        if n1 == 0 or n1 == len(k):
            continue
        yk = y[k]
        obs += yk[grp[k] == 1].mean() - yk[grp[k] == 0].mean()
        tot = yk.sum()
        vals = [ (sum(yk[list(c)]) / n1) - (tot - sum(yk[list(c)])) / (len(k) - n1)
                 for c in itertools.combinations(range(len(k)), n1)]
        per.append(np.array(vals))
    if not per:
        return float('nan'), float('nan'), 0
    sums = per[0]
    for v in per[1:]:
        sums = (sums[:, None] + v[None, :]).ravel()
    return float(obs), float(np.mean(sums >= obs - 1e-12)), int(len(sums))


def mediator(y, s0, strata, n_perm=10_000, seed=0):
    y, s0, strata = np.asarray(y, float), np.asarray(s0, float), np.asarray(strata)
    ok = np.isfinite(y) & np.isfinite(s0)
    y, s0, strata = y[ok], s0[ok], strata[ok]

    def slope(x):
        xr, yr = x.copy(), y.copy()
        for s in set(strata):
            k = strata == s
            xr[k] -= xr[k].mean()
            yr[k] -= yr[k].mean()
        return float((xr * yr).sum() / (xr ** 2).sum())
    b = slope(s0)
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        xp = s0.copy()
        for s in set(strata):
            k = np.flatnonzero(strata == s)
            xp[k] = xp[rng.permutation(k)]
        null.append(slope(xp))
    return dict(slope=b, p_two_sided=float((np.sum(np.abs(null) >= abs(b) - 1e-12) + 1) / (n_perm + 1)), n=int(ok.sum()))


def analyze(rows) -> dict:
    w = np.array([r['world'] for r in rows])
    g = np.array([float(r['gain']) for r in rows])
    M = np.array([measurable(r['step0']) for r in rows], int)
    s0 = np.array([_log(r['step0']['S_star']) for r in rows])
    Y = {'log10_S_final': np.array([_log(r['final']['S_star']) for r in rows]),
         'F_final': np.array([r.get('F_final', float('nan')) for r in rows], float)}
    F0 = np.array([r.get('F_step0', float('nan')) for r in rows], float)
    table = {}
    for wv in sorted(set(w)):
        for gv in sorted(set(g)):
            k = (w == wv) & (g == gv)
            table[f'{wv}|gain={gv}'] = dict(n=int(k.sum()), step0_measurable=int(M[k].sum()),
                                            log10_S_final_mean=float(np.nanmean(Y['log10_S_final'][k])) if k.any() else None,
                                            F_final_mean=float(np.nanmean(Y['F_final'][k])) if k.any() else None,
                                            F_step0_mean=float(np.nanmean(F0[k])) if k.any() else None)
    res = dict(n=len(rows), table=table, coprimary={}, secondary_gain1={}, mediator={})
    arm = (g == 0.5) | (g == 2.0)
    for name, y in Y.items():
        k = arm & np.isfinite(y)
        obs, p, n = stratified_exact_diff(y[k], (g[k] == 0.5).astype(int), w[k])
        res['coprimary'][name] = dict(diff_sum_over_worlds=obs, p_one_sided=p, n_reassignments=n, n_networks=int(k.sum()),
                                      confirmed=bool(p < 0.05 and obs > 0))
        k1 = (g == 1.0) & np.isfinite(y)
        obs1, p1, n1 = stratified_exact_diff(y[k1], M[k1], w[k1])
        res['secondary_gain1'][name] = dict(diff_sum_over_worlds=obs1, p_one_sided=p1, n_reassignments=n1,
                                            smallest_attainable_p=(1 / n1) if n1 else None,
                                            measurable_by_world={wv: [int(M[k1 & (w == wv)].sum()), int((k1 & (w == wv)).sum())]
                                                                 for wv in sorted(set(w))})
        res['mediator'][name] = mediator(y, s0, w)
    c = res['coprimary']
    both = c['log10_S_final']['confirmed'] and c['F_final']['confirmed']
    res['outcome'] = ('inheritance supported on both outcomes (gain 0.5 above gain 2.0 on final S* and final F)' if both else
                      'S* only: the inherited code is kept as a decodable code that the network does not use more'
                      if c['log10_S_final']['confirmed'] else
                      'F only: the inherited code changes use without a larger variance-fraction code'
                      if c['F_final']['confirmed'] else 'inheritance prediction not confirmed on either outcome')
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('analyze',))
    ap.add_argument('--rows', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise FileExistsError(a.out)
    rows = [json.loads(l) for l in open(a.rows)]
    res = analyze(rows)
    with open(a.out, 'x') as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps(res, default=float)[:3000])


if __name__ == '__main__':
    main()
