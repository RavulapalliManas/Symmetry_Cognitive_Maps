#!/usr/bin/env python3
"""End-state delay test with the planted measurement bias removed (registration predictions/T_timing_endstate.json),
and an exploratory censored-regression check of the planted bias.

Data: the T_timing_strength rows (strength_*.jsonl): per network, the real final strength (S, L, S*, below_limit)
and the planted strengths at timing_floor.STRENGTHS.
Matched bias, per network above the limit (S >= L), with y = log10 S*:
  pooled planted curve m_k = median over all networks of log10 S*_planted(s_k); world curve w_k = median over the
  world's networks; u = the log10 strength at which the pooled curve equals y (linear interpolation of log10 s_k
  against m_k, clamped to the planted range); dev = (w_k - m_k) interpolated at u (linear in log10 s, clamped).
  dev is the expected measurement offset of the network's world at a code of the network's own strength.
Statistic: D = slope(y on log2(1 + delay)) - slope(dev on log2(1 + delay)) = slope(y - dev on log2(1 + delay)),
OLS over the above-limit networks; 95% percentile interval from a world-cluster bootstrap (5,000 resamples of
worlds, the curves m_k and w_k recomputed in each resample).
Exploratory (stage tobit): at each planted strength, a Tobit (normal, left-censored at each network's own log10 L)
of log10 S_planted on log2(1 + delay), against the OLS slope of log10 S* (the registered validation): if the Tobit
slope is near 0 where the OLS slope is negative, the planted bias comes from the censoring.

CLI: timing_endstate.py endstate --rows DIR --out FILE.json
     timing_endstate.py tobit --rows DIR --out FILE.json
Peak memory: the strength rows (200 networks), under 0.2 GB.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np

from project7_retention.analysis.audit import timing as tm
from project7_retention.analysis.audit import timing_floor as tf

LOGS = np.log10(np.array(tf.STRENGTHS))
N_BOOT = 5000


def load(rows_dir):
    return [json.loads(l) for f in sorted(glob.glob(str(Path(rows_dir) / 'strength_*.jsonl'))) for l in open(f)]


def planted_matrix(rows):
    """(n, 4) log10 S*_planted per network and strength."""
    return np.array([[math.log10(r['planted'][str(s)]['S_star']) for s in tf.STRENGTHS] for r in rows])


def matched_dev(y, world, Pm, worlds_of_rows):
    """dev for each (y, world) from the planted matrix Pm of the rows in worlds_of_rows."""
    m = np.median(Pm, 0)
    wcurve = {w: np.median(Pm[np.array(worlds_of_rows) == w], 0) for w in set(worlds_of_rows)}
    o = np.argsort(m)
    u = np.interp(y, m[o], LOGS[o])                  # clamped to the planted range by np.interp
    return np.array([np.interp(ui, LOGS, wcurve[wi] - m) for ui, wi in zip(u, world)]), u


def slope(y, x):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    xc = x - x.mean()
    return float((xc * (y - y.mean())).sum() / (xc ** 2).sum())


def endstate(rows, n_boot=N_BOOT, seed=0) -> dict:
    P = tm.predictors()
    worlds = [r['world'] for r in rows]
    x_all = np.array([tm.scale('delay', P[w]['delay']) for w in worlds])
    Pm = planted_matrix(rows)
    above = np.array([not r['real']['below_limit'] and r['real']['S'] > 0 for r in rows])

    def stat(idx):
        idx = np.asarray(idx)
        a = idx[above[idx]]
        y = np.array([math.log10(rows[i]['real']['S_star']) for i in a])
        dev, u = matched_dev(y, [worlds[i] for i in a], Pm[idx], [worlds[i] for i in idx])
        x = x_all[a]
        return slope(y, x), slope(dev, x), slope(y - dev, x), u

    b_real, b_bias, D, u = stat(np.arange(len(rows)))
    wl = sorted(set(worlds))
    by_w = {w: np.flatnonzero(np.array(worlds) == w) for w in wl}
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        pick = rng.choice(wl, len(wl), replace=True)
        idx = np.concatenate([by_w[w] for w in pick])
        if above[idx].sum() < 10 or len(set(x_all[idx[above[idx]]])) < 3:
            continue
        boot.append(stat(idx)[:3])
    boot = np.array(boot)
    q = lambda c: [float(np.percentile(boot[:, c], 2.5)), float(np.percentile(boot[:, c], 97.5))]   # noqa: E731
    D_ci = q(2)
    return dict(n_above=int(above.sum()), n_networks=len(rows), n_worlds_above=len({worlds[i] for i in np.flatnonzero(above)}),
                b_real=b_real, b_real_ci95=q(0), b_bias=b_bias, b_bias_ci95=q(1), D=D, D_ci95=D_ci, n_boot=len(boot),
                clamped_fraction=float(np.mean((u <= LOGS.min() + 1e-12) | (u >= LOGS.max() - 1e-12))),
                outcome=('delay lowers the end-state code strength beyond the measurement bias' if D_ci[1] < 0 else
                         'longer delay goes with stronger end-state codes beyond the bias' if D_ci[0] > 0 else
                         'no end-state delay effect beyond the measurement bias is shown'))


def tobit_slope(y, x, cens, ylim):
    """Normal Tobit, left-censored: y observed where not cens, else y <= ylim. Returns (intercept, slope, sigma)."""
    from scipy.optimize import minimize
    from scipy.stats import norm
    X = np.column_stack([np.ones(len(x)), x])

    def nll(p):
        b, ls = p[:2], p[2]
        s = math.exp(ls)
        mu = X @ b
        ll = np.where(cens, norm.logcdf((ylim - mu) / s), norm.logpdf((y - mu) / s) - ls)
        return -ll.sum()
    ok = ~cens
    b0 = np.polyfit(x[ok], y[ok], 1)[::-1] if ok.sum() > 2 else np.array([np.mean(ylim), 0.0])
    r = minimize(nll, np.r_[b0, math.log(np.std(y[ok]) + 1e-6 if ok.sum() > 2 else 1.0)], method='Nelder-Mead',
                 options=dict(maxiter=20000, xatol=1e-8, fatol=1e-10))
    return float(r.x[0]), float(r.x[1]), float(math.exp(r.x[2])), bool(r.success)


def tobit(rows, n_boot=500, seed=0) -> dict:
    P = tm.predictors()
    worlds = [r['world'] for r in rows]
    x = np.array([tm.scale('delay', P[w]['delay']) for w in worlds])
    wl = sorted(set(worlds))
    by_w = {w: np.flatnonzero(np.array(worlds) == w) for w in wl}
    out = {}
    rng = np.random.default_rng(seed)
    for s in map(str, tf.STRENGTHS):
        S = np.array([r['planted'][s]['S'] for r in rows])
        L = np.array([r['planted'][s]['L'] for r in rows])
        cens = (S < L) | ~(S > 0)
        y = np.where(cens, np.log10(np.maximum(L, 1e-12)), np.log10(np.maximum(S, 1e-12)))
        ylim = np.log10(np.maximum(L, 1e-12))
        _, b, sig, conv = tobit_slope(y, x, cens, ylim)
        ols = slope(np.log10(np.maximum(np.maximum(S, L), 1e-12)), x)
        bs = []
        for _ in range(n_boot):
            idx = np.concatenate([by_w[w] for w in rng.choice(wl, len(wl), replace=True)])
            bs.append(tobit_slope(y[idx], x[idx], cens[idx], ylim[idx])[1])
        out[s] = dict(tobit_slope=b, tobit_ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                      ols_slope_S_star=ols, censored_fraction=float(cens.mean()), sigma=sig, converged=conv)
    return dict(label='EXPLORATORY: censored-regression check of the planted bias (parent request after the '
                      'strength validation FAILED); not a registered test', strengths=out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('endstate', 'tobit'))
    ap.add_argument('--rows', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise FileExistsError(a.out)
    rows = load(a.rows)
    res = endstate(rows) if a.stage == 'endstate' else tobit(rows)
    with open(a.out, 'x') as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps(res, default=float)[:2500])


if __name__ == '__main__':
    main()
