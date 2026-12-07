#!/usr/bin/env python3
"""Statistics of workstream M (ledger section 40). Pure functions on per-network rows; no file access, no scoring.

Unit: the network (one training run, one seed). Means with a two-sided 95% t interval over networks. Paired by seed where the
arms share seeds (equal initial weights in the same world and size). The n of every interval is counted from the rows.

  t_interval(x)            mean, lo, hi, n over finite values (n < 2: interval NaN)
  paired_difference(a, b)  per-seed a - b over the seeds present in both, then t_interval
  trend(rows, order, stat) Kendall tau-b between the ordered arms and a statistic, per seed (needs >= 4 arms with a finite
                           value), then mean tau with a 95% t interval over seeds; and the value of the last arm minus the
                           first arm (per seed, paired)
  half_life_value(x)       half-life on a rank scale: NaN (decayed before the first bin) -> 0, inf (never decays) -> 1e6
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats as st


def t_interval(x, level=0.95):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    n = len(x)
    if n == 0:
        return dict(mean=float('nan'), lo=float('nan'), hi=float('nan'), n=0)
    m = float(x.mean())
    if n < 2:
        return dict(mean=m, lo=float('nan'), hi=float('nan'), n=n)
    h = float(st.t.ppf(0.5 + level / 2, n - 1) * x.std(ddof=1) / math.sqrt(n))
    return dict(mean=m, lo=m - h, hi=m + h, n=n)


def paired_difference(a: dict, b: dict):
    """a, b: {seed: value}. Difference a - b over the seeds present in both with finite values."""
    d = {s: a[s] - b[s] for s in a if s in b and np.isfinite(a[s]) and np.isfinite(b[s])}
    return dict(t_interval(list(d.values())), per_seed=d)


def half_life_value(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return 0.0
    return 1e6 if (isinstance(x, str) and x == 'inf') or x == float('inf') else float(x)


def trend(values: dict, order: list, min_arms=4):
    """values: {arm: {seed: v}}, order: arms from the smallest to the largest of the registered ordering variable.
    Returns tau per seed, the t interval of tau, and last-minus-first (paired by seed)."""
    seeds = sorted(set.intersection(*[set(values[a]) for a in order if a in values])) if all(a in values for a in order) else []
    tau = {}
    for s in seeds:
        xs = [(i, values[a][s]) for i, a in enumerate(order) if np.isfinite(values[a][s])]
        if len(xs) >= min_arms and len({v for _, v in xs}) > 1:
            tau[s] = float(st.kendalltau([i for i, _ in xs], [v for _, v in xs], variant='b').statistic)
        elif len(xs) >= min_arms:
            tau[s] = 0.0                       # all values equal: no trend
    eff = paired_difference(values[order[-1]], values[order[0]]) if all(a in values for a in (order[0], order[-1])) else None
    return dict(tau_per_seed=tau, tau=t_interval(list(tau.values())), last_minus_first=eff, n_seeds=len(seeds))


def trend_verdict(tr, min_effect, ratio=False):
    """confirmed: the tau interval lies above 0 and the last arm exceeds the first by min_effect (a difference, or, with
    ratio=True, a ratio of arm means). not defined: fewer than 2 seeds with a tau. failed: otherwise."""
    t = tr['tau']
    if t['n'] < 2 or tr['last_minus_first'] is None:
        return 'not defined'
    ok_tau = t['lo'] > 0
    eff = tr['last_minus_first']['mean']
    ok_eff = (eff >= min_effect) if not ratio else (eff >= min_effect)
    return 'confirmed' if ok_tau and ok_eff else 'failed'
