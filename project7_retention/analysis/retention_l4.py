#!/usr/bin/env python3
"""The registered L4 statistics (predictions/L4.json, key `protocol`) and L3, the re-analysis of the
8 translated-room networks on the derived distinctions. No training.

Part A, the statistics. Each one is validated on synthetic data with a known positive and a known
negative in tests/project7_retention/test_retention_l4.py before any real use.

  rho_at_lag, drho4   rho in the bin of lag exactly 4 (stage2_retention.BINS holds (4, 4)) under the
                      count rule (fewer than side_retention.MIN_SPLIT = 200 scored states: no rho),
                      and drho4 = rho4(network) - rho4(value-zero control, same seed, same lag level),
                      per lag definition. The raw rho4 of both is kept.
  value_test          A1. drho4 ~ 1 + x + (1 + x | seed), statsmodels MixedLM, REML. Fallback: the
                      random-intercept model when the fit does not converge (`converged` False or a
                      non-finite standard error) or the random-slope variance is 0 (<= VAR_ZERO);
                      both fits are reported, the verdict uses the fallback when it applies. 95% Wald
                      interval of the fixed slope; per-seed OLS slopes; effect = slope * (x_max - x_min).
                      rise: interval above 0, per-seed slope > 0 in >= 4 seeds, effect >= 0.1.
                      no useful effect: the interval of the effect inside (-0.1, 0.1). Else inconclusive.
  plateau_test        A4. log(half-life) ~ log10(step) + one intercept per seed (within-seed slope),
                      checkpoints from 32,000 to 320,000 updates. Censored: half-life inf or NaN; more
                      than 20% censored values in the window: inconclusive. 90% interval: cluster
                      bootstrap over seeds, 10,000 resamples (a seed drawn twice counts as two
                      clusters). plateaued: interval inside (-ln 1.2, ln 1.2); still growing: lower end
                      above 0 and not inside the band; else inconclusive.
  split_time, split_order_test
                      A5. Split time: the first checkpoint from which drho4 >= 0.1 there and at every
                      later checkpoint; never: censored, placed last and tied. Kendall tau-b per seed
                      between split time and predicted rank (1 = predicted earliest); mean tau against
                      10,000 permutations of the conditions within each seed (p = (1 + count of
                      permuted means >= observed) / (1 + 10,000)); match: mean tau > 0, p < 0.05, tau >
                      0 in >= 4 seeds. A seed whose split times are all tied has tau NaN: it counts as
                      0 in the mean and as not positive.
  readout_f           f = (E_net - E_io) / (E_mem - E_io) as a ratio of sums over the steps of a mask
                      (oracle value of the target above 0), overall and per class.
  a6_target           A6. Of derived_m1 and derived_m4, the one with the larger V5 mean, after excluding
                      a derived latent whose partition of the N states is identical to position or to
                      heading (partition_identical: the contingency table of the two labelings has one
                      nonzero entry per row and per column). The derived partition is the global class
                      (PartitionLatent.glabel, the bisimulation block). Agreement inside alias groups
                      (partition_equals) is not identity. Within 10% in V5 (|a - b| <= 0.1 max(a, b)):
                      both are targets. stage `a6` applies it to every L4 world with a sheet.

Part B, L3 (stages; usage: retention_l4.py STAGE --out DIR ...; no stage overwrites a file).

  oracle   The derived partitions of rooms_translation (derived.derive at m = 1 and m = 4, the random
           walk, T of the sheet), the A6 selection, and two records of the training store:
             trace  derived.trace on every store path (steps 0..194, the steps the networks are
                    read on): within-group bound and both retrospective lags of derived_m1 and
                    derived_m4.
             f      on the first --f-paths store paths (steps 0..199): oracle.run values V5 and
                    forward lags of side, room, derived_m1 and derived_m4; the exact filter; and per anchor t
                    (0..194) the squared error, mean over the 5 future views and 147 pixels, of the
                    ideal observer (E_io) and of the observer whose belief is reset on the target
                    latent (E_mem, oracle.py's reset with w = p_t L_t). Both use the rollout
                    conditioning of the networks (Architectures.pRNN_th._rollout_from_anchors):
                    the target at t + j is predicted from the views up to t and the action inputs
                    up to t + j, that is the speed bits of actions t..t+j-1 and the headings of
                    states t+1..t+j. Checks written to the record: the filter's posterior on
                    `side` against oracle.run, and the policy-conditioned V5 recomputed from the
                    filter against oracle.run's value[5].
  network  One checkpoint. Hidden states in the order and batches of side_retention.collect_side
           (same torch seed, same paths, same forward), and the eligible sets:
             side:lag_discriminating, side:lag_moved   side_retention's sets of all side cells; their
                    curves must equal the r2 record bin for bin (regression check, written).
             derived_m1:lag_secondary, derived_m1:lag_primary   (the A6 target) a step whose state is
                    in an alias group with two or more classes, within-group bound >= 0.99, lag >= 0
                    on the retrospective clock; B = the within-group bound (the posterior maximum on
                    these steps). Groups hold up to 8 states and classes, and class indices have no
                    orientation shared across groups, so groupwise_retention fits one decoder per
                    alias group (K classes) and scores rho with the paper's F and B.
             derived_m4:lag_secondary, derived_m4:lag_primary   the same rule on derived_m4. Its groups
                    hold two states, one on each side; label = `side` of the state (the two
                    partitions agree inside every derived_m4 group, checked in l3_world), so the
                    paper's estimator (one pooled decoder) applies unchanged.
           The paper's estimator runs through analysis/retention.paper_retention, with label and cell
           read from a per-state table through stage2's label_rooms (pos holds the state).
           Then f: the rollout of the network on the f paths (seeded initial state as
           retention.prediction_loss), E_net per anchor (horizons 1..5), and f per latent.
  aggregate  per-network and median tables, the figure, manifest.json.

A choice the protocol did not make: groupwise_retention. One decoder per alias group, trained on
states balanced over the classes present in the group (balanced_k), scored on a class-balanced subset
per group; the null codes and F, B and rho as the paper's. On a group of two classes it differs from
the paper's estimator only in fitting one decoder per group instead of one pooled decoder.

Peak memory, stated before the run. One process at a time, 4 threads.
  oracle: derived.trace on 16 paths at a time with at most max_rows = 20,000 retrospective rows of
    400 states: 64 MB per array, about 4 arrays: 260 MB. oracle.run on 50 paths x 201 steps: views
    50 x 201 x 147 x 8 B = 12 MB, results 3 latents x 50 x 201 x 16 x 8 B = 4 MB. Filter beliefs of
    50 paths: 50 x 200 x 400 x 8 B = 32 MB; rollout rows 50 x 195 = 9,750 x 400 x 8 B = 31 MB, about 8
    live: 250 MB. Records: 10,000 x 195 x 12 B = 23 MB; f record 1,000 x 195 x 8 x 8 B = 12 MB.
    Torch, sklearn and the store: 400 MB. Bound: 1.0 GB.
  network: 6 sets of at most 17 bins x 3,000 states x (500 + 152) x 4 B = 133 MB each, 800 MB if
    every bin of every set fills (r2's sets held 26,000 to 51,000 states, 70 to 130 MB); one estimator
    call as side_retention (null codes 202 MB, scaler copies 326 MB), the per-group decoders far less;
    torch and sklearn 340 MB. The f part runs after the sets are freed: 50 paths x 6 x 195 x 147 x 4 B
    = 34 MB per batch. Bound: 1.75 GB; r2 measured 1.39 to 1.45 GB with 4 sets.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import resource  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project7_retention.analysis.side_retention import MIN_SPLIT  # noqa: E402

LAG4 = 4
SEI = 0.1                       # smallest effect of interest in drho4; also the split threshold of A5
BAND = math.log(1.2)            # A4 band on the slope of log half-life per decade of updates
WINDOW = (32_000, 320_000)      # A4 window, updates
CENSOR_MAX = 0.2                # A4: more censored values than this share -> inconclusive
N_BOOT = N_PERM = 10_000
MIN_POSITIVE = 4                # seeds out of 5 with a positive per-seed slope or tau
VAR_ZERO = 1e-10                # a random-slope variance at or below this counts as 0 (A1 fallback)
TIE = 0.10                      # A6: V5 within 10% -> both targets
VALUE_TOL = 0.05                # L4_amendment1: |V5 - V5(position)| / V5(position) <= 0.05 -> excluded
HELDOUT_PATHS = 10_000          # L4_amendment1: held-out paths per network for every rho
CANDIDATES = ('derived_m1', 'derived_m4')
EXCLUDE_IF_EQUAL = ('position', 'heading')
VALUE_EPS = 1e-12               # oracle value above this: a payoff step (the oracle's eps)
HORIZON = 5


class Heartbeat:
    """Owner rule (20 November 2026): every long job writes a heartbeat file with the UTC time and its progress,
    at least every 5 minutes (here every `every` seconds at most, at each call). `alive_check` reads it."""

    def __init__(self, path, every=60):
        self.path, self.every, self.t = Path(path), every, 0.0
        self.beat('started', force=True)

    def beat(self, msg, force=False):
        now = time.time()
        if force or now - self.t >= self.every:
            tmp = self.path.with_suffix('.tmp')
            tmp.write_text(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(now))} pid {os.getpid()} {msg}\n")
            os.replace(tmp, self.path)
            self.t = now


# ================================================================ Part A: statistics
def rho_at_lag(rows, lag=LAG4, key='rho', min_split=MIN_SPLIT):
    """rho of the bin (lag, lag) of a curve (rows with lo, hi, n_scored and `key`); NaN when the bin
    is absent or holds fewer than `min_split` scored states (the count rule)."""
    for r in rows:
        if int(r['lo']) == lag and int(r['hi']) == lag:
            n, v = float(r.get('n_scored', 0) or 0), float(r.get(key, np.nan))
            return v if n >= min_split and np.isfinite(v) else np.nan
    return np.nan


def drho4(net_rows, ctrl_rows, key='rho', min_split=MIN_SPLIT):
    """dict(rho4, rho4_control, drho4) for one network and its value-zero control (same seed, same
    lag level, same lag definition)."""
    a = rho_at_lag(net_rows, LAG4, key, min_split)
    b = rho_at_lag(ctrl_rows, LAG4, key, min_split)
    return dict(rho4=a, rho4_control=b, drho4=a - b)


def _slope_fit(res, x):
    ci = res.conf_int(alpha=0.05)
    se = float(res.bse[x])
    cov = res.cov_re
    var_slope = float(cov.iloc[1, 1]) if cov.shape[0] > 1 else np.nan
    return dict(slope=float(res.params[x]), se=se, lo=float(ci.loc[x, 0]), hi=float(ci.loc[x, 1]),
                converged=bool(res.converged) and np.isfinite(se), re_slope_var=var_slope,
                re_intercept_var=float(cov.iloc[0, 0]))


def value_test(df, x='x', y='drho4', group='seed', sei=SEI, min_positive=MIN_POSITIVE):
    """A1 on a frame with one row per (seed, condition). Returns both fits, the per-seed slopes,
    the effect and its interval, the model used and the verdict."""
    import statsmodels.formula.api as smf
    d = df[[x, y, group]].dropna()
    rng_x = float(d[x].max() - d[x].min())
    fits, caught = {}, {}
    for name, re in (('random_slope', f'~{x}'), ('random_intercept', None)):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            try:
                m = smf.mixedlm(f'{y} ~ {x}', d, groups=d[group], re_formula=re).fit(reml=True)
                fits[name] = _slope_fit(m, x)
            except (ValueError, np.linalg.LinAlgError) as err:
                fits[name] = dict(slope=np.nan, se=np.nan, lo=np.nan, hi=np.nan, converged=False,
                                  re_slope_var=np.nan, error=str(err))
        caught[name] = sorted({str(i.message)[:120] for i in w})
        fits[name]['warnings'] = caught[name]
    rs = fits['random_slope']
    fallback = (not rs['converged']) or not (rs['re_slope_var'] > VAR_ZERO)
    use = 'random_intercept' if fallback else 'random_slope'
    f = fits[use]
    per_seed = {}
    for s, g in d.groupby(group):
        per_seed[s] = float(np.polyfit(g[x], g[y], 1)[0]) if g[x].nunique() > 1 else np.nan
    n_pos = int(sum(v > 0 for v in per_seed.values()))
    eff, elo, ehi = f['slope'] * rng_x, f['lo'] * rng_x, f['hi'] * rng_x
    from scipy.stats import norm
    p_one = float(norm.sf(f['slope'] / f['se'])) if np.isfinite(f['se']) and f['se'] > 0 else np.nan   # H1: slope > 0
    if f['lo'] > 0 and n_pos >= min_positive and eff >= sei:
        verdict = 'rise'
    elif -sei < elo and ehi < sei:
        verdict = 'no useful effect'
    else:
        verdict = 'inconclusive'
    return dict(fits=fits, model_used=use, fallback=fallback, per_seed_slopes=per_seed, n_positive=n_pos, p_one_sided=p_one,
                n_seeds=len(per_seed), x_range=rng_x, effect=eff, effect_lo=elo, effect_hi=ehi, verdict=verdict)


def _within_sums(x, y, g):
    """Per group: sum (x - mean x)(y - mean y) and sum (x - mean x)^2."""
    keys = np.unique(g)
    sxy, sxx = np.empty(len(keys)), np.empty(len(keys))
    for i, k in enumerate(keys):
        m = g == k
        xc, yc = x[m] - x[m].mean(), y[m] - y[m].mean()
        sxy[i], sxx[i] = (xc * yc).sum(), (xc * xc).sum()
    return keys, sxy, sxx


def plateau_test(df, step='step', hl='half_life', group='seed', window=WINDOW, n_boot=N_BOOT, seed=0,
                 band=BAND, censor_max=CENSOR_MAX):
    """A4 on a frame with one row per (seed, checkpoint)."""
    d = df[(df[step] >= window[0]) & (df[step] <= window[1])]
    v = d[hl].to_numpy(float)
    cens = ~np.isfinite(v) | (v <= 0)
    out = dict(n=int(len(v)), n_censored=int(cens.sum()), frac_censored=float(cens.mean()) if len(v) else np.nan,
               slope=np.nan, lo=np.nan, hi=np.nan, n_seeds=int(d[group].nunique()))
    if not len(v) or out['frac_censored'] > censor_max:
        return out | dict(verdict='inconclusive', reason='censoring' if len(v) else 'no checkpoints in the window')
    x = np.log10(d[step].to_numpy(float))[~cens]
    y = np.log(v[~cens])
    _, sxy, sxx = _within_sums(x, y, d[group].to_numpy()[~cens])
    out['slope'] = float(sxy.sum() / sxx.sum())
    G = len(sxy)
    counts = np.random.default_rng(seed).multinomial(G, np.full(G, 1.0 / G), size=n_boot)
    den = counts @ sxx
    boot = np.where(den > 0, (counts @ sxy) / np.where(den > 0, den, 1), np.nan)
    out['lo'], out['hi'] = (float(q) for q in np.nanpercentile(boot, [5, 95]))
    if -band < out['lo'] and out['hi'] < band:
        verdict = 'plateaued'
    elif out['lo'] > 0:
        verdict = 'still growing'
    else:
        verdict = 'inconclusive'
    return out | dict(verdict=verdict, n_boot=n_boot)


def split_time(steps, d4, thr=SEI):
    """First checkpoint from which d4 >= thr at that checkpoint and every later one; inf: never."""
    o = np.argsort(np.asarray(steps, float))
    s, ok = np.asarray(steps, float)[o], np.nan_to_num(np.asarray(d4, float)[o], nan=-np.inf) >= thr
    tail = np.flip(np.cumprod(np.flip(ok)))      # tail[i] = ok at i and every later index
    hit = np.flatnonzero(tail)
    return float(s[hit[0]]) if len(hit) else np.inf


def tau_b(x, y):
    """Kendall tau-b of y against each row of x: x (m,) or (P, m), y (m,). NaN when a variable is
    constant."""
    x = np.atleast_2d(np.asarray(x, float))
    y = np.asarray(y, float)
    i, j = np.triu_indices(x.shape[1], 1)
    sx, sy = np.sign(x[:, i] - x[:, j]), np.sign(y[i] - y[j])
    den = np.sqrt((sx != 0).sum(1) * float((sy != 0).sum()))
    return np.where(den > 0, (sx * sy).sum(1) / np.where(den > 0, den, 1), np.nan)


def predicted_rank(values, sweep):
    """A5 predicted order: rank 1 = predicted earliest split. payoff_views and contrast: largest V5
    first; cue_lag: shortest L first. Ties share the lowest rank."""
    v = np.asarray(values, float)
    key = -v if sweep in ('payoff_views', 'contrast') else v
    if sweep not in ('payoff_views', 'contrast', 'cue_lag'):
        raise ValueError(f'unknown sweep {sweep!r}')
    return np.searchsorted(np.sort(key), key, side='left') + 1


def split_order_test(df, cond='condition', rank='predicted_rank', group='seed', step='step', y='drho4',
                     n_perm=N_PERM, seed=0, min_positive=MIN_POSITIVE, thr=SEI):
    """A5 on a frame with one row per (seed, condition, checkpoint)."""
    rng = np.random.default_rng(seed)
    per_seed, obs, perms = {}, [], []
    for s, g in df.groupby(group):
        conds = sorted(g[cond].unique(), key=str)
        t = np.array([split_time(g[g[cond] == c][step], g[g[cond] == c][y], thr) for c in conds])
        r = np.array([g[g[cond] == c][rank].iloc[0] for c in conds], float)
        fin = np.isfinite(t)
        last = (t[fin].max() + 1.0) if fin.any() else 0.0
        tt = np.where(fin, t, last)                        # censored: last, tied
        tau = float(tau_b(tt, r)[0])
        per_seed[s] = dict(split_times=dict(zip(map(str, conds), t.tolist())), tau=tau)
        obs.append(0.0 if np.isnan(tau) else tau)
        P = np.array([rng.permutation(tt) for _ in range(n_perm)])
        perms.append(np.nan_to_num(tau_b(P, r), nan=0.0))
    mean_tau = float(np.mean(obs))
    perm_mean = np.mean(perms, 0)
    p = float((1 + (perm_mean >= mean_tau - 1e-12).sum()) / (1 + n_perm))
    n_pos = int(sum(v['tau'] > 0 for v in per_seed.values() if np.isfinite(v['tau'])))
    match = mean_tau > 0 and p < 0.05 and n_pos >= min_positive
    return dict(per_seed=per_seed, mean_tau=mean_tau, p=p, n_positive=n_pos, n_seeds=len(per_seed),
                n_perm=n_perm, verdict='match' if match else 'no match')


def determined_pairs(V, lag):
    """L5_combination: ordered pairs (i, j) of worlds where i has V at least as high and a lag no longer than
    j, with at least one of the two strictly better (i is predicted to split no later than j)."""
    V, lag = np.asarray(V, float), np.asarray(lag, float)
    i, j = np.nonzero((V[:, None] >= V[None, :]) & (lag[:, None] <= lag[None, :]) &
                      ((V[:, None] > V[None, :]) | (lag[:, None] < lag[None, :])))
    return i, j


def pooled_tau(T, i, j):
    """Kendall tau-b on the determined pairs only: C - D over sqrt(P (P - ties in T)), the predicted order
    having no ties on a determined pair. T (P_perm, n) or (n,); NaN when every pair is tied."""
    T = np.atleast_2d(np.asarray(T, float))
    d = np.sign(T[:, j] - T[:, i])                 # +1: the dominating world i split earlier (concordant)
    P = len(i)
    ties = (d == 0).sum(1)
    den = np.sqrt(P * (P - ties).astype(float))
    return np.where(den > 0, d.sum(1) / np.where(den > 0, den, 1), np.nan)


def pooled_split_test(df, V, lag, n_perm=N_PERM, seed=0, min_positive=MIN_POSITIVE):
    """L5_combination pooled split-order test. df: one row per (seed, condition, step) with drho4 (as
    split_order_test); V, lag: dicts condition -> value and lag. Split times per seed (censored: tied last),
    tau on determined pairs per seed, mean tau against `n_perm` within-seed permutations; match = mean tau
    > 0, p < 0.05, tau > 0 in >= 4 seeds. A seed with every pair tied has tau NaN: 0 in the mean, not positive."""
    rng = np.random.default_rng(seed)
    conds = sorted(set(df['condition']) & set(V) & set(lag), key=str)
    i, j = determined_pairs([V[c] for c in conds], [lag[c] for c in conds])
    per_seed, obs, perms = {}, [], []
    for s_, g in df.groupby('seed'):
        t = np.array([split_time(g[g.condition == c]['step'], g[g.condition == c]['drho4']) for c in conds])
        fin = np.isfinite(t)
        tt = np.where(fin, t, (t[fin].max() + 1.0) if fin.any() else 0.0)
        tau = float(pooled_tau(tt, i, j)[0]) if len(i) else np.nan
        per_seed[s_] = dict(split_times=dict(zip(conds, t.tolist())), tau=tau)
        obs.append(0.0 if np.isnan(tau) else tau)
        P = np.array([rng.permutation(tt) for _ in range(n_perm)])
        perms.append(np.nan_to_num(pooled_tau(P, i, j), nan=0.0) if len(i) else np.zeros(n_perm))
    mean_tau = float(np.mean(obs)) if obs else np.nan
    p = float((1 + (np.mean(perms, 0) >= mean_tau - 1e-12).sum()) / (1 + n_perm)) if obs else np.nan
    n_pos = int(sum(v['tau'] > 0 for v in per_seed.values() if np.isfinite(v['tau'])))
    if not obs or not len(i):
        verdict = 'not computable'
    else:
        verdict = 'match' if (mean_tau > 0 and p < 0.05 and n_pos >= min_positive) else 'no match'
    return dict(per_seed=per_seed, n_determined_pairs=int(len(i)), conditions=conds, mean_tau=mean_tau, p=p,
                n_positive=n_pos, n_seeds=len(per_seed), n_perm=n_perm, verdict=verdict)


def h_fit(split_rows, V, lag):
    """EXPLORATORY (L5_combination): log T = a - b (log V - h(lag)), fitted by OLS of log T on log V and one
    indicator per lag level (finite split times only): log T = c0 + c1 log V + c_L, so b = -c1 and
    h(lag) = c_L / b relative to the shortest lag. Returns the fit or the reason it cannot run."""
    import statsmodels.formula.api as smf
    import pandas as pd
    d = pd.DataFrame(split_rows)
    if d.empty or 'T' not in d:
        return dict(status='not computable', reason='no split times')
    d = d[np.isfinite(d['T']) & (d['T'] > 0)]
    if len(d) < 4 or d['condition'].map(lag).nunique() < 2:
        return dict(status='not computable', reason=f'{len(d)} finite split times, {d["condition"].map(lag).nunique()} lag levels')
    d = d.assign(logT=np.log(d['T']), logV=np.log(d['condition'].map(V).astype(float)),
                 lag=d['condition'].map(lag).astype(int).astype(str))
    ref = sorted(d['lag'].unique(), key=int)[0]
    m = smf.ols(f"logT ~ logV + C(lag, Treatment(reference='{ref}'))", d).fit()
    b = -float(m.params['logV'])
    h = {ref: 0.0} | {k.split('[T.')[1].rstrip(']'): (float(v) / b if b else np.nan)
                      for k, v in m.params.items() if k.startswith('C(lag')}
    return dict(status='EXPLORATORY', b=b, h=h, n=int(len(d)), r2=float(m.rsquared))


def readout_f(E_net, E_io, E_mem, mask, classes=None):
    """f = (sum E_net - sum E_io) / (sum E_mem - sum E_io) over the mask; NaN when the denominator is
    not positive. classes (same shape): f per class value as well."""
    E_net, E_io, E_mem, mask = (np.asarray(a, float) for a in (E_net, E_io, E_mem, mask))
    mask = mask.astype(bool) & np.isfinite(E_net) & np.isfinite(E_io) & np.isfinite(E_mem)

    def one(m):
        num, den = float((E_net[m] - E_io[m]).sum()), float((E_mem[m] - E_io[m]).sum())
        return dict(f=num / den if den > 0 else np.nan, n=int(m.sum()), excess_net=num / max(int(m.sum()), 1),
                    excess_mem=den / max(int(m.sum()), 1))
    out = one(mask)
    if classes is not None:
        classes = np.asarray(classes)
        out['by_class'] = {str(c): one(mask & (classes == c)) for c in np.unique(classes[mask])}
    return out


def partition_equals(base, label, other) -> bool:
    """Inside every group of `base` with two or more states: same `label` <=> same `other`."""
    base, label, other = (np.asarray(a) for a in (base, label, other))
    o = np.argsort(base, kind='stable')
    for g in np.split(o, np.flatnonzero(np.diff(base[o])) + 1):
        if len(g) < 2:
            continue
        i, j = np.triu_indices(len(g), 1)
        if not np.array_equal(label[g[i]] == label[g[j]], other[g[i]] == other[g[j]]):
            return False
    return True


def partition_identical(a, b) -> bool:
    """Two labelings of the same states define the same partition: their contingency table has exactly
    one nonzero entry in every row and every column (number of distinct label pairs = number of
    distinct values of a = number of distinct values of b)."""
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    if a.shape != b.shape:
        raise ValueError('the two labelings cover different states')
    n_pairs = len(np.unique(np.stack([a, b], 1), axis=0))
    return n_pairs == len(np.unique(a)) == len(np.unique(b))


def a6_target(sheet, partitions, named, tie=TIE, value_tol=VALUE_TOL):
    """A6 for one world, as amended by predictions/L4_amendment1.json. sheet: the information sheet
    (dict). partitions: {name: global class per state} of the derived latents (PartitionLatent.glabel,
    the bisimulation block). named: {name: label per state} of position and heading. A candidate is
    excluded when |V5 - V5(position)| / V5(position) <= value_tol ('value of position'), or when its
    partition of the N states is identical to a named partition (the registered rule, kept).
    value_tol=None gives the registered rule alone. Of the candidates left, the larger V5; within 10%
    in V5, both. None left: targets = [] and dropped = True (the world leaves A1 and A5)."""
    q = sheet['quantities']
    v5 = {c: float(q[c]['value']['5']['mean']) for c in CANDIDATES}
    vpos = float(q['position']['value']['5']['mean']) if 'position' in q else np.nan
    excluded = {c: [n for n in EXCLUDE_IF_EQUAL if n in named and partition_identical(partitions[c], named[n])]
                for c in CANDIDATES}
    if value_tol is not None:
        for c in CANDIDATES:
            if vpos > 0 and abs(v5[c] - vpos) / vpos <= value_tol:
                excluded[c].append('value of position')
    keep = [c for c in CANDIDATES if not excluded[c]]
    if len(keep) == 2:
        a, b = sorted(keep, key=lambda c: -v5[c])
        targets = [a, b] if abs(v5[a] - v5[b]) <= tie * max(v5[a], v5[b]) else [a]
    else:
        targets = keep
    ratio = {c: q[c]['value']['5']['mean'] / q['position']['value']['5']['mean']
             if 'position' in q and q['position']['value']['5']['mean'] > 0 else np.nan for c in CANDIDATES}
    return dict(spec_hash=sheet.get('spec_hash'), tag=sheet.get('tag'), targets=targets, v5=v5, v5_position=vpos,
                dropped=not targets, value_tol=value_tol,
                excluded=excluded, v5_over_position=ratio,
                reported=[n for n in q if n not in targets],
                n_classes={c: int(len(np.unique(partitions[c]))) for c in CANDIDATES} |
                          {n: int(len(np.unique(v))) for n, v in named.items()},
                rule=('L4_amendment1 A6' if value_tol is not None else 'registered A6') +
                     ': larger V5 of derived_m1, derived_m4; exclude a candidate whose partition of all states is '
                     'identical to position or heading' + ('' if value_tol is None else
                     f', or whose V5 is within {value_tol:g} of V5(position) (relative)') + '; within 10% in V5: both')


def sheet_partitions(world, sheet):
    """The derived partitions of a sheet's world, rebuilt as info_sheet.compute builds them (the random
    walk, T of the sheet, m = 1 and 4), and the named labels of position and heading."""
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import derived
    if world.spec_hash() != sheet['spec_hash']:
        raise ValueError('the world is not the world of the sheet')
    probs = RandomWalk().p[:world.A]
    d1 = derived.derive(world, probs, int(sheet['T']), 1)
    d4 = derived.derive(world, probs, int(sheet['T']), 4, alias1=d1.alias, named=False)
    lats = {lat.name: lat for lat in (derived.derived_latent(d1, 'derived_m1'), derived.derived_latent(d4, 'derived_m4'))}
    parts = {n: np.asarray(lat.glabel) for n, lat in lats.items()}
    named = {n: world.latents[n].label for n in EXCLUDE_IF_EQUAL if n in world.latents}
    return parts, named, lats


# ================================================================ Part B: L3
R2 = Path.home() / 'symm/results/project7/side_retention_20261118_r2'
SHEET = Path.home() / 'symm/results/project7/derived_20261119/info_sheets'
CELL_BASE = 1_000_000           # cells = loc0 * CELL_BASE + loc1 through stage2's SIZE
T_READ = 195                    # steps read per path (200 actions - k)
T_F = 200                       # states of a path in the f record (targets up to t + 5 = 199)
SETS = (('side', 'lag_discriminating'), ('side', 'lag_moved'),
        ('derived_m1', 'lag_secondary'), ('derived_m1', 'lag_primary'),
        ('derived_m4', 'lag_secondary'), ('derived_m4', 'lag_primary'))
CLOCK_NAME = {'lag_discriminating': 'secondary', 'lag_moved': 'primary',
              'lag_secondary': 'secondary', 'lag_primary': 'primary'}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def l3_world():
    """rooms_translation with derived_m1 and derived_m4 added, the sheet, the A6 result and the
    derived_m4 tables (group, side-oriented label, multi)."""
    from project7_retention.analysis import side_retention as sr
    from project7_retention.pomdp import derived
    world = sr.make_world()
    sheet = json.loads((SHEET / f'{world.spec_hash()}.json').read_text())
    parts, named, lats = sheet_partitions(world, sheet)
    a6 = a6_target(sheet, parts, named)
    W = derived.with_latents(world, lats)
    m4 = lats['derived_m4']
    side = world.latents['side'].label
    multi = derived._multi_label(m4.base, m4.label)
    if not partition_equals(m4.base, m4.label, side):
        raise SystemExit('derived_m4 is not side inside its groups; the side orientation does not apply')
    lab4 = np.where(multi, side, -1)
    if (lab4[multi] > 1).any():
        raise SystemExit('a derived_m4 group holds a state off the side cells')
    for g in np.unique(m4.base[multi]):
        if sorted(lab4[m4.base == g]) != [0, 1]:
            raise SystemExit('a derived_m4 group is not one A state and one B state')
    vis = world.channels['vision'].mean()
    for g in np.unique(m4.base[multi]):
        s = np.flatnonzero(m4.base == g)
        if not (vis[s] == vis[s[0]]).all():
            raise SystemExit('a derived_m4 group holds two views: its steps are not silent')
    m1 = lats['derived_m1']
    multi1 = derived._multi_label(m1.base, m1.label)
    for g in np.unique(m1.base[multi1]):
        st = np.flatnonzero(m1.base == g)
        if not (vis[st] == vis[st[0]]).all():
            raise SystemExit('a derived_m1 group holds two views: its steps are not silent')
    sizes = np.bincount(m1.base[multi1])
    a6['equal_checks'] = dict(
        m4_equals_side_in_groups=True, m4_groups=int(len(np.unique(m4.base[multi]))),
        m1_groups=int(len(np.unique(m1.base[multi1]))), m1_group_sizes=np.bincount(sizes[sizes > 0]).tolist(),
        m1_classes_per_group_max=int(m1.label[multi1].max()) + 1,
        m1_equals_side_in_groups=partition_equals(m1.base, m1.label, side),
        m1_equals_position_in_groups=partition_equals(m1.base, m1.label, named['position']),
        m4_equals_position_in_groups=partition_equals(m4.base, m4.label, named['position']),
        glabel_m1_equals_glabel_m4=partition_identical(parts['derived_m1'], parts['derived_m4']))
    return world, W, sheet, a6, dict(base=m4.base, lab=lab4, multi=multi), \
        dict(base=m1.base, lab=np.where(multi1, m1.label, -1), multi=multi1)


def _store_inputs(ds, j, tab, T):
    from project7_retention.analysis import side_retention as sr
    return sr.store_path(ds, j, tab, T)


def _obs(world, S, speed):
    vis, hd = world.channels['vision'], world.channels['hd']
    return dict(vision=vis.mean()[S], hd=hd.P.argmax(1)[S], speed=speed)


def rollout_errors(W, probs, S, obs, latents, horizon=HORIZON, n_anchor=T_READ):
    """Filter the paths of S (n, T+1) and return E_io (n, n_anchor), E_mem {latent: (n, n_anchor)},
    v5 {latent: (n, n_anchor)} recomputed from the filter (policy conditioning, oracle.py), and the
    posterior on `side` (n, T+1, 3). Rollout conditioning: module docstring."""
    from project7_retention.pomdp import oracle
    n, T1 = S.shape
    N = W.N
    probs = np.ascontiguousarray(np.broadcast_to(np.asarray(probs, float), (N, W.A)))
    P = W.policy_matrix(probs)
    PT, TT = P.T.tocsr(), [Ta.T.tocsr() for Ta in W.transition]
    chans = [W.channels[c] for c in sorted(W.channels) if c in obs]
    sp_ch, hd_ch = W.action_channels['speed'], W.channels['hd']
    O = W.channels['vision'].mean()
    G = [O]
    for _ in range(horizon - 1):
        G.append(P @ G[-1])
    p = np.empty((T1, N)); p[0] = W.start
    for t in range(T1 - 1):
        p[t + 1] = PT @ p[t]
    tabs = {nm: oracle._tables(W.latents[nm]) for nm in latents}
    b = np.empty((n, T1, N))
    Lt = np.empty((n, T1, N))
    pred = np.broadcast_to(W.start, (n, N))
    la = np.stack([sp_ch.likelihood(obs['speed'][:, t]) for t in range(T1 - 1)], 1)      # (n, T, A)
    for t in range(T1):
        L = np.prod([c.likelihood(obs[c.name][:, t]) for c in chans], axis=0)
        bt = pred * L
        bt /= bt.sum(1, keepdims=True)
        b[:, t], Lt[:, t] = bt, L
        if t < T1 - 1:
            pred = oracle._predict(TT, PT, probs, bt, la[:, t])
    side_post = (b.reshape(-1, N) @ np.eye(3)[W.latents['side'].label]).reshape(n, T1, 3)
    A = n_anchor
    rows_t = np.tile(np.arange(A), n)
    rows_p = np.repeat(np.arange(n), A)
    hdl = np.stack([hd_ch.likelihood(obs['hd'][:, t]) for t in range(T1)], 1)            # (n, T+1, N)
    y = O[S]                                                                                   # (n, T+1, D)

    def err(q0):
        q, e = q0, np.zeros(len(q0))
        for j in range(1, horizon + 1):
            q = oracle._predict(TT, PT, probs, q, la[rows_p, rows_t + j - 1])
            q = q * hdl[rows_p, rows_t + j]
            q /= q.sum(1, keepdims=True)
            e += ((q @ O - y[rows_p, rows_t + j]) ** 2).mean(1)
        return (e / horizon).reshape(n, A)

    B0 = b[:, :A].reshape(-1, N)
    E_io = err(B0)
    E_mem, v5 = {}, {}
    for nm in latents:
        w = p[:A][None] * Lt[:, :A]
        br = oracle._reset(B0, tabs[nm], w.reshape(-1, N))
        E_mem[nm] = err(br)
        b1 = oracle._predict(TT, PT, probs, B0, la[rows_p, rows_t])
        d1 = b1 - oracle._predict(TT, PT, probs, br, la[rows_p, rows_t])
        acc = np.zeros(len(d1))
        for Gi in G:
            acc += ((d1 @ Gi) ** 2).sum(1)
        v5[nm] = (acc / (O.shape[1] * horizon)).reshape(n, A)
    return E_io, E_mem, v5, side_post


def stage_oracle(a):
    import torch  # noqa: F401  (stage2 imports it; loaded here so the manifest names it)
    from project5_symmetry.analysis import stage2_retention as s2
    from project7_retention import provenance
    from project7_retention.analysis import side_retention as sr
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import derived, oracle
    out = Path(a.out)
    files = dict(a6=out / 'a6_target.json', trace=out / 'trace_derived.npz', f=out / 'f_record.npz', meta=out / 'oracle_record.json')
    for f in files.values():
        if f.exists():
            raise FileExistsError(f'{f} exists; a result is never overwritten')
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    world, W, sheet, a6, m4, m1 = l3_world()
    with open(files['a6'], 'x') as f:
        json.dump(_jsonable(a6), f, indent=1)
    print('A6:', {k: a6[k] for k in ('targets', 'v5', 'excluded', 'v5_over_position')}, flush=True)
    tab = sr.side_tables(world)
    probs = RandomWalk().p[:world.A]
    view32 = world.channels['vision'].mean().astype(np.float32)
    ds = s2.LazyTrajectoryDataset(a.store)
    n = len(ds) if a.max_store is None else min(len(ds), a.max_store)
    DER = ('derived_m1', 'derived_m4')
    rec = dict(state=np.empty((n, T_READ), np.int16))
    for nm in DER:
        rec |= {f'within_{nm}': np.empty((n, T_READ), np.float32), f'lag_primary_{nm}': np.empty((n, T_READ), np.int16),
                f'lag_secondary_{nm}': np.empty((n, T_READ), np.int16)}
    spec = {nm: derived.spec_of(W, nm, retro=True, field='none') for nm in DER}
    multis = dict(derived_m1=m1['multi'], derived_m4=m4['multi'])
    stats = dict(max_rows=0, cap_drops=0, censored={nm: 0 for nm in DER})
    for lo in range(0, n, a.chunk):
        ids = range(lo, min(lo + a.chunk, n))
        S, sp_ = [], []
        for j in ids:
            s, views, spd = _store_inputs(ds, j, tab, T_READ)
            if not np.array_equal(views, view32[s]):
                raise SystemExit(f'path {j}: stored views differ from the oracle world table')
            S.append(s); sp_.append(spd)
        S, sp_ = np.array(S), np.array(sp_)
        tr = derived.trace(W, probs, S, _obs(world, S, sp_), spec, chunk=16, max_rows=20_000, retro_channels=False)
        sl = slice(lo, lo + len(S))
        rec['state'][sl] = S
        for nm in DER:
            r = tr['latents'][nm]
            rec[f'within_{nm}'][sl] = r['within_bound']
            rec[f'lag_primary_{nm}'][sl], rec[f'lag_secondary_{nm}'][sl] = r['lag_primary'], r['lag_secondary']
            stats['censored'][nm] += tr['stats']['censored_steps'][nm]
            if not np.array_equal(r['twin_step'], multis[nm][S]):
                raise SystemExit(f'trace twin steps differ from the {nm} groups')
        stats['max_rows'] = max(stats['max_rows'], tr['stats']['max_rows'])
        stats['cap_drops'] += tr['stats']['cap_drops']
        if lo % (a.chunk * 20) == 0:
            print(f'{time.strftime("%H:%M:%S")} trace {sl.stop}/{n} paths, {time.time() - t0:.0f} s', flush=True)
    with open(files['trace'], 'xb') as f:
        np.savez_compressed(f, **rec)
    t1 = time.time()
    # ---- f record
    nf = min(a.f_paths, n)
    lat_f = ['side', 'room', 'derived_m1', 'derived_m4']
    fr = dict(E_io=np.empty((nf, T_READ)), state=np.empty((nf, T_F), np.int16))
    for nm in lat_f:
        fr |= {f'E_mem_{nm}': np.empty((nf, T_READ)), f'v5_{nm}': np.empty((nf, T_READ)),
               f'v5_filter_{nm}': np.empty((nf, T_READ))}
    for nm in ('side', 'room'):
        fr |= {f'lag_moved_{nm}': np.empty((nf, T_READ), np.int16), f'lag_discriminating_{nm}': np.empty((nf, T_READ), np.int16)}
    checks = dict(side_post_maxdiff=0.0, v5_maxdiff={nm: 0.0 for nm in lat_f}, v5_maxrel={nm: 0.0 for nm in lat_f})
    for lo in range(0, nf, a.f_chunk):
        ids = range(lo, min(lo + a.f_chunk, nf))
        S, sp_ = [], []
        for j in ids:
            s, views, spd = _store_inputs(ds, j, tab, T_F)
            if not np.array_equal(views, view32[s]):
                raise SystemExit(f'path {j}: stored views differ from the oracle world table')
            S.append(s); sp_.append(spd)
        S, sp_ = np.array(S), np.array(sp_)
        obs = _obs(world, S, sp_)
        res = oracle.run(W, probs, S, obs, latents=lat_f, ks=(1, HORIZON))
        E_io, E_mem, v5f, side_post = rollout_errors(W, probs, S, obs, lat_f)
        sl = slice(lo, lo + len(S))
        fr['E_io'][sl], fr['state'][sl] = E_io, S
        checks['side_post_maxdiff'] = max(checks['side_post_maxdiff'], float(np.abs(side_post - res['side']['post']).max()))
        for nm in lat_f:
            v = res[nm]['value'][HORIZON][:, :T_READ]
            fr[f'E_mem_{nm}'][sl], fr[f'v5_{nm}'][sl], fr[f'v5_filter_{nm}'][sl] = E_mem[nm], v, v5f[nm]
            dmax = float(np.abs(v - v5f[nm]).max())
            checks['v5_maxdiff'][nm] = max(checks['v5_maxdiff'][nm], dmax)
            checks['v5_maxrel'][nm] = max(checks['v5_maxrel'][nm], dmax / max(float(v.max()), 1e-300))
        for nm in ('side', 'room'):
            fr[f'lag_moved_{nm}'][sl] = res[nm]['lag_moved'][:, :T_READ]
            fr[f'lag_discriminating_{nm}'][sl] = res[nm]['lag_discriminating'][:, :T_READ]
        del res, E_mem, v5f
    with open(files['f'], 'xb') as f:
        np.savez_compressed(f, **fr)
    meta = dict(a6=str(files['a6']), n_paths=n, steps=T_READ, f_paths=nf, f_steps=T_F, trace_stats=stats,
                f_checks=checks, seconds_trace=round(t1 - t0, 1), seconds_f=round(time.time() - t1, 1),
                world=world.name, spec_hash=world.spec_hash(), sheet_sha256=_sha(SHEET / f'{world.spec_hash()}.json'),
                sha256={k: _sha(v) for k, v in files.items() if k in ('trace', 'f')},
                peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                manifest=provenance.manifest(vars(a)))
    with open(files['meta'], 'x') as f:
        json.dump(_jsonable(meta), f, indent=1, default=str)
    print(json.dumps(_jsonable({k: meta[k] for k in ('trace_stats', 'f_checks', 'seconds_trace', 'seconds_f', 'peak_rss_mb')})), flush=True)


@contextmanager
def state_labels(label, cell):
    """stage2_retention reads label and cell of a step from label_rooms(pos); here pos = (state, 0)
    and both come from per-state tables. Restored on exit."""
    from project5_symmetry.analysis import stage2_retention as s2
    saved = s2.label_rooms, s2.SIZE, s2.TAIL
    loc = np.stack([cell // CELL_BASE, cell % CELL_BASE], 1)

    def label_rooms(pos, mode=None):
        k = np.asarray(pos)[:, 0].astype(int)
        return label[k], loc[k]
    s2.label_rooms, s2.SIZE = label_rooms, CELL_BASE
    try:
        yield
    finally:
        s2.label_rooms, s2.SIZE, s2.TAIL = saved


def estimate(e, label, cell, seed, cache):
    """The paper's estimator (retention.paper_retention) on set e, with R30 added as
    side_retention.side_retention adds it."""
    from project5_symmetry.analysis import stage2_retention as s2
    from project7_retention.analysis.retention import paper_retention
    code = {'net_logit': (e['H'], s2.logit)}
    with state_labels(label, cell):
        s2.TAIL = 20
        rows, summ = paper_retention(e, seed, code, cache)
        s2.TAIL = 31
        _, s31 = paper_retention(e, seed, code, cache)
    summ['rho_tail31_net_logit'] = s31.get('rho_tail_net_logit', np.nan)
    return rows, summ


def balanced_k(label, group, rng, idx):
    """stage2_retention.balanced for K classes: inside each group, the same number of states of every
    class present among idx (the smallest count), drawn without replacement; groups with fewer than 2
    classes present are left out. With 2 classes it draws as stage2's balanced does."""
    idx = np.asarray(idx, int)
    keep = []
    for g in np.unique(group[idx]):
        m = idx[group[idx] == g]
        parts = [m[label[m] == k] for k in np.unique(label[m])]
        if len(parts) < 2:
            continue
        n = min(len(p) for p in parts)
        for p in parts:
            keep.extend(rng.choice(p, n, replace=False))
    return np.asarray(keep, dtype=int)


def groupwise_predictions(codes, label, group, tid, eligible, seed):
    """Path-held-out predictions with one decoder per alias group: GroupKFold(5) by path as
    stage2_retention.path_predictions; per fold, training states balanced over classes per group
    (balanced_k); per group with >= 2 classes in the balanced training set, one StandardScaler and one
    decoder per code, applied to the held-out states of that group. -1: no decoder for the state's
    group in its fold (the state is not scored)."""
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)
    ix = np.flatnonzero(eligible)
    pred = {name: np.full(len(label), -1) for name in codes}
    for tr, te in GroupKFold(n_splits=5).split(ix, groups=tid[ix]):
        tr, te = ix[tr], ix[te]
        trb = balanced_k(label, group, rng, tr)
        for g in np.unique(group[trb]):
            a, b = trb[group[trb] == g], te[group[te] == g]
            if not len(b):
                continue
            for name, (X, make) in codes.items():
                sc = StandardScaler().fit(X[a])
                pred[name][b] = make().fit(sc.transform(X[a]), label[a]).predict(sc.transform(X[b]))
    return pred


def groupwise_retention(e, label_of_state, group_of_state, seed):
    """rho per lag bin with one decoder per alias group: the paper's codes (net_logit, mem_logit, five
    path-identity draws), F = mean(mem, path), B = mean bound of the scored states, rho = (R - F) / (B - F),
    scored on a subset of each bin balanced over classes per group (balanced_k) among states with a
    decoder. Half-life as stage2_retention (bins with >= 50 scored states); rho20 on lags >= 20."""
    from project5_symmetry.analysis import stage2_retention as s2
    k = e['pos'][:, 0].astype(int)
    label, group = label_of_state[k], group_of_state[k]
    codes = {'net_logit': (e['H'], s2.logit)} | s2.null_codes(e, seed)
    pred = groupwise_predictions(codes, label, group, e['tid'], label >= 0, seed)
    ok = pred['net_logit'] >= 0
    srng = np.random.default_rng(seed + 11)

    def score(sel):
        ix = balanced_k(label, group, srng, np.flatnonzero(sel & ok))
        if not len(ix):
            return None, 0, ix
        acc = s2.merge_path({name: float(np.mean(p[ix] == label[ix])) for name, p in pred.items()})
        return acc, len(ix), ix
    rows = []
    for lo, hi in s2.BINS:
        acc, n, ix = score((e['lag'] >= lo) & (e['lag'] <= hi))
        row = dict(lo=lo, hi=hi, n_scored=n, n_paths=int(len(np.unique(e['tid'][ix]))) if n else 0,
                   lag_mean=float(e['lag'][ix].mean()) if n else np.nan, F=np.nan, B=np.nan,
                   n_classes_mean=float(np.mean([len(np.unique(label[ix][group[ix] == g])) for g in np.unique(group[ix])])) if n else np.nan)
        if n:
            F, B = 0.5 * (acc['mem_logit'] + acc['path_logit']), float(np.mean(e['B'][ix]))
            row |= dict(F=F, B=B)
            for name in ('net_logit', 'mem_logit', 'path_logit'):
                row[name] = acc[name]
                row[f'rho_{name}'] = (acc[name] - F) / (B - F) if B > F else np.nan
        rows.append(row)
    r = [x for x in rows if x['n_scored'] >= 50]
    summ = dict(n_elig=int(len(label)), n_elig_paths=int(len(np.unique(e['tid']))), n_no_decoder=int((~ok).sum()),
                half_lag_net_logit=s2.half_lag([x['lag_mean'] for x in r], [x['rho_net_logit'] for x in r]))
    acc, n, ix = score(e['lag'] >= 20)
    if n:
        F, B = 0.5 * (acc['mem_logit'] + acc['path_logit']), float(np.mean(e['B'][ix]))
        summ |= dict(n_tail=n, rho_tail_net_logit=(acc['net_logit'] - F) / (B - F) if B > F else np.nan)
    return rows, summ


def collect(model, ds, seed, max_paths, quota, specs):
    """One pass over the paths in side_retention.collect_side's order and batches. specs: name ->
    function(j, positions, headings) returning (states, mask, lag, B) for the T_READ steps of path j.
    Returns name -> set
    with H, x, pos (state, 0), lag, tid, B, step."""
    import torch
    from project5_symmetry.analysis import stage2_retention as s2
    from project7_retention.analysis import side_retention as sr
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(ds), generator=g)[:max_paths]
    Ta = ds[0][1].shape[0]
    T = Ta - model.k
    keys = ('H', 'x', 'pos', 'lag', 'tid', 'B', 'step')
    sets = {k: {f: [] for f in keys} for k in specs}
    filled = {k: np.zeros(len(s2.BINS), int) for k in specs}
    with torch.no_grad():
        for i in range(0, len(order), 100):
            ids = [int(j) for j in order[i:i + 100]]
            items = [ds[j] for j in ids]
            O = torch.stack([it[0][:Ta] for it in items]); A = torch.stack([it[1] for it in items])
            H = model._forward_main_trajectory(O, A)[:, :Ta - model.k].numpy()
            for (obs, act, pos, hd), h, j in zip(items, H, ids):
                x = np.concatenate([obs.numpy()[:T], act.numpy()[:T]], 1)
                for name, fn in specs.items():
                    S, m, lag, B = fn(j, pos.numpy().astype(int)[:T], hd.numpy().astype(int)[:T])
                    keep = sr.take(m, lag, filled[name], quota)
                    f = dict(H=h[keep], x=x[keep], pos=np.stack([S[keep], np.zeros(len(keep), int)], 1),
                             lag=lag[keep], tid=np.full(len(keep), j), B=B[keep], step=keep)
                    for k in keys:
                        sets[name][k].append(f[k])
    return {name: {k: np.concatenate(v, 0) for k, v in d.items()} for name, d in sets.items()}


def net_errors(model, ds, n, seed, sigma, batch=50, horizon=HORIZON):
    """E_net (n, T_READ): squared error of the network rollout, mean over horizons 1..5 and pixels,
    on store paths 0..n-1; the initial state as retention.prediction_loss draws it. Also returns
    the largest difference between the rollout targets and the stored views."""
    import torch
    items = [ds[j] for j in range(n)]
    obs = torch.stack([x[0] for x in items]); act = torch.stack([x[1] for x in items])
    g = torch.Generator().manual_seed(1000 + seed)
    h0 = torch.rand(n, model.rnn.cell.hidden_size, generator=g) * sigma
    E, tgt_diff = np.empty((n, T_READ)), 0.0
    for i in range(0, n, batch):
        with torch.no_grad():
            pred, _, tgt = model(obs[i:i + batch], act[i:i + batch], state=h0[i:i + batch])
        for th in range(1, horizon + 1):
            tgt_diff = max(tgt_diff, float((tgt[:, th] - obs[i:i + batch, th:th + T_READ]).abs().max()))
        E[i:i + batch] = ((pred[:, 1:horizon + 1] - tgt[:, 1:horizon + 1]) ** 2).mean((1, 3)).numpy()
    return E, tgt_diff


def lag_bins():
    from project5_symmetry.analysis import stage2_retention as s2
    return s2.BINS


def f_table(E_net, fr, rec, lab_side, lab_room, lab4, multi1):
    """f per latent: overall, at lag 4 per clock, and by lag bin per clock; per class of the true
    state: A, B, other (side, room, derived_m4 oriented by side); derived_m1: 1 = in an alias group
    with two or more classes, 0 = not (its class indices have no shared orientation)."""
    S = fr['state'][:, :T_READ]
    n = len(S)
    der = lambda nm: {'secondary': rec[f'lag_secondary_{nm}'][:n], 'primary': rec[f'lag_primary_{nm}'][:n]}  # noqa: E731
    lat = dict(side=(lab_side, {'secondary': fr['lag_discriminating_side'], 'primary': fr['lag_moved_side']}),
               room=(lab_room, {'secondary': fr['lag_discriminating_room'], 'primary': fr['lag_moved_room']}),
               derived_m1=(multi1, der('derived_m1')), derived_m4=(lab4, der('derived_m4')))
    rows = []
    for nm, (lab, clocks) in lat.items():
        mask = fr[f'v5_{nm}'] > VALUE_EPS
        cls = np.where(lab[S] >= 0, lab[S], 2)
        base = readout_f(E_net, fr['E_io'], fr[f'E_mem_{nm}'], mask, cls)
        rows.append(dict(latent=nm, clock='none', lo=np.nan, hi=np.nan, **{k: base[k] for k in ('f', 'n', 'excess_net', 'excess_mem')},
                         **{f'f_class{c}': v['f'] for c, v in base['by_class'].items()},
                         **{f'n_class{c}': v['n'] for c, v in base['by_class'].items()}))
        for cname, lag in clocks.items():
            for lo, hi in lag_bins():
                r = readout_f(E_net, fr['E_io'], fr[f'E_mem_{nm}'], mask & (lag >= lo) & (lag <= hi))
                rows.append(dict(latent=nm, clock=cname, lo=lo, hi=hi, **{k: r[k] for k in ('f', 'n', 'excess_net', 'excess_mem')}))
    return rows


def stage_network(a):
    import sklearn
    import torch
    from project5_symmetry.analysis import stage2_retention as s2
    from project7_retention import provenance
    from project7_retention.analysis import side_retention as sr
    torch.set_num_threads(min(4, a.threads))
    sklearn.set_config(working_memory=256)
    out = Path(a.out)
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    meta = ck['meta']
    assert meta['mode'] == 'translation' and float(meta.get('tint', 0.0)) == 0.0, meta
    seed = int(meta['seed'])
    files = {k: out / 'parts' / f's{seed}_{k}' for k in ('summary.csv', 'curves.csv', 'f.csv', 'provenance.json')}
    for f in files.values():
        if f.exists():
            raise FileExistsError(f'{f} exists; a result is never overwritten')
    (out / 'parts' / 'cache').mkdir(parents=True, exist_ok=True)
    cache = str(out / 'parts' / 'cache' / f's{seed}')
    world, W, sheet, a6, m4, m1 = l3_world()
    tab = sr.side_tables(world)
    r2meta = json.loads((Path(a.r2) / 'oracle_store_paths.json').read_text())
    if r2meta['spec_hash'] != world.spec_hash():
        raise SystemExit('the r2 oracle record is not of this world')
    rec = dict(np.load(Path(a.r2) / 'oracle_store_paths.npz'))
    rm4 = dict(np.load(out / 'trace_derived.npz'))
    if not np.array_equal(rm4['state'], rec['state'][:len(rm4['state'])]):
        raise SystemExit('the derived trace and the r2 record hold different states')
    tabs_d = dict(derived_m1=m1, derived_m4=m4)
    side_label = tab['label']
    side_cell = np.where(side_label >= 0, tab['loc'][:, 0] * sr.WIDTH + tab['loc'][:, 1], -1)
    m4_cell = np.where(m4['multi'], m4['base'], -1)

    def side_spec(clock):
        def fn(j, p, h):
            S = tab['sid'][p[:, 0], p[:, 1], h]
            if not np.array_equal(S, rec['state'][j]):
                raise SystemExit(f'path {j}: states differ from the oracle record')
            lag = rec[clock][j].astype(int)
            return S, sr.eligible(tab, S, rec['bound'][j], lag, 'all'), lag, sr.ceiling(rec['post_ab'][j])
        return fn

    def der_spec(nm, clock):
        def fn(j, p, h):
            S = rm4['state'][j].astype(int)
            lag = rm4[f'{clock}_{nm}'][j].astype(int)
            wb = rm4[f'within_{nm}'][j].astype(float)
            return S, tabs_d[nm]['multi'][S] & (wb >= sr.BOUND_MIN) & (lag >= 0), lag, wb
        return fn

    specs = {f'{lat}:{c}': (side_spec(c) if lat == 'side' else der_spec(lat, c)) for lat, c in SETS}
    ds = s2.LazyTrajectoryDataset(a.store)
    model = s2.model_from_checkpoint(ck, torch.device('cpu'))
    sets = collect(model, ds, seed, a.max_paths, a.bin_quota, specs)
    ident = dict(seed=seed, checkpoint=str(a.checkpoint), step=ck['step'])
    r2c = [r for r in csv.DictReader(open(Path(a.r2) / 'parts' / f's{seed}_curves.csv'))
           if r['label'] == 'side' and r['cells'] == 'all']
    row, curves = dict(ident), []
    for name in list(sets):
        e = sets.pop(name)
        lat, clock = name.split(':')
        if lat == 'derived_m1':
            rows, summ = groupwise_retention(e, m1['lab'], m1['base'], seed)
        else:
            lab, cell = (side_label, side_cell) if lat == 'side' else (m4['lab'], m4_cell)
            rows, summ = estimate(e, lab, cell, seed, f'{cache}_{lat}_{clock}')
        curves += [ident | dict(latent=lat, clock=clock, lag_def=CLOCK_NAME[clock]) | r for r in rows]
        tag = f'{lat}_{CLOCK_NAME[clock]}'
        row |= {f'half_{tag}': summ.get('half_lag_net_logit', np.nan), f'rho4_{tag}': rho_at_lag(rows, LAG4, 'rho_net_logit'),
                f'n4_{tag}': next((r['n_scored'] for r in rows if r['lo'] == LAG4 and r['hi'] == LAG4), 0),
                f'rho20_{tag}': summ.get('rho_tail_net_logit', np.nan), f'rho31_{tag}': summ.get('rho_tail31_net_logit', np.nan),
                f'n_elig_{tag}': summ.get('n_elig', 0), f'n_paths_{tag}': summ.get('n_elig_paths', 0),
                f'half_countrule_{tag}': s2.half_lag([r['lag_mean'] for r in rows if r['n_scored'] >= MIN_SPLIT],
                                                     [r['rho_net_logit'] for r in rows if r['n_scored'] >= MIN_SPLIT])}
        if lat == 'side':
            old = [r for r in r2c if r['clock'] == clock]
            new = {(int(r['lo']), int(r['hi'])): r for r in rows}
            diff = 0.0
            for r in old:
                v_old, v_new = float(r['rho_net_logit'] or 'nan'), float(new[(int(r['lo']), int(r['hi']))]['rho_net_logit'])
                if np.isnan(v_old) != np.isnan(v_new) or int(float(r['n_scored'])) != int(new[(int(r['lo']), int(r['hi']))]['n_scored']):
                    diff = np.inf
                elif np.isfinite(v_old):
                    diff = max(diff, abs(v_old - v_new))
            row[f'r2_maxdiff_{tag}'] = diff
        del e
    # ---- readout f
    fr = dict(np.load(out / 'f_record.npz'))
    nf = len(fr['E_io'])
    if not np.array_equal(fr['state'][:, :T_READ], rm4['state'][:nf]):
        raise SystemExit('the f record and the derived_m4 trace hold different paths')
    E_net, tgt_diff = net_errors(model, ds, nf, seed, float(meta['hidden_init_sigma']))
    S = fr['state']
    view = world.channels['vision'].mean().astype(np.float32)
    row['f_target_view_maxdiff'] = tgt_diff
    row['f_store_view_check'] = bool(all(np.array_equal(ds[j][0].numpy()[:T_F], view[S[j]]) for j in range(min(nf, 50))))
    row |= dict(E_net_mean=float(E_net.mean()), E_io_mean=float(fr['E_io'].mean()),
                frac_steps_net_below_io=float((E_net < fr['E_io']).mean()))
    room_lab = np.where(world.latents['room'].label < 2, world.latents['room'].label, -1)
    frows = [ident | r for r in f_table(E_net, fr, rm4, side_label, room_lab, m4['lab'], m1['multi'].astype(int))]
    for r in frows:
        if r['clock'] == 'none':
            row[f'f_{r["latent"]}'], row[f'n_f_{r["latent"]}'] = r['f'], r['n']
        elif r['lo'] == LAG4 and r['hi'] == LAG4:
            row[f'f4_{r["latent"]}_{r["clock"]}'], row[f'n_f4_{r["latent"]}_{r["clock"]}'] = r['f'], r['n']
    del model
    row |= dict(n_paths_read=a.max_paths, bin_quota=a.bin_quota, f_paths=nf,
                peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    _write(files['curves.csv'], curves)
    _write(files['f.csv'], frows)
    _write(files['summary.csv'], [row])
    with open(files['provenance.json'], 'x') as f:
        json.dump(provenance.manifest(vars(a)) | dict(script_sha256=_sha(__file__)), f, indent=1, default=str)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


def stage_aggregate(a):
    import pandas as pd
    out = Path(a.out)
    files = dict(net=out / 'L3_per_network.csv', curves=out / 'L3_curves.csv', f=out / 'L3_f.csv',
                 table=out / 'L3_table.csv', fig=out / 'L3_retention.png', manifest=out / 'manifest.json')
    for f in files.values():
        if f.exists():
            raise FileExistsError(f'{f} exists; a result is never overwritten')
    read = lambda kind: pd.concat([pd.read_csv(f) for f in sorted((out / 'parts').glob(f's*_{kind}.csv'))], ignore_index=True)  # noqa: E731
    net, curves, fdf = read('summary').sort_values('seed'), read('curves'), read('f')
    r2net = pd.read_csv(Path(a.r2) / 'side_retention_per_network.csv').set_index('seed')
    r2cur = pd.read_csv(Path(a.r2) / 'side_retention_curves.csv')
    net['half_room_published'] = net['seed'].map(r2net['half_room_published'])
    net['half_room_old'] = net['seed'].map(r2net['half_room_old'])
    net['half_room_secondary'] = net['seed'].map(r2net['half_side_discriminating_roomonly'])
    net['half_room_primary'] = net['seed'].map(r2net['half_side_moved_roomonly'])
    old = r2cur[(r2cur['label'] == 'room') & (r2cur['path'] == 'old')]
    net['rho4_room_old'] = net['seed'].map({s: rho_at_lag(g.to_dict('records'), LAG4, 'rho_net_logit') for s, g in old.groupby('seed')})
    for clock, tag in (('lag_discriminating', 'secondary'), ('lag_moved', 'primary')):
        ro = r2cur[(r2cur['label'] == 'side') & (r2cur['cells'] == 'room') & (r2cur['clock'] == clock)]
        net[f'rho4_room_{tag}'] = net['seed'].map({s: rho_at_lag(g.to_dict('records'), LAG4, 'rho_net_logit') for s, g in ro.groupby('seed')})
    net.to_csv(files['net'], index=False, mode='x')
    curves.to_csv(files['curves'], index=False, mode='x')
    fdf.to_csv(files['f'], index=False, mode='x')

    def med(col):
        v = net[col].to_numpy(float) if col in net else np.full(len(net), np.nan)
        fin = v[np.isfinite(v)]
        return dict(median=float(np.median(fin)) if len(fin) else np.nan, lo=float(fin.min()) if len(fin) else np.nan,
                    hi=float(fin.max()) if len(fin) else np.nan, n_finite=int(len(fin)), n_inf=int(np.isinf(v).sum()),
                    n_nan=int(np.isnan(v).sum()))
    table = []
    spec = [('room, room cells, paper clock (14.6-step result)', 'paper', 'half_room_old', 'rho4_room_old', None, None),
            ('room (side on room cells)', 'secondary', 'half_room_secondary', 'rho4_room_secondary', 'f_room', 'f4_room_secondary'),
            ('room (side on room cells)', 'primary', 'half_room_primary', 'rho4_room_primary', 'f_room', 'f4_room_primary'),
            ('side, all side cells', 'secondary', 'half_side_secondary', 'rho4_side_secondary', 'f_side', 'f4_side_secondary'),
            ('side, all side cells', 'primary', 'half_side_primary', 'rho4_side_primary', 'f_side', 'f4_side_primary'),
            ('derived_m1 (A6 target)', 'secondary', 'half_derived_m1_secondary', 'rho4_derived_m1_secondary', 'f_derived_m1', 'f4_derived_m1_secondary'),
            ('derived_m1 (A6 target)', 'primary', 'half_derived_m1_primary', 'rho4_derived_m1_primary', 'f_derived_m1', 'f4_derived_m1_primary'),
            ('derived_m4', 'secondary', 'half_derived_m4_secondary', 'rho4_derived_m4_secondary', 'f_derived_m4', 'f4_derived_m4_secondary'),
            ('derived_m4', 'primary', 'half_derived_m4_primary', 'rho4_derived_m4_primary', 'f_derived_m4', 'f4_derived_m4_primary')]
    for name, clock, h, r4, f, f4 in spec:
        row = dict(latent=name, lag=clock)
        for key, col in (('half_life', h), ('rho4', r4), ('f', f), ('f_lag4', f4)):
            if col is None:
                continue
            m = med(col)
            row |= {f'{key}_median': m['median'], f'{key}_min': m['lo'], f'{key}_max': m['hi'],
                    f'{key}_n_finite': m['n_finite'], f'{key}_n_inf': m['n_inf'], f'{key}_n_nan': m['n_nan']}
        table.append(row)
    pd.DataFrame(table).to_csv(files['table'], index=False, mode='x')
    _figure(old, curves, files['fig'])
    doc = dict(command=' '.join(sys.argv), n_networks=int(len(net)),
               inputs=dict(r2=str(a.r2), r2_per_network_sha256=_sha(Path(a.r2) / 'side_retention_per_network.csv'),
                           r2_curves_sha256=_sha(Path(a.r2) / 'side_retention_curves.csv'),
                           oracle_record=json.loads((out / 'oracle_record.json').read_text()),
                           checkpoints={str(c): _sha(c) for c in net['checkpoint']}),
               a6=json.loads((out / 'a6_target.json').read_text()),
               stage_commands={f.name: ' '.join(json.loads(f.read_text())['argv']) for f in sorted((out / 'parts').glob('s*_provenance.json'))},
               script_sha256=_sha(__file__),
               outputs={f.name: _sha(f) for k, f in files.items() if k != 'manifest'})
    with open(files['manifest'], 'x') as f:
        json.dump(_jsonable(doc), f, indent=1, default=str)
    print(pd.DataFrame(table).to_string(), flush=True)


def _figure(old, curves, path):
    """Median rho over networks against the mean lag of each bin: the paper's probe (room, room
    cells, paper clock) and the derived target under both lags; side for reference."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def medcurve(df):
        df = df[df['n_scored'] >= MIN_SPLIT]
        g = df.groupby(['lo', 'hi']).agg(lag=('lag_mean', 'median'), rho=('rho_net_logit', 'median'),
                                         n=('seed', 'nunique')).reset_index()
        g = g[g['n'] >= 6].sort_values('lag')
        return g['lag'].to_numpy(), g['rho'].to_numpy()
    lines = [('room, room cells, paper clock (the 14.6-step probe)', old, '#2a8c5a', '-', 'o'),
             ('derived_m1 (A6 target), secondary lag', curves[(curves['latent'] == 'derived_m1') & (curves['lag_def'] == 'secondary')], '#1f6fb4', '-', 's'),
             ('derived_m1 (A6 target), primary lag', curves[(curves['latent'] == 'derived_m1') & (curves['lag_def'] == 'primary')], '#1f6fb4', '--', 's'),
             ('side, all side cells, secondary lag', curves[(curves['latent'] == 'side') & (curves['lag_def'] == 'secondary')], '#c46a1b', '-', '^'),
             ('side, all side cells, primary lag', curves[(curves['latent'] == 'side') & (curves['lag_def'] == 'primary')], '#c46a1b', '--', '^')]
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    for label, df, c, ls, mk in lines:
        x, y = medcurve(df)
        ax.plot(x, y, ls, color=c, marker=mk, ms=3.5, lw=1.4, label=label)
    ax.axhline(0.5, color='#888888', lw=0.8, ls=':')
    ax.axhline(0.0, color='#bbbbbb', lw=0.6)
    ax.set_xscale('symlog', linthresh=10)
    ax.set_xlabel('steps since the last informative event (bin mean lag)')
    ax.set_ylabel('retention rho = (R - F) / (B - F)')
    ax.set_title('8 translated-room networks, median per bin (bins with >= 200 states in >= 6 networks)', fontsize=8)
    ax.legend(fontsize=7, frameon=False)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def stage_a6(a):
    """A6 for every world of predictions/L4.json that has an information sheet. Unequal class counts
    prove that two partitions differ; where a candidate's count equals the count of position or
    heading, the world is rebuilt (analysis/pomdp_derived.build, spec hash checked against the sheet)
    and the partitions are compared state by state. Writes DIR/a6_all_worlds.json."""
    from project7_retention.analysis import pomdp_derived as pd_
    out = Path(a.out) / 'a6_all_worlds.json'
    if out.exists():
        raise FileExistsError(f'{out} exists; a result is never overwritten')
    l4 = json.loads((Path(__file__).resolve().parents[1] / 'predictions' / 'L4.json').read_text())
    reg = pd_.registry()
    res = {}
    for tag, entry in l4['entries'].items():
        sheet_file = Path(entry['information_sheet'].replace('~', str(Path.home()), 1))
        if not sheet_file.exists():
            res[tag] = dict(status='no information sheet', sheet=str(sheet_file))
            print(tag, 'no information sheet', flush=True)
            continue
        sheet = json.loads(sheet_file.read_text())
        named_k = {n: sheet['distinctions']['named'][n]['K'] for n in EXCLUDE_IF_EQUAL if n in sheet['distinctions']['named']}
        blocks = {c: sheet['distinctions']['derived'][c.split('_')[1]]['bisimulation']['n_blocks_final'] for c in CANDIDATES}
        if all(blocks[c] != k for c in CANDIDATES for k in named_k.values()):
            # no named latent to compare against: nothing is excluded, which unequal counts prove
            r = a6_target(sheet, {c: np.zeros(1) for c in CANDIDATES}, {}) | dict(method='class counts differ')
            r['n_classes'] = blocks | named_k
        else:
            key = tag if tag in reg else next((t for t, v in reg.items() if v.get('spec_hash') == sheet['spec_hash']), None)
            if key is None:
                res[tag] = dict(status='world not in the registry', sheet=str(sheet_file))
                print(tag, 'world not in the registry', flush=True)
                continue
            world = pd_.build(reg[key])
            p_, named, _ = sheet_partitions(world, sheet)      # raises when the spec hash differs
            r = a6_target(sheet, p_, named) | dict(method='partition identity, world rebuilt', registry_tag=key)
        res[tag] = dict(status='ok', sheet=str(sheet_file)) | r
        print(tag, r['method'], 'targets', r['targets'], 'excluded', r['excluded'], 'classes', r['n_classes'], flush=True)
    with open(out, 'x') as f:
        json.dump(_jsonable(res), f, indent=1)


PILOT_CONFIG = Path(__file__).resolve().parents[1] / 'configs' / 'L4_pilot_contrast.json'
CLOCKS_D = (('secondary', 'lag_secondary'), ('primary', 'lag_primary'))


def l4_world(tag):
    """(world, sheet or None, registry entry tag) of an L4 world, rebuilt by analysis/pomdp_derived and
    checked against the spec hash of its sheet (when the sheet exists)."""
    from project7_retention.analysis import pomdp_derived as pd_
    l4 = json.loads((Path(__file__).resolve().parents[1] / 'predictions' / 'L4.json').read_text())
    sheet_file = Path(l4['entries'][tag]['information_sheet'].replace('~', str(Path.home()), 1))
    sheet = json.loads(sheet_file.read_text()) if sheet_file.exists() else None
    reg = pd_.registry()
    want = sheet['spec_hash'] if sheet else reg.get(tag, {}).get('spec_hash')
    key = tag if tag in reg else next((t for t, v in reg.items() if want and v.get('spec_hash') == want), None)
    if key is None:
        raise SystemExit(f'{tag}: not in the world registry')
    world = pd_.build(reg[key])
    if sheet and world.spec_hash() != sheet['spec_hash']:
        raise SystemExit(f'{tag}: rebuilt spec hash differs from the sheet')
    return world, sheet, key


def derived_of(world, T):
    """derived_m1 and derived_m4 of a world (random walk, window 1 and 4, marginal over T steps)."""
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import derived
    probs = RandomWalk().p[:world.A]
    d1 = derived.derive(world, probs, T, 1)
    d4 = derived.derive(world, probs, T, 4, alias1=d1.alias, named=False)
    return {lat.name: lat for lat in (derived.derived_latent(d1, 'derived_m1'), derived.derived_latent(d4, 'derived_m4'))}


class Lag4:
    """Lag-4 bookkeeping of one latent and one clock over paths in order: eligible states per path
    (in an alias group with two or more classes, within-group bound >= 0.99, lag exactly 4), the
    first QUOTA of them (stage2's per-bin quota, path order), and the class-balanced count of those
    (balanced_k: what the count rule is applied to; a group without a decoder in its fold would
    lower it further)."""

    def __init__(self, lat, quota):
        from project7_retention.pomdp import derived
        self.multi = derived._multi_label(lat.base, lat.label)
        self.base, self.label, self.quota = lat.base, lat.label, quota
        self.per_path, self.kept = [], []

    def add(self, S, within, lag):
        m = self.multi[S] & (within >= 0.99) & (lag == LAG4)
        self.per_path += m.sum(1).tolist()
        room = self.quota - len(self.kept)
        if room > 0:
            st = S[m][:room]                       # row-major: path order, then step order
            self.kept += st.tolist()

    def summary(self, n_target=HELDOUT_PATHS):
        c = np.asarray(self.per_path, float)
        n = len(c)
        kept = np.asarray(self.kept, int)
        lab, grp = self.label[kept], self.base[kept]
        bal = int(sum(len(np.unique(lab[grp == g])) * min(np.bincount(lab[grp == g])[np.unique(lab[grp == g])])
                      for g in np.unique(grp) if len(np.unique(lab[grp == g])) >= 2)) if len(kept) else 0
        tot = float(c.sum())
        est = tot * n_target / n if n else np.nan
        half = 1.96 * c.std(ddof=1) * math.sqrt(n) * n_target / n if n > 1 else np.nan
        frac = bal / len(kept) if len(kept) else np.nan
        return dict(n_paths=n, eligible=int(tot), kept=int(len(kept)), balanced=bal, balanced_frac=frac,
                    eligible_at_target=est, eligible_at_target_lo=est - half, eligible_at_target_hi=est + half,
                    scored_at_target=(bal if n >= n_target else min(est, self.quota) * frac) if len(kept) else 0.0,
                    exact=bool(n >= n_target))


def heldout_chunks(world, W, names, n_paths, chunk, T=200):
    """Per chunk of the bridge's held-out paths (bridge.paths, key (HELDOUT_STREAM,), path j = path j of
    every call): (lo, states (m, T+1), actions (m, T), observations sliced to steps 0..T_READ-1, trace
    of `names` with retrospective lags). Observations: World.observe with seed HELDOUT_STREAM and batch =
    the chunk index (the noise of a noisy channel then depends on the chunk size; noise-free channels do
    not)."""
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import derived
    from project7_retention.training import bridge
    probs = RandomWalk().p[:world.A]
    spec = {nm: derived.spec_of(W, nm, retro=True, field='none') for nm in names}
    max_rows = int(max(300, 0.025 * 2 ** 31 // (8 * world.N)))      # 54 MB per row array
    for b, lo in enumerate(range(0, n_paths, chunk)):
        m = min(chunk, n_paths - lo)
        st, ac = bridge.paths(world, m, T, (bridge.HELDOUT_STREAM,), start=lo)
        o = world.observe(st, ac, bridge.HELDOUT_STREAM, batch=b)
        o = {k: (v[:, :T_READ] if k in world.channels else v[:, :T_READ - 1]) for k, v in o.items()}
        S = st[:, :T_READ].astype(np.int64)
        tr = derived.trace(W, probs, S, o, spec, chunk=16, max_rows=max_rows, retro_channels=False)
        yield lo, st, ac, S, tr['latents']


def stage_feasibility(a):
    """Oracle only. Per L4 world (--tags; one process per world group): the amended A6 target, its V5,
    and the lag-4 counts of each target (derived_m1 when the world is dropped) under both retrospective clocks on the first
    --feas-paths held-out paths (T = 200, the trainer's length), extrapolated to HELDOUT_PATHS when fewer
    paths are read (paths are independent; 95% interval from the per-path counts). --survey: only the A6
    result and the number of states in alias groups with two or more classes (0 means no eligible step).
    Writes DIR/feasibility_<tag>.json. Peak: derived.trace with max_rows = 54 MB / (8 N) rows per array
    (about 6 such arrays live: 0.3 GB), the derivation (window dictionaries 0.3 GB at N = 22,340), torch
    and the world 0.4 GB. Measured before this change: 1.92 GiB at N = 22,340 with two latents and 107 MB
    rows. Bound: 1.6 GB."""
    from project7_retention.pomdp import derived
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for tag in a.tags:
        f = out / f'feasibility_{tag}.json' if not a.survey else out / f'survey_{tag}.json'
        if f.exists():
            raise FileExistsError(f'{f} exists')
        t0 = time.time()
        world, sheet, key = l4_world(tag)
        T = int(sheet['T']) if sheet else 200
        lats = derived_of(world, T)
        named = {n: world.latents[n].label for n in EXCLUDE_IF_EQUAL if n in world.latents}
        a6 = a6_target(sheet, {n: np.asarray(l.glabel) for n, l in lats.items()}, named) if sheet else None
        multi = {n: int(derived._multi_label(l.base, l.label).sum()) for n, l in lats.items()}
        doc = dict(tag=tag, registry_tag=key, N=world.N, spec_hash=world.spec_hash(), sheet=bool(sheet), sheet_T=T,
                   a6=a6, states_in_multiclass_groups=multi, derive_s=round(time.time() - t0, 1))
        names = sorted(a6['targets'] or ['derived_m1']) if a6 else sorted(lats)    # the target only (cost)
        if not a.survey:
            W = derived.with_latents(world, lats)
            bk = {(nm, c): Lag4(lats[nm], a.bin_quota) for nm in names for c, _ in CLOCKS_D}
            for lo, st, ac, S, trl in heldout_chunks(world, W, names, a.feas_paths, a.chunk):
                for nm in names:
                    for c, key_ in CLOCKS_D:
                        bk[(nm, c)].add(S, trl[nm]['within_bound'], trl[nm][key_])
                print(f'{time.strftime("%H:%M:%S")} {tag} {lo + len(S)}/{a.feas_paths} paths {time.time() - t0:.0f} s', flush=True)
            doc['lag4'] = {nm: {c: bk[(nm, c)].summary() for c, _ in CLOCKS_D} for nm in names}
            doc['paths'] = a.feas_paths
        doc |= dict(seconds=round(time.time() - t0, 1), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        with open(f, 'x') as fh:
            json.dump(_jsonable(doc), fh, indent=1)
        print(json.dumps(_jsonable({k: doc[k] for k in doc if k not in ('a6',)} | dict(
            targets=a6['targets'] if a6 else None, v5=a6['v5'] if a6 else None))), flush=True)


def stage_pilot(a):
    """A7 contrast pilot for one world (--pilot-tag): its seed_<s>/ckpt_final.pt under --pilot-runs, the
    world from configs/L4_pilot_contrast.json (spec hash checked against the run's config.json), the
    amended A6 target from the world's sheet (none: 'pending sheet', both derived latents scored),
    HELDOUT_PATHS held-out paths streamed in chunks of --chunk: bridge.encode (a noise-free world:
    checked), derived.trace, the network's hidden states (pRNN_th main trajectory, torch seed = network
    seed), kept steps only; then groupwise_retention per derived latent and retrospective clock, and the
    lag-4 bookkeeping (Lag4). Writes DIR/pilot_<tag>.csv (curves), pilot_<tag>_summary.csv, pilot_<tag>.json.
    Peak memory, stated before the run: one chunk of 500 paths (views 500 x 201 x 147 x 4 B = 59 MB,
    hidden states 500 x 195 x 500 x 4 B = 195 MB, trace rows 20,000 x 616 x 8 B = 99 MB per array, about
    4 arrays); kept steps of 4 sets, at most 4 x 17 x 3,000 x (500 + 152) x 4 B = 532 MB; one
    groupwise_retention call 250 MB; torch 340 MB. Bound: 1.6 GB."""
    import torch
    from project7_retention import provenance
    from project7_retention.analysis import side_retention as sr
    from project7_retention.pomdp import derived
    from project7_retention.training import bridge, train
    torch.set_num_threads(min(4, a.threads))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = a.pilot_tag
    files = {k: out / f'pilot_{tag}{k}' for k in ('.csv', '_summary.csv', '.json')}
    for f in files.values():
        if f.exists():
            raise FileExistsError(f'{f} exists; a result is never overwritten')
    doc = json.loads(PILOT_CONFIG.read_text())['entries'][tag]['document']
    world = bridge.world_from_entry(doc)
    sh = world.spec_hash()
    runs = [p for p in Path(a.pilot_runs).glob('*/seed_*/ckpt_final.pt')
            if json.loads((p.parent / 'config.json').read_text())['spec_hash'] == sh]
    if len(runs) != 1:
        raise SystemExit(f'{tag}: {len(runs)} pilot checkpoints of this world')
    ckpt = runs[0]
    cfg = json.loads((ckpt.parent / 'config.json').read_text())
    sheet_file = SHEET / f'{sh}.json'
    sheet = json.loads(sheet_file.read_text()) if sheet_file.exists() else None
    lats = derived_of(world, int(sheet['T']) if sheet else 200)
    named = {n: world.latents[n].label for n in EXCLUDE_IF_EQUAL if n in world.latents}
    a6 = a6_target(sheet, {n: np.asarray(l.glabel) for n, l in lats.items()}, named) if sheet else None
    W = derived.with_latents(world, lats)
    lay = bridge.layout(world)
    vis = world.channels['vision'].mean()
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    seed = int(cfg.get('seed', ckpt.parent.name.split('_')[-1]))
    core = train.build_net(lay.obs_dim, lay.act_dim, int(cfg['k']), int(cfg['hidden']), 0).core
    core.load_state_dict(ck['model'], strict=True)
    core.eval()
    names = sorted(lats)
    sets = {(nm, c, k): dict(filled=np.zeros(len(LOWS_BINS()), int), H=[], x=[], pos=[], lag=[], tid=[], B=[])
            for nm in names for c, k in CLOCKS_D}
    bk = {(nm, c): Lag4(lats[nm], a.bin_quota) for nm in names for c, _ in CLOCKS_D}
    torch.manual_seed(seed)
    t0 = time.time()
    for lo, st, ac, S, trl in heldout_chunks(world, W, names, a.pilot_paths, a.chunk):
        enc = bridge.encode(world, lay, st, ac, bridge.HELDOUT_STREAM, 0)
        if enc['extra'] is not None or enc['u8'] is None:
            raise SystemExit(f'{tag}: the layout is not 147 views plus SpeedHD')
        obs = enc['u8'].astype(np.float32) * np.float32(1 / 255)
        if np.abs(obs - vis[st]).max() > 1e-6:
            raise SystemExit(f'{tag}: encoded views differ from the view table (a noisy world?)')
        with torch.no_grad():
            Hc = np.concatenate([core._forward_main_trajectory(torch.from_numpy(obs[i:i + 100, :200]),
                                                               torch.from_numpy(enc['act'][i:i + 100]))[:, :T_READ].numpy()
                                 for i in range(0, len(st), 100)])
        for (nm, c, k), d in sets.items():
            r = trl[nm]
            lagc = r[k].astype(int)
            bk[(nm, c)].add(S, r['within_bound'], lagc)
            multi = bk[(nm, c)].multi
            for i in range(len(S)):
                m = multi[S[i]] & (r['within_bound'][i] >= sr.BOUND_MIN) & (lagc[i] >= 0)
                keep = sr.take(m, lagc[i], d['filled'], a.bin_quota)
                if len(keep):
                    d['H'].append(Hc[i, keep]); d['x'].append(np.concatenate([obs[i, keep], enc['act'][i, keep]], 1))
                    d['pos'].append(np.stack([S[i, keep], np.zeros(len(keep), int)], 1)); d['lag'].append(lagc[i, keep])
                    d['tid'].append(np.full(len(keep), lo + i)); d['B'].append(r['within_bound'][i, keep].astype(float))
        del Hc, obs, enc, trl
        print(f'{time.strftime("%H:%M:%S")} {tag} {lo + len(S)}/{a.pilot_paths} paths {time.time() - t0:.0f} s', flush=True)
    rows, curves = [], []
    for (nm, c, k), d in sets.items():
        e = {f: np.concatenate(d[f]) for f in ('H', 'x', 'pos', 'lag', 'tid', 'B')}
        d.clear()
        lat = lats[nm]
        lab = np.where(bk[(nm, c)].multi, lat.label, -1)
        rws, summ = groupwise_retention(e, lab, lat.base, seed)
        curves += [dict(tag=tag, latent=nm, clock=c) | r for r in rws]
        lg = bk[(nm, c)].summary()
        rows.append(dict(tag=tag, seed=seed, checkpoint=str(ckpt), checkpoint_sha256=_sha(ckpt), step=ck['step'],
                         spec_hash=sh, latent=nm, is_target=(nm in a6['targets']) if a6 else 'pending sheet', clock=c,
                         rho4=rho_at_lag(rws, LAG4, 'rho_net_logit'),
                         n4=next((r['n_scored'] for r in rws if r['lo'] == LAG4 and r['hi'] == LAG4), 0),
                         lag4_eligible=lg['eligible'], lag4_balanced=lg['balanced'],
                         half_life=summ['half_lag_net_logit'], rho20=summ.get('rho_tail_net_logit', np.nan),
                         n_elig=summ['n_elig'], n_paths=a.pilot_paths, n_classes=int(len(np.unique(lat.glabel))),
                         peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
        print({kk: v for kk, v in rows[-1].items() if kk not in ('checkpoint', 'checkpoint_sha256')}, flush=True)
        del e
    _write(files['.csv'], curves)
    _write(files['_summary.csv'], rows)
    with open(files['.json'], 'x') as f:
        json.dump(_jsonable(dict(tag=tag, a6=a6, sheet=str(sheet_file) if sheet else None, seconds=round(time.time() - t0, 1),
                                 lag4={f'{nm}:{c}': bk[(nm, c)].summary() for nm in names for c, _ in CLOCKS_D},
                                 script_sha256=_sha(__file__), pilot_config_sha256=_sha(PILOT_CONFIG),
                                 manifest=provenance.manifest(vars(a)))), f, indent=1, default=str)


def LOWS_BINS():
    from project5_symmetry.analysis import stage2_retention as s2
    return s2.BINS


# ================================================================ L4_amendment2: derived-class lags
EPS_A2 = (0.01, 0.001, 0.1)       # primary epsilon, then the two sensitivity values (nats)


def class_kl(pred_cls, post_cls):
    """Row-wise KL(post || pred) in nats over the classes with post > 0. post comes from pred by an
    observation update, so pred > 0 wherever post > 0."""
    ok = post_cls > 0
    return (post_cls * np.log(np.divide(post_cls, pred_cls, out=np.ones(post_cls.shape), where=ok))).sum(1)


def update_lag(last, kl, eps, t):
    """One step of the amendment-2 primary lag: an event at t when kl > eps; returns (last event step,
    lag), lag = t - last event, -1 before the first event."""
    last = np.where(kl > eps, t, last)
    return last, np.where(last >= 0, t - last, -1)


def filter_class_lags(world, lats, S, obs, probs=None, eps=EPS_A2):
    """The exact forward filter of oracle.run over paths S (n, T+1) with observations obs, and per latent
    in `lats` (PartitionLatent or registry Latent): the amendment-2 primary lag for every eps (class =
    the latent's global class, glabel; the KL is taken at the observation update only, from the
    prediction-step class belief to the observation-step class belief), and the within-group bound
    (posterior of the true label inside the twin class of the true state). Also the posterior on `side`
    when the world has it (for the check against oracle.run). Memory: about 8 arrays of n x N x 8 B."""
    import scipy.sparse as sp
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import derived, oracle
    if probs is None:
        probs = RandomWalk().p[:world.A]
    N, A = world.N, world.A
    probs = np.ascontiguousarray(np.broadcast_to(np.asarray(probs, float), (N, A)))
    S = np.asarray(S)
    n, T1 = S.shape
    PT, TT = world.policy_matrix(probs).T.tocsr(), [Ta.T.tocsr() for Ta in world.transition]
    chans = [world.channels[c] for c in sorted(world.channels) if c in obs]
    achans = [world.action_channels[c] for c in sorted(world.action_channels) if c in obs]
    tabs = {}
    for nm, lat in lats.items():
        g = np.asarray(getattr(lat, 'glabel', lat.label))
        g = np.unique(g, return_inverse=True)[1].ravel()
        base, lab = np.asarray(lat.base), np.asarray(lat.label)
        tabs[nm] = dict(Y=sp.csr_matrix((np.ones(N), (np.arange(N), g)), shape=(N, int(g.max()) + 1)),
                        tb=dict(members=derived._members(base), K=int(lab.max()) + 1, label=lab), base=base, label=lab)
    out = {nm: dict(within=np.empty((n, T1), np.float32), **{f'lag_eps{e:g}': np.empty((n, T1), np.int16) for e in eps})
           for nm in lats}
    last = {(nm, e): np.full(n, -1, np.int64) for nm in lats for e in eps}
    side = world.latents.get('side')
    side_post = np.empty((n, T1, side.K)) if side is not None else None
    rows = np.arange(n)
    pred = np.broadcast_to(world.start, (n, N)).copy()
    for t in range(T1):
        L = oracle._likelihood(chans, obs, slice(None), t, (n, N))
        b = pred * L
        z = b.sum(1)
        if np.any(z <= 0) or np.any(b[rows, S[:, t]] <= 0):
            raise AssertionError(f'filter lost the true state at t={t}')
        b /= z[:, None]
        for nm, tb in tabs.items():
            kl = class_kl((tb['Y'].T @ pred.T).T, (tb['Y'].T @ b.T).T)
            for e in eps:
                last[(nm, e)], lag = update_lag(last[(nm, e)], kl, e, t)
                out[nm][f'lag_eps{e:g}'][:, t] = lag
            post = derived._local_post(b, tb['tb'], tb['base'][S[:, t]])
            out[nm]['within'][:, t] = post[rows, tb['label'][S[:, t]]]
        if side_post is not None:
            side_post[:, t] = (sp.csr_matrix(b) @ sp.csr_matrix((np.ones(N), (np.arange(N), side.label)),
                                                                  shape=(N, side.K))).toarray()
        if t < T1 - 1:
            la = oracle._likelihood(achans, obs, slice(None), t, (n, A)) if achans else None
            pred = oracle._predict(TT, PT, probs, b, la)
    return out, side_post


def model_and_inputs(ckpt_path, world):
    """(core network, seed, kind) for a checkpoint: the paper's j3_comp networks (meta 'mode') through
    stage2_retention.model_from_checkpoint, or a trainer network (config.json beside it) through
    train.build_net with its state dict loaded strictly."""
    import torch
    from project5_symmetry.analysis import stage2_retention as s2
    from project7_retention.training import bridge, train
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg_file = Path(ckpt_path).parent / 'config.json'
    if isinstance(ck.get('meta'), dict) and 'mode' in ck['meta'] and not cfg_file.exists():
        return s2.model_from_checkpoint(ck, torch.device('cpu')), int(ck['meta']['seed']), 'paper', ck
    cfg = json.loads(cfg_file.read_text())
    if cfg['spec_hash'] != world.spec_hash():
        raise SystemExit(f'{ckpt_path}: trained on another world')
    lay = bridge.layout(world)
    core = train.build_net(lay.obs_dim, lay.act_dim, int(cfg['k']), int(cfg['hidden']), 0).core
    core.load_state_dict(ck['model'], strict=True)
    core.eval()
    return core, int(cfg.get('seed', Path(ckpt_path).parent.name.split('_')[-1])), 'trainer', ck


def heldout_world(tag):
    """(world, sheet) for an L4 tag or a pilot tag (configs/L4_pilot_contrast.json)."""
    from project7_retention.training import bridge
    l4 = json.loads((Path(__file__).resolve().parents[1] / 'predictions' / 'L4.json').read_text())['entries']
    if tag in l4:
        world, sheet, _ = l4_world(tag)
        return world, sheet
    ex = extra_entries()
    doc = ex[tag]['document'] if tag in ex else json.loads(PILOT_CONFIG.read_text())['entries'][tag]['document']
    world = bridge.world_from_entry(doc)
    f = SHEET / f'{world.spec_hash()}.json'
    return world, (json.loads(f.read_text()) if f.exists() else None)


def a2_lag4(world, lats, names, n_paths, chunk, quota, on_chunk=None):
    """Stream n_paths held-out paths in chunks: World.observe (seed HELDOUT_STREAM, batch = chunk index),
    filter_class_lags on steps 0..T_READ-1, Lag4 bookkeeping per latent and eps. on_chunk(lo, st, ac,
    S, res) is called per chunk (the network stage hooks in here). Returns the Lag4 summaries."""
    from project7_retention.training import bridge
    bk = {(nm, e): Lag4(lats[nm], quota) for nm in names for e in EPS_A2}
    for b, lo in enumerate(range(0, n_paths, chunk)):
        m = min(chunk, n_paths - lo)
        st, ac = bridge.paths(world, m, 200, (bridge.HELDOUT_STREAM,), start=lo)
        o = world.observe(st, ac, bridge.HELDOUT_STREAM, batch=b)
        o = {k: (v[:, :T_READ] if k in world.channels else v[:, :T_READ - 1]) for k, v in o.items()}
        S = st[:, :T_READ].astype(np.int64)
        res, _ = filter_class_lags(world, {nm: lats[nm] for nm in names}, S, o)
        for nm in names:
            for e in EPS_A2:
                bk[(nm, e)].add(S, res[nm]['within'], res[nm][f'lag_eps{e:g}'])
        if on_chunk is not None:
            on_chunk(lo, st, ac, S, res)
        del o, res
    return {f'{nm}:eps{e:g}': bk[(nm, e)].summary() for nm in names for e in EPS_A2}


def stage_feasibility2(a):
    """Amendment-2 feasibility, oracle only, one world per process (--tags holds one tag): the
    amended-A6 target from DIR/survey_<tag>.json, derived_m4 rebuilt (window 4, marginal over the
    sheet's T), and the lag-4 counts of the target under the amendment-2 primary lag (eps 0.01, 0.001,
    0.1) on --feas-paths held-out paths in chunks of --chunk. The registered secondary lag
    (lag_discriminating) is -1 at every step for a derived target, so it has no count. Writes
    DIR/feasibility2_<tag>.json. Peak memory, stated before the run: the derivation (measured 1.9 GB at
    N = 22,340 with both windows and a trace; here window 4 only), filter arrays 8 x chunk x N x 8 B
    (chunk 50, N = 22,340: 72 MB), torch 340 MB."""
    from project7_retention.pomdp import derived
    from project7_retention.policies import RandomWalk
    out = Path(a.out)
    for tag in a.tags:
        f = out / f'feasibility2_{tag}.json'
        if f.exists():
            raise FileExistsError(f'{f} exists')
        t0 = time.time()
        survey = json.loads((out / f'survey_{tag}.json').read_text())
        targets = survey['a6']['targets'] or ['derived_m1']
        world, sheet, _ = l4_world(tag)
        probs = RandomWalk().p[:world.A]
        lats = {}
        for nm in targets:
            d = derived.derive(world, probs, int(survey['sheet_T']), int(nm[-1]), named=False)
            lats[nm] = derived.derived_latent(d, nm)
            del d
        if survey['states_in_multiclass_groups'][targets[0]] == 0:
            counts = 'no state in an alias group with two or more classes: 0 at every lag'
        else:
            counts = a2_lag4(world, lats, targets, a.feas_paths, a.chunk, a.bin_quota)
        doc = dict(tag=tag, N=world.N, targets=targets, v5={nm: survey['a6']['v5'][nm] for nm in targets},
                   paths=a.feas_paths, lag4_primary=counts,
                   lag4_secondary='undefined: oracle lag_discriminating is -1 at every step for a derived target',
                   seconds=round(time.time() - t0, 1), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        with open(f, 'x') as fh:
            json.dump(_jsonable(doc), fh, indent=1)
        print(json.dumps(_jsonable(doc)), flush=True)


def stage_heldout(a):
    """Amendment-2 retention of one network (--checkpoint) on one world (--world-tag), one process:
    HELDOUT_PATHS held-out paths in chunks, the amendment-2 primary lag of the target at eps 0.01, 0.001
    and 0.1, eligibility as before (state in an alias group with two or more classes, within-group bound
    >= 0.99, lag >= 0), hidden states of the kept steps only (torch seed = network seed; inputs from
    bridge.encode, checked against the view table, so only noise-free worlds), and the estimator: the
    paper's pooled decoder with the label oriented by `side` when the target equals side inside every
    alias group (checked), else groupwise_retention. Writes DIR/heldout_<tag>_s<seed>{.csv,_summary.csv,.json}.
    Peak memory, stated before the run: chunk 500 paths: views 59 MB, hidden states 195 MB, filter
    8 x 500 x N x 8 B (N = 616: 20 MB); kept steps of 3 sets at most 3 x 17 x 3,000 x 652 x 4 B = 400 MB;
    one estimator call 550 MB (pooled) or 250 MB (groupwise); torch 340 MB. Bound: 1.6 GB."""
    import torch
    from project5_symmetry.analysis import stage2_retention as s2
    from project7_retention import provenance
    from project7_retention.analysis import side_retention as sr
    from project7_retention.pomdp import derived
    from project7_retention.training import bridge
    torch.set_num_threads(min(4, a.threads))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    world, sheet = heldout_world(a.world_tag)
    core, seed, kind, ck = model_and_inputs(a.checkpoint, world)
    stem = f'heldout_{a.world_tag}_s{seed}'
    files = {k: out / f'{stem}{k}' for k in ('.csv', '_summary.csv', '.json')}
    for f in files.values():
        if f.exists():
            raise FileExistsError(f'{f} exists; a result is never overwritten')
    T_sheet = int(sheet['T']) if sheet else 200
    lats_all = derived_of(world, T_sheet)
    named = {n: world.latents[n].label for n in EXCLUDE_IF_EQUAL if n in world.latents}
    a6 = a6_target(sheet, {n: np.asarray(l.glabel) for n, l in lats_all.items()}, named) if sheet else None
    target = (a6['targets'] or [None])[0] if a6 else 'derived_m4'
    if target is None:
        raise SystemExit(f'{a.world_tag}: no derived target (dropped)')
    lat = lats_all[target]
    multi = derived._multi_label(lat.base, lat.label)
    side = world.latents.get('side')
    pooled = side is not None and partition_equals(lat.base, lat.label, side.label) and (side.label[multi] < 2).all()
    lab = np.where(multi, side.label if pooled else lat.label, -1)
    cell = np.where(multi, lat.base, -1)
    lay = bridge.layout(world)
    vis = world.channels['vision'].mean()
    sets = {e: dict(filled=np.zeros(len(LOWS_BINS()), int), H=[], x=[], pos=[], lag=[], tid=[], B=[]) for e in EPS_A2}
    torch.manual_seed(seed)

    def on_chunk(lo, st, ac, S, res):
        enc = bridge.encode(world, lay, st, ac, bridge.HELDOUT_STREAM, 0)
        if enc['extra'] is not None or enc['u8'] is None:
            raise SystemExit('the layout is not 147 views plus SpeedHD')
        obs = enc['u8'].astype(np.float32) * np.float32(1 / 255)
        if np.abs(obs - vis[st]).max() > 1e-6:
            raise SystemExit('encoded views differ from the view table (a noisy world?)')
        with torch.no_grad():
            Hc = np.concatenate([core._forward_main_trajectory(torch.from_numpy(obs[i:i + 100, :200]),
                                                               torch.from_numpy(enc['act'][i:i + 100]))[:, :T_READ].numpy()
                                 for i in range(0, len(st), 100)])
        r = res[target]
        for e, d in sets.items():
            lagc = r[f'lag_eps{e:g}'].astype(int)
            for i in range(len(S)):
                m = multi[S[i]] & (r['within'][i] >= sr.BOUND_MIN) & (lagc[i] >= 0)
                keep = sr.take(m, lagc[i], d['filled'], a.bin_quota)
                if len(keep):
                    d['H'].append(Hc[i, keep]); d['x'].append(np.concatenate([obs[i, keep], enc['act'][i, keep]], 1))
                    d['pos'].append(np.stack([S[i, keep], np.zeros(len(keep), int)], 1)); d['lag'].append(lagc[i, keep])
                    d['tid'].append(np.full(len(keep), lo + i)); d['B'].append(r['within'][i, keep].astype(float))
        print(f'{time.strftime("%H:%M:%S")} {stem} {lo + len(S)}/{a.pilot_paths} paths', flush=True)

    t0 = time.time()
    lag4 = a2_lag4(world, {target: lat}, [target], a.pilot_paths, a.chunk, a.bin_quota, on_chunk)
    rows, curves = [], []
    for e, d in sets.items():
        ev = {f: np.concatenate(d[f]) for f in ('H', 'x', 'pos', 'lag', 'tid', 'B')}
        d.clear()
        if pooled:
            rws, summ = estimate(ev, lab, cell, seed, None)
        else:
            rws, summ = groupwise_retention(ev, lab, lat.base, seed)
        curves += [dict(world=a.world_tag, latent=target, lag_def=f'amendment2_primary_eps{e:g}') | r for r in rws]
        rows.append(dict(world=a.world_tag, seed=seed, checkpoint=str(a.checkpoint), checkpoint_sha256=_sha(a.checkpoint),
                         kind=kind, latent=target, estimator='pooled, side-oriented' if pooled else 'groupwise',
                         lag_def=f'amendment2_primary_eps{e:g}', rho4=rho_at_lag(rws, LAG4, 'rho_net_logit'),
                         n4=next((r['n_scored'] for r in rws if r['lo'] == LAG4 and r['hi'] == LAG4), 0),
                         half_life=summ.get('half_lag_net_logit', np.nan), rho20=summ.get('rho_tail_net_logit', np.nan),
                         n_elig=summ.get('n_elig', 0), n_paths=a.pilot_paths,
                         peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
        print({k: v for k, v in rows[-1].items() if k not in ('checkpoint', 'checkpoint_sha256')}, flush=True)
        del ev
    _write(files['.csv'], curves)
    _write(files['_summary.csv'], rows)
    with open(files['.json'], 'x') as f:
        json.dump(_jsonable(dict(world=a.world_tag, a6=a6, target=target, pooled=bool(pooled), lag4=lag4,
                                 secondary='undefined for a derived target: oracle lag_discriminating is -1 at every step',
                                 seconds=round(time.time() - t0, 1), script_sha256=_sha(__file__),
                                 manifest=provenance.manifest(vars(a)))), f, indent=1, default=str)


# ================================================================ L4_amendment3: within-group lags
EPS_A3 = EPS_A2                    # 0.01 primary, 0.001 and 0.1 sensitivity (nats)


def within_group_kl(P, Q, grp):
    """Chain rule of predictions/L4_amendment3.json. P, Q (n, K): observation-step and prediction-step
    beliefs over the (group, class) pairs of a derived latent; grp (K,): the alias group of each pair.
    Returns (joint KL(P(g,c) || Q(g,c)), group term KL(P(g) || Q(g)), within-group term
    sum_g P(g) KL(P(c|g) || Q(c|g))), each (n,), in nats. The within term is computed directly, not as a
    difference; P > 0 implies Q > 0 (P comes from Q by an observation update)."""
    import scipy.sparse as sp
    K = P.shape[1]
    G = sp.csr_matrix((np.ones(K), (np.arange(K), grp)), shape=(K, int(grp.max()) + 1))
    Pg, Qg = (G.T @ P.T).T, (G.T @ Q.T).T
    ok = P > 0
    lr = lambda a, b, m: np.log(np.divide(a, b, out=np.ones(a.shape), where=m))  # noqa: E731
    joint = (P * lr(P, Q, ok)).sum(1)
    gterm = (Pg * lr(Pg, Qg, Pg > 0)).sum(1)
    Pc = np.divide(P, Pg[:, grp], out=np.zeros(P.shape), where=ok)
    Qc = np.divide(Q, Qg[:, grp], out=np.ones(Q.shape), where=ok)
    within = (P * lr(Pc, Qc, ok)).sum(1)
    return joint, gterm, within


def marginal_within(b, base, vlab, S_t):
    """L4_amendment5 exploratory bound. b (n, N) beliefs, base (N,) alias groups, vlab (N,) value label
    (last_room: 0 = A, 1 = B, 2 = none), S_t (n,) true states. Inside the alias group of the true state,
    the posterior summed over everything but the value latent (side, in the timed worlds), evaluated at the
    true value: sum over group members with the true value of b, divided by the group mass."""
    from project7_retention.pomdp import derived
    tb = dict(members=derived._members(np.asarray(base)), K=int(np.max(vlab)) + 1, label=np.asarray(vlab))
    post = derived._local_post(b, tb, np.asarray(base)[S_t])
    return post[np.arange(len(S_t)), np.asarray(vlab)[S_t]]


def filter_a3(world, lat, S, obs, eps=EPS_A3, probs=None, value=True, marg=None):
    """The exact forward filter of oracle.run over paths S (n, T+1) and, for one derived latent: the
    amendment-3 primary lag per eps (within-group term of the chain rule at the observation update;
    transitions and the group term never count), the within-group bound, and (value=True) the predictive
    value V1 of oracle.py (reset of the latent with w = p_t L_t, the predict step with the action
    observation, squared difference of the predicted means of the predicted channels / D) with the
    payoff onsets (V1 > 1e-12 after a step without). Also the posterior on `side` when the world has it.
    marg (N,): a value label (last_room) for the amendment-5 exploratory bound, out['marg_within'].
    Memory: about 10 arrays of n x N x 8 B."""
    import scipy.sparse as sp
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import derived, oracle
    if probs is None:
        probs = RandomWalk().p[:world.A]
    N, A = world.N, world.A
    probs = np.ascontiguousarray(np.broadcast_to(np.asarray(probs, float), (N, A)))
    S = np.asarray(S)
    n, T1 = S.shape
    PT, TT = world.policy_matrix(probs).T.tocsr(), [Ta.T.tocsr() for Ta in world.transition]
    chans = [world.channels[c] for c in sorted(world.channels) if c in obs]
    achans = [world.action_channels[c] for c in sorted(world.action_channels) if c in obs]
    base, lab = np.asarray(lat.base), np.asarray(lat.label)
    pair = np.unique(np.stack([base, lab], 1), axis=0, return_inverse=True)[1].ravel()
    grp_of_pair = np.zeros(pair.max() + 1, np.int64)
    grp_of_pair[pair] = np.unique(base, return_inverse=True)[1].ravel()
    Y = sp.csr_matrix((np.ones(N), (np.arange(N), pair)), shape=(N, pair.max() + 1))
    tb = dict(members=derived._members(base), K=int(lab.max()) + 1, label=lab)
    out = {f'lag_eps{e:g}': np.empty((n, T1), np.int16) for e in eps}
    out |= dict(within=np.empty((n, T1), np.float32), wkl=np.empty((n, T1), np.float32))
    if marg is not None:
        out['marg_within'] = np.empty((n, T1), np.float32)
    last = {e: np.full(n, -1, np.int64) for e in eps}
    if value:
        otab = oracle._tables(lat)
        O = np.hstack([c.mean() for c in chans if c.predicted] + [np.zeros((N, 0))])
        D = O.shape[1]
        p = world.start.astype(float).copy()
        out['v1'] = np.zeros((n, T1))
    side = world.latents.get('side')
    side_post = np.empty((n, T1, side.K)) if side is not None else None
    rows = np.arange(n)
    pred = np.broadcast_to(world.start, (n, N)).copy()
    for t in range(T1):
        L = oracle._likelihood(chans, obs, slice(None), t, (n, N))
        b = pred * L
        z = b.sum(1)
        if np.any(z <= 0) or np.any(b[rows, S[:, t]] <= 0):
            raise AssertionError(f'filter lost the true state at t={t}')
        b /= z[:, None]
        _, _, wkl = within_group_kl((Y.T @ b.T).T, (Y.T @ pred.T).T, grp_of_pair)
        out['wkl'][:, t] = wkl
        for e in eps:
            last[e], lag = update_lag(last[e], wkl, e, t)
            out[f'lag_eps{e:g}'][:, t] = lag
        post = derived._local_post(b, tb, base[S[:, t]])
        out['within'][:, t] = post[rows, lab[S[:, t]]]
        if marg is not None:
            out['marg_within'][:, t] = marginal_within(b, base, marg, S[:, t])
        if side_post is not None:
            side_post[:, t] = (sp.csr_matrix(b) @ sp.csr_matrix((np.ones(N), (np.arange(N), side.label)),
                                                                  shape=(N, side.K))).toarray()
        la = oracle._likelihood(achans, obs, slice(None), t, (n, A)) if (achans and t < T1 - 1) else None
        if value and D:
            br = oracle._reset(b, otab, p * L)
            d1 = oracle._predict(TT, PT, probs, b, la) - oracle._predict(TT, PT, probs, br, la)
            out['v1'][:, t] = ((d1 @ O) ** 2).sum(1) / D
        if t < T1 - 1:
            pred = oracle._predict(TT, PT, probs, b, la)
            if value:
                p = PT @ p
    if value:
        pay = out['v1'] > VALUE_EPS
        on = pay.copy()
        on[:, 1:] &= ~pay[:, :-1]
        out['onset'] = on
    return out, side_post


def pair_kind(world, lat):
    """Per state: 1 when the state's alias group (two or more classes) pairs states that differ in the
    world's value latent (last_room in timed worlds, side otherwise), 0 for another multi-class group,
    -1 off the multi-class groups. Returns (kind, name of the value latent)."""
    from project7_retention.pomdp import derived
    vname = 'last_room' if 'last_room' in world.latents else ('side' if 'side' in world.latents else None)
    base, lab = np.asarray(lat.base), np.asarray(lat.label)
    multi = derived._multi_label(base, lab)
    kind = np.full(world.N, -1)
    if vname is None:                     # no value latent (the arena): every multi-class group is 'other'
        kind[multi] = 0
        return kind, None
    v = world.latents[vname].label
    for g in np.unique(base[multi]):
        s = np.flatnonzero(base == g)
        kind[s] = int(len(np.unique(v[s])) > 1)
    return kind, vname


def stage_feasibility3(a):
    """Amendment-3 recount, oracle only, one world per process (--tags holds one tag): the amended-A6
    target (DIR/survey_<tag>.json), derived_m4 rebuilt (window 4, the sheet's T), and on --feas-paths
    held-out paths in chunks of --chunk: the balanced lag-4 counts under the amendment-3 primary lag (eps
    0.01, 0.001, 0.1), split by value pairs (last_room or side differs) and other pairs; the payoff onsets
    and V1 > 1e-12 steps of the target (the sheets' check); the event rate per step. The secondary lag is
    left empty (derived.py's per-step callable is pending). Writes DIR/feasibility3_<tag>.json.
    Peak memory, stated before the run: the window-4 derivation (measured 0.60 GB at N = 22,340), the
    filter with value, about 10 arrays of chunk x N x 8 B (chunk 50, N = 22,340: 90 MB), torch and the
    world 0.4 GB. Bound: 1.2 GB."""
    from project7_retention.pomdp import derived
    from project7_retention.policies import RandomWalk
    from project7_retention.training import bridge
    out = Path(a.out)
    for tag in a.tags:
        f = out / f'feasibility3_{tag}.json'
        if f.exists():
            raise FileExistsError(f'{f} exists')
        t0 = time.time()
        survey = json.loads((out / f'survey_{tag}.json').read_text())
        target = (survey['a6']['targets'] or ['derived_m1'])[0]
        world, sheet, _ = l4_world(tag)
        probs = RandomWalk().p[:world.A]
        d = derived.derive(world, probs, int(survey['sheet_T']), int(target[-1]), named=False)
        lat = derived.derived_latent(d, target)
        del d
        kind, vname = pair_kind(world, lat)
        doc = dict(tag=tag, N=world.N, target=target, v5=survey['a6']['v5'][target], value_latent=vname,
                   groups=dict(value_pairs=int(len(np.unique(np.asarray(lat.base)[kind == 1]))),
                               other_pairs=int(len(np.unique(np.asarray(lat.base)[kind == 0])))),
                   paths=a.feas_paths, secondary='pending: derived.py per-step lag_secondary callable')
        if (kind >= 0).sum() == 0:
            doc['lag4_primary'] = 'no alias group with two or more classes: 0 at every lag'
        else:
            bk = {(k, e): Lag4(lat, a.bin_quota) for k in (1, 0) for e in EPS_A3}
            for k in (1, 0):
                for e in EPS_A3:
                    bk[(k, e)].multi = bk[(k, e)].multi & (kind == k)
            onsets = v1pos = events = steps = 0
            for b, lo in enumerate(range(0, a.feas_paths, a.chunk)):
                m = min(a.chunk, a.feas_paths - lo)
                st, ac = bridge.paths(world, m, 200, (bridge.HELDOUT_STREAM,), start=lo)
                o = world.observe(st, ac, bridge.HELDOUT_STREAM, batch=b)
                o = {kk: (v[:, :T_READ] if kk in world.channels else v[:, :T_READ - 1]) for kk, v in o.items()}
                S = st[:, :T_READ].astype(np.int64)
                r, _ = filter_a3(world, lat, S, o)
                for (k, e), x in bk.items():
                    x.add(S, r['within'], r[f'lag_eps{e:g}'])
                onsets += int(r['onset'].sum()); v1pos += int((r['v1'] > VALUE_EPS).sum())
                events += int((r['lag_eps0.01'] == 0).sum()); steps += int(S.size)
                del o, r
                if b % 20 == 0:
                    print(f'{time.strftime("%H:%M:%S")} {tag} {lo + m}/{a.feas_paths} paths', flush=True)
            doc['lag4_primary'] = {('value_pairs' if k else 'other_pairs') + f':eps{e:g}': x.summary() for (k, e), x in bk.items()}
            doc['event_rate_eps0.01'] = events / steps
            doc['payoff_onsets'], doc['steps_v1_positive'] = onsets, v1pos
        doc |= dict(seconds=round(time.time() - t0, 1), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        with open(f, 'x') as fh:
            json.dump(_jsonable(doc), fh, indent=1)
        print(json.dumps(_jsonable(doc)), flush=True)


def a3_chunk(world, lat, S, o, probs, value=True, max_gb=1.0, marg=None):
    """Per chunk of paths, for one derived latent: filter_a3 (within-group bound, the amendment-3 primary
    lag per eps, the within-group KL, V1 and onsets) and the amendment-3 secondary lag,
    derived.lag_secondary_steps (-1 before the first event, -2 censored at the look-back)."""
    from project7_retention.pomdp import derived
    r, _ = filter_a3(world, lat, S, o, value=value, marg=marg)
    r['lag_secondary'] = derived.lag_secondary_steps(world, lat, S, o, probs, max_gb=max_gb)
    return r


def stage_recount(a):
    """Amendment-3 recount, oracle only, one world per process (--tags holds one tag): the amended-A6
    target (DIR/survey_<tag>.json), derived_m4 (derived.derive at windows 1 and 4, alias1 from window
    1, the sheet's T, as the derived workstream calls it), and on --feas-paths held-out paths in chunks
    of --chunk: balanced lag-4 counts under the amendment-3 primary lag (eps 0.01, 0.001, 0.1) and the
    amendment-3 secondary lag, split by value pairs (last_room or side differs) and other pairs; the
    largest within-group KL; censored secondary steps; payoff onsets and V1 > 1e-12 steps (the sheets'
    check). Writes DIR/recount_<tag>.json. Peak memory, stated before the run: the derivations (window 4
    alone measured 0.60 GB at N = 22,340), filter_a3 about 10 x chunk x N x 8 B, lag_secondary_steps
    bounded by its max_gb = 1.0 GB, torch and the world 0.4 GB. Bound: 1.9 GB at N = 22,340, 1.2 GB at
    N <= 1,440."""
    from project7_retention.pomdp import derived
    from project7_retention.policies import RandomWalk
    from project7_retention.training import bridge
    out = Path(a.out)
    for tag in a.tags:
        f = out / f'recount_{tag}.json'
        if f.exists():
            raise FileExistsError(f'{f} exists')
        t0 = time.time()
        survey = json.loads((out / f'survey_{tag}.json').read_text())
        target = (survey['a6']['targets'] or ['derived_m1'])[0]
        world, sheet, _ = l4_world(tag)
        probs = RandomWalk().p[:world.A]
        T = int(survey['sheet_T'])
        d1 = derived.derive(world, probs, T, 1, named=False)
        d = d1 if target == 'derived_m1' else derived.derive(world, probs, T, 4, alias1=d1.alias, named=False)
        lat = derived.derived_latent(d, target)
        del d, d1
        kind, vname = pair_kind(world, lat)
        doc = dict(tag=tag, N=world.N, target=target, v5=survey['a6']['v5'][target], value_latent=vname,
                   groups=dict(value_pairs=int(len(np.unique(np.asarray(lat.base)[kind == 1]))),
                               other_pairs=int(len(np.unique(np.asarray(lat.base)[kind == 0])))),
                   paths=a.feas_paths)
        if (kind >= 0).sum() == 0:
            doc['lag4'] = 'no alias group with two or more classes: 0 at every lag'
        else:
            clocks = [f'primary_eps{e:g}' for e in EPS_A3] + ['secondary']
            bk = {(k, c): Lag4(lat, a.bin_quota) for k in (1, 0) for c in clocks}
            for (k, c), x in bk.items():
                x.multi = x.multi & (kind == k)
            acc = dict(onsets=0, v1_positive=0, censored=0, steps=0, wkl_max=0.0)
            for b, lo in enumerate(range(0, a.feas_paths, a.chunk)):
                m = min(a.chunk, a.feas_paths - lo)
                st, ac = bridge.paths(world, m, 200, (bridge.HELDOUT_STREAM,), start=lo)
                o = world.observe(st, ac, bridge.HELDOUT_STREAM, batch=b)
                o = {kk: (v[:, :T_READ] if kk in world.channels else v[:, :T_READ - 1]) for kk, v in o.items()}
                S = st[:, :T_READ].astype(np.int64)
                r = a3_chunk(world, lat, S, o, probs)
                for (k, c), x in bk.items():
                    x.add(S, r['within'], r['lag_secondary'] if c == 'secondary' else r[f'lag_eps{c.split("eps")[1]}'])
                acc['onsets'] += int(r['onset'].sum()); acc['v1_positive'] += int((r['v1'] > VALUE_EPS).sum())
                acc['censored'] += int((r['lag_secondary'] == -2).sum()); acc['steps'] += int(S.size)
                acc['wkl_max'] = max(acc['wkl_max'], float(r['wkl'].max()))
                del o, r
                if b % 10 == 0:
                    print(f'{time.strftime("%H:%M:%S")} {tag} {lo + m}/{a.feas_paths} paths {time.time() - t0:.0f} s', flush=True)
            doc['lag4'] = {('value_pairs' if k else 'other_pairs') + ':' + c: x.summary() for (k, c), x in bk.items()}
            doc |= acc
        doc |= dict(seconds=round(time.time() - t0, 1), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        with open(f, 'x') as fh:
            json.dump(_jsonable(doc), fh, indent=1)
        print(json.dumps(_jsonable({k: v for k, v in doc.items() if k != 'lag4'})), flush=True)


def stage_heldout3(a):
    """Amendment-3 retention of one network (--checkpoint) on one world (--world-tag), one process: as
    stage_heldout, with the lags of predictions/L4_amendment3.json. Sets: the secondary lag
    (derived.lag_secondary_steps; -2 censored, not scored) and the primary lag at eps 0.01, 0.001, 0.1
    (the within-group term; a set with no eligible state is reported as empty). The target and the
    estimator choice as stage_heldout. Writes DIR/heldout3_<tag>_s<seed>{.csv,_summary.csv,.json}.
    Peak memory, stated before the run: stage_heldout's 1.6 GB bound plus lag_secondary_steps (max_gb
    1.0 per internal chunk; rooms and contrast worlds realise far less). Bound: 1.9 GB."""
    import torch
    from project7_retention import provenance
    from project7_retention.analysis import side_retention as sr
    from project7_retention.pomdp import derived
    from project7_retention.policies import RandomWalk
    from project7_retention.training import bridge
    torch.set_num_threads(min(4, a.threads))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    world, sheet = heldout_world(a.world_tag)
    core, seed, kind, ck = model_and_inputs(a.checkpoint, world)
    stem = f'heldout3_{a.world_tag}_s{seed}'
    files = {k: out / f'{stem}{k}' for k in ('.csv', '_summary.csv', '.json')}
    for f in files.values():
        if f.exists():
            raise FileExistsError(f'{f} exists; a result is never overwritten')
    probs = RandomWalk().p[:world.A]
    T_sheet = int(sheet['T']) if sheet else 200
    d1 = derived.derive(world, probs, T_sheet, 1, named=False)
    d4 = derived.derive(world, probs, T_sheet, 4, alias1=d1.alias, named=False)
    lats_all = {'derived_m1': derived.derived_latent(d1, 'derived_m1'), 'derived_m4': derived.derived_latent(d4, 'derived_m4')}
    named = {n: world.latents[n].label for n in EXCLUDE_IF_EQUAL if n in world.latents}
    a6 = a6_target(sheet, {n: np.asarray(l.glabel) for n, l in lats_all.items()}, named) if sheet else None
    target = (a6['targets'] or [None])[0] if a6 else 'derived_m4'
    if target is None:
        raise SystemExit(f'{a.world_tag}: no derived target (dropped)')
    lat = lats_all[target]
    multi = derived._multi_label(lat.base, lat.label)
    side = world.latents.get('side')
    pooled = side is not None and partition_equals(lat.base, lat.label, side.label) and (side.label[multi] < 2).all()
    lab = np.where(multi, side.label if pooled else lat.label, -1)
    cell = np.where(multi, lat.base, -1)
    lay = bridge.layout(world)
    vis = world.channels['vision'].mean()
    clocks = ['secondary'] + [f'primary_eps{e:g}' for e in EPS_A3]
    sets = {c: dict(filled=np.zeros(len(LOWS_BINS()), int), H=[], x=[], pos=[], lag=[], tid=[], B=[]) for c in clocks}
    bk = {c: Lag4(lat, a.bin_quota) for c in clocks}
    censored = 0
    torch.manual_seed(seed)
    t0 = time.time()
    for bno, lo in enumerate(range(0, a.pilot_paths, a.chunk)):
        m = min(a.chunk, a.pilot_paths - lo)
        st, ac = bridge.paths(world, m, 200, (bridge.HELDOUT_STREAM,), start=lo)
        o = world.observe(st, ac, bridge.HELDOUT_STREAM, batch=bno)
        o = {k: (v[:, :T_READ] if k in world.channels else v[:, :T_READ - 1]) for k, v in o.items()}
        S = st[:, :T_READ].astype(np.int64)
        r = a3_chunk(world, lat, S, o, probs, value=False)
        censored += int((r['lag_secondary'] == -2).sum())
        enc = bridge.encode(world, lay, st, ac, bridge.HELDOUT_STREAM, 0)
        if enc['extra'] is not None or enc['u8'] is None:
            raise SystemExit('the layout is not 147 views plus SpeedHD')
        obs = enc['u8'].astype(np.float32) * np.float32(1 / 255)
        if np.abs(obs - vis[st]).max() > 1e-6:
            raise SystemExit('encoded views differ from the view table (a noisy world?)')
        with torch.no_grad():
            Hc = np.concatenate([core._forward_main_trajectory(torch.from_numpy(obs[i:i + 100, :200]),
                                                               torch.from_numpy(enc['act'][i:i + 100]))[:, :T_READ].numpy()
                                 for i in range(0, len(st), 100)])
        for c, d in sets.items():
            lagc = (r['lag_secondary'] if c == 'secondary' else r[f'lag_eps{c.split("eps")[1]}']).astype(int)
            bk[c].add(S, r['within'], lagc)
            for i in range(len(S)):
                mk = multi[S[i]] & (r['within'][i] >= sr.BOUND_MIN) & (lagc[i] >= 0)
                keep = sr.take(mk, lagc[i], d['filled'], a.bin_quota)
                if len(keep):
                    d['H'].append(Hc[i, keep]); d['x'].append(np.concatenate([obs[i, keep], enc['act'][i, keep]], 1))
                    d['pos'].append(np.stack([S[i, keep], np.zeros(len(keep), int)], 1)); d['lag'].append(lagc[i, keep])
                    d['tid'].append(np.full(len(keep), lo + i)); d['B'].append(r['within'][i, keep].astype(float))
        del Hc, obs, enc, r, o
        print(f'{time.strftime("%H:%M:%S")} {stem} {lo + m}/{a.pilot_paths} paths {time.time() - t0:.0f} s', flush=True)
    rows, curves = [], []
    for c, d in sets.items():
        base_row = dict(world=a.world_tag, seed=seed, checkpoint=str(a.checkpoint), checkpoint_sha256=_sha(a.checkpoint),
                        kind=kind, latent=target, estimator='pooled, side-oriented' if pooled else 'groupwise',
                        lag_def=f'amendment3_{c}', n_paths=a.pilot_paths)
        if not d['H']:
            rows.append(base_row | dict(rho4=np.nan, n4=0, half_life=np.nan, n_elig=0, note='no eligible state'))
            d.clear()
            continue
        ev = {f: np.concatenate(d[f]) for f in ('H', 'x', 'pos', 'lag', 'tid', 'B')}
        d.clear()
        rws, summ = estimate(ev, lab, cell, seed, None) if pooled else groupwise_retention(ev, lab, lat.base, seed)
        curves += [dict(world=a.world_tag, latent=target, lag_def=f'amendment3_{c}') | r for r in rws]
        rows.append(base_row | dict(rho4=rho_at_lag(rws, LAG4, 'rho_net_logit'),
                                    n4=next((r['n_scored'] for r in rws if r['lo'] == LAG4 and r['hi'] == LAG4), 0),
                                    half_life=summ.get('half_lag_net_logit', np.nan), rho20=summ.get('rho_tail_net_logit', np.nan),
                                    n_elig=summ.get('n_elig', 0),
                                    peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
        print({k: v for k, v in rows[-1].items() if k not in ('checkpoint', 'checkpoint_sha256')}, flush=True)
        del ev
    _write(files['.csv'], curves or [dict(world=a.world_tag, note='no curve')])
    _write(files['_summary.csv'], rows)
    with open(files['.json'], 'x') as f:
        json.dump(_jsonable(dict(world=a.world_tag, a6=a6, target=target, pooled=bool(pooled),
                                 lag4={c: bk[c].summary() for c in clocks}, secondary_censored_steps=censored,
                                 seconds=round(time.time() - t0, 1), script_sha256=_sha(__file__),
                                 peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                                 manifest=provenance.manifest(vars(a)))), f, indent=1, default=str)


# ================================================================ L4_amendment4: scorable worlds
SCORE_RANGE = (1, 32)       # lag bins wholly inside 1..32 steps (stage2 bins 1..10, 11-15, 16-20, 21-30)
SCORE_BINS_MIN = 4          # at least 4 such bins with >= MIN_SPLIT balanced states, for every seed


def bins_in_range():
    from project5_symmetry.analysis import stage2_retention as s2
    return [(lo, hi) for lo, hi in s2.BINS if lo >= SCORE_RANGE[0] and hi <= SCORE_RANGE[1]]


class BinCounts:
    """Per stage2 lag bin, in path order: eligible states (state in an alias group with two or more
    classes, within-group bound >= 0.99, lag in the bin), the first `quota` of them (the estimator's
    per-bin quota), and the class-balanced count of those (balanced_k's count: what the count rule and
    amendment 4 apply to; a group without a decoder in its fold would lower it further)."""

    def __init__(self, lat, quota, mask=None):
        from project5_symmetry.analysis import stage2_retention as s2
        from project7_retention.pomdp import derived
        self.bins = list(s2.BINS)
        self.multi = derived._multi_label(lat.base, lat.label) & (True if mask is None else mask)
        self.base, self.label, self.quota = np.asarray(lat.base), np.asarray(lat.label), quota
        self.elig = np.zeros(len(self.bins), np.int64)
        self.kept = [[] for _ in self.bins]

    def add(self, S, within, lag):
        ok = self.multi[S] & (within >= 0.99)
        for i, (lo, hi) in enumerate(self.bins):
            m = ok & (lag >= lo) & (lag <= hi)
            self.elig[i] += int(m.sum())
            room = self.quota - len(self.kept[i])
            if room > 0:
                self.kept[i] += S[m][:room].tolist()

    def _balanced(self, kept):
        kept = np.asarray(kept, int)
        if not len(kept):
            return 0
        lab, grp = self.label[kept], self.base[kept]
        tot = 0
        for g in np.unique(grp):
            c = np.bincount(lab[grp == g])
            c = c[c > 0]
            if len(c) >= 2:
                tot += len(c) * int(c.min())
        return tot

    def summary(self):
        rows = [dict(lo=lo, hi=hi, eligible=int(e), kept=len(k), balanced=self._balanced(k))
                for (lo, hi), e, k in zip(self.bins, self.elig, self.kept)]
        inr = [r for r in rows if r['lo'] >= SCORE_RANGE[0] and r['hi'] <= SCORE_RANGE[1]]
        q = [r for r in inr if r['balanced'] >= MIN_SPLIT]
        lag4 = next(r for r in rows if r['lo'] == LAG4 and r['hi'] == LAG4)
        return dict(bins=rows, n_bins_in_range=len(inr), n_qualifying=len(q),
                    min_balanced_in_range=min(r['balanced'] for r in inr), scorable=len(q) >= SCORE_BINS_MIN,
                    lag4_balanced=lag4['balanced'], lag4_rho_allowed=lag4['balanced'] >= MIN_SPLIT)


def stage_recount2(a):
    """Amendment-4 recount, oracle only, one world per process (--tags holds one tag): as stage_recount,
    with BinCounts for every stage2 lag bin, for the amendment-3 primary lag (eps 0.01, 0.001, 0.1) and
    the amendment-3 secondary lag, for all target pairs and for value pairs alone. The held-out paths,
    the eligibility and the balancing do not depend on the network seed, so the count is the same for
    every seed (a network can lower it only through a group without a decoder in a fold). Writes
    DIR/recount2_<tag>.json. Peak memory, stated before the run: 1.2 GB at N <= 1,440 (measured 0.40 GB
    on rooms); at N > 5,000 the secondary lag gets max_gb = 0.5 (measured with 1.0: 0.86 GB at N = 7,492
    and 2.02 GB at N = 22,340, over the cap, so N = 22,340 is probed again before its run)."""
    from project7_retention.pomdp import derived
    from project7_retention.policies import RandomWalk
    from project7_retention.training import bridge
    out = Path(a.out)
    for tag in a.tags:
        f = out / f'recount2_{tag}.json'
        if f.exists():
            raise FileExistsError(f'{f} exists')
        t0 = time.time()
        survey = json.loads((out / f'survey_{tag}.json').read_text())
        target = (survey['a6']['targets'] or ['derived_m1'])[0]
        world, sheet, _ = l4_world(tag)
        probs = RandomWalk().p[:world.A]
        T = int(survey['sheet_T'])
        # window 4 alone above N = 5,000: alias1 changes only a statistic of derive, not the partition
        # (identical base, label and glabel in rooms_translation, cue lag L8 and L16), and the window-1
        # derivation peaks at 1.97 GB at N = 22,340
        skip_m1 = target == 'derived_m4' and world.N > 5000
        d1 = None if skip_m1 else derived.derive(world, probs, T, 1, named=False)
        d = d1 if target == 'derived_m1' else derived.derive(world, probs, T, 4, alias1=None if skip_m1 else d1.alias,
                                                             named=False)
        lat = derived.derived_latent(d, target)
        del d, d1
        kind, vname = pair_kind(world, lat)
        doc = dict(tag=tag, N=world.N, target=target, v5=survey['a6']['v5'][target], value_latent=vname,
                   groups=dict(value_pairs=int(len(np.unique(np.asarray(lat.base)[kind == 1]))),
                               other_pairs=int(len(np.unique(np.asarray(lat.base)[kind == 0])))),
                   paths=a.feas_paths, score_range=SCORE_RANGE, score_bins_min=SCORE_BINS_MIN, min_split=MIN_SPLIT,
                   window1_derived=not skip_m1)
        clocks = ['secondary'] + [f'primary_eps{e:g}' for e in EPS_A3]
        if (kind >= 0).sum() == 0:
            doc['counts'] = 'no alias group with two or more classes: 0 in every bin'
            doc['scorable'] = {c: False for c in clocks}
        else:
            bk = {(sub, c): BinCounts(lat, a.bin_quota, None if sub == 'all' else (kind == 1))
                  for sub in ('all', 'value_pairs') for c in clocks}
            acc = dict(onsets=0, censored=0, steps=0, wkl_max=0.0)
            for bno, lo in enumerate(range(0, a.feas_paths, a.chunk)):
                m = min(a.chunk, a.feas_paths - lo)
                st, ac = bridge.paths(world, m, 200, (bridge.HELDOUT_STREAM,), start=lo)
                o = world.observe(st, ac, bridge.HELDOUT_STREAM, batch=bno)
                o = {kk: (v[:, :T_READ] if kk in world.channels else v[:, :T_READ - 1]) for kk, v in o.items()}
                S = st[:, :T_READ].astype(np.int64)
                r = a3_chunk(world, lat, S, o, probs, max_gb=0.5 if world.N > 5000 else 1.0)
                for (sub, c), x in bk.items():
                    x.add(S, r['within'], r['lag_secondary'] if c == 'secondary' else r[f'lag_eps{c.split("eps")[1]}'])
                acc['onsets'] += int(r['onset'].sum()); acc['censored'] += int((r['lag_secondary'] == -2).sum())
                acc['steps'] += int(S.size); acc['wkl_max'] = max(acc['wkl_max'], float(r['wkl'].max()))
                del o, r
                if bno % 10 == 0:
                    print(f'{time.strftime("%H:%M:%S")} {tag} {lo + m}/{a.feas_paths} paths {time.time() - t0:.0f} s', flush=True)
            doc['counts'] = {f'{sub}:{c}': x.summary() for (sub, c), x in bk.items()}
            doc['scorable'] = {c: doc['counts'][f'all:{c}']['scorable'] for c in clocks}
            doc |= acc
        doc |= dict(seconds=round(time.time() - t0, 1), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        with open(f, 'x') as fh:
            json.dump(_jsonable(doc), fh, indent=1)
        print(json.dumps(_jsonable({k: v for k, v in doc.items() if k != 'counts'})), flush=True)


def stage_funnel(a):
    """Where the value-pair count of a timed world goes, oracle only, one world per process (--tags
    holds one tag), on the held-out paths of stage_recount2 (same T = 200, same chunk size and batch
    index, so the same observations): (a) cue steps (timer j = 0) and payoff steps (j = L); (b) steps
    with the timer at j, by j; (c) of those, the steps in a derived_m4 alias group with two classes whose
    members differ in last_room, then with within-group bound >= 0.99, then with secondary lag >= 0, by
    secondary-lag bin, before and after the per-bin quota and the balance step. The filter and the
    secondary lag run only on paths that hold a value-pair step: rows are independent, so the counts
    equal stage_recount2's (checked against DIR/recount2_<tag>.json). Writes DIR/funnel_<tag>.json.
    Peak memory: stage_recount2's on fewer rows."""
    from project5_symmetry.analysis import stage2_retention as s2
    from project7_retention.pomdp import derived
    from project7_retention.policies import RandomWalk
    from project7_retention.training import bridge
    out = Path(a.out)
    for tag in a.tags:
        f = out / f'funnel_{tag}.json'
        if f.exists():
            raise FileExistsError(f'{f} exists')
        t0 = time.time()
        survey = json.loads((out / f'survey_{tag}.json').read_text())
        world, sheet, _ = l4_world(tag)
        probs = RandomWalk().p[:world.A]
        T = int(survey['sheet_T'])
        skip_m1 = world.N > 5000
        d1 = None if skip_m1 else derived.derive(world, probs, T, 1, named=False)
        lat = derived.derived_latent(derived.derive(world, probs, T, 4, alias1=None if skip_m1 else d1.alias,
                                                    named=False), 'derived_m4')
        del d1
        kind, vname = pair_kind(world, lat)
        timer = world.latents['timer']
        jval = np.array([-1 if v == 'idle' else int(v) for v in timer.values])
        J = jval[timer.label]                     # timer j per state, -1 idle
        Lmax = int(jval.max())
        by_j = np.zeros(Lmax + 1, np.int64)
        by_j_vp = np.zeros(Lmax + 1, np.int64)
        by_j_vp_bound = np.zeros(Lmax + 1, np.int64)
        by_j_vp_elig = np.zeros(Lmax + 1, np.int64)
        bc = BinCounts(lat, a.bin_quota, kind == 1)
        cue = pay = rows_run = 0
        vp_steps = vp_bound = vp_lag = 0
        for bno, lo in enumerate(range(0, a.feas_paths, a.chunk)):
            m = min(a.chunk, a.feas_paths - lo)
            st, ac = bridge.paths(world, m, 200, (bridge.HELDOUT_STREAM,), start=lo)
            o = world.observe(st, ac, bridge.HELDOUT_STREAM, batch=bno)
            o = {kk: (v[:, :T_READ] if kk in world.channels else v[:, :T_READ - 1]) for kk, v in o.items()}
            S = st[:, :T_READ].astype(np.int64)
            Js = J[S]
            cue += int((Js == 0).sum()); pay += int((Js == Lmax).sum())
            by_j += np.bincount(Js[Js >= 0], minlength=Lmax + 1)
            vp = kind[S] == 1
            by_j_vp += np.bincount(Js[vp & (Js >= 0)], minlength=Lmax + 1)
            vp_steps += int(vp.sum())
            rows = np.flatnonzero(vp.any(1))
            if not len(rows):
                continue
            rows_run += len(rows)
            Sr = S[rows]
            orow = {kk: v[rows] for kk, v in o.items()}
            r = a3_chunk(world, lat, Sr, orow, probs, value=False, max_gb=0.5 if world.N > 5000 else 1.0)
            vpr = kind[Sr] == 1
            okb = vpr & (r['within'] >= 0.99)
            okl = okb & (r['lag_secondary'] >= 0)
            vp_bound += int(okb.sum()); vp_lag += int(okl.sum())
            by_j_vp_bound += np.bincount(J[Sr][okb], minlength=Lmax + 1)
            by_j_vp_elig += np.bincount(J[Sr][okl], minlength=Lmax + 1)
            bc.add(Sr, r['within'], r['lag_secondary'])
            del r
        sm = bc.summary()
        ref = json.loads((out / f'recount2_{tag}.json').read_text())['counts']['value_pairs:secondary']
        doc = dict(tag=tag, N=world.N, paths=a.feas_paths, steps_per_path=T_READ, L=Lmax, value_latent=vname,
                   a_cue_steps=cue, a_payoff_steps=pay,
                   b_steps_by_j={str(j): int(v) for j, v in enumerate(by_j)},
                   c_value_pair_steps_by_j={str(j): int(v) for j, v in enumerate(by_j_vp)},
                   c_value_pair_bound099_by_j={str(j): int(v) for j, v in enumerate(by_j_vp_bound)},
                   c_value_pair_eligible_by_j={str(j): int(v) for j, v in enumerate(by_j_vp_elig)},
                   c_value_pair_steps=vp_steps, c_value_pair_bound099=vp_bound, c_value_pair_eligible=vp_lag,
                   c_by_secondary_bin=sm['bins'], binding=sorted((x['balanced'] for x in sm['bins'] if x['lo'] >= 1 and x['hi'] <= 32), reverse=True)[3],
                   matches_recount2=[x['balanced'] for x in sm['bins']] == [x['balanced'] for x in ref['bins']]
                                    and [x['eligible'] for x in sm['bins']] == [x['eligible'] for x in ref['bins']],
                   value_pair_groups=int(len(np.unique(np.asarray(lat.base)[kind == 1]))),
                   value_pair_states=int((kind == 1).sum()),
                   value_pair_states_by_j={str(j): int(((kind == 1) & (J == j)).sum()) for j in range(Lmax + 1)},
                   rows_filtered=rows_run, seconds=round(time.time() - t0, 1),
                   peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        with open(f, 'x') as fh:
            json.dump(_jsonable(doc), fh, indent=1)
        print(json.dumps(_jsonable({k: v for k, v in doc.items() if k != 'c_by_secondary_bin'})), flush=True)


class _ValueLatent:
    """base of a derived latent with the value latent's label: the exploratory last_room target."""

    def __init__(self, lat, vlab):
        self.base, self.label = np.asarray(lat.base), np.asarray(vlab)


def lastroom_target(world, lat):
    """(value label per state: last_room 0 = A, 1 = B, 2 = none; mask of the value-pair states, those in
    an alias group of `lat` whose members differ in last_room) for the amendment-5 exploratory target."""
    kind, vname = pair_kind(world, lat)
    if vname != 'last_room':
        raise SystemExit('the exploratory target needs last_room (a timed world)')
    return np.asarray(world.latents['last_room'].label), kind == 1


def stage_funnel_lr(a):
    """Amendment-5 exploratory target, oracle only, one timed world per process (--tags holds one tag):
    last_room as the derived_m4 within-group posterior summed over side. On the held-out paths of
    stage_recount2 (same chunk size and batch index): value-pair steps by timer j, those with marginal
    bound >= 0.99, those with derived_m4 secondary lag >= 0, and BinCounts (quota, balance by last_room per
    alias group) by secondary-lag bin with the binding count and the lag-4 count. The filter runs only on
    paths that hold a value-pair step (rows are independent). Writes DIR/funnel_lr_<tag>.json.
    Peak memory: stage_funnel's (measured 0.44 GB at L = 8, 0.71 GB at L = 32)."""
    from project7_retention.pomdp import derived
    from project7_retention.policies import RandomWalk
    from project7_retention.training import bridge
    out = Path(a.out)
    for tag in a.tags:
        f = out / f'funnel_lr_{tag}.json'
        if f.exists():
            raise FileExistsError(f'{f} exists')
        t0 = time.time()
        survey = json.loads((out / f'survey_{tag}.json').read_text())
        world, sheet, _ = l4_world(tag)
        probs = RandomWalk().p[:world.A]
        T = int(survey['sheet_T'])
        skip_m1 = world.N > 5000
        d1 = None if skip_m1 else derived.derive(world, probs, T, 1, named=False)
        lat = derived.derived_latent(derived.derive(world, probs, T, 4, alias1=None if skip_m1 else d1.alias,
                                                    named=False), 'derived_m4')
        del d1
        vlab, vp = lastroom_target(world, lat)
        timer = world.latents['timer']
        jval = np.array([-1 if v == 'idle' else int(v) for v in timer.values])
        J = jval[timer.label]
        Lmax = int(jval.max())
        by = {k: np.zeros(Lmax + 1, np.int64) for k in ('value_pair', 'marg099', 'eligible', 'joint099')}
        bc = BinCounts(_ValueLatent(lat, vlab), a.bin_quota, vp)
        for bno, lo in enumerate(range(0, a.feas_paths, a.chunk)):
            m = min(a.chunk, a.feas_paths - lo)
            st, ac = bridge.paths(world, m, 200, (bridge.HELDOUT_STREAM,), start=lo)
            o = world.observe(st, ac, bridge.HELDOUT_STREAM, batch=bno)
            o = {kk: (v[:, :T_READ] if kk in world.channels else v[:, :T_READ - 1]) for kk, v in o.items()}
            S = st[:, :T_READ].astype(np.int64)
            rows = np.flatnonzero(vp[S].any(1))
            if not len(rows):
                continue
            Sr = S[rows]
            r = a3_chunk(world, lat, Sr, {kk: v[rows] for kk, v in o.items()}, probs, value=False,
                         max_gb=0.5 if world.N > 5000 else 1.0, marg=vlab)
            v = vp[Sr]
            okm = v & (r['marg_within'] >= 0.99)
            oke = okm & (r['lag_secondary'] >= 0)
            Jr = J[Sr]
            by['value_pair'] += np.bincount(Jr[v], minlength=Lmax + 1)
            by['marg099'] += np.bincount(Jr[okm], minlength=Lmax + 1)
            by['eligible'] += np.bincount(Jr[oke], minlength=Lmax + 1)
            by['joint099'] += np.bincount(Jr[v & (r['within'] >= 0.99)], minlength=Lmax + 1)
            bc.add(Sr, r['marg_within'], r['lag_secondary'])
            del r
        sm = bc.summary()
        doc = dict(tag=tag, N=world.N, paths=a.feas_paths, steps_per_path=T_READ, L=Lmax,
                   target='EXPLORATORY last_room: derived_m4 within-group posterior summed over side',
                   by_j={k: v.tolist() for k, v in by.items()},
                   totals={k: int(v.sum()) for k, v in by.items()},
                   bins=sm['bins'], n_qualifying=sm['n_qualifying'],
                   binding=sorted((x['balanced'] for x in sm['bins'] if x['lo'] >= 1 and x['hi'] <= 32), reverse=True)[3],
                   scorable=sm['scorable'], lag4_balanced=sm['lag4_balanced'], lag4_rho_allowed=sm['lag4_rho_allowed'],
                   seconds=round(time.time() - t0, 1), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        with open(f, 'x') as fh:
            json.dump(_jsonable(doc), fh, indent=1)
        print(json.dumps(_jsonable({k: v for k, v in doc.items() if k != 'bins'})), flush=True)


# ================================================================ L4 scoring driver (amendments 1 to 5)
SWEEPS = dict(
    contrast=['contrast_corrected_c5', 'contrast_corrected_c10', 'contrast_corrected_c20', 'contrast_corrected_c40',
              'contrast_corrected_c80', 'contrast_corrected_c144'],
    payoff_views=['l4_cue_lag_refractory_L8', 'l4_payoff_views_v2', 'l4_payoff_views_v4', 'l4_payoff_views_v8',
                  'l4_payoff_views_v16'],
    cue_lag=['l4_cue_lag_refractory_L2', 'l4_cue_lag_refractory_L4', 'l4_cue_lag_refractory_L8',
             'l4_cue_lag_refractory_L16', 'l4_cue_lag_refractory_L32'])
CUE_L = {f'l4_cue_lag_refractory_L{L}': L for L in (2, 4, 8, 16, 32)}
VALUE_ZERO = {f'l4_cue_lag_refractory_L{L}': f'l4_value_zero_L{L}' for L in (2, 4, 8, 16, 32)}
VALUE_ZERO |= {t: 'l4_value_zero_L8' for t in SWEEPS['payoff_views']}      # the payoff sweep is at L = 8
# Prediction files whose entries the driver also scores (20 November 2026): the extended cue-lag sweep, and any
# file passed with --predictions (N3, scenes workstream). L4's own tags, sweeps and controls do not change.
EXTRA_PREDICTIONS = [Path(__file__).resolve().parents[1] / 'predictions' / 'L4x.json']


def extra_entries():
    out = {}
    for f in EXTRA_PREDICTIONS:
        if Path(f).exists():
            out |= json.loads(Path(f).read_text())['entries']
    return out


def cue_lag_of(tag):
    """L of a cue-lag world by tag (L4's table, else a tag ending in cue_lag_refractory_L<L>), else None."""
    import re
    if tag in CUE_L:
        return CUE_L[tag]
    m = re.search(r'cue_lag_refractory_L(\d+)$', tag)
    return int(m[1]) if m else None


COUNT_OUTCOMES = ('single', 'half', 'payoff')


def count_plan(table_csv):
    """L4_amendment8 (option A): {(world, set, outcome): N} from count_table.csv (l4_count_table.py), each outcome
    scored on the first N held-out paths of the stream. An outcome that is structural, not applicable, or not
    scorable within the table takes the amendment-1 count, 10,000 (its bins stay below the count rule and the
    amendment-7 gate removes it). The driver checks the table against L4_amendment8 (verify_count_table)."""
    import pandas as pd
    t = Path(table_csv)
    plan = {}
    for r in pd.read_csv(t).itertuples():
        if not isinstance(r.set, str):
            continue
        for o in COUNT_OUTCOMES:
            v = getattr(r, f'n_{o}')
            try:
                n = int(float(v))
            except (TypeError, ValueError):
                n = HELDOUT_PATHS
            plan[(r.world, r.set, o)] = n if n == n else HELDOUT_PATHS
    return plan


def verify_count_table(table_csv):
    """The table's sha256 must equal the one registered in predictions/L4_amendment8.json."""
    am = json.loads((Path(__file__).resolve().parents[1] / 'predictions' / 'L4_amendment8.json').read_text())['amendment']
    if _sha(Path(table_csv)) != am['count_table_csv_sha256']:
        raise SystemExit(f'{table_csv}: sha256 {_sha(Path(table_csv))} is not the registered count table '
                         f'{am["count_table_csv_sha256"]}')


def counts_for_world(plan, tag):
    """The sorted held-out counts at which a world's checkpoints are scored (one score file per count)."""
    return sorted({n for (w, _, _), n in plan.items() if w == tag} or {HELDOUT_PATHS})


def value_zero_of(tag):
    """The value-zero control of a cue-lag world (L4's table, else the same tag with value_zero), or None."""
    if tag in VALUE_ZERO:
        return VALUE_ZERO[tag]
    if 'cue_lag_refractory_L' in tag:
        vz = tag.replace('cue_lag_refractory', 'value_zero')
        return vz if vz in extra_entries() else None
    return None


def world_tags_by_hash():
    """spec hash -> tag for the L4 worlds (the sheet file name is the spec hash) and the pilot worlds."""
    from project7_retention.training import bridge
    l4 = json.loads((Path(__file__).resolve().parents[1] / 'predictions' / 'L4.json').read_text())['entries']
    out = {Path(e['information_sheet']).stem: t for t, e in l4.items()}
    for t, e in json.loads(PILOT_CONFIG.read_text())['entries'].items():
        h = e['document'].get('spec_hash') or bridge.world_from_entry(e['document']).spec_hash()
        out.setdefault(h, t)
    for t, e in extra_entries().items():
        h = e['document'].get('spec_hash') or bridge.world_from_entry(e['document']).spec_hash()
        out.setdefault(h, t)
    return out


def tag_hashes():
    """tag -> registered spec hash, from the same sources as world_tags_by_hash (L4 sheets, pilot, extra files)."""
    from project7_retention.training import bridge
    l4 = json.loads((Path(__file__).resolve().parents[1] / 'predictions' / 'L4.json').read_text())['entries']
    out = {t: Path(e['information_sheet']).stem for t, e in l4.items()}
    for t, e in list(json.loads(PILOT_CONFIG.read_text())['entries'].items()) + list(extra_entries().items()):
        out.setdefault(t, e['document'].get('spec_hash') or bridge.world_from_entry(e['document']).spec_hash())
    return out


def run_tag(cfg, byhash=None, hashes=None):
    """Tag of a run (code correction, 21 November 2026): the config's own 'world' when it is a registered tag, else
    the tag of its spec hash. Two registered worlds can share a spec hash, because the hash omits training-side
    settings: arena_s4_hd_harmonic1 and l4_arena_s4_hd_staged differ only in hd_sigma_schedule, and keying by hash
    alone scored harmonic1's networks under the staged tag and left the staged networks unscored. The tag's
    registered spec hash must equal the config's, else the run is refused."""
    hashes = tag_hashes() if hashes is None else hashes
    w = cfg.get('world')
    tag = w if w in hashes else (world_tags_by_hash() if byhash is None else byhash).get(cfg['spec_hash'])
    if tag is not None and hashes.get(tag) != cfg['spec_hash']:
        raise SystemExit(f'run world {w!r} -> tag {tag!r}: registered spec hash {hashes.get(tag)} differs from the '
                         f'config spec hash {cfg["spec_hash"]}')
    return tag


def stage_cache(a):
    """Oracle cache of one world (--world-tag), one process, independent of every network (L4_amendment6):
    --pilot-paths held-out paths in chunks of --chunk (World.observe, seed HELDOUT_STREAM, batch = chunk
    index). Targets: in a timed world (it has last_room) the named latent last_room on both oracle lags
    (sets 'last_room:lag_moved' and 'last_room:lag_discriminating'; eligibility: twin step, silent,
    within-twin bound >= 0.99, lag >= 0; label A/B; balance cell = position; pooled estimator); in every
    other world derived_m4 on the derived.py secondary lag (two-class alias group, within-group bound >=
    0.99, lag >= 0; side-oriented pooled estimator where derived_m4 equals side inside its groups, else
    groupwise). The derived primary lag is not computed (0 within alias groups, amendments 5 and 6). Per
    set the kept steps (per-bin quota in path order) with tid, step, state, lag and B, the per-state label
    and cell, and BinCounts. Writes DIR/cache_<tag>.npz and .json. Peak memory, stated before the run:
    timed worlds as stage_recount_named (0.8 GB bound); others as stage_recount2 (1.2 GB; 0.72 GB measured
    at N = 22,340)."""
    from project7_retention.analysis import side_retention as sr
    from project7_retention.pomdp import derived, oracle
    from project7_retention.policies import RandomWalk
    from project7_retention.training import bridge
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = a.world_tag
    fz, fj = out / f'cache_{tag}.npz', out / f'cache_{tag}.json'
    for f in (fz, fj):
        if f.exists():
            raise FileExistsError(f'{f} exists')
    t0 = time.time()
    world, sheet = heldout_world(tag)
    probs = RandomWalk().p[:world.A]
    timed = 'last_room' in world.latents
    sets = {}
    if timed:
        nt = named_target(world)
        lat = nt['lat']
        vl = _ValueLatent(type('X', (), dict(base=nt['pos']))(), np.where(nt['label'] >= 0, nt['label'], 2))
        for c in NAMED_CLOCKS:
            sets[f'last_room:{c}'] = dict(label=nt['label'], cell=nt['cell'], base=nt['pos'], estimator='pooled',
                                          status='confirmatory (L4_amendment6), named latent', clock=c,
                                          elig=(nt['label'] >= 0) & nt['silent'],
                                          counts=BinCounts(vl, a.bin_quota, (nt['label'] >= 0) & nt['silent']))
    else:
        T = int(sheet['T']) if sheet else 200
        skip_m1 = world.N > 5000
        d1 = None if skip_m1 else derived.derive(world, probs, T, 1, named=False)
        lat = derived.derived_latent(derived.derive(world, probs, T, 4, alias1=None if skip_m1 else d1.alias,
                                                    named=False), 'derived_m4')
        del d1
        multi = derived._multi_label(lat.base, lat.label)
        side = world.latents.get('side')
        pooled = side is not None and partition_equals(lat.base, lat.label, side.label) and (side.label[multi] < 2).all()
        sets['derived_m4'] = dict(label=np.where(multi, side.label if pooled else lat.label, -1),
                                  cell=np.where(multi, lat.base, -1), base=np.asarray(lat.base),
                                  estimator='pooled' if pooled else 'groupwise', clock='secondary',
                                  status='confirmatory (contrast, L4_amendment6) / registered', elig=multi,
                                  counts=BinCounts(lat, a.bin_quota))
    keep = {k: dict(filled=np.zeros(len(LOWS_BINS()), int), tid=[], step=[], state=[], lag=[], B=[]) for k in sets}
    hb = Heartbeat(out / f'heartbeat_cache_{tag}.txt')
    for bno, lo in enumerate(range(0, a.pilot_paths, a.chunk)):
        hb.beat(f'cache {tag} {lo}/{a.pilot_paths} paths')
        m = min(a.chunk, a.pilot_paths - lo)
        st, ac = bridge.paths(world, m, 200, (bridge.HELDOUT_STREAM,), start=lo)
        o = world.observe(st, ac, bridge.HELDOUT_STREAM, batch=bno)
        o = {kk: (v[:, :T_READ] if kk in world.channels else v[:, :T_READ - 1]) for kk, v in o.items()}
        S = st[:, :T_READ].astype(np.int64)
        anyel = np.zeros(len(S), bool)
        for d in sets.values():
            anyel |= d['elig'][S].any(1)
        rows = np.flatnonzero(anyel)                      # rows are independent: the others hold no target step
        if not len(rows):
            continue
        Sr = S[rows]
        orow = {kk: v[rows] for kk, v in o.items()}
        if timed:
            res = oracle.run(world, probs, Sr, orow, latents=['last_room'], ks=(1,), chunk=25)['last_room']
            r, _ = filter_a3(world, lat, Sr, orow, value=False)
            lags = {c: res[c].astype(int) for c in NAMED_CLOCKS}
            del res
        else:
            r = a3_chunk(world, lat, Sr, orow, probs, value=False, max_gb=0.5 if world.N > 5000 else 1.0)
            lags = {'secondary': r['lag_secondary'].astype(int)}
        for k, d in sets.items():
            lag = lags[d['clock']]
            Bv = r['within']
            d['counts'].add(Sr, Bv, lag)
            ok = d['elig'][Sr] & (d['label'][Sr] >= 0) & (Bv >= sr.BOUND_MIN) & (lag >= 0)
            kk = keep[k]
            for i in range(len(Sr)):
                idx = sr.take(ok[i], lag[i], kk['filled'], a.bin_quota)
                if len(idx):
                    kk['tid'].append(np.full(len(idx), lo + rows[i])); kk['step'].append(idx); kk['state'].append(Sr[i, idx])
                    kk['lag'].append(lag[i, idx]); kk['B'].append(Bv[i, idx].astype(np.float32))
        del r, o, orow
        if bno % 20 == 0:
            print(f'{time.strftime("%H:%M:%S")} cache {tag} {lo + m}/{a.pilot_paths} paths', flush=True)
    arrays = {}
    for k, kk in keep.items():
        for f in ('tid', 'step', 'state', 'lag', 'B'):
            arrays[f'{k}__{f}'] = np.concatenate(kk[f]) if kk[f] else np.zeros(0)
        arrays[f'{k}__label'], arrays[f'{k}__cell'], arrays[f'{k}__base'] = sets[k]['label'], sets[k]['cell'], sets[k]['base']
    with open(fz, 'xb') as f:
        np.savez_compressed(f, **arrays)
    sums = {}
    for k, d in sets.items():
        sm = d['counts'].summary()
        v = sorted((x['balanced'] for x in sm['bins'] if x['lo'] >= 1 and x['hi'] <= 32), reverse=True) + [0] * 4
        sums[k] = dict(estimator=d['estimator'], status=d['status'], clock=d['clock'], counts=sm | dict(binding=v[3]),
                       n_kept=int(len(arrays[f'{k}__tid'])))
    doc = dict(world=tag, spec_hash=world.spec_hash(), n_paths=a.pilot_paths, chunk=a.chunk, T_read=T_READ,
               quota=a.bin_quota, sets=sums,
               primary_lag_derived='undefined for derived targets (L4_amendments 5 and 6: identically 0 within alias groups)',
               seconds=round(time.time() - t0, 1), script_sha256=_sha(__file__),
               peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    with open(fj, 'x') as f:
        json.dump(_jsonable(doc), f, indent=1)
    hb.beat('done', force=True)
    print(json.dumps(_jsonable({k: v for k, v in doc.items() if k != 'sets'} |
                               {k: (v['counts']['n_qualifying'], v['counts']['binding'], v['counts']['lag4_balanced'])
                                for k, v in sums.items()})), flush=True)


def stage_score(a):
    """One network checkpoint (--checkpoint) on its world's cache (--cache-dir), one process. The world
    comes from the run's config.json spec hash (world_tags_by_hash). Only the chunks that hold kept
    paths are rebuilt (bridge.paths with the cache's chunk and batch index); bridge.encode with the same
    batch index gives the network's input, checked against World.observe channel by channel (offsets
    removed) so that the network sees the observations the oracle used; the forward pass runs on the kept
    paths only. Then the estimator of each set. Writes DIR/score_<tag>_s<seed>_<step>.json. Peak memory:
    one chunk (encode, 100 paths), the forward pass in batches of 100 paths, the kept steps of at most 2 sets
    (2 x 17 x 3,000 x 652 x 4 B = 266 MB, held per step, not per path), one estimator call 550 MB, torch 340 MB.
    Bound: 1.4 GB. Measured on contrast c5: 0.68 GB at 10,000 paths and 0.80 GB at 30,000 (whole paths were held
    before: 1.29 and 2.46 GB)."""
    import torch
    from project7_retention.training import bridge
    torch.set_num_threads(min(4, a.threads))
    out = Path(a.out)
    ck_path = Path(a.checkpoint)
    cfg = json.loads((ck_path.parent / 'config.json').read_text())
    tag = run_tag(cfg)
    if tag is None:
        raise SystemExit(f'{ck_path}: world {cfg["spec_hash"]} is not an L4 or pilot world')
    world, sheet = heldout_world(tag)
    core, seed, kind, ck = model_and_inputs(ck_path, world)
    step = int(ck['step']) if str(ck['step']).isdigit() else int(cfg.get('n_steps', 0))
    f = out / f'score_{tag}_s{seed}_{step}.json'
    if f.exists():
        raise FileExistsError(f'{f} exists')
    cj = json.loads((Path(a.cache_dir) / f'cache_{tag}.json').read_text())
    cz = dict(np.load(Path(a.cache_dir) / f'cache_{tag}.npz'))
    lay = bridge.layout(world)
    hb = Heartbeat(out / f'heartbeat_score_{tag}_s{seed}_{step}.txt')
    Lw = CUE_L.get(tag, 8 if tag in SWEEPS['payoff_views'] or tag.startswith('l4_value_zero') else None)
    if tag.startswith('l4_value_zero_L'):
        Lw = int(tag.rsplit('L', 1)[1])
    if Lw is None and tag not in json.loads((Path(__file__).resolve().parents[1] / 'predictions' / 'L4.json').read_text())['entries']:
        Lw = cue_lag_of(tag.replace('value_zero', 'cue_lag_refractory'))      # l4x_ and --predictions tags
    sets = list(cj['sets'])
    need = np.unique(np.concatenate([cz[f'{k}__tid'] for k in sets]).astype(int)) if sets else np.zeros(0, int)
    # only the kept steps are held, keyed by (path, step): memory is bounded by the per-bin quota, not by the
    # number of held-out paths (whole paths were held before; 2.46 GB at 30,000 paths, 20 November 2026)
    want = {}
    for k in sets:
        for t_, s_ in zip(cz[f'{k}__tid'].astype(int), cz[f'{k}__step'].astype(int)):
            want.setdefault(int(t_), set()).add(int(s_))
    H = {}
    X = {}
    torch.manual_seed(seed)
    chunk = int(cj['chunk'])
    for bno in np.unique(need // chunk):
        lo = int(bno) * chunk
        m = min(chunk, int(cj['n_paths']) - lo)
        st, ac = bridge.paths(world, m, 200, (bridge.HELDOUT_STREAM,), start=lo)
        enc = bridge.encode(world, lay, st, ac, bridge.HELDOUT_STREAM, int(bno))
        o = world.observe(st, ac, bridge.HELDOUT_STREAM, batch=int(bno))
        cols = [enc['u8'].astype(np.float32) * np.float32(1 / 255)] + ([enc['extra']] if enc['extra'] is not None else [])
        obs = np.concatenate(cols, -1)
        if np.abs(cols[0] - world.channels['vision'].mean()[st]).max() > 1e-6:
            raise SystemExit('encoded views differ from the view table')
        off = 0
        for col in lay.obs[1:]:
            w_ = col.width
            ref = o[col.name]
            ref = (np.eye(w_)[ref] if col.kind == 'onehot' else np.asarray(ref, float).reshape(ref.shape[0], ref.shape[1], -1))
            if np.abs(enc['extra'][..., off:off + w_] - col.offset - ref).max() > 1e-5:
                raise SystemExit(f'encoded channel {col.name} differs from World.observe: the network would see other observations')
            off += w_
        rows = need[(need >= lo) & (need < lo + m)] - lo
        hb.beat(f'score {tag} s{seed} {step}: chunk {int(bno)}, {len(H)} kept steps held')
        with torch.no_grad():
            for i in range(0, len(rows), 100):
                rr = rows[i:i + 100]
                h = core._forward_main_trajectory(torch.from_numpy(obs[rr, :200]), torch.from_numpy(enc['act'][rr]))[:, :T_READ].numpy()
                for j, r_ in enumerate(rr):
                    t_ = lo + int(r_)
                    for s_ in want[t_]:
                        H[(t_, s_)] = h[j, s_].copy()
                        X[(t_, s_)] = np.concatenate([obs[r_, s_], enc['act'][r_, s_]])
                del h
        del enc, o, obs
    res = dict(world=tag, seed=seed, step=step, checkpoint=str(ck_path), checkpoint_sha256=_sha(ck_path), kind=kind,
               n_paths=cj['n_paths'], cache_sha256=_sha(Path(a.cache_dir) / f'cache_{tag}.npz'), sets={})
    for k in sets:
        tid, stp = cz[f'{k}__tid'].astype(int), cz[f'{k}__step'].astype(int)
        if not len(tid):
            res['sets'][k] = dict(status=cj['sets'][k]['status'], note='no eligible state', rho4=np.nan, n4=0, half_life=np.nan)
            continue
        ev = dict(H=np.stack([H[(t, s_)] for t, s_ in zip(tid, stp)]), x=np.stack([X[(t, s_)] for t, s_ in zip(tid, stp)]),
                  pos=np.stack([cz[f'{k}__state'].astype(int), np.zeros(len(tid), int)], 1),
                  lag=cz[f'{k}__lag'].astype(int), tid=tid, B=cz[f'{k}__B'].astype(float))
        lab, cell, base = cz[f'{k}__label'].astype(int), cz[f'{k}__cell'].astype(int), cz[f'{k}__base'].astype(int)
        try:
            if cj['sets'][k]['estimator'] == 'pooled':
                rws, summ = estimate(ev, lab, cell, seed, None)
            else:
                rws, summ = groupwise_retention(ev, lab, base, seed)
        except ValueError as err:           # e.g. a fold with no balanced training state: recorded, not raised
            res['sets'][k] = dict(status=cj['sets'][k]['status'], note=f'not estimable: {err}', rho4=np.nan, n4=0,
                                  half_life=np.nan, n_qualifying=0, scorable=False)
            del ev
            continue
        inr = [r for r in rws if r['lo'] >= SCORE_RANGE[0] and r['hi'] <= SCORE_RANGE[1]]
        nq = sum(int(r['n_scored']) >= MIN_SPLIT for r in inr)
        pay = next((r for r in rws if Lw is not None and r['lo'] <= Lw <= r['hi']), None)
        res['sets'][k] = dict(status=cj['sets'][k]['status'], estimator=cj['sets'][k]['estimator'],
                              rho4=rho_at_lag(rws, LAG4, 'rho_net_logit'),
                              n4=next((int(r['n_scored']) for r in rws if r['lo'] == LAG4 and r['hi'] == LAG4), 0),
                              payoff_bin=None if pay is None else [pay['lo'], pay['hi']],
                              n_payoff=0 if pay is None else int(pay['n_scored']),
                              rho_payoff=(float(pay.get('rho_net_logit', np.nan))
                                          if pay is not None and int(pay['n_scored']) >= MIN_SPLIT else np.nan),
                              half_life=summ.get('half_lag_net_logit', np.nan), n_qualifying=nq, scorable=nq >= SCORE_BINS_MIN,
                              curve=[{kk: r.get(kk) for kk in ('lo', 'hi', 'n_scored', 'lag_mean', 'F', 'B', 'net_logit', 'rho_net_logit')}
                                     for r in rws])
        del ev
    res['peak_rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    with open(f, 'x') as fh:
        json.dump(_jsonable(res), fh, indent=1)
    hb.beat('done', force=True)
    print(json.dumps(_jsonable({k: v for k, v in res.items() if k != 'sets'} |
                               {k: (v.get('rho4'), v.get('n4'), v.get('half_life')) for k, v in res['sets'].items()})), flush=True)


def _sheet_v5(tag, latent):
    l4 = json.loads((Path(__file__).resolve().parents[1] / 'predictions' / 'L4.json').read_text())['entries']
    f = Path(l4[tag]['information_sheet'].replace('~', str(Path.home()), 1)) if tag in l4 else None
    if f is None or not f.exists():
        return np.nan
    q = json.loads(f.read_text())['quantities']
    return float(q[latent]['value']['5']['mean']) if latent in q else np.nan


SALIENCE = ('contrast sweep: the junction view is both the cue and the payoff, so contrast raises value and input '
            'salience together; a rise in retention may be salience (L4_amendment6)')


def _t_interval(v, level=0.95):
    from scipy.stats import t as tdist
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return np.nan, np.nan, np.nan
    m, se = float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))
    q = float(tdist.ppf(0.5 + level / 2, len(v) - 1))
    return m, m - q * se, m + q * se


def _contrast_lag(tag):
    """L5_combination lag of a contrast world (a choice the file does not make): the median secondary
    delay of derived_m4 at its k = 1 payoff onsets in the information sheet."""
    l4 = json.loads((Path(__file__).resolve().parents[1] / 'predictions' / 'L4.json').read_text())['entries']
    f = Path(l4[tag]['information_sheet'].replace('~', str(Path.home()), 1)) if tag in l4 else None
    if f is None or not f.exists():
        return np.nan
    q = json.loads(f.read_text())['quantities']['derived_m4']
    return float(q['delay_retrospective']['payoff_k1']['discriminating']['median'])


def stage_analyze(a):
    """The tests in the fixed order of L4_amendments 6 and 7 and L5_combination, from DIR/score_*.json,
    written to DIR/analysis.json. Scorability per outcome (amendment 7): a single-lag outcome (rho at lag 4,
    drho4, split times from drho4, retention at the payoff step) enters only where every seed has >= 200
    balanced states in that bin (world and, for drho4, its control); a half-life outcome (half-life, A4)
    only where every seed has >= 4 bins within 1..32 with >= 200 each. Sections:
      1 contrast A1 (confirmatory; derived_m4, raw rho at lag 4; salience confound stated)
      2 payoff A1 (confirmatory if computable; last_room drho4 against value_zero_L8, each oracle lag), with
        the below-detectable-range rule of amendment 7
      3 value claim (Holm across the two sweeps; payoff p = the larger over its two lags)
      4 cue-lag A5 (last_room drho4, each lag; worlds whose lag-4 bin is short enter no split time)
      5 contrast raw (rho at lag 4, half-life)  6 plateau A4  7 split order A5 (payoff each lag; contrast)
      8 pooled split order (L5_combination; each oracle lag for the timed worlds; contrast on its secondary lag)
      9 EXPLORATORY h(lag) fit (L5_combination)
      payoff-step retention table (single-lag outcome)."""
    import pandas as pd
    out = Path(a.out)
    rows = []
    plan = count_plan(a.count_table) if getattr(a, 'count_table', None) else None
    files = sorted(out.glob('n*/score_*.json')) if plan is not None else sorted(out.glob('score_*.json'))
    by = {}
    for f in files:
        d = json.loads(f.read_text())
        for k, v in d['sets'].items():
            by[(d['world'], d['seed'], d['step'], k, int(d.get('n_paths', HELDOUT_PATHS)))] = v
    keys = sorted({kk[:4] for kk in by}, key=str)
    for w, sd, st, k in keys:
        if plan is None:                         # one count per world: the score files in DIR
            pick = {o: next(n for (w_, s_, t_, k_, n) in by if (w_, s_, t_, k_) == (w, sd, st, k)) for o in COUNT_OUTCOMES}
        else:                                    # L4_amendment8: each outcome at its own table count
            pick = {o: plan.get((w, k, o), HELDOUT_PATHS) for o in COUNT_OUTCOMES}
        g = {o: by.get((w, sd, st, k, pick[o]), {}) for o in COUNT_OUTCOMES}
        rows.append(dict(world=w, seed=sd, step=st, set=k, rho4=g['single'].get('rho4'), n4=g['single'].get('n4', 0),
                         half_life=g['half'].get('half_life'), nq=g['half'].get('n_qualifying', 0),
                         rho_payoff=g['payoff'].get('rho_payoff'), n_payoff=g['payoff'].get('n_payoff', 0),
                         paths_single=pick['single'], paths_half=pick['half'], paths_payoff=pick['payoff']))
    rep = dict(order=['1 contrast A1', '2 payoff A1', '3 value claim (Holm)', '4 cue-lag A5', '5 contrast raw', '6 plateau A4',
                      '7 split order A5', '8 pooled split order (L5_combination)', '9 EXPLORATORY h(lag)'],
               amendments='L4_amendment6, L4_amendment7, L5_combination', salience_confound=SALIENCE,
               exploratory_amendment5='superseded by L4_amendment6; not run', n_score_files=len(files),
               count_table=None if plan is None else dict(file=str(a.count_table), sha256=_sha(Path(a.count_table)),
                                                         rule='L4_amendment8: each outcome on the first N paths of its table count'))
    df = pd.DataFrame(rows)
    if df.empty:
        rep['note'] = 'no score files'
    else:
        for c in ('rho4', 'half_life', 'rho_payoff'):
            df[c] = pd.to_numeric(df[c], errors='coerce')
        # amendment 7: per outcome, every seed
        g = df.groupby(['world', 'set', 'step'])
        df['single_ok'] = g['n4'].transform('min') >= MIN_SPLIT
        df['half_ok'] = g['nq'].transform('min') >= SCORE_BINS_MIN
        df['payoff_ok'] = g['n_payoff'].transform('min') >= MIN_SPLIT
        df.loc[~df['single_ok'], 'rho4'] = np.nan
        df.loc[~df['half_ok'], 'half_life'] = np.nan
        df.loc[~df['payoff_ok'], 'rho_payoff'] = np.nan
        rep['outcome_gates'] = df.groupby(['world', 'set'])[['single_ok', 'half_ok', 'payoff_ok']].all().reset_index().to_dict('records')
        final = df.loc[df.groupby(['world', 'seed', 'set'])['step'].transform('max') == df['step']]

        def value(sub, ylab):
            if sub.empty or 'y' not in sub:
                return dict(status='not computable', reason=f'no rows with a {ylab}')
            sub = sub.dropna(subset=['y'])
            if sub['seed'].nunique() < 2 or sub['x'].nunique() < 2:
                return dict(status='not computable', reason=f'{len(sub)} rows with a finite {ylab}, '
                                                            f'{sub["seed"].nunique()} seeds, {sub["x"].nunique()} conditions')
            try:
                # code correction (21 November 2026, AMENDMENT_LOG): the payoff rows already hold a drho4 column, and
                # renaming y to drho4 made a second one, so value_test received two columns (TypeError at np.polyfit)
                return dict(status='computed') | value_test(sub.drop(columns=['drho4'], errors='ignore')
                                                            .rename(columns={'y': 'drho4'}), x='x', y='drho4')
            except Exception as err:          # a fit that cannot run is a result, reported with its error
                return dict(status='not computable', reason=f'{type(err).__name__}: {err}')

        def with_control(sub, k):
            ctrl = df[df.set == k].set_index(['world', 'seed', 'step'])['rho4']
            sub = sub.copy()
            sub['drho4'] = [r.rho4 - ctrl.get((value_zero_of(r.world), r.seed, r.step), np.nan) for r in sub.itertuples()]
            return sub
        # 1 contrast A1
        c = final[(final.set == 'derived_m4') & final.world.isin(SWEEPS['contrast'])].copy()
        c['x'] = [np.log(_sheet_v5(w, 'derived_m4')) for w in c.world]
        c['y'] = c['rho4']
        rep['1_contrast_A1'] = dict(target='derived_m4, secondary lag, raw rho at lag 4', salience_confound=SALIENCE,
                                    rows=c[['world', 'seed', 'rho4', 'n4']].to_dict('records'), test=value(c, 'rho at lag 4'))
        # 2 payoff A1 per lag, with the below-detectable-range rule
        rep['2_payoff_A1'] = {}
        for clk in NAMED_CLOCKS:
            k = f'last_room:{clk}'
            fk = final[final.set == k]
            e = with_control(fk[fk.world.isin(SWEEPS['payoff_views'])], k) if len(fk) else fk.assign(drho4=[])
            e = e.assign(x=[np.log(_sheet_v5(w, 'last_room')) for w in e.world], y=e['drho4'])
            top = e[e.world == SWEEPS['payoff_views'][-1]]['drho4'] if len(e) else []
            mt, lo_t, hi_t = _t_interval(top)
            cl = with_control(fk[fk.world.isin(SWEEPS['cue_lag'])], k) if len(fk) else fk.assign(drho4=[])
            detected = []
            for w in SWEEPS['cue_lag']:
                m_, lo_, _ = _t_interval(cl[cl.world == w]['drho4'] if len(cl) else [])
                if np.isfinite(lo_) and lo_ > 0:
                    detected.append((_sheet_v5(w, 'last_room'), w))
            vmax = max((_sheet_v5(w, 'last_room') for w in SWEEPS['payoff_views']), default=np.nan)
            weakest = min(detected) if detected else None
            below = bool(np.isfinite(lo_t) and lo_t <= 0 and weakest is not None and vmax < weakest[0])
            rep['2_payoff_A1'][clk] = dict(target=k, rows=e[['world', 'seed', 'rho4', 'drho4', 'n4']].to_dict('records') if len(e) else [],
                                           test=value(e, 'drho4'),
                                           below_detectable_range=dict(applies=below, top_level=SWEEPS['payoff_views'][-1],
                                                                       top_drho4_mean=mt, top_ci95=[lo_t, hi_t],
                                                                       max_payoff_v5=vmax, weakest_detected_cue_lag=weakest))
        # 3 value claim with Holm
        tc = rep['1_contrast_A1']['test']
        tps = [rep['2_payoff_A1'][c_]['test'] for c_ in NAMED_CLOCKS]
        if tc.get('status') == 'computed' and all(t.get('status') == 'computed' for t in tps):
            pc, pp = tc['p_one_sided'], max(t['p_one_sided'] for t in tps)
            lo_p, hi_p = sorted([pc, pp])
            holm = lo_p <= 0.025 and hi_p <= 0.05
            rise = tc['verdict'] == 'rise' and all(t['verdict'] == 'rise' for t in tps)
            rep['3_value_claim'] = dict(p_contrast=pc, p_payoff_max_over_lags=pp, holm_pass=holm, rise_in_both=rise,
                                        value_claim=bool(holm and rise),
                                        below_detectable_range=any(rep['2_payoff_A1'][c_]['below_detectable_range']['applies'] for c_ in NAMED_CLOCKS))
        else:
            rep['3_value_claim'] = dict(status='not computable', reason='a sweep test is not computable')

        def split_sweep(k, worlds, ranks, control):
            sub = df[(df.set == k) & df.world.isin(worlds)]
            if sub.empty:
                return dict(status='not computable', reason='no rows')
            sub = with_control(sub, k) if control else sub.assign(drho4=sub['rho4'])
            dropped = sorted(w for w in worlds if w not in set(sub.dropna(subset=['drho4']).world))
            sub = sub[~sub.world.isin(dropped)]
            if sub.empty:
                return dict(status='not computable', reason='no world with a drho4', dropped=dropped)
            sub = sub.assign(predicted_rank=sub.world.map(dict(zip(worlds, ranks))))
            return split_order_test(sub.rename(columns={'world': 'condition'}), n_perm=a.n_perm) | dict(dropped_short_lag4_bin=dropped)
        # 4 cue-lag A5 per lag
        rep['4_cue_lag_A5'] = {clk: split_sweep(f'last_room:{clk}', SWEEPS['cue_lag'],
                                                predicted_rank([CUE_L[w] for w in SWEEPS['cue_lag']], 'cue_lag'), True)
                               for clk in NAMED_CLOCKS}
        # 5 contrast raw; payoff-step table
        rep['5_contrast_raw'] = final[(final.set == 'derived_m4') & final.world.isin(SWEEPS['contrast'] + ['contrast_corrected_c0'])][
            ['world', 'seed', 'rho4', 'n4', 'half_life']].to_dict('records')
        rep['payoff_step_retention'] = final[['world', 'seed', 'set', 'rho_payoff', 'n_payoff']].to_dict('records')
        # 6 plateau A4 (half-life outcome)
        rep['6_plateau'] = {f'{w}|{k}': plateau_test(gg, n_boot=a.n_boot) for (w, k), gg in df.groupby(['world', 'set'])}
        # 7 split order A5
        rep['7_split_order'] = {f'payoff:{clk}': split_sweep(f'last_room:{clk}', SWEEPS['payoff_views'],
                                                             predicted_rank([_sheet_v5(w, 'last_room') for w in SWEEPS['payoff_views']],
                                                                            'payoff_views'), True) for clk in NAMED_CLOCKS}
        rep['7_split_order']['contrast'] = split_sweep('derived_m4', SWEEPS['contrast'],
                                                       predicted_rank([_sheet_v5(w, 'derived_m4') for w in SWEEPS['contrast']], 'contrast'), False)
        # 8 pooled split order and 9 EXPLORATORY h(lag)
        rep['8_pooled_split_order'], rep['9_EXPLORATORY_h_fit'] = {}, {}
        for clk in NAMED_CLOCKS:
            parts = []
            k = f'last_room:{clk}'
            timed = sorted(set(SWEEPS['payoff_views'] + SWEEPS['cue_lag']))
            sub = df[(df.set == k) & df.world.isin(timed)]
            if len(sub):
                parts.append(with_control(sub, k))
            sub = df[(df.set == 'derived_m4') & df.world.isin(SWEEPS['contrast'])]
            if len(sub):
                parts.append(sub.assign(drho4=sub['rho4']))
            if not parts:
                rep['8_pooled_split_order'][clk] = dict(status='not computable', reason='no rows')
                continue
            pool = pd.concat(parts).dropna(subset=['drho4']).rename(columns={'world': 'condition'})
            V = {w: _sheet_v5(w, 'last_room' if w in timed else 'derived_m4') for w in pool.condition.unique()}
            lag = {w: (CUE_L.get(w, 8) if w in timed else _contrast_lag(w)) for w in pool.condition.unique()}
            ps = getattr(a, 'pooled_seeds', None)
            if ps:      # cohortA_fig3_amendment2: complete replicates only; the other seeds descriptive, no verdict
                ps = [int(x) for x in ps]
                exc = pool[~pool['seed'].isin(ps)]
                res8 = pooled_split_test(pool[pool['seed'].isin(ps)], V, lag, n_perm=a.n_perm) | dict(
                    seeds_used=ps, rule='cohortA_fig3_amendment2: seeds that hold every sweep only (one seed = one '
                                        'initialisation); the bar "tau > 0 in at least 4 seeds" is applied literally',
                    DESCRIPTIVE_other_seeds=(pooled_split_test(exc, V, lag, n_perm=a.n_perm)['per_seed'] if len(exc) else {}))
            else:
                res8 = pooled_split_test(pool, V, lag, n_perm=a.n_perm)
            rep['8_pooled_split_order'][clk] = res8 | dict(V=V, lag=lag, lag_of_contrast_worlds='sheet median secondary delay of derived_m4 at k = 1 onsets (choice)')
            srows = [dict(condition=c_, T=t_) for sd in res8['per_seed'].values() for c_, t_ in sd['split_times'].items()]
            rep['9_EXPLORATORY_h_fit'][clk] = h_fit(srows, V, lag) | dict(
                l5_reference='~/symm/results/project7/L5_20261119/analysis_full/summary.json, shift/h_D per slice (indexed by D, not converted)')
        # 10 EXPLORATORY-to-L4 extended cue-lag A5 (predictions/L4x.json): L4's L8, L16, L32 pooled with L4x's
        # L6, L12, L24 (each with its value-zero control); registered in L4x.json, not an L4 outcome
        ext = sorted([w for w in df.world.unique() if w.startswith('l4x_cue_lag_refractory_L')] +
                     [w for w in SWEEPS['cue_lag'] if CUE_L[w] in (8, 16, 32)], key=cue_lag_of)
        if any(w.startswith('l4x_') for w in ext):
            rep['10_L4x_six_lag_A5'] = {clk: split_sweep(f'last_room:{clk}', ext, predicted_rank([cue_lag_of(w) for w in ext], 'cue_lag'),
                                                         True) | dict(worlds=ext, registration='predictions/L4x.json')
                                        for clk in NAMED_CLOCKS}
        # 11 other cue-lag sets (--predictions, for example N3): A5 by prefix, drho4 where every world has a
        # value-zero control in the files, else raw rho at lag 4 (labelled); a comparison, never an L4 outcome
        known = set(SWEEPS['cue_lag']) | set(ext)
        other = {}
        for w in df.world.unique():
            if w not in known and cue_lag_of(w) is not None and 'value_zero' not in w:
                other.setdefault(w.split('cue_lag_refractory_L')[0], []).append(w)
        for pre, ws in sorted(other.items()):
            ws = sorted(ws, key=cue_lag_of)
            ctl = all(value_zero_of(w) in set(df.world) for w in ws)
            rep.setdefault('11_other_cue_lag_A5', {})[pre] = {
                clk: split_sweep(f'last_room:{clk}', ws, predicted_rank([cue_lag_of(w) for w in ws], 'cue_lag'), ctl) |
                dict(worlds=ws, outcome='drho4' if ctl else 'raw rho at lag 4 (no value-zero control)')
                for clk in NAMED_CLOCKS}
    f = out / 'analysis.json'
    if f.exists():
        f = out / f'analysis_{int(time.time())}.json'
    with open(f, 'x') as fh:
        json.dump(_jsonable(rep), fh, indent=1, default=str)
    print(f, flush=True)


def count_score_jobs(runs, plan, cache_root, out, base, threads, extra=()):
    """L4_amendment8 score jobs: for each run (tag, step, checkpoint) and each count its world needs
    (counts_for_world), one `score` call reading cache_root/n<N>/cache_<tag> and writing into out/n<N>/; a job
    whose score file exists is skipped. A missing cache stops the driver (caches are built by the count rule)."""
    sid = lambda p: Path(p).parent.name.split('_')[-1].lstrip('0') or '0'      # noqa: E731
    jobs = []
    for t, s_, p in runs:
        for n in counts_for_world(plan, t):
            cd, od = Path(cache_root) / f'n{n}', Path(out) / f'n{n}'
            if not (cd / f'cache_{t}.json').exists():
                raise SystemExit(f'no cache for {t} at {n} paths in {cd}: build it with the count table rule first')
            od.mkdir(parents=True, exist_ok=True)
            if not (od / f'score_{t}_s{sid(p)}_{s_}.json').exists():
                jobs.append((f'score_{t}_{Path(p).parent.name}_{s_}_n{n}',
                             list(base) + ['score', '--out', str(od), '--cache-dir', str(cd), '--checkpoint', str(p),
                                           '--threads', str(threads)] + list(extra)))
    return jobs


def drive_runs(runs_dir, window=False, max_ckpts=8, step=None):
    """[(tag, step, checkpoint)] of the runs under runs_dir (<config_hash>/seed_<s>/ckpt_*.pt): each run's tag by
    run_tag (its own world name, the spec hash only as a fallback); the last checkpoint (or the one nearest `step`),
    and with `window` every checkpoint from 32,000 to 320,000 updates, at most max_ckpts, evenly spaced."""
    byhash, hashes = world_tags_by_hash(), tag_hashes()
    runs = []
    for cfg in sorted(Path(runs_dir).glob('*/seed_*/config.json')):
        c = json.loads(cfg.read_text())
        tag = run_tag(c, byhash, hashes)
        if tag is None:
            continue
        cks = {}
        for p in cfg.parent.glob('ckpt_*.pt'):
            nm = p.stem.split('_', 1)[1]
            cks[int(c.get('n_steps', 0)) if nm == 'final' else int(nm)] = p
        if not cks:
            continue
        top = max(cks) if step is None else min(cks, key=lambda s_: (abs(s_ - step), s_))
        pick = {top: cks[top]}
        if window:
            win = sorted(s_ for s_ in cks if WINDOW[0] <= s_ <= WINDOW[1])
            if len(win) > max_ckpts:
                win = [win[int(round(i))] for i in np.linspace(0, len(win) - 1, max_ckpts)]
            pick |= {s_: cks[s_] for s_ in win}
        runs += [(tag, s_, p) for s_, p in sorted(pick.items())]
    return runs


def stage_drive(a):
    """Fixed-order L4 scoring for the runs under --runs (<config_hash>/seed_<s>/ckpt_*.pt): world of each run
    from its config.json; a cache per world (stage_cache) when DIR/cache_<tag>.json is missing; one
    `score` process per checkpoint (the final checkpoint, and with --window every checkpoint from 32,000 to
    320,000 updates, at most --max-ckpts per network, evenly spaced); at most --jobs processes at once
    (default 3); then `analyze`. Every child process writes its own log under DIR/logs."""
    out = Path(a.out)
    (out / 'logs').mkdir(parents=True, exist_ok=True)
    base = [sys.executable, str(Path(__file__).resolve())]
    runs = drive_runs(a.runs, a.window, a.max_ckpts, a.step)
    tags = sorted({t for t, _, _ in runs})
    pr = ['--predictions', *a.predictions] if a.predictions else []
    jobs = [('cache_' + t, base + ['cache', '--out', str(out), '--world-tag', t, '--pilot-paths', str(a.pilot_paths),
                                   '--chunk', str(a.chunk)] + pr) for t in tags if not (out / f'cache_{t}.json').exists()]
    if a.count_table:
        jobs = []                        # L4_amendment8: the registered caches under --cache-root, never rebuilt here

    hb = Heartbeat(out / 'heartbeat_drive.txt')

    def run_all(js):
        running = []
        for n_, (name, cmd) in enumerate(js):
            while len(running) >= a.jobs:
                for pr in running[:]:
                    if pr[1].poll() is not None:
                        print(f'{time.strftime("%H:%M:%S")} {pr[0]} exit {pr[1].returncode}', flush=True); running.remove(pr)
                hb.beat(f'drive: job {n_ + 1} of {len(js)} waiting; running {[r[0] for r in running]}')
                time.sleep(2)
            hb.beat(f'drive: starting {name} ({n_ + 1} of {len(js)})', force=True)
            log = open(out / 'logs' / f'{name}.log', 'a')
            running.append((name, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)))
        for name, pr in running:
            pr.wait(); print(f'{time.strftime("%H:%M:%S")} {name} exit {pr.returncode}', flush=True)
    run_all(jobs)
    sid = lambda p: Path(p).parent.name.split("_")[-1].lstrip("0") or "0"      # noqa: E731
    if a.count_table:                    # L4_amendment8: one score per (checkpoint, count), caches from --cache-root
        verify_count_table(a.count_table)
        sc = count_score_jobs(runs, count_plan(a.count_table), Path(a.cache_root), out, base, a.threads, pr)
        ct = ['--count-table', str(a.count_table)]
    else:
        sc = [(f'score_{t}_{Path(p).parent.name}_{s_}', base + ['score', '--out', str(out), '--cache-dir', str(out),
                                                               '--checkpoint', str(p), '--threads', str(a.threads)] + pr)
              for t, s_, p in runs if not (out / f'score_{t}_s{sid(p)}_{s_}.json').exists()]
        ct = []
    run_all(sc)
    hb.beat('drive: analyze', force=True)
    psd = ['--pooled-seeds', *map(str, a.pooled_seeds)] if a.pooled_seeds else []
    subprocess.run(base + ['analyze', '--out', str(out), '--n-perm', str(a.n_perm), '--n-boot', str(a.n_boot)] + pr + ct + psd)
    hb.beat('drive: done', force=True)


# ================================================================ L4_amendment6: the named last_room target
NAMED_CLOCKS = ('lag_moved', 'lag_discriminating')


def named_target(world, name='last_room'):
    """Per-state tables of a named latent with twin pairs (side_retention's rule): label (0, 1 for the two
    twin values, -1 elsewhere), cell (the balance cell: the position (col, row) of the state, the analogue
    of stage2's twin-paired local cell, which ignores heading; last_room twins share their layout state, so
    both twins have the same cell), silent (every input channel, cue included, has the same emission as
    the twin) and the registry latent."""
    from project7_retention.pomdp import derived
    lat = world.latents[name]
    base, lab = np.asarray(lat.base), np.asarray(lat.label)
    multi = derived._multi_label(base, lab)
    code = derived.emission_code(world, derived.channel_names(world, include_inputs=True))
    silent = np.zeros(world.N, bool)
    for g in np.unique(base[multi]):
        st = np.flatnonzero(base == g)
        silent[st] = len(np.unique(code[st])) == 1
    label = np.where(multi & (lab < 2), lab, -1)
    pos = np.unique(np.asarray(world.pose)[:, :2].astype(np.int64), axis=0, return_inverse=True)[1].ravel()
    return dict(lat=lat, label=label, cell=np.where(label >= 0, pos, -1), silent=silent, base=base, pos=pos)


L4X_LAGS = (6, 12, 24)        # the extended cue-lag sweep (priority update, 20 November 2026; predictions/L4x.json)


def l4x_world(tag):
    """A world of the extended cue-lag sweep: l4x_cue_lag_refractory_L<L> or l4x_value_zero_L<L>, built exactly
    as the registered L4 cue-lag worlds (pomdp_derived.L4: make_lagged with _T and L, a = 0 for the control)."""
    import re
    from project7_retention.analysis import pomdp_derived as pdr
    from project7_retention.pomdp import lagged
    m = re.fullmatch(r'l4x_(cue_lag_refractory|value_zero)_L(\d+)', tag)
    if not m:
        raise ValueError(tag)
    return lagged.make_lagged(**dict(pdr._T, L=int(m[2]), **({'a': 0.0} if m[1] == 'value_zero' else {})))


def l4x_document(tag):
    """The prediction-file document of an l4x_ world, in the form of the L4.json cue-lag entries (the call
    arguments of make_lagged under params.lagged, the other keys from world.params) and its spec_hash."""
    from project7_retention.analysis import pomdp_derived as pdr
    w = l4x_world(tag)
    lag = dict(pdr._T, L=w.params['lagged']['L'], **({'a': 0.0} if '_value_zero_' in tag else {}))
    return dict(params={**{k: v for k, v in w.params.items() if k != 'lagged'}, 'lagged': lag},
                spec_hash=w.spec_hash(), tag=tag)


def world_for(tag, amplitude=None):
    """An L4 world by tag, or (amplitude given) the registered cue-lag L = 8 world rebuilt with payoff
    amplitude `amplitude` (the amendment-6 fallback sweep; no sheet), or an l4x_ world (extended sweep)."""
    if tag.startswith('l4x_'):
        return l4x_world(tag)
    if amplitude is None:
        w, _, _ = l4_world(tag)
        return w
    from project7_retention.analysis import pomdp_derived as pdr
    from project7_retention.pomdp import lagged
    p = dict(pdr.registry()['l4_cue_lag_refractory_L8']['params'])
    p['a'] = amplitude
    return lagged.make_lagged(**p)


def stage_recount_named(a):
    """Amendment-4 recount of the named last_room target (L4_amendment6), oracle only, one world per process
    (--tags holds one tag; or --amplitude for the fallback sweep at L = 8): --feas-paths held-out paths of
    200 steps in chunks of --chunk (World.observe with batch = chunk index); oracle.run on last_room for both
    lags and the exact filter for the within-twin bound, on the paths that hold a twin step (rows are
    independent); eligibility: twin step, silent, within-twin bound >= 0.99, lag >= 0; BinCounts per clock
    (quota in path order, balance A against B per twin class); the funnel by timer j; V5 and the mean
    within-twin bound. Writes DIR/recount_named_<tag>.json. Peak memory, stated before the run: oracle.run
    and the filter on 25 paths: about 20 arrays of 25 x N x 8 B (N = 22,340: 90 MB), the record of the
    kept rows, torch and the world 0.4 GB. Bound: 0.8 GB."""
    from project7_retention.pomdp import oracle
    from project7_retention.policies import RandomWalk
    from project7_retention.training import bridge
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tags = a.tags if a.amplitude is None else [f'amplitude_{a.amplitude:g}']
    for tag in tags:
        f = out / f'recount_named_{tag}.json'
        if f.exists():
            raise FileExistsError(f'{f} exists')
        t0 = time.time()
        world = world_for(tag, a.amplitude)
        probs = RandomWalk().p[:world.A]
        nt = named_target(world)
        lat = nt['lat']
        twin = nt['label'] >= 0
        J = None
        if 'timer' in world.latents:
            tm = world.latents['timer']
            J = np.array([-1 if v == 'idle' else int(v) for v in tm.values])[tm.label]
        Lmax = int(J.max()) if J is not None else 0
        vl = _ValueLatent(type('X', (), dict(base=nt['pos']))(), np.where(twin, nt['label'], 2))
        bk = {c: BinCounts(vl, a.bin_quota, twin & nt['silent']) for c in NAMED_CLOCKS}
        fun = {k: np.zeros(Lmax + 1, np.int64) for k in ('timer', 'twin', 'silent', 'bound099')} | \
              {f'lag_{c}': np.zeros(Lmax + 1, np.int64) for c in NAMED_CLOCKS}
        wsum = wn = 0.0
        v5 = []
        rows_run = 0
        hb = Heartbeat(out / f'heartbeat_recount_named_{tag}.txt')
        for bno, lo in enumerate(range(0, a.feas_paths, a.chunk)):
            m = min(a.chunk, a.feas_paths - lo)
            st, ac = bridge.paths(world, m, 200, (bridge.HELDOUT_STREAM,), start=lo)
            o = world.observe(st, ac, bridge.HELDOUT_STREAM, batch=bno)
            o = {kk: (v[:, :T_READ] if kk in world.channels else v[:, :T_READ - 1]) for kk, v in o.items()}
            S = st[:, :T_READ].astype(np.int64)
            if J is not None:
                Js = J[S]
                fun['timer'] += np.bincount(Js[Js >= 0], minlength=Lmax + 1)
            rows = np.flatnonzero(twin[S].any(1))
            if not len(rows):
                continue
            rows_run += len(rows)
            Sr = S[rows]
            orow = {kk: v[rows] for kk, v in o.items()}
            res = oracle.run(world, probs, Sr, orow, latents=['last_room'], ks=(1, HORIZON), chunk=25)['last_room']
            r, _ = filter_a3(world, lat, Sr, orow, value=False)
            v5.append(res['value'][HORIZON][twin[Sr]])
            tw, si = twin[Sr], twin[Sr] & nt['silent'][Sr]
            ok = si & (r['within'] >= 0.99)
            wsum += float(r['within'][tw].sum()); wn += int(tw.sum())
            if J is not None:
                Jr = J[Sr]
                fun['twin'] += np.bincount(Jr[tw & (Jr >= 0)], minlength=Lmax + 1)
                fun['silent'] += np.bincount(Jr[si & (Jr >= 0)], minlength=Lmax + 1)
                fun['bound099'] += np.bincount(Jr[ok & (Jr >= 0)], minlength=Lmax + 1)
            for c in NAMED_CLOCKS:
                lag = res[c].astype(int)
                if J is not None:
                    fun[f'lag_{c}'] += np.bincount(Jr[ok & (lag >= 0) & (Jr >= 0)], minlength=Lmax + 1)
                bk[c].add(Sr, r['within'], lag)
            del res, r, o
            hb.beat(f'{tag} {lo + m}/{a.feas_paths} paths')
            if bno % 20 == 0:
                print(f'{time.strftime("%H:%M:%S")} {tag} {lo + m}/{a.feas_paths} paths {time.time() - t0:.0f} s', flush=True)
        counts = {c: x.summary() for c, x in bk.items()}
        for c in NAMED_CLOCKS:
            v = sorted((x['balanced'] for x in counts[c]['bins'] if x['lo'] >= 1 and x['hi'] <= 32), reverse=True) + [0] * 4
            counts[c]['binding'] = v[3]
        doc = dict(tag=tag, amplitude=a.amplitude, N=world.N, target='last_room (named latent; L4_amendment6)',
                   paths=a.feas_paths, steps_per_path=T_READ, rows_filtered=rows_run,
                   twin_pairs=int(len(np.unique(nt['base'][twin]))), silent_twin_states=int((twin & nt['silent']).sum()),
                   twin_states=int(twin.sum()), mean_within_twin_bound=wsum / wn if wn else np.nan,
                   v5_twin_steps_mean=float(np.concatenate(v5).mean()) if v5 else np.nan,
                   funnel_by_j={k: v.tolist() for k, v in fun.items()}, funnel_totals={k: int(v.sum()) for k, v in fun.items()},
                   counts=counts, scorable={c: counts[c]['scorable'] for c in NAMED_CLOCKS},
                   seconds=round(time.time() - t0, 1), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        with open(f, 'x') as fh:
            json.dump(_jsonable(doc), fh, indent=1)
        hb.beat('done', force=True)
        print(json.dumps(_jsonable({k: v for k, v in doc.items() if k != 'counts'} |
                                   {c: (counts[c]['n_qualifying'], counts[c]['binding'], counts[c]['lag4_balanced']) for c in NAMED_CLOCKS})), flush=True)


def stage_alive(a):
    """Owner rule: before reporting 'waiting', every heartbeat under --out (recursively) is listed with its age
    and whether its process is alive. Exit status 1 when a heartbeat that is not 'done' is older than 300 s or
    its process is gone."""
    bad = 0
    for f in sorted(Path(a.out).rglob('heartbeat_*.txt')):
        txt = f.read_text().strip()
        age = time.time() - f.stat().st_mtime
        pid = int(txt.split(' pid ')[1].split()[0]) if ' pid ' in txt else -1
        try:
            os.kill(pid, 0)
            alive = True
        except (OSError, ValueError):
            alive = False
        done = txt.endswith(' done')
        stale = (not done) and (age > 300 or not alive)
        bad += stale
        print(f'{"STALE" if stale else ("done " if done else "ok   ")} age {age:7.0f} s alive {alive!s:5} {f.name}: {txt}', flush=True)
    raise SystemExit(1 if bad else 0)


def stage_labels(a):
    """L4d report labels for one world (--world-tag), the --report-labels interface of training/train.py: one
    integer per world state, -1 where the target is undefined. Target: the amended A6 target derived_m4
    (window 4, the sheet's T, the random walk), equal to side inside its two-class alias groups in these
    worlds (checked). A pooled readout needs one class meaning across states, so the label is side
    (A = 0, B = 1) on every state of a two-class alias group of derived_m4 and -1 elsewhere. Checks, written
    to the json: the spec hash against the sheet; derived_m4 equals side inside every such group; every state
    of an aliased pair has a defined label; the labels equal side wherever both are defined; train.py's own
    validation (integer dtype, shape (N,), values >= -1) and bridge.label_of returns the table unchanged.
    Writes DIR/labels_<tag>.npz (keys: the tag and 'label') and DIR/labels_<tag>.json. Peak memory: the
    derivation at N <= 616 (< 0.5 GB)."""
    from project7_retention.pomdp import derived
    from project7_retention.policies import RandomWalk
    from project7_retention.training import bridge
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = a.world_tag
    fz, fj = out / f'labels_{tag}.npz', out / f'labels_{tag}.json'
    for f in (fz, fj):
        if f.exists():
            raise FileExistsError(f'{f} exists')
    world, sheet, _ = l4_world(tag)
    probs = RandomWalk().p[:world.A]
    T = int(sheet['T'])
    d1 = derived.derive(world, probs, T, 1, named=False)
    lat = derived.derived_latent(derived.derive(world, probs, T, 4, alias1=d1.alias, named=False), 'derived_m4')
    survey = a6_target(sheet, {n: np.asarray(l.glabel) for n, l in
                               {'derived_m1': derived.derived_latent(d1, 'derived_m1'), 'derived_m4': lat}.items()},
                       {n: world.latents[n].label for n in EXCLUDE_IF_EQUAL if n in world.latents})
    if survey['targets'] != ['derived_m4']:
        raise SystemExit(f'{tag}: the amended A6 target is {survey["targets"]}, not derived_m4')
    multi = derived._multi_label(lat.base, lat.label)
    side = np.asarray(world.latents['side'].label)
    if not partition_equals(lat.base, lat.label, side):
        raise SystemExit(f'{tag}: derived_m4 is not side inside its alias groups')
    if (side[multi] > 1).any():
        raise SystemExit(f'{tag}: a two-class alias group holds a state off the side cells')
    labels = np.where(multi, side, -1).astype(np.int16)
    both = (labels >= 0) & (side < 2)
    checks = dict(
        spec_hash_matches_sheet=world.spec_hash() == sheet['spec_hash'],
        derived_m4_equals_side_in_groups=True,
        every_aliased_state_labelled=bool((labels[multi] >= 0).all()),
        aliased_groups_hold_both_values=bool(all(sorted(set(labels[lat.base == g])) == [0, 1] for g in np.unique(lat.base[multi]))),
        labels_equal_side_where_both_defined=bool((labels[both] == side[both]).all()),
        n_both_defined=int(both.sum()),
        train_py_validation=bool(np.issubdtype(labels.dtype, np.integer) and labels.shape == (world.N,) and labels.min() >= -1),
        bridge_label_of_unchanged=bool(np.array_equal(bridge.label_of(world, labels), labels)))
    if not all(v for k, v in checks.items() if k != 'n_both_defined'):
        raise SystemExit(f'{tag}: a check failed: {checks}')
    with open(fz, 'xb') as f:
        np.savez(f, **{tag: labels, 'label': labels})
    doc = dict(world=tag, spec_hash=world.spec_hash(), sheet_T=T, N=world.N, target='derived_m4 (L4_amendment1; equal to side here)',
               label_meaning='side value: 0 = A, 1 = B; -1 = not in a two-class alias group of derived_m4',
               counts={'-1': int((labels == -1).sum()), '0': int((labels == 0).sum()), '1': int((labels == 1).sum())},
               alias_groups=int(len(np.unique(lat.base[multi]))), side_twin_states=int((side < 2).sum()),
               checks=checks, npz_sha256=_sha(fz), npz_keys=[tag, 'label'], script_sha256=_sha(__file__),
               peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    with open(fj, 'x') as f:
        json.dump(_jsonable(doc), f, indent=1)
    print(json.dumps(_jsonable(doc)), flush=True)


def stage_labels_manifest(a):
    """Combine DIR/labels_<tag>.npz of --tags into DIR/L4d_report_labels.npz (one key per tag, for one
    --report-labels file across an ensemble) and write DIR/manifest.json (spec hash, counts, checks, sha256)."""
    out = Path(a.out)
    fz, fm = out / 'L4d_report_labels.npz', out / 'manifest.json'
    for f in (fz, fm):
        if f.exists():
            raise FileExistsError(f'{f} exists')
    docs = {t: json.loads((out / f'labels_{t}.json').read_text()) for t in a.tags}
    arrays = {t: np.load(out / f'labels_{t}.npz')[t] for t in a.tags}
    with open(fz, 'xb') as f:
        np.savez(f, **arrays)
    man = dict(purpose='L4d report labels (--report-labels of project7_retention/training/train.py)',
               combined=dict(file=fz.name, keys=list(a.tags), sha256=_sha(fz)),
               worlds={t: {k: d[k] for k in ('spec_hash', 'N', 'sheet_T', 'target', 'label_meaning', 'counts',
                                             'alias_groups', 'side_twin_states', 'checks', 'npz_sha256', 'npz_keys')}
                       | dict(file=f'labels_{t}.npz') for t, d in docs.items()},
               script_sha256=_sha(__file__), written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    with open(fm, 'x') as f:
        json.dump(_jsonable(man), f, indent=1)
    print(json.dumps(_jsonable(man), indent=1), flush=True)


def stage_all(a):
    out = Path(a.out)
    if out.exists() and not a.resume:
        raise FileExistsError(f'{out} exists; a result is never overwritten')
    (out / 'logs').mkdir(parents=True, exist_ok=True)
    base = [sys.executable, str(Path(__file__).resolve())]
    common = ['--out', str(out), '--store', str(a.store), '--r2', str(a.r2)]
    jobs = [] if (out / 'oracle_record.json').exists() else [('oracle', ['oracle', *common, '--f-paths', str(a.f_paths)])]
    jobs += [(f'network_{i}', ['network', *common, '--checkpoint', str(c), '--max-paths', str(a.max_paths),
                              '--bin-quota', str(a.bin_quota), '--threads', str(a.threads)])
             for i, c in enumerate(a.checkpoints)
             if not (out / 'parts' / f's{int(Path(c).parent.name.split("_")[-1])}_summary.csv').exists()]
    jobs += [('aggregate', ['aggregate', *common])]
    for name, args in jobs:            # one process at a time
        log = out / 'logs' / f'{name}.log'
        if log.exists():
            log = out / 'logs' / f'{name}_{int(time.time())}.log'
        with open(log, 'x') as fh:
            code = subprocess.run(base + args, stdout=fh, stderr=subprocess.STDOUT).returncode
        print(f'{time.strftime("%H:%M:%S")} {name} exit {code}', flush=True)
        if code:
            raise SystemExit(f'{name} failed; see {log}')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('a6', 'oracle', 'network', 'aggregate', 'all', 'pilot', 'feasibility',
                                      'feasibility2', 'heldout', 'feasibility3', 'recount', 'heldout3', 'recount2',
                                      'funnel', 'funnel_lr', 'cache', 'score', 'analyze', 'drive', 'recount_named', 'alive', 'labels',
                                      'labels_manifest'))
    ap.add_argument('--amplitude', type=float, default=None, help='recount_named: the fallback amplitude sweep at L = 8')
    ap.add_argument('--cache-dir')
    ap.add_argument('--runs')
    ap.add_argument('--window', action='store_true')
    ap.add_argument('--step', type=int, default=None, help='drive: score the checkpoint nearest this step instead of the last')
    ap.add_argument('--count-table', default=None, help='L4_amendment8: count_table.csv; each outcome at its own count')
    ap.add_argument('--pooled-seeds', nargs='*', type=int, default=None,
                    help='section 8 only: the seeds that enter the verdict (cohortA_fig3_amendment2: 26 27 28 29)')
    ap.add_argument('--cache-root', default=None, help='with --count-table: folder holding n<N>/cache_<tag>.json')
    ap.add_argument('--predictions', nargs='*', default=[], help='extra prediction files whose entries are scored (N3)')
    ap.add_argument('--max-ckpts', type=int, default=8)
    ap.add_argument('--jobs', type=int, default=3)
    ap.add_argument('--n-perm', type=int, default=N_PERM)
    ap.add_argument('--n-boot', type=int, default=N_BOOT)
    ap.add_argument('--world-tag', help='heldout: an L4 tag, rooms_translation, or a pilot tag')
    ap.add_argument('--out', required=True)
    ap.add_argument('--store', default=None)
    ap.add_argument('--pilot-runs', help='pilot: folder of the A7 runs (<hash>/seed_<s>/ckpt_final.pt), read only')
    ap.add_argument('--pilot-paths', type=int, default=HELDOUT_PATHS)
    ap.add_argument('--pilot-tag', help='pilot: the world (contrast_corrected_c0, _c5 or _c144)')
    ap.add_argument('--tags', nargs='+', default=[], help='feasibility: L4 world tags')
    ap.add_argument('--feas-paths', type=int, default=HELDOUT_PATHS)
    ap.add_argument('--survey', action='store_true', help='feasibility: A6 and group sizes only, no trace')
    ap.add_argument('--r2', default=str(R2), help='folder of the side_retention r2 record (read only)')
    ap.add_argument('--checkpoint')
    ap.add_argument('--checkpoints', nargs='+', default=[])
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--bin-quota', type=int, default=3000)
    ap.add_argument('--max-paths', type=int, default=5000)
    ap.add_argument('--max-store', type=int, default=None, help='oracle: read only the first paths (tests)')
    ap.add_argument('--f-paths', type=int, default=1000)
    ap.add_argument('--chunk', type=int, default=64)
    ap.add_argument('--f-chunk', type=int, default=50)
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args(argv)
    EXTRA_PREDICTIONS.extend(Path(x).expanduser() for x in a.predictions)
    dict(a6=stage_a6, oracle=stage_oracle, network=stage_network, aggregate=stage_aggregate, all=stage_all,
         pilot=stage_pilot, feasibility=stage_feasibility, feasibility2=stage_feasibility2,
         heldout=stage_heldout, feasibility3=stage_feasibility3, recount=stage_recount,
         heldout3=stage_heldout3, recount2=stage_recount2, funnel=stage_funnel, funnel_lr=stage_funnel_lr,
         cache=stage_cache, score=stage_score, analyze=stage_analyze, drive=stage_drive,
         recount_named=stage_recount_named, alive=stage_alive, labels=stage_labels,
         labels_manifest=stage_labels_manifest)[a.stage](a)


if __name__ == '__main__':
    main()
