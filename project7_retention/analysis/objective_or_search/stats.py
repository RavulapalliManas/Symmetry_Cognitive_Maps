#!/usr/bin/env python3
"""Workstream Q: pure statistics (no files). Tests: tests/project7_retention/test_objective_or_search.py.

d-prime curves. acc(lag) = share correct of a two-alternative decision with chance 1/2. Models with a lapse rate lam (0..0.02) shared by all:
  probit_exp   acc = lam/2 + (1 - lam) Phi(A exp(-lag/T) / 2)
  probit_pow   acc = lam/2 + (1 - lam) Phi(A lag^-p / 2)
  acc_exp      acc = 1/2 + a exp(-lag/T)        (a <= 1/2; a free floor is not added: chance is 1/2 by construction)
  probit_str   probit_exp with exponent (lag/T)^beta                    (shape check only, never used for a headline)
Binomial likelihood on lag cells. A is the FITTED INTERCEPT of d-prime at lag 0, an extrapolation, never an observed quantity.
"""
from __future__ import annotations

import numpy as np
from scipy import stats as st
from scipy.optimize import minimize

N_MIN, PATHS_MIN, LAG_FIT = 200, 30, 60
A_LOG_MAX = 6.0            # fitted intercepts are capped at d' = 403; a capped fit says only that the write is not resolvable


# ------------------------------------------------------------------------------------------------ lag cells
def cells(lag, correct, path, w=None, lag_max=LAG_FIT, n_min=N_MIN, paths_min=PATHS_MIN, cls=None):
    """Per-lag cells (lag, n, k) that hold >= n_min states and >= paths_min paths (the rule, fixed before any network is read).
    correct in [0, 1]. With cls (two classes) the accuracy is the mean over classes (balanced)."""
    L, n, k, p = [], [], [], []
    for l in range(0, lag_max + 1):
        ix = np.flatnonzero(lag == l)
        if len(ix) < n_min or len(np.unique(path[ix])) < paths_min:
            continue
        if cls is None:
            acc = correct[ix].mean()
        else:
            acc = np.mean([correct[ix][cls[ix] == c].mean() for c in (0, 1)])
        L.append(l); n.append(len(ix)); k.append(acc * len(ix))
    return np.array(L, float), np.array(n, float), np.array(k, float)


def z2d(acc, n):
    """d-prime 2 z(acc) with accuracy clipped to [0.5/n, 1 - 0.5/n] (a lower bound when the cell has no error)."""
    return 2 * st.norm.ppf(np.clip(acc, 0.5 / n, 1 - 0.5 / n))


def acc_model(name, p, lag):
    if name == 'acc_exp':
        return np.clip(0.5 + 0.5 / (1 + np.exp(-p[0])) * np.exp(-lag / np.exp(p[1])), 0.5, 1 - 1e-9)
    lam = 0.02 / (1 + np.exp(-p[2]))
    if name == 'probit_exp':
        d = np.exp(min(p[0], A_LOG_MAX) - lag / np.exp(p[1]))
    elif name == 'probit_pow':
        d = np.exp(min(p[0], A_LOG_MAX) - np.exp(p[1]) * np.log(np.maximum(lag, 1)))
    elif name == 'probit_str':
        d = np.exp(min(p[0], A_LOG_MAX) - (lag / np.exp(p[1])) ** np.exp(p[3]))
    else:
        raise ValueError(name)
    return lam / 2 + (1 - lam) * st.norm.cdf(d / 2)


def nll(name, p, lag, n, k):
    a = np.clip(acc_model(name, p, lag), 1e-9, 1 - 1e-9)
    return -float((k * np.log(a) + (n - k) * np.log(1 - a)).sum())


STARTS = dict(probit_exp=[(np.log(a), np.log(t), -2.0) for a in (3, 10, 40) for t in (3, 10, 40, 300)],
              probit_pow=[(a, np.log(q), -2.0) for a in (1, 3, 6, 12) for q in (0.05, 0.5, 1.5, 4)],
              acc_exp=[(a, np.log(t)) for a in (0.0, 3.0) for t in (3, 10, 40, 300)],
              probit_str=[(np.log(a), np.log(t), -2.0, b) for a in (3, 10) for t in (5, 15, 60) for b in (0.0, 0.7)])


def fit(name, lag, n, k, starts=None):
    best = None
    for s in (STARTS[name] if starts is None else starts):
        r = minimize(lambda p: nll(name, p, lag, n, k), s, method='Nelder-Mead', options=dict(maxiter=4000, maxfev=4000, xatol=1e-4, fatol=1e-4))
        if best is None or r.fun < best.fun:
            best = r
    p = best.x
    p[0] = min(p[0], A_LOG_MAX) if name != 'acc_exp' else p[0]
    out = dict(model=name, nll=float(best.fun), p=p)
    if name == 'probit_exp':
        out |= dict(A=float(np.exp(p[0])), T=float(np.exp(p[1])), lapse=float(0.02 / (1 + np.exp(-p[2]))))
    return out


def sat_nll(n, k):
    a = np.clip(k / n, 1e-9, 1 - 1e-9)
    return -float((k * np.log(a) + (n - k) * np.log(1 - a)).sum())


def heldout(lag, n, k, models=('probit_exp', 'probit_pow', 'acc_exp'), block=4):
    """Leave-block-out over consecutive lag cells. Per model: total held-out deviance (2 x (nll - saturated)) and RMSE of accuracy."""
    B = np.arange(len(lag)) // block
    out = {}
    for m in models:
        dev, se = 0.0, []
        full = fit(m, lag, n, k)['p']                   # folds start from the full-data optimum and two coarse starts (speed only; frozen code used all starts)
        starts = [full, STARTS[m][0], STARTS[m][len(STARTS[m]) // 2]]
        for b in np.unique(B):
            te = B == b
            f = fit(m, lag[~te], n[~te], k[~te], starts)
            dev += 2 * (nll(m, f['p'], lag[te], n[te], k[te]) - sat_nll(n[te], k[te]))
            se.extend((acc_model(m, f['p'], lag[te]) - k[te] / n[te]) ** 2)
        out[m] = dict(dev=float(dev), rmse=float(np.sqrt(np.mean(se))))
    return out


def profile_T(lag, n, k, best, phi=1.0):
    """95% profile interval of T (probit_exp), likelihood divided by the overdispersion phi. Grid: 2% steps around the estimate and a coarse
    grid to T = 3000; upper = inf when T = 3000 is not rejected."""
    T0 = best['T']
    Ts = np.unique(np.r_[T0 * np.exp(np.linspace(-0.8, 0.8, 81)), np.exp(np.linspace(0, np.log(3000), 41))])
    Ts = Ts[Ts <= 3000.0001]
    ok = np.zeros(len(Ts), bool)
    for i, T in enumerate(Ts):
        bn = np.inf
        for a0 in (np.log(best['A']), 1.0, 3.0):
            r = minimize(lambda p: nll('probit_exp', (p[0], np.log(T), p[1]), lag, n, k), (a0, -2.0), method='Nelder-Mead',
                         options=dict(maxiter=500, xatol=1e-3, fatol=1e-3))
            bn = min(bn, r.fun)
        ok[i] = 2 * (bn - best['nll']) / phi <= 3.84
    ix = np.flatnonzero(ok)
    if not len(ix):
        return T0, T0
    return float(Ts[ix[0]]), float(np.inf if ix[-1] == len(Ts) - 1 else Ts[ix[-1]])


def curve_summary(lag, n, k, with_profile=True, with_heldout=True):
    """One network: fits, the fitted intercept, T with its profile interval and identifiability, the first observed lag, held-out comparison."""
    f = fit('probit_exp', lag, n, k)
    a = acc_model('probit_exp', f['p'], lag)
    phi = max(1.0, float((((k / n - a) ** 2) / (a * (1 - a) / n + 1e-6)).sum() / max(len(lag) - 3, 1)))
    out = dict(A=f['A'], T=f['T'], lapse=f['lapse'], phi=phi, dev=2 * (f['nll'] - sat_nll(n, k)), n_cells=len(lag), lag_first=float(lag[0]),
               lag_last=float(lag[-1]), d_first=float(z2d(k[0] / n[0], n[0])), acc_first=float(k[0] / n[0]),
               d_first_saturated=bool(n[0] - k[0] < 1), d_first_fitted=float(f['A'] * np.exp(-lag[0] / f['T'])))
    lo, hi = profile_T(lag, n, k, f, phi) if with_profile else (np.nan, np.nan)
    out |= dict(T_lo=lo, T_hi=hi, T_identified=bool(np.isfinite(hi)))
    informative = ((k / n < 0.98) & (k / n > 0.55)).sum()
    out['n_informative_cells'] = int(informative)
    h = heldout(lag, n, k) if with_heldout else {}
    if not with_heldout:
        return out | dict(ho_best='probit_exp')
    for m, v in h.items():
        out |= {f'ho_dev_{m}': v['dev'], f'ho_rmse_{m}': v['rmse']}
    out['ho_best'] = min(h, key=lambda m: h[m]['dev'])
    s = fit('probit_str', lag, n, k)
    out['beta'] = float(np.exp(s['p'][3])); out['beta_dev_gain'] = float(2 * (f['nll'] - s['nll']))
    return out


def gauss_check(lag, sdv, correct, edges=((4, 8), (9, 12), (13, 16), (17, 20), (21, 30), (31, 60))):
    """Signed decision values (positive = correct side) in lag windows: d from mean/sd of the decision value (2 mean / sd), d from accuracy (2 z),
    skew, excess kurtosis, and an AUC-free ratio. Equal-variance Gaussian decision values give ratio 1."""
    rows = []
    for lo, hi in edges:
        ix = np.flatnonzero((lag >= lo) & (lag <= hi))
        if len(ix) < N_MIN:
            continue
        x = sdv[ix]
        d_m, d_z = 2 * x.mean() / x.std(), float(z2d(correct[ix].mean(), len(ix)))
        rows.append(dict(lo=lo, hi=hi, n=len(ix), d_moment=float(d_m), d_z=d_z, acc=float(correct[ix].mean()), skew=float(st.skew(x)), exkurt=float(st.kurtosis(x)),
                         saturated=bool(correct[ix].mean() > 1 - 2.0 / len(ix))))
    return rows


def t_int(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    n = len(v)
    if n < 2:
        return dict(n=n, mean=float(v.mean()) if n else np.nan, lo=np.nan, hi=np.nan)
    h = st.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
    return dict(n=n, mean=float(v.mean()), lo=float(v.mean() - h), hi=float(v.mean() + h))


# ------------------------------------------------------------------------------------------------ Q2: one time factor
def rescale_stat(steps, X, Y, grid=np.exp(np.linspace(np.log(0.25), np.log(8.0), 141)), min_overlap=4):
    """X (n_x, T, F), Y (n_y, T, F): curves of F quantities over training steps for two groups of networks. Finds one factor c with
    Y(t) = X(c t) (X interpolated linearly in log t, only inside its range) for all F quantities together.
    Statistic: mean over (step, quantity) of (mean Y - mean X(ct))^2 / (sem_Y^2 + sem_X(ct)^2). Returns (c, stat, n_points)."""
    ls = np.log(np.asarray(steps, float))
    best = (np.nan, np.inf, 0)
    for c in grid:
        q = ls + np.log(c)
        ok = (q >= ls[0] - 1e-9) & (q <= ls[-1] + 1e-9)
        if ok.sum() < min_overlap:
            continue
        Xi = np.empty((X.shape[0], ok.sum(), X.shape[2]))
        for i in range(X.shape[0]):
            for f in range(X.shape[2]):
                Xi[i, :, f] = np.interp(q[ok], ls, X[i, :, f])
        Yo = Y[:, ok]
        num = (Yo.mean(0) - Xi.mean(0)) ** 2
        den = Yo.var(0, ddof=1) / len(Yo) + Xi.var(0, ddof=1) / len(Xi)
        s = float((num / (den + 1e-12)).mean())
        if s < best[1]:
            best = (float(c), s, int(ok.sum() * X.shape[2]))
    return best


def rescale_test(steps, X, Y, n_null=200, seed=0):
    """Null: split-halves of the reference group X (random halves play X and Y). The statistic is in units of its own standard error, so
    the sizes of the groups drop out to first order. p = share of null statistics >= observed."""
    c, s, n = rescale_stat(steps, X, Y)
    rng = np.random.default_rng(seed)
    null, cn = [], []
    for _ in range(n_null):
        o = rng.permutation(len(X)); h = len(X) // 2
        cc, ss, _ = rescale_stat(steps, X[o[:h]], X[o[h:]])
        null.append(ss); cn.append(cc)
    null = np.array(null)
    return dict(c=c, stat=s, n_points=n, null_median=float(np.median(null)), null_q95=float(np.quantile(null, 0.95)), p=float((1 + (null >= s).sum()) / (1 + n_null)),
                null_c_q=[float(v) for v in np.quantile(cn, [0.025, 0.975])])


# ------------------------------------------------------------------------------------------------ Q3
def room_part(pD, DD, yD=None):
    """Room part of the prediction over affected steps: pooled gain G = sum <p - f, D> / sum <D, D> (0 = forgetful observer, 1 = exact,
    -1 = the wrong room when f is the midpoint) and captured share 1 - sum (|D|^2 (1 - g)^2) / sum |D|^2 of the observer's gain along D."""
    g = pD / DD
    return float(pD.sum() / DD.sum()), float(1 - (DD * (1 - g) ** 2).sum() / DD.sum())


# ------------------------------------------------------------------------------------------------ certification gate (amendment 2)
GATE, D_FIRST_MIN = 1.35, 2.5     # D_FIRST_MIN: amendment 3, from planted codes alone (leaky codes read wrongly have d' at the first lag <= 1.6; the right ones >= 4)


def gate(pool, wind):
    """pool, wind: curve_summary of the pooled and of the windowed decoder. Certified time constant: both T identified, ratio within GATE, at least
    3 informative cells in both, probit_exp best on held-out lags under the pooled decoder, and d' at the first observed lag >= D_FIRST_MIN."""
    r = wind['T'] / pool['T'] if pool['T'] > 0 else np.inf
    ok = dict(identified=bool(pool['T_identified'] and wind['T_identified']), informative=bool(pool['n_informative_cells'] >= 3 and wind['n_informative_cells'] >= 3),
              agree=bool(1 / GATE < r < GATE), shape=bool(pool['ho_best'] == 'probit_exp'), strong=bool(pool['d_first'] >= D_FIRST_MIN))
    return dict(ratio=float(r), **ok, certified=all(ok.values()))
