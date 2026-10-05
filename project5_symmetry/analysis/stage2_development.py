#!/usr/bin/env python3
"""Aggregate stage2_retention.py per-network parts into the Stage 2 tables, fit D10, score R1-R4, T1-T3.

Inputs: <parts>/*_summary.csv and *_bins.csv (one pair per checkpoint, written by stage2_retention.py).
Outputs (all new files under --out-dir):
  retention_bins.csv        R(tau), F(tau), provisional rho per lag bin, final checkpoints (j3 + j6)
  retention_networks.csv    one row per final network: silent fraction, fits, A, Q, phi
  retention_omega.csv       per arm: mean and 95% t-interval over networks of Omega = 1 - rho_inf
  development_checkpoints.csv  j3 summaries at every checkpoint
  development_fits.csv      per j3 network: D10 sigmoid (rho_tail for translation, A for rotation),
                            first step where Q and A reach 90% of final, phi minimum, A decreases
  weakcue_levels.csv        j6 translation arm: per cue level, mean A (network, memoryless), silent fraction
B is the exact per-step ceiling (ceiling_exact.run_filter) computed by stage2_retention.py on the same
paths; tinted stores have no B (B_source 'none_assumed_1'), and no silent steps either.

Peak memory: a few thousand CSV rows (< 50 MB).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit
from scipy.special import expit


def ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan, np.nan, len(x)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - h, x.mean() + h, len(x)


def sigmoid_fit(step, y):
    """D10: y = low + amp * expit((log10(step+1) - m) / s); t_u = 10**m - 1; w = 2 s ln 9 (log10 units)."""
    x = np.log10(np.asarray(step, float) + 1); y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y); x, y = x[ok], y[ok]
    out = dict(t_u=np.nan, width_log10=np.nan, low=np.nan, amp=np.nan, status='insufficient')
    if len(x) < 6:
        return out
    f = lambda t, lo, amp, m, ls: lo + amp * expit((t - m) / np.exp(ls))  # noqa: E731
    try:
        p, _ = curve_fit(f, x, y, p0=(y.min(), max(np.ptp(y), 1e-3), np.median(x), np.log(0.3)),
                         bounds=([-2, 0, -1, np.log(0.01)], [2, 3, 7, np.log(5)]), maxfev=20000)
    except (RuntimeError, ValueError):
        return out | dict(status='fit_failed')
    lo, amp, m, ls = p
    status = 'censored_no_transition' if amp < 0.05 else ('ok' if x.min() < m < x.max() else 'censored_outside_range')
    return dict(t_u=float(10 ** m - 1), width_log10=float(2 * np.exp(ls) * np.log(9)), low=float(lo), amp=float(amp),
                status=status)


def first_reach(step, y, frac):
    y = np.asarray(y, float); final = y[-1]
    hit = np.flatnonzero(y >= frac * final)
    return int(step[hit[0]]) if len(hit) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', required=True)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()
    parts, out = Path(a.parts), Path(a.out_dir)
    S = pd.concat([pd.read_csv(f) for f in sorted(parts.glob('*_summary.csv'))], ignore_index=True)
    # rotation and tinted stores have no silent steps: their bins files are empty (no lag curve exists)
    def read(f):
        try:
            return pd.read_csv(f)
        except pd.errors.EmptyDataError:
            return None
    Bn = pd.concat([x for x in map(read, sorted(parts.glob('*_bins.csv'))) if x is not None], ignore_index=True)
    S['arm'] = np.where(S.store.str.startswith('weakbreak'), 'weakcue_' + S.store.str.split('/').str[1], S['mode'])
    Bn['arm'] = np.where(Bn.store.str.startswith('weakbreak'), 'weakcue_' + Bn.store.str.split('/').str[1], Bn['mode'])
    S['step_n'] = pd.to_numeric(S.step.replace('final', 80000))
    Bn['step_n'] = pd.to_numeric(Bn.step.replace('final', 80000))
    fin = S[S.step_n == 80000].copy()
    for c in ('rho_inf_net_logit', 'rho_tail_net_logit', 'rho_tail_memF_net_logit', 'rho_tail_net_knn'):
        if c not in fin:
            fin[c] = np.nan
    fin['Omega_fit'] = 1 - fin.rho_inf_net_logit
    fin['Omega_tail'] = 1 - fin.rho_tail_net_logit
    fin['Omega_tail_memF'] = 1 - fin.rho_tail_memF_net_logit
    fin['Omega_tail_knn'] = 1 - fin.rho_tail_net_knn
    fin.to_csv(out / 'retention_networks.csv', index=False)
    Bn[Bn.step_n == 80000].to_csv(out / 'retention_bins.csv', index=False)
    rows = []
    for arm, g in fin.groupby('arm'):
        for col in ('Omega_fit', 'Omega_tail', 'Omega_tail_memF', 'Omega_tail_knn', 'rho_0_net_logit', 'tau_m_net_logit',
                    'fit_rmse_net_logit', 'half_lag_net_logit', 'half_lag_net_knn', 'tail_net_logit', 'tail_own_net_logit',
                    'F_tail', 'tail_mem_logit', 'tail_path_logit', 'A_net_logit', 'A_net_knn', 'Bhi_net_logit',
                    'Blo_net_logit', 'pre_net_logit', 'frac_room_B_ge099', 'silent_frac', 'Q', 'phi', 'peak_rss_mb'):
            if col in g:
                m, lo, hi, n = ci(g[col])
                rows.append(dict(arm=arm, quantity=col, mean=m, ci_lo=lo, ci_hi=hi, n_networks=n))
    pd.DataFrame(rows).to_csv(out / 'retention_omega.csv', index=False)

    dev = S[S.store.str.startswith('compartment')].sort_values(['mode', 'seed', 'step_n'])
    for c in ('rho_tail_net_logit', 'rho_inf_net_logit'):
        if c not in dev:
            dev[c] = np.nan
    dev.to_csv(out / 'development_checkpoints.csv', index=False)
    fits = []
    for (mode, seed), g in dev.groupby(['mode', 'seed']):
        if len(g) < 2:
            continue
        st = g.step_n.to_numpy()
        A, Q, phi = g.A_net_logit.to_numpy(), g.Q.to_numpy(), g.phi.to_numpy()
        target = g.rho_tail_net_logit if mode == 'translation' else g.A_net_logit
        f = sigmoid_fit(st, target)
        imin = int(np.nanargmin(phi))
        fits.append(dict(mode=mode, seed=seed, n_checkpoints=len(g),
                         sigmoid_of='rho_tail_net_logit' if mode == 'translation' else 'A_net_logit',
                         **{f'sig_{k}': v for k, v in f.items()},
                         max_rho_tail=float(np.nanmax(g.rho_tail_net_logit)) if g.rho_tail_net_logit.notna().any() else np.nan,
                         max_rho_inf=float(np.nanmax(g.rho_inf_net_logit)) if g.rho_inf_net_logit.notna().any() else np.nan,
                         Q90_step=first_reach(st, Q, 0.9), A90_step=first_reach(st, A, 0.9),
                         A90_rise_step=first_reach(st, A - 0.5, 0.9),
                         Q90_rise_step=first_reach(st, Q - Q[0], 0.9),
                         A_max_drop=float(np.max(np.maximum(0, -np.diff(A)))), A_n_drops_gt_0p02=int(np.sum(np.diff(A) < -0.02)),
                         phi_0=phi[0], phi_min=phi[imin], phi_min_step=int(st[imin]), phi_final=phi[-1],
                         phi_shrink_then_grow=bool(0 < imin < len(phi) - 1 and phi[imin] < phi[0] and phi[imin] < phi[-1])))
    if fits:
        pd.DataFrame(fits).to_csv(out / 'development_fits.csv', index=False)

    wc = fin[fin.arm.str.startswith('weakcue')]
    if len(wc):
        lv = wc.groupby('d_prime').agg(n=('seed', 'size'), A_net=('A_net_logit', 'mean'), A_net_sd=('A_net_logit', 'std'),
                                       A_mem=('A_mem_logit', 'mean'), A_knn=('A_net_knn', 'mean'),
                                       silent_frac=('silent_frac', 'mean'), Omega_tail=('Omega_tail', 'mean'),
                                       rho_tail=('rho_tail_net_logit', 'mean')).reset_index()
        rho, p = stats.spearmanr(wc.d_prime, wc.A_net_logit)
        lv['spearman_A_vs_dprime_networks'] = rho; lv['spearman_p'] = p
        lv.to_csv(out / 'weakcue_levels.csv', index=False)
    print(pd.read_csv(out / 'retention_omega.csv').to_string())


if __name__ == '__main__':
    main()
