"""L5 analysis: theory against simulation, the trivial limits, the (v, D) phase diagram and the collapse test.

Usage (cpu-angad, from ~/symm/repo):
    python -m theory.minimal.analysis --runs RESULTS_DIR --out RESULTS_DIR/analysis
RESULTS_DIR holds the sweep directories reduced_aligned, reduced_random, limits_*.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from theory.minimal import modes
from theory.minimal.process import Process
from theory.minimal.sweep import DP_FIX, SIG_FIX, manifest

THETA_REL = 0.5          # primary split threshold: M >= 0.5 * M_inf of the per-mode model
THETA_ABS = 0.05         # secondary: M >= 0.05 (5 % of the ideal linear observer's gain)
TOL = 0.10               # acceptance: |T_sim / T_theory - 1| <= 0.10
EPS = 0.1                # initial a = b = c of the per-mode model (matches --scale of the sweep)


def wiener_asymptote(p: Process) -> float:
    """Global minimum of the full linear RNN when its kernel g_k is unconstrained (N_h >= D + 1):
    g_D = s / w_D and g_k = 0 otherwise, so M = (1 + mu^2) / w_D. NOTES.md section 3.6."""
    return float((1 + p.mu ** 2) / modes.lag_weights(p)[p.D])


def load_run(d: Path):
    rows = list(csv.DictReader(open(d / 'cells.csv')))
    ens = {}
    for r in rows:
        k = int(r['ensemble'])
        if k not in ens:
            ens[k] = np.load(d / f'ens_{k}.npz')
        z = ens[k]
        j = int(r['member'])
        r.update(t=z['t'][j].astype(float), gain=z['gain'][j].astype(float),
                 probe_init=float(z['probe_init'][j]), probe_final=float(z['probe_final'][j]))
        for key in ('v', 'dprime', 'sigma', 'lr'):
            r[key] = float(r[key])
        r['D'], r['seed'] = int(r['D']), int(r['seed'])
    return rows


def per_network(r):
    p = Process(r['v'], r['D'], r['dprime'], r['sigma'])
    t = r['t']
    out = dict(v=p.v, D=p.D, dprime=p.dprime, sigma=p.sigma, seed=r['seed'], t_max=float(t[-1]),
               probe_init=r['probe_init'], probe_final=r['probe_final'],
               mem_end=float(r['gain'][-1] * p.mu), mem_init=float(r['gain'][0] * p.mu))
    Minf, bstar = modes.asymptote(p)
    out.update(M_inf_mode=Minf, b_star=bstar, M_inf_wiener=wiener_asymptote(p))
    if p.v == 0:
        th = modes.integrate(p, EPS, EPS, EPS, t)
        out.update(mem_end_theory=float(th['gain'][-1] * p.mu))
        return out
    M = r['gain'] / p.beta_star
    th = modes.integrate(p, EPS, EPS, EPS, t)
    thr = THETA_REL * Minf
    T_sim, T_th = modes.split_time(t, M, thr), modes.split_time(t, th['M'], thr)
    out.update(M_end=float(M[-1]), M_end_theory=float(th['M'][-1]), T_sim=T_sim, T_theory=T_th,
               T_sim_abs=modes.split_time(t, M, THETA_ABS), T_theory_abs=modes.split_time(t, th['M'], THETA_ABS),
               M0=float(M[0]))
    # departure from the per-mode trajectory: first time |M_sim - M_theory| > 0.1 * M_inf_mode, sustained
    dev = np.abs(M - th['M']) > 0.1 * Minf
    out['t_depart'] = modes.split_time(t, dev.astype(float), 0.5)
    # trajectory error up to the earlier of departure and 3 x theory split time
    stop = min(out['t_depart'], 3 * T_th if np.isfinite(T_th) else np.inf)
    keep = t <= stop
    out['traj_err'] = float(np.max(np.abs(M[keep] - th['M'][keep])) / Minf) if keep.any() else np.nan
    return out


def summarise(nets, key_cols=('v', 'D', 'dprime', 'sigma')):
    cells = {}
    for n in nets:
        cells.setdefault(tuple(n[k] for k in key_cols), []).append(n)
    rows = []
    for key, ns in sorted(cells.items()):
        row = dict(zip(key_cols, key), n=len(ns))
        for f in ('T_sim', 'T_theory', 'T_sim_abs', 'T_theory_abs', 'M_end', 'M_end_theory', 'M_inf_mode',
                  'M_inf_wiener', 't_depart', 'traj_err', 'probe_init', 'probe_final', 'mem_end',
                  'mem_init', 'mem_end_theory', 't_max', 'M0'):
            vals = [n[f] for n in ns if f in n]
            if vals:
                row[f] = float(np.median(vals))
                if f in ('T_sim', 'M_end'):
                    row[f + '_min'], row[f + '_max'] = float(np.min(vals)), float(np.max(vals))
        if 'T_sim' in row and row['T_theory'] == 0:     # threshold already met at initialisation
            row['ratio'] = np.nan
            row['pass'] = row['all_seeds_pass'] = bool(row['T_sim_max'] == 0)
        elif 'T_sim' in row and np.isfinite(row['T_theory']) and np.isfinite(row['T_sim']):
            row['ratio'] = row['T_sim'] / row['T_theory']
            row['pass'] = bool(abs(row['ratio'] - 1) <= TOL)
            lo, hi = row['T_sim_min'] / row['T_theory'], row['T_sim_max'] / row['T_theory']
            row['all_seeds_pass'] = bool(abs(lo - 1) <= TOL and abs(hi - 1) <= TOL)
        elif 'T_sim' in row:
            row['ratio'] = np.nan
            row['pass'] = bool(np.isinf(row['T_theory']) and np.isinf(row['T_sim']))
            row['all_seeds_pass'] = row['pass']
        rows.append(row)
    return rows


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- theory grid and collapse test

def theory_grid(vs, Ds, dprime, sigma, eps=EPS, t_max=1e5, n=4000):
    t = np.concatenate([[0.0], np.logspace(-2, np.log10(t_max), n)])
    T = np.full((len(vs), len(Ds)), np.inf)
    for j, D in enumerate(Ds):
        for i, v in enumerate(vs):
            p = Process(v, D, dprime, sigma)
            Minf = modes.asymptote(p)[0]
            th = modes.integrate(p, eps, eps, eps, t)
            T[i, j] = modes.split_time(t, th['M'], THETA_REL * Minf)
    return T


def _poly_resid(x, y, deg=3):
    c = np.polyfit(x, y, deg)
    return y - np.polyval(c, x)


def collapse_test(logv, D, logT):
    """Fit three descriptions of log10 T over finite cells and return their RMS residuals (log10 units).

    separable : log T = f(v) + g(D), free f per v level and g per D level (two-way additive, no interaction).
    shift     : log T = F(log v - h(D)), F a cubic polynomial, h free per D level with h(D_min) = 0.
                This is the statement 'T depends on v and D only through v / 10^h(D)'.
    geometric : the shift model with h(D) = D log10(kappa), one parameter kappa.
    value only: log T = F(log v), D ignored.
    """
    logv, D, logT = map(np.asarray, (logv, D, logT))
    uv, iv = np.unique(logv, return_inverse=True)
    uD, iD = np.unique(D, return_inverse=True)
    # separable: least squares on indicator design
    X = np.zeros((len(logT), len(uv) + len(uD) - 1))
    X[np.arange(len(logT)), iv] = 1
    for k in range(1, len(uD)):
        X[iD == k, len(uv) + k - 1] = 1
    coef, *_ = np.linalg.lstsq(X, logT, rcond=None)
    r_sep = logT - X @ coef
    res = dict(separable=dict(rms=float(np.sqrt(np.mean(r_sep ** 2))), n_par=X.shape[1],
                              g_D={int(d): float(c) for d, c in zip(uD, np.r_[0.0, coef[len(uv):]])}))

    def shift_rms(h_free):
        h = np.r_[0.0, h_free][iD]
        return float(np.sqrt(np.mean(_poly_resid(logv - h, logT) ** 2)))

    best = None
    for start in (0.3, 0.6, 1.0):
        o = minimize(shift_rms, start * np.arange(1, len(uD)), method='Nelder-Mead',
                     options=dict(maxiter=20000, xatol=1e-6, fatol=1e-9))
        if best is None or o.fun < best.fun:
            best = o
    res['shift'] = dict(rms=float(best.fun), n_par=len(uD) - 1 + 4,
                        h_D={int(d): float(h) for d, h in zip(uD, np.r_[0.0, best.x])})
    og = minimize(lambda k: shift_rms(k[0] * (uD[1:] - uD[0])), [0.6], method='Nelder-Mead')
    res['geometric'] = dict(rms=float(og.fun), n_par=1 + 4, log10_kappa=float(og.x[0]))
    res['value_only'] = dict(rms=float(np.sqrt(np.mean(_poly_resid(logv, logT) ** 2))), n_par=4)
    return res


def escape_law(vs, Ds, T, eps):
    """NOTES.md section 3.8: for D >= 3 the per-mode model predicts ln(s T) ~ 2 X + const with
    X = 1 / (r D (D - 2) eps^(D - 2)), r = s / w_0. Least-squares slope, intercept and R^2 over finite cells."""
    X, Y = [], []
    for j, D in enumerate(Ds):
        if D < 3:
            continue
        for i, v in enumerate(vs):
            if np.isfinite(T[i, j]) and T[i, j] > 0:
                p = Process(v, D, DP_FIX, SIG_FIX)
                r = p.s / modes.lag_weights(p)[0]
                X.append(1.0 / (r * D * (D - 2) * eps ** (D - 2)))
                Y.append(np.log(p.s * T[i, j]))
    if len(X) < 3:
        return dict(n=len(X))
    X, Y = np.array(X), np.array(Y)
    A = np.c_[X, np.ones_like(X)]
    coef, *_ = np.linalg.lstsq(A, Y, rcond=None)
    r2 = 1 - np.sum((Y - A @ coef) ** 2) / np.sum((Y - Y.mean()) ** 2)
    return dict(n=len(X), slope=float(coef[0]), intercept=float(coef[1]), r2=float(r2), predicted_slope=2.0)


def plot_phase(vs, Ds, T, sim_cells, path_base, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    Z = np.log10(np.where(np.isfinite(T), T, np.nan))
    im = ax[0].pcolormesh(np.arange(len(Ds)), np.log10(vs), Z, shading='nearest', cmap='viridis')
    ax[0].set_xticks(range(len(Ds)), [str(d) for d in Ds])
    ax[0].set_xlabel('delay D (steps)')
    ax[0].set_ylabel('log10 v')
    fig.colorbar(im, ax=ax[0], label='log10 split time (per-mode theory)')
    for c in sim_cells:
        if c.get('T_sim') is not None and np.isfinite(c['T_sim']) and c['v'] > 0:
            ax[0].plot(Ds.index(c['D']), np.log10(c['v']), 'wo', ms=4)
    ax[0].set_title(title, fontsize=9)
    for j, D in enumerate(Ds):
        ok = np.isfinite(T[:, j])
        ax[1].loglog(vs[ok], T[ok, j], '-', label=f'D={D}')
    for c in sim_cells:
        if c.get('T_sim') is not None and np.isfinite(c['T_sim']) and c['v'] > 0:
            ax[1].loglog(c['v'], c['T_sim'], 'k.', ms=5)
    ax[1].set_xlabel('effect size v')
    ax[1].set_ylabel('split time (training time)')
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(str(path_base) + '.pdf')
    fig.savefig(str(path_base) + '.png', dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    runs, out = Path(args.runs), Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'manifest.json').write_text(json.dumps(manifest(vars(args)), indent=1))
    summary = {}

    # 1. agreement tables
    for init in ('aligned', 'random'):
        d = runs / f'reduced_{init}'
        if not (d / 'DONE').exists():
            continue
        nets = [per_network(r) for r in load_run(d)]
        write_csv(out / f'networks_{init}.csv', nets)
        cells = summarise(nets)
        write_csv(out / f'agreement_{init}.csv', cells)
        comp = [c for c in cells if c['v'] > 0]
        fin = [c for c in comp if np.isfinite(c['T_theory'])]
        summary[f'agreement_{init}'] = dict(
            n_cells=len(comp), n_theory_finite=len(fin),
            n_pass_median=int(sum(c['pass'] for c in comp)),
            n_pass_all_seeds=int(sum(c['all_seeds_pass'] for c in comp)),
            n_pass_median_finite=int(sum(c['pass'] for c in fin)),
            max_abs_ratio_err_finite=float(max(abs(c['ratio'] - 1) for c in fin if np.isfinite(c['ratio'])))
            if any(np.isfinite(c['ratio']) for c in fin) else None,
            n_end_above_mode_asymptote=int(sum(c['M_end'] > 1.1 * c['M_inf_mode'] for c in comp)),
            n_end_within_5pct_of_wiener=int(sum(abs(c['M_end'] / c['M_inf_wiener'] - 1) <= 0.05 for c in comp)),
            n_depart_before_split=int(sum(c['t_depart'] < c['T_sim'] for c in comp if np.isfinite(c['T_sim']))),
            n_split_sim_finite=int(sum(np.isfinite(c['T_sim']) for c in comp)),
            n_split_sim_finite_theory_inf=int(sum(np.isfinite(c['T_sim']) and np.isinf(c['T_theory']) for c in comp)),
            n_split_sim_inf_theory_finite=int(sum(np.isinf(c['T_sim']) and np.isfinite(c['T_theory']) for c in comp)),
            v0_max_abs_mem_end=float(max(abs(c['mem_end']) for c in cells if c['v'] == 0)),
            v0_max_abs_mem_init=float(max(abs(c['mem_init']) for c in cells if c['v'] == 0)),
            v0_probe_final=[c['probe_final'] for c in cells if c['v'] == 0],
            ideal_probe_accuracy_by_dprime={dp: float(0.5 * (1 + __import__('math').erf(dp / 2 / np.sqrt(2))))
                                            for dp in sorted({c['dprime'] for c in cells})})
        if init == 'aligned':
            sim_slice = [c for c in cells if c['dprime'] == DP_FIX and c['sigma'] == SIG_FIX]
            summary['sim_slice_cells'] = len(sim_slice)

    # 2. D = 0 limit: W_h frozen against trained
    for init in ('aligned', 'random'):
        a, b = runs / f'limits_trained_{init}', runs / f'limits_frozen_{init}'
        if (a / 'DONE').exists() and (b / 'DONE').exists():
            ca = summarise([per_network(r) for r in load_run(a)])
            cb = summarise([per_network(r) for r in load_run(b)])
            rows = []
            for x, y in zip(ca, cb):
                assert (x['v'], x['sigma']) == (y['v'], y['sigma'])
                row = dict(v=x['v'], sigma=x['sigma'], T_trained=x.get('T_sim'), T_frozen=y.get('T_sim'),
                           T_theory=x.get('T_theory'), M_end_trained=x.get('M_end'), M_end_frozen=y.get('M_end'),
                           M_inf_mode=x['M_inf_mode'], mem_end_trained=x['mem_end'], mem_end_frozen=y['mem_end'])
                if row['T_trained'] and np.isfinite(row['T_trained']):
                    row['frozen_over_trained'] = row['T_frozen'] / row['T_trained']
                    p = Process(x['v'], 0, DP_FIX, x['sigma'])
                    row['T_closed_form'] = modes.closed_form_split(p, EPS ** 2, THETA_REL * x['M_inf_mode'], b=0.0)
                rows.append(row)
            write_csv(out / f'limit_D0_{init}.csv', rows)
            summary[f'limit_D0_{init}'] = rows

    # 3. phase diagram and collapse test, per-mode theory
    vs = np.logspace(-1, 1, 21)
    Ds = [0, 1, 2, 3, 4, 5, 6, 8]
    T = theory_grid(vs, Ds, DP_FIX, SIG_FIX)
    np.savez(out / 'phase_theory.npz', v=vs, D=np.array(Ds), T=T)
    with open(out / 'phase_theory.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['v'] + [f'D={D}' for D in Ds])
        for i, v in enumerate(vs):
            w.writerow([f'{v:.4g}'] + [f'{x:.6g}' for x in T[i]])
    sim_cells = []
    if (out / 'agreement_aligned.csv').exists():
        sim_cells = [dict((k, float(v) if k not in ('pass', 'all_seeds_pass') else v) for k, v in r.items() if v != '')
                     for r in csv.DictReader(open(out / 'agreement_aligned.csv'))]
        sim_cells = [c for c in sim_cells if c['dprime'] == DP_FIX and c['sigma'] == SIG_FIX]
        for c in sim_cells:
            c['D'] = int(c['D'])
    plot_phase(vs, Ds, T, sim_cells, out / 'phase_diagram',
               f"split time, d'={DP_FIX}, sigma={SIG_FIX}, threshold {THETA_REL} x M_inf; dots: simulation")
    # cells with T = 0 crossed the threshold at initialisation (no learned split) and are excluded
    for eps in (EPS, 0.05, 0.2):
        Te = T if eps == EPS else theory_grid(vs, Ds, DP_FIX, SIG_FIX, eps=eps)
        if eps != EPS:
            np.savez(out / f'phase_theory_eps{eps}.npz', v=vs, D=np.array(Ds), T=Te)
        for dmin in (0, 1):
            ok = np.isfinite(Te) & (Te > 0) & (np.array(Ds)[None, :] >= dmin)
            iv, jD = np.nonzero(ok)
            key = f'collapse_theory_eps{eps}_Dmin{dmin}'
            summary[key] = collapse_test(np.log10(vs[iv]), np.array(Ds)[jD], np.log10(Te[ok]))
            summary[key].update(n_finite=int(ok.sum()), D_used=sorted({int(d) for d in np.array(Ds)[jD]}),
                                n_zero=int((Te == 0).sum()), n_censored=int(np.isinf(Te).sum()))
        summary[f'escape_law_eps{eps}'] = escape_law(vs, Ds, Te, eps)

    # collapse test on simulated cells (aligned init, v > 0, finite, T > 0)
    sc = [c for c in sim_cells if c['v'] > 0 and np.isfinite(c.get('T_sim', np.inf)) and c['T_sim'] > 0]
    nets = list(csv.DictReader(open(out / 'networks_aligned.csv'))) if sc else []
    for dmin in (0, 1):
        sd_ = [c for c in sc if c['D'] >= dmin]
        if len(sd_) < 6:
            continue
        key = f'collapse_sim_aligned_Dmin{dmin}'
        summary[key] = collapse_test(np.log10([c['v'] for c in sd_]), [c['D'] for c in sd_],
                                     np.log10([c['T_sim'] for c in sd_]))
        summary[key]['n_finite'] = len(sd_)
        sd = {}
        for n in nets:
            if float(n['v']) > 0 and float(n['dprime']) == DP_FIX and float(n['sigma']) == SIG_FIX \
                    and int(n['D']) >= dmin and np.isfinite(float(n['T_sim'])) and float(n['T_sim']) > 0:
                sd.setdefault((n['v'], n['D']), []).append(np.log10(float(n['T_sim'])))
        summary[key]['seed_sd_log10T_median'] = float(np.median([np.std(x, ddof=1)
                                                                 for x in sd.values() if len(x) > 1]))
    (out / 'summary.json').write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float))


if __name__ == '__main__':
    main()
