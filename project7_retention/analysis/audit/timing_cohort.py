#!/usr/bin/env python3
"""End-state delay test on cohort-A seeds 25-29 (registration predictions/T_timing_endstate_cohort.json) and the
exploratory version of the same rule on the original seeds (parent decision after T_timing_clean, 22 Nov 2026).

Reference and restriction (both analyses): the clean plant (timing_clean: step-0 states with the step-0 latent code
projected out, unit plant vectors projected and renormalised) at REF_STRENGTHS = 10^-2, 10^-1.5, 10^-1, 10^-0.5, 10^0
(the strengths where the T_timing_clean validation passed). Pooled curve m_k = median over networks of log10 S*_planted
at s_k; world curve w_k = the median over the world's networks. A network is in range when it is above its detection
limit (S >= L, S > 0) and min(m) <= y <= max(m), y = log10 S*. dev = (w_k - m_k) at u, u = the log10 strength where the
pooled curve equals y (no clamping inside the range). D = OLS slope of (y - dev) on log2(1 + delay) over the in-range
networks; 95% percentile interval from a world-cluster bootstrap (5,000 resamples; m_k, w_k and the in-range set
recomputed in each resample; a resample is skipped when it holds fewer than 10 in-range networks or fewer than 3
distinct delays). Restricting on the outcome attenuates the slope toward 0.

Cohort measures per network: the real final strength S, L, S* (timing_strength.strength on the final checkpoint,
held-out paths timing.PATHS), the step-0 strength, and the clean plant at REF_STRENGTHS (as timing_clean.clean_run;
total variance by a chunked two-pass float64 sum, equal to X.astype(float64).var(0).sum() up to summation order).
Timing inputs: timing.endpoint (classes, G0) and timing.trajectory (acc_{T->t}) unchanged; split by timing.split_time.

CLI: timing_cohort.py manifest --root ~/symm/results/project7 --out FILE.csv
     timing_cohort.py run --manifest FILE.csv --kind strength|endpoint|trajectory --experiment Y3 --out DIR
     timing_cohort.py analyze --rows DIR --out FILE.json          (confirmatory; cohort)
     timing_cohort.py explore --strength-rows DIR --clean-rows DIR --out FILE.json   (exploratory; original seeds)
Peak memory: X0 and XT (Y3: 400 x 195 x 500 x 4 bytes = 156 MB each), XT freed before the clean plant; then Xc and the
planted array (156 MB each), float64 variance in 20,000-row chunks (80 MB), class sums in 20,000-row chunks; endpoint and
trajectory as timing.py (measured 1.45 GB at most). Bound 1.6 GB, checked on the first network of each kind.
4 BLAS threads, nice 19, under guarded_run.sh (1,900 MiB cap).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import resource
import time
from pathlib import Path

import numpy as np

from project7_retention.analysis.audit import repchange as rc
from project7_retention.analysis.audit import timing as tm
from project7_retention.analysis.audit import timing_clean as tc
from project7_retention.analysis.audit import timing_endstate as te
from project7_retention.analysis.audit import timing_floor as tf
from project7_retention.analysis.audit import timing_strength as ts

REF_STRENGTHS = tuple(s for s in tc.STRENGTHS if s >= 10 ** -2 - 1e-15)
COHORT_SEEDS = (25, 26, 27, 28, 29)
WORLDS = {
    'Y3': ['y3_floor_n1_r1', 'y3_floor_n1_r2', 'y3_floor_n2_r1', 'y3_floor_n2_r2', 'y3_odour_n1_r1', 'y3_odour_n1_r2',
           'y3_odour_n2_r1', 'y3_odour_n2_r2', 'y3_vision_patch', 'y3_wall_n1_r1', 'y3_wall_n1_r2', 'y3_wall_n2_r1',
           'y3_wall_n2_r2'],
    'Y3b2': ['y3b2_floor', 'y3b2_odour', 'y3b2_vision', 'y3b2_wall'],
    'S2': ['s2_odour_L16', 's2_odour_L32', 's2_odour_L8', 's2_touch_L16', 's2_touch_L32', 's2_touch_L8',
           's2_vision_L16', 's2_vision_L32', 's2_vision_L8'],
    'A1': ['morph_frequent', 'morph_rare'],
    'A2': ['compartments_const', 'compartments_const_rodent', 'compartments_full', 'compartments_full_rodent',
           'odour_identity', 'odour_identity_rodent', 'odour_shared', 'odour_shared_rodent'],
}
ROOTS = {'Y3': 'gpu_mirror_*/runs/cohortA/Y3/Y3', 'S2': 'gpu_mirror_*/runs/cohortA/S2/S2',
         'A1': 'gpu_mirror_*/runs/cohortA/A1/A1', 'A2': 'gpu_mirror_*/runs/cohortA/A2/A2',
         'Y3b2': 'gpu_mirror_61781421/runs/Y3b2/Y3b'}
FIGURE = dict(Y3='fig4', Y3b2='fig4', S2='fig4', A1='fig6', A2='fig6')
N_BOOT = 5000
MIN_COX_EVENTS, MIN_COX_WORLDS = 10, 5
REGISTRATION = Path('project7_retention/predictions/T_timing_endstate_cohort.json')


# ================================================================ measures
def tot_var(X, chunk=20_000) -> float:
    """sum over columns of the population variance, float64, two passes in row chunks."""
    n = X.shape[0]
    s = np.zeros(X.shape[1])
    for i in range(0, n, chunk):
        s += X[i:i + chunk].astype(np.float64).sum(0)
    mu = s / n
    q = 0.0
    for i in range(0, n, chunk):
        q += float(((X[i:i + chunk].astype(np.float64) - mu) ** 2).sum())
    return q / n


def clean_strengths(X0, lab, cls, g, path, nc, strengths=REF_STRENGTHS) -> dict:
    """timing_clean.clean_run with the chunked variance and an in-place planted array."""
    Q, d = tc.projector(X0, cls, g, path, nc)
    Xc = X0 @ Q
    U = tf.plant_vectors(int(lab.max()) + 1, X0.shape[1]) @ Q
    U /= np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    tot = tot_var(Xc)
    m_res = rc.distinction_measures(Xc, Xc, cls, g, path, nc)
    out = dict(projection_dim=d, residual_step0=ts.strength(m_res, tot), planted={})
    for s in strengths:
        XP = U[lab]
        XP *= np.float32(math.sqrt(s * tot))
        XP += Xc
        m = rc.distinction_measures(Xc, XP, cls, g, path, nc)
        out['planted'][repr(s)] = dict(ts.strength(m, tot_var(XP)), detect_T=m.get('detect_T'))
        del XP
    return out


def strength_network(row) -> dict:
    exp, run = row['experiment'], Path(row['run'])
    core0, _, cfg = rc.load_core(run, 0)
    coreT, _, cfg = rc.load_core(run, 'final' if (run / 'ckpt_final.pt').exists() else int(row['n_steps']))
    world = rc.cached_world(exp, cfg, Path('.'))
    n_paths, T = tm.paths_for(exp)
    st, ac = rc.run_paths(world, cfg.get('policy', 'random_walk'), n_paths, T)
    H0, HT = rc.hidden_many([core0, coreT], world, st, ac, 0)
    n, Tl = H0.shape[:2]
    lat = rc.EXP_LATENTS[exp][0]
    S_ = st[:, :Tl]
    cls_state, g, nc = rc.latent_arrays(world, lat, S_)
    cls = cls_state.ravel()
    lab = np.asarray(world.latents[lat.split(':')[0]].label)[S_].ravel()
    path = np.repeat(np.arange(n), Tl)
    X0, XT = H0.reshape(-1, H0.shape[-1]), HT.reshape(-1, HT.shape[-1])
    del H0, HT
    m = rc.distinction_measures(X0, XT, cls, g, path, nc)
    out = dict(figure=row['figure'], experiment=exp, world=row['world'], seed=int(row['seed']), run=str(run),
               real=dict(ts.strength(m, tot_var(XT)), detect_T=m.get('detect_T'), ET=m.get('ET'), ET_se=m.get('ET_se'),
                         n_classes=m.get('n_classes')))
    del XT
    m0 = rc.distinction_measures(X0, X0, cls, g, path, nc)
    out['step0'] = ts.strength(m0, tot_var(X0))
    out.update(clean_strengths(X0, lab, cls, g, path, nc))
    return out


# ================================================================ cohort manifest
def stage_manifest(a):
    from project7_retention.analysis.audit import manifest as mf
    if a.out.exists():
        raise FileExistsError(a.out)
    rows = []
    for exp, pat in ROOTS.items():
        for c in sorted(glob.glob(str(a.root / pat / '**' / 'config.json'), recursive=True)):
            cfg = json.load(open(c))
            if int(cfg['seed']) not in COHORT_SEEDS or cfg['world'] not in WORLDS[exp]:
                continue
            r = mf.network_row(FIGURE[exp], exp, Path(c).parent, {}, {})
            rows.append(r)
    seen = {}
    for r in rows:
        seen.setdefault((r['world'], r['seed']), []).append(r['run'])
    for r in rows:
        r['duplicate'] = len(seen[(r['world'], r['seed'])]) > 1
        r['registered_seed'] = True        # timing.rows_for convention; here: a cohort-A seed of a registered world
    with open(a.out, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    planned = sum(len(v) for v in WORLDS.values()) * len(COHORT_SEEDS)
    print(json.dumps(dict(rows=len(rows), complete=sum(r['complete'] for r in rows), planned=planned,
                          duplicates=sum(r['duplicate'] for r in rows))))


# ================================================================ run
def check_frozen():
    if not REGISTRATION.exists() or os.access(REGISTRATION, os.W_OK):
        raise SystemExit('the registration is not frozen (read-only); no cohort network is measured before it')


def stage_run(a):
    check_frozen()
    rows = [r for r in csv.DictReader(open(a.manifest)) if r['experiment'] == a.experiment and r['complete'] == 'True'
            and r['duplicate'] == 'False']
    rows.sort(key=lambda r: (r['world'], int(r['seed'])))
    a.out.mkdir(parents=True, exist_ok=True)
    stem = {'strength': 'strength', 'endpoint': 'endpoints', 'trajectory': 'trajectory'}[a.kind]
    target = a.out / f'{stem}_{FIGURE[a.experiment]}_{a.experiment}.jsonl'
    done = {json.loads(l)['run'] for l in open(target)} if target.exists() else set()
    fn = dict(strength=strength_network, endpoint=lambda r: tm.endpoint(r, Path('.')),
              trajectory=lambda r: tm.trajectory(r, Path('.')))[a.kind]
    for i, r in enumerate(rows):
        if r['run'] in done:
            continue
        t0 = time.time()
        res = fn(r)
        res['seconds'] = round(time.time() - t0, 1)
        res['peak_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
        with open(target, 'a') as f:
            f.write(json.dumps(res, default=float) + '\n')
        (a.out / f'HEARTBEAT_{target.stem}').write_text(f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} {i + 1}/{len(rows)}\n')
    (a.out / f'DONE_{target.stem}').write_text(f'{len(rows)} rows\n')


# ================================================================ statistic
def _log(v):
    return math.log10(v) if v is not None and v == v and v > 0 else float('nan')


def endstate_inrange(rows, strengths=REF_STRENGTHS, n_boot=N_BOOT, seed=0) -> dict:
    """rows: dict(world, real=dict(S, L, S_star, below_limit), planted={repr(s): dict(S_star)})."""
    P = tm.predictors()
    logs = np.log10(np.array(strengths))
    worlds = np.array([r['world'] for r in rows])
    x_all = np.array([tm.scale('delay', P[w]['delay']) for w in worlds])
    Pm = np.array([[_log(r['planted'][repr(s)]['S_star']) for s in strengths] for r in rows])
    y_all = np.array([_log(r['real']['S_star']) for r in rows])
    above = np.array([not r['real']['below_limit'] and (r['real']['S'] or 0) > 0 for r in rows]) & np.isfinite(y_all)

    def curves(idx):
        m = np.nanmedian(Pm[idx], 0)
        wc = {w: np.nanmedian(Pm[idx][worlds[idx] == w], 0) for w in set(worlds[idx])}
        return m, wc

    def stat(idx):
        m, wc = curves(idx)
        a = idx[above[idx] & (y_all[idx] >= m.min()) & (y_all[idx] <= m.max())]
        y = y_all[a]
        o = np.argsort(m)
        u = np.interp(y, m[o], logs[o])
        dev = np.array([np.interp(ui, logs, wc[wi] - m) for ui, wi in zip(u, worlds[a])])
        x = x_all[a]
        if len(a) < 3 or len(set(x)) < 2:
            return None, a, m
        return (te.slope(y, x), te.slope(dev, x), te.slope(y - dev, x)), a, m

    full, a, m = stat(np.arange(len(rows)))
    n_below_range = int((above & (y_all < m.min())).sum())
    n_above_range = int((above & (y_all > m.max())).sum())
    out = dict(strengths=[repr(s) for s in strengths], pooled_curve=m.tolist(), n_networks=len(rows),
               n_above_limit=int(above.sum()), n_in_range=int(len(a)), n_below_range=n_below_range,
               n_above_range=n_above_range, n_worlds_in_range=len(set(worlds[a])),
               delays_in_range=sorted({float(P[w]['delay']) for w in worlds[a]}))
    if full is None:
        return dict(out, note='not computable: fewer than 3 in-range networks or 2 delays')
    wl = sorted(set(worlds))
    by_w = {w: np.flatnonzero(worlds == w) for w in wl}
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        idx = np.concatenate([by_w[w] for w in rng.choice(wl, len(wl), replace=True)])
        r, a_b, _ = stat(idx)
        if r is None or len(a_b) < 10 or len(set(x_all[a_b])) < 3:
            continue
        boot.append(r)
    boot = np.array(boot)
    q = lambda c: [float(np.percentile(boot[:, c], 2.5)), float(np.percentile(boot[:, c], 97.5))]  # noqa: E731
    D_ci = q(2)
    return dict(out, b_real=full[0], b_real_ci95=q(0), b_bias=full[1], b_bias_ci95=q(1), D=full[2], D_ci95=D_ci,
                n_boot=len(boot),
                outcome=('delay lowers the end-state code strength beyond the measurement bias' if D_ci[1] < 0 else
                         'longer delay goes with stronger end-state codes beyond the bias' if D_ci[0] > 0 else
                         'no end-state delay effect beyond the measurement bias is shown'))


def validation(rows, strengths=REF_STRENGTHS) -> dict:
    P = tm.predictors()
    ld = [tm.scale('delay', P[r['world']]['delay']) for r in rows]
    wl = [r['world'] for r in rows]
    res, ok = {}, True
    for s in strengths:
        y = [_log(r['planted'][repr(s)]['S_star']) for r in rows]
        c = ts.clustered_slope(y, ld, wl)
        c['pass'] = bool(c['ci95'][0] >= -ts.SLOPE_BAR and c['ci95'][1] <= ts.SLOPE_BAR)
        c['below_limit_fraction'] = float(np.mean([r['planted'][repr(s)]['below_limit'] for r in rows]))
        ok = ok and c['pass']
        res[repr(s)] = c
    res['verdict'] = 'PASS' if ok else 'FAIL'
    return res


def cox_with_strength(split_rows, strength_rows) -> dict:
    """Registered pooled Cox (timing.stage_test data rule, clock log10(updates + 1), world-clustered SE) with
    log10 S* of the final code added (as timing_strength 'cox_plus_log_strength')."""
    from statsmodels.duration.hazard_regression import PHReg
    P = tm.predictors()
    S_of = {(r['world'], int(r['seed'])): r['real']['S_star'] for r in strength_rows}
    split = [r for r in split_rows if r['figure'] in ('fig4', 'fig6') and r['cls'] in ('acquired', 'never')
             and P[r['world']]['all_defined'] and float(r['G0']) > 0 and (r['world'], int(r['seed'])) in S_of
             and S_of[(r['world'], int(r['seed']))] == S_of[(r['world'], int(r['seed']))]
             and S_of[(r['world'], int(r['seed']))] > 0]
    ev = np.array([r['cls'] == 'acquired' for r in split], int)
    nw = len({r['world'] for r in split})
    base = dict(n_networks=len(split), events=int(ev.sum()), n_worlds=nw)
    if ev.sum() < MIN_COX_EVENTS or nw < MIN_COX_WORLDS:
        return dict(base, note=f'not computable: fewer than {MIN_COX_EVENTS} events or {MIN_COX_WORLDS} worlds')
    tr = [tm.transform(P[r['world']], float(r['G0'])) for r in split]
    X = np.column_stack([np.array([[t[k] for k in ('bound', 'G0', 'value', 'delay')] for t in tr]),
                         [math.log10(S_of[(r['world'], int(r['seed']))]) for r in split]])
    sd = X.std(0)
    if (sd == 0).any():
        return dict(base, note='not computable: a predictor is constant over the networks')
    Z = (X - X.mean(0)) / sd
    dur = np.log10(np.array([float(r['split']) if r['cls'] == 'acquired' else float(r['end']) for r in split]) + 1)
    gid = {w: i for i, w in enumerate(sorted({r['world'] for r in split}))}
    f = PHReg(dur, Z, status=ev).fit(groups=np.array([gid[r['world']] for r in split]))
    ci = f.conf_int()
    return dict(base, order=['bound', 'G0', 'value', 'delay', 'log10_S_star'], coef=f.params.tolist(), ci95=ci.tolist(),
                delay_coef=float(f.params[3]), delay_ci95=[float(ci[3][0]), float(ci[3][1])],
                log_strength_coef=float(f.params[4]), log_strength_ci95=[float(ci[4][0]), float(ci[4][1])],
                converged=bool(np.isfinite(f.params).all()),
                outcome=('delay slows the split beyond the final code strength' if ci[3][1] < 0 else
                         'delay speeds the split beyond the final code strength' if ci[3][0] > 0 else
                         'no delay effect on the split beyond the final code strength is shown'))


FAMILY = ('Y3', 'Y3b2')        # amendment 1 secondary: delay varies within this task family


def below_range_logistic(rows, strengths=REF_STRENGTHS, experiments=None) -> dict:
    """Amendment 1 co-primary. A measurable network (real S finite) is below the calibrated range when it is below its
    detection limit (S < L or S <= 0) or log10 S* < min(m), m_k the median over ALL rows of the clean planted log10 S*
    at the reference strengths (the subset analysis keeps the all-row floor). Logistic regression (GLM binomial) of the
    indicator on log2(1 + delay), covariance clustered by world; 95% Wald interval of the slope."""
    import statsmodels.api as sm
    P = tm.predictors()
    Pm = np.array([[_log(r['planted'][repr(s)]['S_star']) for s in strengths] for r in rows])
    floor = float(np.nanmin(np.nanmedian(Pm, 0)))
    sel = [r for r in rows if experiments is None or r['experiment'] in experiments]
    meas = [r for r in sel if r['real']['S'] == r['real']['S']]
    below = np.array([bool(r['real']['below_limit']) or not r['real']['S'] > 0 or _log(r['real']['S_star']) < floor
                      for r in meas], int)
    d = np.array([P[r['world']]['delay'] for r in meas], float)
    x = np.array([tm.scale('delay', v) for v in d])
    worlds = [r['world'] for r in meas]
    bands = {}
    for name, lo, hi in (('0', -1, 0), ('0-5', 0, 5), ('5-16', 5, 16), ('>16', 16, 1e9)):
        k = (d > lo) & (d <= hi) if name != '0' else d == 0
        bands[name] = dict(n=int(k.sum()), below=int(below[k].sum()))
    out = dict(experiments=list(experiments) if experiments else 'all', floor_log10=floor, n_rows=len(sel),
               n_not_measurable=len(sel) - len(meas), n=len(meas), n_below=int(below.sum()), n_worlds=len(set(worlds)),
               by_delay=bands)
    if len(set(worlds)) < 3 or below.min() == below.max() or len(set(x)) < 2:
        return dict(out, note='not computable: fewer than 3 worlds, one outcome value or one delay')
    gid = {w: i for i, w in enumerate(sorted(set(worlds)))}
    try:
        fit = sm.GLM(below, sm.add_constant(x), family=sm.families.Binomial()).fit(
            cov_type='cluster', cov_kwds=dict(groups=np.array([gid[w] for w in worlds])))
    except Exception as e:                                   # recorded (for example perfect separation)
        return dict(out, note=f'not computable: {type(e).__name__}: {e}')
    ci = fit.conf_int()[1]
    return dict(out, slope=float(fit.params[1]), ci95=[float(ci[0]), float(ci[1])], p=float(fit.pvalues[1]),
                odds_ratio_per_doubling_of_1_plus_delay=float(math.exp(fit.params[1])),
                converged=bool(fit.converged),
                outcome=('longer delay raises the fraction of networks below the calibrated range' if ci[0] > 0 else
                         'longer delay lowers the fraction of networks below the calibrated range' if ci[1] < 0 else
                         'no delay effect on the fraction below the calibrated range is shown'))


# ================================================================ amendment 2
LONG_HOLD = 5.0                 # indicator: delay > 5 (operational; no oracle "cue absent" flag exists for every experiment)
EQ_BOUND = 0.5                  # equivalence bound on the logit slope per doubling of (1 + delay), set before computing
CHI2_95, CHI2_90 = 3.841458820694124, 2.705543454095404


def _below_arrays(rows, strengths=REF_STRENGTHS, experiments=None):
    """The amendment-1 indicator (floor from ALL rows), the delays and worlds of the selected measurable rows."""
    P = tm.predictors()
    Pm = np.array([[_log(r['planted'][repr(s)]['S_star']) for s in strengths] for r in rows])
    floor = float(np.nanmin(np.nanmedian(Pm, 0)))
    meas = [r for r in rows if (experiments is None or r['experiment'] in experiments) and r['real']['S'] == r['real']['S']]
    below = np.array([bool(r['real']['below_limit']) or not r['real']['S'] > 0 or _log(r['real']['S_star']) < floor
                      for r in meas], int)
    d = np.array([P[r['world']]['delay'] for r in meas], float)
    return below, d, np.array([tm.scale('delay', v) for v in d]), [r['world'] for r in meas]


from scipy.special import expit  # noqa: E402


def _firth_pl(beta, y, X):
    eta = X @ beta
    p = expit(eta)
    ll = float(np.sum(y * eta - np.logaddexp(0, eta)))
    w = p * (1 - p)
    sign, logdet = np.linalg.slogdet(X.T @ (X * w[:, None]))
    return ll + 0.5 * logdet if sign > 0 else -np.inf


def firth_fit(y, X, fixed=None, iters=200):
    """Firth (Jeffreys-penalised) logistic regression by modified-score Newton steps with step halving. fixed: optional
    (index, value) held constant (for the profile). Returns (beta, penalised log-likelihood)."""
    y = np.asarray(y, float)
    k = X.shape[1]
    free = [j for j in range(k) if fixed is None or j != fixed[0]]
    beta = np.zeros(k)
    if fixed is not None:
        beta[fixed[0]] = fixed[1]
        if 0 in free and np.all(X[:, 0] == 1):          # intercept start: the event log-odds net of the fixed term
            ybar = min(max(y.mean(), 0.5 / len(y)), 1 - 0.5 / len(y))
            off = X[:, fixed[0]] * fixed[1]
            beta[0] = math.log(ybar / (1 - ybar)) - off.mean()
    pl = _firth_pl(beta, y, X)
    for _ in range(iters):
        p = expit(X @ beta)
        w = p * (1 - p)
        I = X.T @ (X * w[:, None])
        Iinv = np.linalg.pinv(I)
        h = np.einsum('ij,jk,ik->i', X * np.sqrt(w)[:, None], Iinv, X * np.sqrt(w)[:, None])
        U = X.T @ (y - p + h * (0.5 - p))
        Xf = np.ix_(free, free)
        step = np.zeros(k)
        step[free] = np.linalg.lstsq(I[Xf], U[free], rcond=None)[0]
        t, accepted = 1.0, False
        while t > 1e-8:
            nb = beta + t * step
            npl = _firth_pl(nb, y, X)
            if np.isfinite(npl) and npl >= pl - 1e-12:
                accepted = True
                break
            t /= 2
        if not accepted:                                  # no ascent step: keep the current point (fix, 22 Nov 2026)
            break
        beta, pl = nb, npl
        if np.max(np.abs(t * step)) < 1e-10:
            break
    return beta, pl


def firth_profile_ci(y, X, j=1, crit=CHI2_95, max_doublings=40):
    """Profile penalised-likelihood interval of coefficient j (Heinze and Schemper 2002): the set where
    2 (pl_max - pl_profile(b_j)) <= crit. An unbounded side is reported as +-inf."""
    from scipy.optimize import brentq
    beta, plmax = firth_fit(y, X)
    f = lambda b: 2 * (plmax - firth_fit(y, X, fixed=(j, b))[1]) - crit     # noqa: E731
    out = []
    for sgn in (-1, 1):
        step, lo = 0.5, beta[j]
        hi = lo + sgn * step
        n = 0
        while f(hi) < 0 and n < max_doublings:
            lo, step = hi, step * 2
            hi = lo + sgn * step
            n += 1
        out.append(sgn * np.inf if n >= max_doublings else brentq(f, *sorted((lo, hi)), xtol=1e-6))
    return float(beta[j]), [float(out[0]), float(out[1])]


def firth_interval(rows, experiments=None) -> dict:
    """Amendment 2: Firth estimate and 95% profile penalised-likelihood interval for the amendment-1 co-primary (and
    the family secondary with experiments=FAMILY). Not clustered by world."""
    below, d, x, worlds = _below_arrays(rows, experiments=experiments)
    if len(set(worlds)) < 3 or below.min() == below.max() or len(set(x)) < 2:
        return dict(note='not computable: fewer than 3 worlds, one outcome value or one delay')
    b, ci = firth_profile_ci(below, np.column_stack([np.ones(len(x)), x]))
    return dict(n=len(x), firth_slope=b, profile_ci95=ci, excludes_0=bool(ci[0] > 0 or ci[1] < 0))


def long_hold_equivalence(rows, experiments=None) -> dict:
    """Amendment 2, test 1: within worlds with delay > LONG_HOLD, below on log2(1 + delay); world-clustered logistic
    (Wald 90% and 95%) and Firth profile intervals (90% and 95%)."""
    import statsmodels.api as sm
    below, d, x, worlds = _below_arrays(rows, experiments=experiments)
    k = d > LONG_HOLD
    below, d, x, worlds = below[k], d[k], x[k], [w for w, kk in zip(worlds, k) if kk]
    out = dict(n=len(x), n_below=int(below.sum()), n_worlds=len(set(worlds)), bound=EQ_BOUND,
               delay_range=[float(d.min()), float(d.max())] if len(d) else None,
               log2_span=float(x.max() - x.min()) if len(x) else None)
    if len(set(worlds)) < 3 or below.min() == below.max() or len(set(x)) < 2:
        return dict(out, note='not computable: fewer than 3 worlds, one outcome value or one delay')
    gid = {w: i for i, w in enumerate(sorted(set(worlds)))}
    X = np.column_stack([np.ones(len(x)), x])
    try:
        fit = sm.GLM(below, X, family=sm.families.Binomial()).fit(cov_type='cluster',
                                                                  cov_kwds=dict(groups=np.array([gid[w] for w in worlds])))
        w90, w95 = fit.conf_int(0.10)[1].tolist(), fit.conf_int(0.05)[1].tolist()
        slope = float(fit.params[1])
    except Exception as e:
        return dict(out, note=f'not computable: {type(e).__name__}: {e}')
    fb, f90 = firth_profile_ci(below, X, crit=CHI2_90)
    _, f95 = firth_profile_ci(below, X, crit=CHI2_95)
    inside = lambda c: -EQ_BOUND < c[0] and c[1] < EQ_BOUND               # noqa: E731
    eq = inside(w90) and inside(f90)
    graded = w95[0] > 0 and f95[0] > 0
    neg = w95[1] < 0 and f95[1] < 0
    outcome = ('graded: below-range fraction rises with delay among long-hold worlds' if graded and not eq else
               'equivalent, with a positive effect inside the bound' if graded and eq else
               'equivalent: no graded delay effect beyond the bound among long-hold worlds' if eq else
               'below-range fraction falls with delay among long-hold worlds' if neg else 'inconclusive')
    return dict(out, slope=slope, wald_cluster_ci90=w90, wald_cluster_ci95=w95, firth_slope=float(fb),
                firth_profile_ci90=f90, firth_profile_ci95=f95, outcome=outcome)


def _logit_ll(y, X):
    import statsmodels.api as sm
    return float(sm.Logit(y, X).fit(disp=0, maxiter=200).llf)


def _bern_ll(y):
    p = y.mean()
    return 0.0 if p in (0, 1) else float(len(y) * (p * math.log(p) + (1 - p) * math.log(1 - p)))


def hold_model_comparison(rows) -> dict:
    """Amendment 2, test 2: below ~ 1 + I(delay > LONG_HOLD) against below ~ 1 + log2(1 + delay), unpenalised
    maximum likelihood (the supremum when a group of the indicator is constant), AIC with 2 parameters each; and the
    likelihood-ratio tests of adding each predictor to the other (1 df; not clustered: anticonservative, reported)."""
    from scipy.stats import chi2
    below, d, x, worlds = _below_arrays(rows)
    out = dict(n=len(x), n_worlds=len(set(worlds)), indicator=f'delay > {LONG_HOLD}')
    if below.min() == below.max() or len(set(x)) < 2:
        return dict(out, note='not computable: one outcome value or one delay')
    ind = d > LONG_HOLD
    ll_ind = _bern_ll(below[ind]) + _bern_ll(below[~ind])
    try:
        ll_cont = _logit_ll(below, np.column_stack([np.ones(len(x)), x]))
        parts = []
        for g in (ind, ~ind):
            yg = below[g]
            if len(yg) == 0 or yg.min() == yg.max():
                continue
            parts.append(g)
        if len(parts) == 2:
            ll_both = _logit_ll(below, np.column_stack([np.ones(len(x)), ind.astype(float), x]))
        elif len(parts) == 1:
            g = parts[0]
            ll_both = _logit_ll(below[g], np.column_stack([np.ones(g.sum()), x[g]])) if len(set(x[g])) > 1 else _bern_ll(below[g])
        else:
            ll_both = 0.0
    except Exception as e:
        return dict(out, note=f'not computable: {type(e).__name__}: {e}')
    aic_ind, aic_cont = -2 * ll_ind + 4, -2 * ll_cont + 4
    dA = aic_cont - aic_ind
    lr_add_cont, lr_add_ind = 2 * (ll_both - ll_ind), 2 * (ll_both - ll_cont)
    return dict(out, ll_indicator=ll_ind, ll_continuous=ll_cont, ll_both=ll_both, aic_indicator=aic_ind,
                aic_continuous=aic_cont, delta_aic_continuous_minus_indicator=dA,
                lr_add_continuous_to_indicator=lr_add_cont, p_add_continuous=float(chi2.sf(max(lr_add_cont, 0), 1)),
                lr_add_indicator_to_continuous=lr_add_ind, p_add_indicator=float(chi2.sf(max(lr_add_ind, 0), 1)),
                indicator_group_constant=[bool(below[ind].min() == below[ind].max()) if ind.any() else None,
                                          bool(below[~ind].min() == below[~ind].max()) if (~ind).any() else None],
                outcome=('the long-hold indicator fits better (delta AIC > 2)' if dA > 2 else
                         'continuous delay fits better (delta AIC < -2)' if dA < -2 else
                         'no preference between the indicator and continuous delay (|delta AIC| <= 2)'))


def stage_analyze(a):
    check_frozen()
    if a.out.exists():
        raise FileExistsError(a.out)
    rows = [json.loads(l) for f in sorted(glob.glob(str(a.rows / 'strength_*.jsonl'))) for l in open(f)]
    split_csv = a.rows / 'split.csv'
    if not split_csv.exists():
        tm.stage_split(argparse.Namespace(endpoints=a.rows, traj=a.rows, out=split_csv))
    split = list(csv.DictReader(open(split_csv)))
    worlds = sorted({r['world'] for r in rows})
    res = dict(label='CONFIRMATORY: T_timing_endstate_cohort', n_networks=len(rows), n_worlds=len(worlds),
               networks_per_world={w: sum(r['world'] == w for r in rows) for w in worlds},
               validation=validation(rows))
    res['endstate'] = endstate_inrange(rows)
    res['cox_secondary'] = cox_with_strength(split, rows)
    res['below_range_coprimary'] = below_range_logistic(rows)                    # amendment 1
    res['below_range_family_secondary'] = below_range_logistic(rows, experiments=FAMILY)
    res['amendment2'] = dict(coprimary_firth=firth_interval(rows), family_firth=firth_interval(rows, experiments=FAMILY),
                             long_hold_equivalence=long_hold_equivalence(rows), model_comparison=hold_model_comparison(rows))
    res['class_counts'] = {c: sum(r['cls'] == c for r in split) for c in ('acquired', 'never', 'present_at_start')}
    with open(a.out, 'x') as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps(res, default=float)[:4000])


def stage_explore(a):
    if a.out.exists():
        raise FileExistsError(a.out)
    strength = [json.loads(l) for f in sorted(glob.glob(str(a.strength_rows / 'strength_*.jsonl'))) for l in open(f)]
    clean = {json.loads(l)['run']: json.loads(l) for f in sorted(glob.glob(str(a.clean_rows / 'clean_*.jsonl')))
             for l in open(f)}
    rows = [dict(world=r['world'], experiment=r['experiment'], real=r['real'], planted=clean[r['run']]['planted'])
            for r in strength if r['run'] in clean]
    res = dict(label='EXPLORATORY: original seeds; this analysis was chosen after their T_timing_clean results '
                     '(parent decision, 22 Nov 2026); not a registered test',
               n_matched=len(rows), n_strength_rows=len(strength), endstate=endstate_inrange(rows),
               below_range_coprimary=below_range_logistic(rows),
               below_range_family_secondary=below_range_logistic(rows, experiments=FAMILY),
               amendment2=dict(coprimary_firth=firth_interval(rows), family_firth=firth_interval(rows, experiments=FAMILY),
                               long_hold_equivalence=long_hold_equivalence(rows), model_comparison=hold_model_comparison(rows)))
    with open(a.out, 'x') as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps(res, default=float)[:3000])


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='stage', required=True)
    s = sub.add_parser('manifest')
    s.add_argument('--root', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    s = sub.add_parser('run')
    s.add_argument('--manifest', type=Path, required=True)
    s.add_argument('--kind', choices=('strength', 'endpoint', 'trajectory'), required=True)
    s.add_argument('--experiment', choices=sorted(WORLDS), required=True)
    s.add_argument('--out', type=Path, required=True)
    s = sub.add_parser('analyze')
    s.add_argument('--rows', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    s = sub.add_parser('explore')
    s.add_argument('--strength-rows', type=Path, required=True)
    s.add_argument('--clean-rows', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    dict(manifest=stage_manifest, run=stage_run, analyze=stage_analyze, explore=stage_explore)[a.stage](a)


if __name__ == '__main__':
    main()
