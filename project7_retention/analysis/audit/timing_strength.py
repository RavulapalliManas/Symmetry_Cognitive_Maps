#!/usr/bin/env python3
"""Floor-modelled timing reanalysis (registration predictions/T_timing_strength.json): final code strength against
delay, validated on planted step-0 states, with the registered Cox conditioned on it.

Final code strength S of a network: the cross-fitted residual class-mean energy per class of the registered latent at
the final checkpoint divided by the total hidden variance (repchange.distinction_measures: E_T / k / tr Cov, which is
vfrac_T), on the registered held-out paths (timing.PATHS). Detection limit L = 1.96 SE_jackknife(E_T) / k / tr Cov;
S* = max(S, L) (left-censored at the limit; flagged below_limit when S < L).
Planted validation: the same measure on the step-0 states with the T_timing_floor plant (timing_floor.plant_vectors,
strengths timing_floor.STRENGTHS), X0 as step 0 and X0 + plant as the end.

CLI: timing_strength.py run --manifest M --figure fig4 [--experiment ...] --out DIR   (one JSON line per network)
     timing_strength.py analyze --rows DIR --floor DIR --split FILE --out FILE.json
Peak memory: three hidden arrays (Y3 400 x 195 x 500 x 4 bytes = 156 MB each), class sums in 20,000-row chunks:
under 1.2 GB. 4 BLAS threads, nice 19, under guarded_run.sh.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import resource
import time
from pathlib import Path

import numpy as np

from project7_retention.analysis.audit import repchange as rc
from project7_retention.analysis.audit import timing as tm
from project7_retention.analysis.audit import timing_floor as tf

SLOPE_BAR = 0.1


def strength(m: dict, tot: float) -> dict:
    k = m.get('n_classes', 0) or 0
    if k < 2 or m.get('ET') is None or not m.get('ET_se') == m.get('ET_se'):
        return dict(S=float('nan'), L=float('nan'), S_star=float('nan'), below_limit=True)
    S = m['ET'] / k / tot
    L = 1.96 * m['ET_se'] / k / tot
    return dict(S=float(S), L=float(L), S_star=float(max(S, L)), below_limit=bool(S < L))


def run_network(row) -> dict:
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
               real=dict(strength(m, float(XT.astype(np.float64).var(0).sum())), detect_T=m.get('detect_T'), ET=m.get('ET'),
                         ET_se=m.get('ET_se'), n_classes=m.get('n_classes')), planted={})
    del XT
    U = tf.plant_vectors(int(lab.max()) + 1, X0.shape[1])
    tot0 = float(X0.astype(np.float64).var(0).sum())
    for s in tf.STRENGTHS:
        P = np.float32(math.sqrt(s * tot0)) * U[lab]
        XP = X0 + P
        mp = rc.distinction_measures(X0, XP, cls, g, path, nc)
        out['planted'][str(s)] = dict(strength(mp, float(XP.astype(np.float64).var(0).sum())), detect_T=mp.get('detect_T'))
        del XP, P
    return out


def stage_run(a):
    P = tm.predictors()
    rows = [r for r in tm.rows_for(a.manifest, a.figure, a.experiment) if P.get(r['world'], {}).get('delay') is not None]
    a.out.mkdir(parents=True, exist_ok=True)
    target = a.out / f"strength_{a.figure}{'_' + '_'.join(a.experiment) if a.experiment else ''}.jsonl"
    done = {json.loads(l)['run'] for l in open(target)} if target.exists() else set()
    for i, r in enumerate(rows):
        if r['run'] in done:
            continue
        t0 = time.time()
        res = run_network(r)
        res['seconds'] = round(time.time() - t0, 1)
        res['peak_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
        with open(target, 'a') as f:
            f.write(json.dumps(res, default=float) + '\n')
        (a.out / f'HEARTBEAT_{target.stem}').write_text(f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} {i + 1}/{len(rows)}\n')
    (a.out / f'DONE_{target.stem}').write_text(f'{len(rows)} rows\n')


def clustered_slope(y, x, groups) -> dict:
    """OLS y ~ 1 + x with cluster-robust (by world) covariance; slope, 95% CI, n, clusters."""
    import statsmodels.api as sm
    y, x = np.asarray(y, float), np.asarray(x, float)
    ok = np.isfinite(y) & np.isfinite(x)
    gid = {gv: i for i, gv in enumerate(sorted(set(np.asarray(groups)[ok])))}
    fit = sm.OLS(y[ok], sm.add_constant(x[ok])).fit(cov_type='cluster',
                                                     cov_kwds=dict(groups=np.array([gid[gv] for gv in np.asarray(groups)[ok]])))
    ci = fit.conf_int()[1]
    return dict(slope=float(fit.params[1]), ci95=[float(ci[0]), float(ci[1])], n=int(ok.sum()), clusters=len(gid))


def detection_curve(floor_rows, world):
    """(log10 planted S median per strength, acquired rate per strength) of one world, strengths ascending."""
    return [np.mean([r['strengths'][str(s)]['class'] == 'acquired' for r in floor_rows if r['world'] == world])
            for s in tf.STRENGTHS]


def stage_analyze(a):
    from statsmodels.duration.hazard_regression import PHReg
    if a.out.exists():
        raise FileExistsError(a.out)
    rows = [json.loads(l) for f in sorted(glob.glob(str(a.rows / 'strength_*.jsonl'))) for l in open(f)]
    P = tm.predictors()
    ld = [tm.scale('delay', P[r['world']]['delay']) for r in rows]
    wl = [r['world'] for r in rows]
    res = dict(n_networks=len(rows), n_worlds=len(set(wl)), validation={}, primary={}, secondary={})
    ok_all = True
    for s in map(str, tf.STRENGTHS):
        y = [math.log10(r['planted'][s]['S_star']) if r['planted'][s]['S_star'] > 0 else float('nan') for r in rows]
        c = clustered_slope(y, ld, wl)
        c['pass'] = bool(c['ci95'][0] >= -SLOPE_BAR and c['ci95'][1] <= SLOPE_BAR)
        c['below_limit_fraction'] = float(np.mean([r['planted'][s]['below_limit'] for r in rows]))
        ok_all = ok_all and c['pass']
        res['validation'][s] = c
    res['validation']['verdict'] = 'PASS' if ok_all else 'FAIL'
    y = [math.log10(r['real']['S_star']) if r['real']['S_star'] > 0 else float('nan') for r in rows]
    res['primary'] = dict(clustered_slope(y, ld, wl),
                          below_limit_fraction=float(np.mean([r['real']['below_limit'] for r in rows])))
    above = [i for i, r in enumerate(rows) if not r['real']['below_limit']]
    res['primary']['sensitivity_above_limit_only'] = clustered_slope([y[i] for i in above], [ld[i] for i in above],
                                                                     [wl[i] for i in above])
    # secondary: registered Cox (timing.stage_test data) + log10 S*; + floor-detection covariate
    S_of = {(r['world'], r['seed']): r['real']['S_star'] for r in rows}
    floor_rows = [json.loads(l) for f in sorted(glob.glob(str(a.floor / 'floor_*.jsonl'))) for l in open(f)]
    plantS = {w: [float(np.median([r['planted'][str(s)]['S_star'] for r in rows if r['world'] == w])) for s in tf.STRENGTHS]
              for w in set(wl)}
    split = [r for r in csv.DictReader(open(a.split)) if r['figure'] in ('fig4', 'fig6') and r['cls'] in ('acquired', 'never')
             and P[r['world']]['all_defined'] and float(r['G0']) > 0 and (r['world'], int(r['seed'])) in S_of]
    def pdet(r):
        xs = np.log10(np.maximum(plantS[r['world']], 1e-12))
        ys = detection_curve(floor_rows, r['world'])
        o = np.argsort(xs)
        p = float(np.interp(math.log10(max(S_of[(r['world'], int(r['seed']))], 1e-12)), xs[o], np.asarray(ys)[o]))
        p = min(max(p, 0.02), 0.98)
        return math.log(p / (1 - p))
    tr = [tm.transform(P[r['world']], float(r['G0'])) for r in split]
    base = np.array([[t[k] for k in ('bound', 'G0', 'value', 'delay')] for t in tr])
    logS = np.array([math.log10(S_of[(r['world'], int(r['seed']))]) for r in split])
    dur = np.log10(np.array([float(r['split']) if r['cls'] == 'acquired' else float(r['end']) for r in split]) + 1)
    ev = np.array([r['cls'] == 'acquired' for r in split], int)
    gid = {w: i for i, w in enumerate(sorted({r['world'] for r in split}))}
    grp = np.array([gid[r['world']] for r in split])
    for name, X in (('cox_plus_log_strength', np.column_stack([base, logS])),
                    ('cox_plus_log_strength_and_floor', np.column_stack([base, logS, [pdet(r) for r in split]]))):
        Z = (X - X.mean(0)) / X.std(0)
        f = PHReg(dur, Z, status=ev).fit(groups=grp)
        ci = f.conf_int()
        res['secondary'][name] = dict(n_networks=len(split), events=int(ev.sum()), n_worlds=len(gid),
                                      delay_coef=float(f.params[3]), delay_ci95=[float(ci[3][0]), float(ci[3][1])],
                                      log_strength_coef=float(f.params[4]), log_strength_ci95=[float(ci[4][0]), float(ci[4][1])],
                                      converged=bool(np.isfinite(f.params).all()))
    with open(a.out, 'x') as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps(res, default=float)[:3000])


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='stage', required=True)
    s = sub.add_parser('run')
    s.add_argument('--manifest', type=Path, required=True)
    s.add_argument('--figure', required=True)
    s.add_argument('--experiment', nargs='*', default=None)
    s.add_argument('--out', type=Path, required=True)
    s = sub.add_parser('analyze')
    s.add_argument('--rows', type=Path, required=True)
    s.add_argument('--floor', type=Path, required=True)
    s.add_argument('--split', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    dict(run=stage_run, analyze=stage_analyze)[a.stage](a)


if __name__ == '__main__':
    main()
