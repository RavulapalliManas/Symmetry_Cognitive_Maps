#!/usr/bin/env python3
"""Clean calibration of the end-state strength measure (registration predictions/T_timing_clean.json): the plant on
step-0 states with each network's existing step-0 latent code projected out, at strengths spanning the real range;
validation; the end-state difference with the new matching; and (exploratory) the step-0 code strength against delay.

Projection, per network: R0 = step-0 residual class means of the registered latent over all held-out samples (kept
classes, repchange.residual_means); V = the top principal directions of R0 holding 90% of its energy (at most 50);
Q = I - V V^T. Clean step-0 states: Xc = X0 Q. Plant vectors: the T_timing_floor unit vectors per label, projected by Q
and renormalised (so the plant lies outside the removed subspace).
Planted states: Xc + a u_l, a = sqrt(s tr Cov(Xc)), s in STRENGTHS; measure as T_timing_strength (S, L, S*) with Xc as
step 0. Also per network: the step-0 strength S0 (the measure on X0 against itself, no plant, no projection) and the
residual step-0 code after projection (the measure on Xc against itself).
End-state difference: as timing_endstate.endstate with the clean planted matrix and log10 STRENGTHS as the axis.

CLI: timing_clean.py run --manifest M --figure fig4 [--experiment ...] --out DIR
     timing_clean.py analyze --rows DIR --strength-rows DIR --out FILE.json
Peak memory: X0, Xc, the planted array (Y3: 156 MB each), class sums in 20,000-row chunks: under 1.2 GB.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import resource
import time
from pathlib import Path

import numpy as np

from project7_retention.analysis.audit import repchange as rc
from project7_retention.analysis.audit import timing as tm
from project7_retention.analysis.audit import timing_endstate as te
from project7_retention.analysis.audit import timing_floor as tf
from project7_retention.analysis.audit import timing_strength as ts

STRENGTHS = tuple(float(10 ** e) for e in (-3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0))
ENERGY_FRAC, D_MAX = 0.9, 50
COVERAGE_MIN = 0.9


def projector(X0, cls, g, path, nc):
    half = path % 2 == 0
    keep = rc.kept_classes(cls, g, half, nc)
    if keep.sum() < 2:
        return np.eye(X0.shape[1], dtype=np.float32), 0
    R = rc.residual_means(X0, cls, g, keep)
    _, sv, Vt = np.linalg.svd(R, full_matrices=False)
    cum = np.cumsum(sv ** 2) / max((sv ** 2).sum(), 1e-300)
    d = int(min(D_MAX, np.searchsorted(cum, ENERGY_FRAC) + 1))
    V = Vt[:d].T
    return (np.eye(X0.shape[1]) - V @ V.T).astype(np.float32), d


def clean_run(X0, lab, cls, g, path, nc, strengths=STRENGTHS) -> dict:
    Q, d = projector(X0, cls, g, path, nc)
    Xc = X0 @ Q
    U = tf.plant_vectors(int(lab.max()) + 1, X0.shape[1]) @ Q
    U /= np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    tot = float(Xc.astype(np.float64).var(0).sum())
    m_res = rc.distinction_measures(Xc, Xc, cls, g, path, nc)
    out = dict(projection_dim=d, residual_step0=ts.strength(m_res, tot), planted={})
    for s in strengths:
        P = np.float32(math.sqrt(s * tot)) * U[lab]
        XP = Xc + P
        m = rc.distinction_measures(Xc, XP, cls, g, path, nc)
        out['planted'][repr(s)] = dict(ts.strength(m, float(XP.astype(np.float64).var(0).sum())), detect_T=m.get('detect_T'))
        del XP, P
    return out


def run_network(row) -> dict:
    exp, run = row['experiment'], Path(row['run'])
    core0, _, cfg = rc.load_core(run, 0)
    world = rc.cached_world(exp, cfg, Path('.'))
    n_paths, T = tm.paths_for(exp)
    st, ac = rc.run_paths(world, cfg.get('policy', 'random_walk'), n_paths, T)
    H0 = rc.hidden_many([core0], world, st, ac, 0)[0]
    n, Tl = H0.shape[:2]
    lat = rc.EXP_LATENTS[exp][0]
    S_ = st[:, :Tl]
    cls_state, g, nc = rc.latent_arrays(world, lat, S_)
    cls = cls_state.ravel()
    lab = np.asarray(world.latents[lat.split(':')[0]].label)[S_].ravel()
    path = np.repeat(np.arange(n), Tl)
    X0 = H0.reshape(-1, H0.shape[-1])
    del H0
    m0 = rc.distinction_measures(X0, X0, cls, g, path, nc)
    out = dict(figure=row['figure'], experiment=exp, world=row['world'], seed=int(row['seed']), run=str(run),
               step0=ts.strength(m0, float(X0.astype(np.float64).var(0).sum())))
    out.update(clean_run(X0, lab, cls, g, path, nc))
    return out


def stage_run(a):
    P = tm.predictors()
    rows = [r for r in tm.rows_for(a.manifest, a.figure, a.experiment) if P.get(r['world'], {}).get('delay') is not None]
    a.out.mkdir(parents=True, exist_ok=True)
    target = a.out / f"clean_{a.figure}{'_' + '_'.join(a.experiment) if a.experiment else ''}.jsonl"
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


def endstate_clean(clean_rows, strength_rows, n_boot=te.N_BOOT, seed=0) -> dict:
    """timing_endstate.endstate with the clean planted matrix (the real S* from the strength rows, matched by run)."""
    by_run = {r['run']: r for r in clean_rows}
    rows = []
    for r in strength_rows:
        c = by_run.get(r['run'])
        if c is None:
            continue
        rows.append(dict(world=r['world'], real=r['real'],
                         planted={repr(s): c['planted'][repr(s)] for s in STRENGTHS}))
    saved = te.LOGS, tf.STRENGTHS
    try:
        te.LOGS = np.log10(np.array(STRENGTHS))
        tf.STRENGTHS = STRENGTHS
        return te.endstate(rows, n_boot=n_boot, seed=seed)
    finally:
        te.LOGS, tf.STRENGTHS = saved


def stage_analyze(a):
    if a.out.exists():
        raise FileExistsError(a.out)
    clean = [json.loads(l) for f in sorted(glob.glob(str(a.rows / 'clean_*.jsonl'))) for l in open(f)]
    strength_rows = te.load(a.strength_rows)
    P = tm.predictors()
    ld = [tm.scale('delay', P[r['world']]['delay']) for r in clean]
    wl = [r['world'] for r in clean]
    res = dict(n_networks=len(clean), validation={}, label_exploratory_step0='EXPLORATORY: step-0 strength against delay')
    ok = True
    for s in STRENGTHS:
        y = [math.log10(r['planted'][repr(s)]['S_star']) if r['planted'][repr(s)]['S_star'] > 0 else float('nan') for r in clean]
        c = ts.clustered_slope(y, ld, wl)
        c['pass'] = bool(c['ci95'][0] >= -ts.SLOPE_BAR and c['ci95'][1] <= ts.SLOPE_BAR)
        c['below_limit_fraction'] = float(np.mean([r['planted'][repr(s)]['below_limit'] for r in clean]))
        c['median_log10_S_star'] = float(np.median([v for v in y if v == v]))
        ok = ok and c['pass']
        res['validation'][repr(s)] = c
    res['validation_verdict'] = 'PASS' if ok else 'FAIL'
    pm = np.array([res['validation'][repr(s)]['median_log10_S_star'] for s in STRENGTHS])
    above = [r for r in strength_rows if not r['real']['below_limit'] and r['real']['S'] > 0]
    yr = np.array([math.log10(r['real']['S_star']) for r in above])
    inside = float(np.mean((yr >= pm.min()) & (yr <= pm.max())))
    res['coverage'] = dict(inside_fraction=inside, n_above=len(yr), planted_median_range=[float(pm.min()), float(pm.max())],
                           meets_bar=bool(inside >= COVERAGE_MIN))
    res['endstate'] = endstate_clean(clean, strength_rows) if inside >= COVERAGE_MIN else dict(
        note=f'not computable as registered: {inside:.3f} of above-limit networks inside the planted range (bar {COVERAGE_MIN})')
    res['residual_step0_after_projection'] = dict(
        below_limit_fraction=float(np.mean([r['residual_step0']['below_limit'] for r in clean])),
        median_projection_dim=float(np.median([r['projection_dim'] for r in clean])))
    y0 = [math.log10(r['step0']['S_star']) if r['step0']['S_star'] > 0 else float('nan') for r in clean]
    res['step0_strength_vs_delay'] = dict(ts.clustered_slope(y0, ld, wl),
                                          below_limit_fraction=float(np.mean([r['step0']['below_limit'] for r in clean])))
    with open(a.out, 'x') as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps(res, default=float)[:3500])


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
    s.add_argument('--strength-rows', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    dict(run=stage_run, analyze=stage_analyze)[a.stage](a)


if __name__ == '__main__':
    main()
