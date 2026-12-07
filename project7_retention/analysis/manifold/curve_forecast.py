#!/usr/bin/env python3
"""Where do the retention curves head with more training? Curve forecasts and representation drift from stored checkpoints.

No training. Reuses the existing scorers unchanged: weights/latch.py (network stage, --anchors all) and weights/ext_score.py's rho_of for the
Y3 hold ratio rho; the K5 door instrument (robust_20261124/K/K5 code, net.py with only its output path changed, G formula of
horizon_rooms_20261125/score/parent_agg.py) for rooms door use G. Run on cpu-angad in ~/symm/curves_20261126/ with
PYTHONPATH=$HOME/symm/repo, threads 4, under nice -n 19. Never run from /tmp.

Stages (run in this order; every output file has one writer and is never overwritten):
  synthetic  fit validation on curves with a known asymptote (writes a CSV that `fit` appends to curve_forecast.csv)
  score-rho  latch.py network at new Y3 checkpoints (parents 4683, 12061, 31063, 49850; continuations 107380, 185369)
  score-g    K5 door instrument at new PP-arm checkpoints (1818, 7516, 19356, 49850, 99356, 129850) of 6 rooms networks (k = 20)
  collect    one long table of (curve, seed, step, y) from the existing and the new scores
  fit        three models per curve and seed; asymptote, bootstrap interval, step at 90%, held-out last checkpoint
  drift      linear CKA and orthogonal Procrustes between consecutive checkpoints on one fixed probe set (200 paths x 200 steps)
  drift-summary  interval rows plus one summary row per network and seed (last interval against the one before it; log-log slope)

Models (t = updates; step 0 is excluded because t^-c and log10 t are undefined there):
  exp  y = a - b exp(-t / tau)     pow  y = a - b t^-c     logistic  y = a / (1 + exp(-(log10 t - m) / s))
Held-out test: fit on all but the last checkpoint, predict the last one; best model = smallest mean absolute error over seeds.

Peak memory. fit and synthetic: under 50 MB. score-rho: latch.py network stage, 0.81 GB measured in the original run. score-g: net.py,
0.93 GB measured in the original run. drift: hidden states 200 x 200 x 500 x 4 B = 80 MB per checkpoint, two held (160 MB), centred
float64 copies of both (2 x 40,000 x 500 x 8 B = 320 MB), torch 0.35 GB: bound 1.0 GB. Jobs run one at a time.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '4'

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402

HOME = Path.home()
for _p in (*Path(__file__).resolve().parents, HOME / 'symm/repo'):    # python -I ignores PYTHONPATH, so find the repo here
    if (_p / 'project7_retention').is_dir():
        sys.path.insert(0, str(_p))
        break

R = HOME / 'symm/results/project7'
LATCH = R / 'weights_20261121/latch'
EXT = LATCH / 'extended'
PARENT_Y3 = {'y3_wall_n1_r1': R / 'gpu_mirror_61665755/runs/Y3/054a9afd6f04de86',
             'y3_odour_n1_r1': R / 'gpu_mirror_61665759/runs/Y3/992ea876563cbcb0'}
CONT_Y3 = {('y3_wall_n1_r1', 20): 'e3c1d3e4d11893bf', ('y3_wall_n1_r1', 21): '2525f76239bba30d', ('y3_wall_n1_r1', 22): '5307564dff2a56a0',
           ('y3_odour_n1_r1', 20): 'b2d9018b456c2231', ('y3_odour_n1_r1', 21): '4290212bc59c5d00', ('y3_odour_n1_r1', 22): '0a5c00340f39a8be'}
CONT_ROOT = R / 'gpu_mirror_61781418/runs/T_extended_training'
HOR_K20 = R / 'horizon_rooms_20261125/runs/k20/71c43c16ed725c71'
PP_DIR = R / 'withdrawal_20261125/runs/PP/e61c4292b370bf69'
K5 = R / 'robust_20261124/K/K5'
SEEDS_Y3, SEEDS_PP = (20, 21, 22), (20, 21, 22, 23, 24, 25)
NEW_Y3_PARENT, NEW_Y3_CONT = (4683, 12061, 31063, 49850), (107380, 185369)
NEW_G_PHASE1, NEW_G_PHASE2 = (1818, 7516, 19356, 49850), (99356, 129850)
MODELS = ('exp', 'pow', 'logistic')
BOOT, ALPHA, T90_FRAC = 5000, 0.10, 0.9


# ======================================================================= curve models
def f_exp(t, a, b, tau):
    return a - b * np.exp(-t / tau)


def f_pow(t, a, b, c):
    return a - b * np.power(t, -c)


def f_log(t, a, m, s):
    return a / (1 + np.exp(-(np.log10(t) - m) / s))


FUN = {'exp': f_exp, 'pow': f_pow, 'logistic': f_log}


def _starts(model, t, y):
    ymax, ylast, tl = max(float(np.max(y)), 1e-3), max(float(y[-1]), 1e-3), float(t[-1])
    if model == 'exp':
        return [(ylast * g, ylast * g, tl * h) for g in (1.0, 1.5, 3.0) for h in (0.1, 0.5, 2.0)]
    if model == 'pow':
        return [(ylast * g, ylast * g * (tl ** c), c) for g in (1.0, 1.5, 3.0) for c in (0.3, 0.8, 1.5)]
    return [(ymax * g, np.log10(tl) - d, s) for g in (1.0, 1.5, 3.0) for d in (0.2, 0.7) for s in (0.2, 0.6)]


def _bounds(model, t, y):
    top = max(10 * float(np.max(np.abs(y))), 1e-2)
    tmax = float(t[-1])
    if model == 'exp':
        return ([-top, 0, tmax * 1e-3], [top, 10 * top, tmax * 1e3])
    if model == 'pow':
        return ([-top, 0, 1e-2], [top, (10 * top) * tmax ** 3, 3.0])
    return ([-top, np.log10(t[0]) - 1, 5e-2], [top, np.log10(tmax) + 3, 3.0])


def fit_one(model, t, y):
    """Least-squares fit, best of several starts. Returns dict(params, a, sse, at_bound) or None."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    lo, hi = _bounds(model, t, y)
    best = None
    for p0 in _starts(model, t, y):
        p0 = np.clip(p0, np.array(lo) * 0.999 + 1e-12, np.array(hi) * 0.999)
        try:
            p, _ = curve_fit(FUN[model], t, y, p0=p0, bounds=(lo, hi), maxfev=4000)
        except (RuntimeError, ValueError):
            continue
        sse = float(np.sum((FUN[model](t, *p) - y) ** 2))
        if best is None or sse < best['sse']:
            best = dict(params=tuple(float(v) for v in p), a=float(p[0]), sse=sse)
    if best is None:
        return None
    p, lo_, hi_ = np.array(best['params']), np.array(lo), np.array(hi)
    span = hi_[1:] - lo_[1:]
    best['at_bound'] = bool(np.any((p[1:] - lo_[1:]) < 1e-3 * span) or np.any((hi_[1:] - p[1:]) < 1e-3 * span))
    return best


def t_frac(model, params, frac=T90_FRAC):
    """Step at which the fitted curve reaches frac of its asymptote a; NaN when a <= 0; 0 when already there at t = 1."""
    a = params[0]
    if not a > 0:
        return float('nan')
    if model == 'exp':
        _, b, tau = params
        r = (1 - frac) * a / b
        return float('nan') if b <= 0 else (0.0 if r >= 1 else float(-tau * np.log(r)))
    if model == 'pow':
        _, b, c = params
        return float('nan') if b <= 0 else float((b / ((1 - frac) * a)) ** (1 / c))
    _, m, s = params
    return float(10 ** (m + s * np.log(frac / (1 - frac))))


def heldout_error(model, t, y):
    """Fit on all but the last point, predict the last. NaN with fewer than 4 points (3 parameters leave no spare point)."""
    if len(t) < 4:
        return float('nan'), float('nan')
    f = fit_one(model, t[:-1], y[:-1])
    if f is None:
        return float('nan'), float('nan')
    pred = float(FUN[model](np.array([t[-1]], float), *f['params'])[0])
    return pred, abs(pred - float(y[-1]))


def boot_mean(x, rng, n=BOOT):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float('nan'), float('nan')
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 100 * ALPHA / 2)), float(np.percentile(m, 100 * (1 - ALPHA / 2)))


def _nm(v):
    v = np.asarray(v, float)
    return float(np.nanmean(v)) if np.any(np.isfinite(v)) else float('nan')


def analyse_curve(curve, steps, Y, rng, flat_tol):
    """Y: (n_seeds, n_steps) at `steps` (all > 0). Returns (one result row per model, name of the held-out-best model)."""
    steps = np.asarray(steps, float)
    n_seeds, n_pts = Y.shape
    rows, mae = [], {}
    for mdl in MODELS:
        fits = [fit_one(mdl, steps, Y[i]) for i in range(n_seeds)]
        a_s = np.array([f['a'] if f else np.nan for f in fits])
        t90 = np.array([t_frac(mdl, f['params']) if f else np.nan for f in fits])
        ho = [heldout_error(mdl, steps, Y[i]) for i in range(n_seeds)]
        mae[mdl] = _nm([h[1] for h in ho])
        lo, hi = boot_mean(a_s, rng)
        lo9, hi9 = boot_mean(t90, rng)
        rows.append(dict(curve=curve, model=mdl, n_seeds=n_seeds, n_checkpoints=n_pts, steps=' '.join(str(int(s)) for s in steps),
                         last_observed_mean=float(Y[:, -1].mean()), asymptote_mean=_nm(a_s), asymptote_lo90=lo, asymptote_hi90=hi,
                         asymptote_per_seed=' '.join(f'{v:.4g}' for v in a_s),
                         t90_median=float(np.nanmedian(t90)) if np.any(np.isfinite(t90)) else float('nan'), t90_lo90=lo9, t90_hi90=hi9,
                         t90_per_seed=' '.join(f'{v:.4g}' for v in t90),
                         heldout_pred_mean=_nm([h[0] for h in ho]), heldout_mae=mae[mdl],
                         heldout_mae_per_seed=' '.join(f'{h[1]:.4g}' for h in ho),
                         at_bound_seeds=int(sum(bool(f and f['at_bound']) for f in fits)),
                         params_per_seed=' | '.join(','.join(f'{v:.4g}' for v in f['params']) if f else 'nan' for f in fits),
                         fit_sse_mean=_nm([f['sse'] if f else np.nan for f in fits])))
    best = min((m for m in MODELS if np.isfinite(mae[m])), key=lambda m: mae[m], default='none')
    a_means = np.array([r['asymptote_mean'] for r in rows])
    flat = bool(np.max(np.abs(Y)) < flat_tol)
    for r in rows:
        why = []
        if n_pts < 5:
            why.append(f'{n_pts} checkpoints')
        if flat:
            why.append('curve is at noise level')
        if r['at_bound_seeds']:
            why.append('parameter at bound')
        if r['asymptote_mean'] > 2 * max(abs(r['last_observed_mean']), 1e-9) and not flat:
            why.append('asymptote above twice the last value')
        if np.all(a_means > 0) and a_means.max() / a_means.min() > 1.5:
            why.append('models disagree by more than 1.5x')
        r['best_heldout'] = int(r['model'] == best)
        r['constrained'] = int(not why)
        r['unconstrained_reason'] = '; '.join(why)
    return rows, best


# ======================================================================= stage: synthetic validation
def synthetic(a):
    """Known truth a = 0.65. Three generators x two checkpoint grids x two noise levels, `reps` replicates of 3 seeds each.
    Reports the median relative error of the mean asymptote, how often the 90% bootstrap interval contains the truth, and
    how often the held-out test picks the generating family."""
    rng = np.random.default_rng(20261126)
    grids = {'dense9': [4683, 12061, 31063, 49850, 80000, 107380, 160000, 185369, 320000], 'three': [80000, 160000, 320000]}
    ta = 0.65
    gens = {'exp': (ta, ta, 60000.0), 'pow': (ta, ta * 20000 ** 0.7, 0.7), 'logistic': (ta, 4.9, 0.30)}
    rows = []
    for gname, gp in gens.items():
        for grid, steps in grids.items():
            t = np.array(steps, float)
            clean = FUN[gname](t, *gp)
            t90_true = t_frac(gname, gp)
            for noise in (0.02, 0.05):
                rel, cover, pick, t90e, relbest, coverbest = [], [], 0, [], [], []
                for _ in range(a.reps):
                    Y = clean[None] + rng.normal(0, noise, (3, len(t)))
                    res, best = analyse_curve('synthetic', t, Y, rng, flat_tol=0.0)
                    own = [r for r in res if r['model'] == gname][0]
                    pick += int(best == gname)
                    if np.isfinite(own['asymptote_mean']):
                        rel.append((own['asymptote_mean'] - ta) / ta)
                        cover.append(int(own['asymptote_lo90'] <= ta <= own['asymptote_hi90']))
                        if np.isfinite(own['t90_median']):
                            t90e.append(own['t90_median'] / t90_true)
                    bm = [r for r in res if r['model'] == best]
                    if bm and np.isfinite(bm[0]['asymptote_mean']):
                        relbest.append((bm[0]['asymptote_mean'] - ta) / ta)
                        coverbest.append(int(bm[0]['asymptote_lo90'] <= ta <= bm[0]['asymptote_hi90']))
                rows.append(dict(
                    curve=f'synthetic_{gname}_{grid}_noise{noise}', model=gname, n_seeds=3, n_checkpoints=len(t), steps=' '.join(map(str, steps)),
                    last_observed_mean=float(clean[-1]), asymptote_mean=ta,
                    asymptote_lo90=float(np.percentile(rel, 5)) if rel else float('nan'),
                    asymptote_hi90=float(np.percentile(rel, 95)) if rel else float('nan'),
                    t90_median=float(np.median(t90e)) if t90e else float('nan'),
                    heldout_mae=float(np.median(np.abs(relbest))) if relbest else float('nan'),
                    best_heldout=pick / a.reps, constrained=float(np.mean(cover)) if cover else float('nan'),
                    unconstrained_reason=(
                        f'SYNTHETIC, truth a = 0.65, {a.reps} replicates, 3 seeds. asymptote_lo90 and asymptote_hi90 = 5th and 95th percentile of the relative '
                        f'error (estimate - truth) / truth of the mean asymptote under the generating model. t90_median = median of estimated / true t90 '
                        f'(true {t90_true:.0f}). heldout_mae = median absolute relative asymptote error of the held-out-best model. best_heldout = share of '
                        f'replicates where the held-out test picks the generating model. constrained = share of 90% bootstrap intervals (generating model) '
                        f'containing the truth; for the held-out-best model that share is {np.mean(coverbest) if coverbest else float("nan"):.2f}. '
                        f'True last value {clean[-1]:.3f}.')))
                print(rows[-1]['curve'], 'median rel err %.3f' % np.median(rel), 'cover %.2f' % np.mean(cover), 'pick %.2f' % (pick / a.reps), flush=True)
    write_csv(Path(a.out), rows)


FIELDS = ['curve', 'model', 'n_seeds', 'n_checkpoints', 'steps', 'last_observed_mean', 'asymptote_mean', 'asymptote_lo90', 'asymptote_hi90',
          'asymptote_per_seed', 't90_median', 't90_lo90', 't90_hi90', 't90_per_seed', 'heldout_pred_mean', 'heldout_mae', 'heldout_mae_per_seed',
          'at_bound_seeds', 'params_per_seed', 'fit_sse_mean', 'best_heldout', 'constrained', 'unconstrained_reason']


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'x', newline='') as f:       # 'x': never overwrite
        w = csv.DictWriter(f, fieldnames=fields or FIELDS, restval='')
        w.writeheader()
        w.writerows(rows)


# ======================================================================= stages that call existing scorers
def run_job(cmd, log, cwd):
    env = dict(os.environ, PYTHONPATH=str(HOME / 'symm/repo'), OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4')
    with open(log, 'x') as f:
        r = subprocess.run(['nice', '-n', '19'] + cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT)
    return r.returncode


def rho_ckpt(world, seed, step):
    if step in NEW_Y3_CONT:
        return CONT_ROOT / CONT_Y3[(world, seed)] / f'seed_{seed}' / f'ckpt_{step}.pt'
    return PARENT_Y3[world] / f'seed_{seed}' / f'ckpt_{step}.pt'


def score_rho(a):
    work = Path(a.work)
    (work / 'rho/logs').mkdir(parents=True, exist_ok=True)
    for w in PARENT_Y3:            # the oracle files are read-only copies of the existing ones (latch.py reads them from --out)
        for ext in ('npz', 'json'):
            dst = work / 'rho' / f'oracle_all_{w}.{ext}'
            if not dst.exists():
                dst.write_bytes((EXT / f'oracle_all_{w}.{ext}').read_bytes())
    for w in PARENT_Y3:
        for seed in SEEDS_Y3:
            for step in NEW_Y3_PARENT + NEW_Y3_CONT:
                if (work / 'rho/parts_all' / f'{w}_s{seed}_c{step}.json').exists():
                    continue
                rc = run_job([str(HOME / 'symm/venv/bin/python'), 'project7_retention/analysis/weights/latch.py', 'network', '--anchors', 'all',
                              '--out', str(work / 'rho'), '--tag', w, '--checkpoint', str(rho_ckpt(w, seed, step))],
                             work / 'rho/logs' / f'{w}_s{seed}_c{step}.log', HOME / 'symm/repo')
                print(w, seed, step, 'exit', rc, flush=True)


def g_ckpt(seed, step):
    return (PP_DIR if step in NEW_G_PHASE2 else HOR_K20) / f'seed_{seed}' / f'ckpt_{step}.pt'


def score_g(a):
    work = Path(a.work)
    for d in ('g/parts', 'g/logs', 'g/code'):
        (work / d).mkdir(parents=True, exist_ok=True)
    src = R / 'withdrawal_20261125/score/code'
    for nm in ('k5c.py', 'net.py'):
        txt = (src / nm).read_text()
        if nm == 'net.py':   # the only change: the output directory (the on-disk copy hard-codes the horizon_rooms path)
            old = str(R / 'horizon_rooms_20261125/score/parts')
            assert txt.count(old) == 1
            txt = txt.replace(old, str(work / 'g/parts'))
        if not (work / 'g/code' / nm).exists():
            (work / 'g/code' / nm).write_text(txt)
    jobs = [(f'PP_s{s}_c{c}', g_ckpt(s, c)) for s in SEEDS_PP for c in NEW_G_PHASE1 + NEW_G_PHASE2]
    if a.identity_check:       # the patched copy must reproduce the existing T-A k = 20 score of ckpt_80000 (seed 20)
        jobs = [('PP_s20_c80000', HOR_K20 / 'seed_20/ckpt_80000.pt')]
    for name, ck in jobs:
        if (work / 'g/parts' / f'{name}.json').exists():
            continue
        rc = run_job([str(HOME / 'symm/venv/bin/python'), '-I', str(work / 'g/code/net.py'), str(work / 'g/code'), name, str(ck), 'm7'],
                     work / 'g/logs' / f'{name}.log', K5)
        print(name, 'exit', rc, flush=True)


# ======================================================================= stage: collect
def collect(a):
    work = Path(a.work)
    from project7_retention.analysis.weights import ext_score as es
    rows = []
    for w in PARENT_Y3:
        ideal = json.loads((EXT / 'parts_all' / f'{w}_s9000_cTinf.json').read_text())
        med = json.loads((EXT / f'oracle_all_{w}.json').read_text())['required_lag']['median']
        for seed in SEEDS_Y3:
            files = {0: LATCH / f'table/parts_all/{w}_s{seed}_c0.json', 80000: LATCH / f'table/parts_all/{w}_s{seed}_c80000.json',
                     160000: EXT / f'parts_all/{w}_s{seed}_c160000.json', 320000: EXT / f'parts_all/{w}_s{seed}_c320000.json'}
            for st in NEW_Y3_PARENT + NEW_Y3_CONT:
                files[st] = work / f'rho/parts_all/{w}_s{seed}_c{st}.json'
            for st, f in sorted(files.items()):
                rows.append(dict(curve=f'{w}_rho', seed=seed, step=st, y=es.rho_of(f, ideal, med), source=str(f)))
    sys.path.insert(0, str(work / 'g/code'))
    os.chdir(K5)
    from k5c import Bank
    bk = Bank(light=True)
    cells = dict(bk.cells())
    for seed in SEEDS_PP:
        files = {80000: R / f'horizon_rooms_20261125/score/parts/k20_s{seed}.npz', 160000: R / f'withdrawal_20261125/score/parts/PP_s{seed}.npz'}
        for st in NEW_G_PHASE1 + NEW_G_PHASE2:
            files[st] = work / f'g/parts/PP_s{seed}_c{st}.npz'
        for st, f in sorted(files.items()):
            z = np.load(f)
            for c in ('door_gt50', 'door_4-10'):     # G of horizon_rooms_20261125/score/parent_agg.py
                ix = cells[c]
                rows.append(dict(curve=f'rooms_PP_G_{c}', seed=seed, step=st,
                                 y=2 * float(z['gnum'][ix].astype(float).sum()) / float(bk.dqq[ix].sum()), source=str(f)))
    write_csv(work / 'collected_curves.csv', rows, ['curve', 'seed', 'step', 'y', 'source'])
    print(len(rows), 'rows')


# ======================================================================= stage: fit
def fit_stage(a):
    work = Path(a.work)
    data = list(csv.DictReader(open(work / 'collected_curves.csv')))
    rng = np.random.default_rng(20261126)
    out = []
    for curve in sorted({d['curve'] for d in data}):
        rs = [d for d in data if d['curve'] == curve and int(d['step']) > 0]
        steps = sorted({int(d['step']) for d in rs})
        seeds = sorted({int(d['seed']) for d in rs})
        Y = np.full((len(seeds), len(steps)), np.nan)
        for d in rs:
            Y[seeds.index(int(d['seed'])), steps.index(int(d['step']))] = float(d['y'])
        keep = np.all(np.isfinite(Y), 0)
        steps, Y = [s for s, k in zip(steps, keep) if k], Y[:, keep]
        res, best = analyse_curve(curve, steps, Y, rng, flat_tol=a.flat_tol)
        out += res
        if curve.endswith('_rho'):       # what the original three-checkpoint design could constrain
            ix = [steps.index(s) for s in (80000, 160000, 320000)]
            res3, _ = analyse_curve(curve + '__3pts_80k_160k_320k', [steps[i] for i in ix], Y[:, ix], rng, flat_tol=a.flat_tol)
            out += res3
        print(curve, 'n_seeds', len(seeds), 'n_checkpoints', len(steps), 'best', best, flush=True)
    if a.synthetic:
        out += list(csv.DictReader(open(a.synthetic)))
    write_csv(Path(a.out), out)


# ======================================================================= stage: drift
def lin_cka(X, Y):
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    return float(np.linalg.norm(X.T @ Y) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


def procrustes(X, Y):
    """Orthogonal Procrustes on centred states, min over orthogonal Q of ||X Q - Y||_F.
    Returns (distance / ||Y||_F, distance after scaling both to unit Frobenius norm; range 0 to sqrt 2)."""
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    s = np.linalg.svd(X.T @ Y, compute_uv=False)
    nx2, ny2 = (X ** 2).sum(), (Y ** 2).sum()
    raw = float(np.sqrt(max(nx2 + ny2 - 2 * s.sum(), 0) / ny2))
    unit = float(np.sqrt(max(2 - 2 * s.sum() / np.sqrt(nx2 * ny2), 0)))
    return raw, unit


def hidden_states(core, w, lay, sigma, seed, n_paths=200):
    """Fixed probe set: held-out paths 0..199 of the world (bridge.paths, HELDOUT_STREAM), 200 steps; the same initial-state
    noise stream (seed + 7, as latch.py) for every checkpoint of a network."""
    import torch
    from project7_retention.analysis.weights import latch as lt
    H = core.rnn.cell.hidden_size
    gen = torch.Generator().manual_seed(seed + 7)
    _, _, xo, xa = lt.inputs(w, lay, 0, n_paths)
    h0 = torch.rand(n_paths, H, generator=gen) * sigma
    with torch.no_grad():
        Hc = core._forward_main_trajectory(torch.from_numpy(xo), torch.from_numpy(xa), state=h0)
    return Hc.reshape(-1, H).numpy().astype(np.float32)


def _ckpts(d, lo=-1, hi=10 ** 9):
    return {int(p.stem.split('_')[1]): p for p in Path(d).glob('ckpt_[0-9]*.pt') if lo < int(p.stem.split('_')[1]) <= hi}


def y3_checkpoints(world, seed):
    ck = _ckpts(PARENT_Y3[world] / f'seed_{seed}')
    ck.update(_ckpts(CONT_ROOT / CONT_Y3[(world, seed)] / f'seed_{seed}', lo=80000))
    return dict(sorted(ck.items()))


def pp_checkpoints(seed):
    ck = _ckpts(HOR_K20 / f'seed_{seed}')                 # phase 1, 0 to 80,000
    ck.update(_ckpts(PP_DIR / f'seed_{seed}', lo=80000, hi=160000))     # phase 2 (fresh optimiser), 80,000 to 160,000
    return dict(sorted(ck.items()))


def drift(a):
    import torch
    torch.set_num_threads(4)
    from project7_retention.analysis import retention_l4 as r4
    from project7_retention.analysis import symmetry_part1 as sp
    from project7_retention.analysis.weights import latch as lt
    rows = []
    jobs = [(w, s, y3_checkpoints(w, s)) for w in PARENT_Y3 for s in SEEDS_Y3] + [('rooms_translation_PP_k20', s, pp_checkpoints(s)) for s in SEEDS_PP]
    for tag, seed, cks in jobs:
        wtag = 'rooms_translation' if tag.startswith('rooms') else tag
        tw, w, latent, lay, exp = lt.world_of(wtag)
        prev, prev_step = None, None
        for st, p in cks.items():
            if wtag == 'rooms_translation':
                core, sd, kind, ck = r4.model_and_inputs(str(p), w)
                sigma = float(json.loads((p.parent / 'config.json').read_text())['hidden_init_sigma'])
                del ck
            else:
                core, cfg = sp.load_network(p.parent, str(st))
                assert cfg['spec_hash'] == tw.spec_hash()
                sigma = float(core.rnn.hidden_init_sigma)
            core.eval()
            h = hidden_states(core, w, lay, sigma, seed)
            if prev is not None:
                x, y = prev.astype(np.float64), h.astype(np.float64)
                cka = lin_cka(x, y)
                praw, punit = procrustes(x, y)
                d = st - prev_step
                rows.append(dict(network=tag, seed=seed, step_from=prev_step, step_to=st, delta_updates=d, cka=cka, one_minus_cka=1 - cka,
                                 procrustes_rel=praw, procrustes_unit=punit, one_minus_cka_per_10k=(1 - cka) / d * 1e4,
                                 procrustes_unit_per_10k=punit / d * 1e4, n_states=h.shape[0]))
                print(tag, seed, prev_step, st, 'cka %.5f' % cka, flush=True)
            prev, prev_step = h, st
            del core
    write_csv(Path(a.out), rows, list(rows[0]))


def drift_summary(a):
    """Reads the interval table written by `drift` and writes representation_drift.csv: the interval rows (row_type interval) plus one
    summary row per network and seed (row_type summary). Summary: the 1 - CKA per 10,000 updates of the last interval (step_from, step_to),
    the ratio of that rate to the rate of the interval before it, and the slope of log rate against log interval midpoint over the late
    intervals (at least 5,000 updates long; Y3 from step 30,000; rooms PP only after the restart at 80,000, which resets the optimiser).
    A negative slope and a ratio below 1 mean that drift is still falling."""
    raw = list(csv.DictReader(open(a.raw)))
    out = [dict(d, row_type='interval') for d in raw]
    for net, seed in sorted({(d['network'], d['seed']) for d in raw}):
        rs = sorted((d for d in raw if d['network'] == net and d['seed'] == seed), key=lambda d: int(d['step_to']))
        lo = 80000 if net.startswith('rooms') else 30000
        late = [d for d in rs if int(d['step_from']) >= lo and int(d['delta_updates']) >= 5000]
        x = np.log([(int(d['step_from']) + int(d['step_to'])) / 2 for d in late])
        y = np.log([float(d['one_minus_cka_per_10k']) for d in late])
        slope = float(np.polyfit(x, y, 1)[0]) if len(late) >= 3 else float('nan')
        last, prev = late[-1], late[-2]
        out.append(dict(network=net, seed=seed, step_from=last['step_from'], step_to=last['step_to'], delta_updates=last['delta_updates'],
                        cka=last['cka'], one_minus_cka=last['one_minus_cka'], procrustes_rel=last['procrustes_rel'],
                        procrustes_unit=last['procrustes_unit'], one_minus_cka_per_10k=last['one_minus_cka_per_10k'],
                        procrustes_unit_per_10k=last['procrustes_unit_per_10k'], n_states=last['n_states'], row_type='summary',
                        prev_interval=f"{prev['step_from']}-{prev['step_to']}",
                        prev_one_minus_cka_per_10k=prev['one_minus_cka_per_10k'], ratio_last_over_prev=float(last['one_minus_cka_per_10k']) / float(prev['one_minus_cka_per_10k']),
                        prev_procrustes_unit_per_10k=prev['procrustes_unit_per_10k'], ratio_procrustes_last_over_prev=float(last['procrustes_unit_per_10k']) / float(prev['procrustes_unit_per_10k']),
                        loglog_slope_one_minus_cka=slope, n_intervals_in_slope=len(late)))
    fields = ['row_type'] + list(raw[0]) + ['prev_interval', 'prev_one_minus_cka_per_10k', 'ratio_last_over_prev', 'prev_procrustes_unit_per_10k',
                                           'ratio_procrustes_last_over_prev', 'loglog_slope_one_minus_cka', 'n_intervals_in_slope']
    fields = list(dict.fromkeys(fields))
    write_csv(Path(a.out), out, fields)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=('synthetic', 'score-rho', 'score-g', 'collect', 'fit', 'drift', 'drift-summary'))
    ap.add_argument('--raw', help='drift-summary: interval table written by the drift stage')
    ap.add_argument('--work', default=str(HOME / 'symm/curves_20261126'))
    ap.add_argument('--out')
    ap.add_argument('--synthetic', help='fit: CSV written by the synthetic stage, appended to the output')
    ap.add_argument('--reps', type=int, default=100)
    ap.add_argument('--flat-tol', type=float, default=0.03, help='a curve whose largest |y| is below this is at noise level')
    ap.add_argument('--identity-check', action='store_true', help='score-g: score only ckpt_80000 of seed 20 to compare with the existing T-A score')
    a = ap.parse_args()
    {'synthetic': synthetic, 'score-rho': score_rho, 'score-g': score_g, 'collect': collect, 'fit': fit_stage, 'drift': drift,
     'drift-summary': drift_summary}[a.stage](a)


if __name__ == '__main__':
    main()
