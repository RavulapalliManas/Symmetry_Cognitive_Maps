#!/usr/bin/env python3
"""Floor check of the timing instrument (registration predictions/T_timing_floor.json): does detection by the
timing decoder depend on delay when the code strength is held fixed?

Planted code. For each network of a timed world (figures 4 and 6, delay defined, registered seeds), the REAL step-0
hidden states X0 on the registered held-out paths (timing.PATHS, torch seed 0) get a planted partial copy of the
world's registered latent (repchange.EXP_LATENTS[exp][0]): x' = x + a f u_l, where l is the state's latent label, u_l a
fixed random unit vector per label value (default_rng(20261122)), a = sqrt(s tr Cov(X0)) for strength s, and f the
ramp factor. Strength per state is fixed; the latent's own time course on each path decides which label, and so
which u, a state carries.
Instrument, unchanged: repchange.distinction_measures (detect_0, detect_T, acc_TT, acc_T0, acc_00) with X0 as step 0
and the fully planted states as the end; timing.classify; acc_{T->t} with timing.fit_final_decoder and
timing.read_decoder at every checkpoint step of the network, the plant scaled by the ramp
f(t) = sigma((log10(t + 1) - MID) / WIDTH) / sigma((log10(T + 1) - MID) / WIDTH); timing.split_time.
Outcomes per network and strength: class, detect_T, split time (acquired only).

CLI: timing_floor.py run --manifest M --figure fig4 [--experiment ...] --out DIR    (one JSON line per network)
     timing_floor.py table --rows DIR --out FILE.json                               (bars and verdict)
Peak memory: Y3 400 x 195 x 500 x 4 bytes per array (156 MB), three arrays, class sums in 20,000-row chunks:
under 1 GB. 4 BLAS threads, nice 19, under guarded_run.sh.
"""
from __future__ import annotations

import argparse
import json
import math
import resource
import time
from pathlib import Path

import numpy as np

from project7_retention.analysis.audit import repchange as rc
from project7_retention.analysis.audit import timing as tm

STRENGTHS = (0.001, 0.003, 0.01, 0.03)
INNER = (0.003, 0.01)                 # the "middle" strengths for the never-rate bar
MID, WIDTH = 3.0, 0.5
SEED = 20261122
TAU_BOUND = 0.3
NEVER_RANGE = 0.10


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def ramp(steps, n_end):
    end = sigmoid((math.log10(n_end + 1) - MID) / WIDTH)
    return [sigmoid((math.log10(s + 1) - MID) / WIDTH) / end for s in steps]


def plant_vectors(n_labels, units, seed=SEED):
    U = np.random.default_rng(seed).standard_normal((n_labels, units))
    return (U / np.linalg.norm(U, axis=1, keepdims=True)).astype(np.float32)


def run_planted(X0, lab, cls, g, path, nc, steps, n_end, strengths=STRENGTHS, seed=SEED) -> dict:
    """Instrument outcomes for each strength on base states X0 (n, units) with per-sample latent labels lab."""
    U = plant_vectors(int(lab.max()) + 1, X0.shape[1], seed)
    tot = float(X0.astype(np.float64).var(0).sum())
    fs = ramp(steps, n_end)
    half = path % 2 == 0
    out = {}
    for s in strengths:
        a = np.float32(math.sqrt(s * tot))
        P = a * U[lab]
        XT = X0 + P
        m = rc.distinction_measures(X0, XT, cls, g, path, nc)
        r = dict(**{k: m.get(k) for k in ('detect_0', 'detect_T', 'acc_TT', 'acc_T0', 'acc_00', 'chance', 'n_classes')})
        r['class'] = tm.classify(m) if m.get('n_classes', 0) >= 2 else 'never'
        r['split'] = float('nan')
        if r['class'] == 'acquired':
            keep = rc.kept_classes(cls, g, half, nc)
            dec = tm.fit_final_decoder(XT, cls, g, keep, half)
            acc = [tm.read_decoder(dec, X0 + np.float32(f) * P, cls, g, keep, ~half) for f in fs]
            r['split'], r['falls'] = tm.split_time(steps, acc, m['acc_T0'], m['acc_TT'], n_end)
            r['acc_curve'] = acc
        out[str(s)] = r
        del XT, P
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
    S = st[:, :Tl]
    cls_state, g, nc = rc.latent_arrays(world, lat, S)
    lab = np.asarray(world.latents[lat.split(':')[0]].label)[S].ravel()
    X0 = H0.reshape(-1, H0.shape[-1])
    steps = tm.ckpt_steps(run)
    res = run_planted(X0, lab, cls_state.ravel(), g, np.repeat(np.arange(n), Tl), nc, steps, int(row['n_steps']))
    return dict(figure=row['figure'], experiment=exp, world=row['world'], seed=int(row['seed']), run=str(run),
                n_steps=int(row['n_steps']), latent=lat, strengths=res)


def stage_run(a):
    P = tm.predictors()
    rows = [r for r in tm.rows_for(a.manifest, a.figure, a.experiment) if P.get(r['world'], {}).get('delay') is not None]
    a.out.mkdir(parents=True, exist_ok=True)
    target = a.out / f"floor_{a.figure}{'_' + '_'.join(a.experiment) if a.experiment else ''}.jsonl"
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


def tau_ci(x, y, n_boot=5000, seed=1):
    from scipy.stats import kendalltau
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(np.unique(y)) < 2:
        return dict(tau=None, ci95=None, note='detection identical in every world: no trend')
    t = float(kendalltau(x, y)[0])
    rng = np.random.default_rng(seed)
    b = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        if len(np.unique(x[i])) > 1 and len(np.unique(y[i])) > 1:
            b.append(kendalltau(x[i], y[i])[0])
    return dict(tau=t, ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], n_boot=len(b))


def stage_table(a):
    import glob
    if a.out.exists():
        raise FileExistsError(a.out)
    rows = [json.loads(l) for f in sorted(glob.glob(str(a.rows / 'floor_*.jsonl'))) for l in open(f)]
    P = tm.predictors()
    worlds = sorted({r['world'] for r in rows})
    ld = {w: tm.scale('delay', P[w]['delay']) for w in worlds}
    order = sorted(worlds, key=lambda w: ld[w])
    terc = {w: min(2, 3 * order.index(w) // len(order)) for w in worlds}
    res = dict(n_networks=len(rows), n_worlds=len(worlds), strengths={}, verdict={})
    ok = True
    for s in map(str, STRENGTHS):
        per = {}
        for w in worlds:
            rs = [r['strengths'][s] for r in rows if r['world'] == w]
            per[w] = dict(n=len(rs), acquired=float(np.mean([x['class'] == 'acquired' for x in rs])),
                          never=float(np.mean([x['class'] == 'never' for x in rs])),
                          present=float(np.mean([x['class'] == 'present_at_start' for x in rs])),
                          detect_T=float(np.mean([bool(x['detect_T']) for x in rs])),
                          split_median=float(np.nanmedian([x['split'] for x in rs])) if any(x['split'] == x['split'] for x in rs) else None,
                          delay=P[w]['delay'], tercile=terc[w])
        tc = tau_ci([ld[w] for w in worlds], [per[w]['acquired'] for w in worlds])
        td = tau_ci([ld[w] for w in worlds], [per[w]['detect_T'] for w in worlds])
        bytt = {k: dict(acquired=float(np.mean([per[w]['acquired'] for w in worlds if terc[w] == k])),
                        never=float(np.mean([per[w]['never'] for w in worlds if terc[w] == k])),
                        detect_T=float(np.mean([per[w]['detect_T'] for w in worlds if terc[w] == k])),
                        n_worlds=sum(terc[w] == k for w in worlds)) for k in range(3)}
        nev = [bytt[k]['never'] for k in range(3)]
        tau_pass = tc['ci95'] is None or (tc['ci95'][0] > -TAU_BOUND and tc['ci95'][1] < TAU_BOUND)
        parent_bar = tc['ci95'] is None or tc['ci95'][1] < TAU_BOUND
        never_pass = (max(nev) - min(nev) <= NEVER_RANGE) if float(s) in INNER else None
        ok = ok and tau_pass and (never_pass is not False)
        split_tau = tau_ci([ld[w] for w in worlds if per[w]['split_median'] is not None],
                           [per[w]['split_median'] for w in worlds if per[w]['split_median'] is not None])
        res['strengths'][s] = dict(per_world=per, by_tercile=bytt, tau_acquired=tc, tau_detect_T=td,
                                   tau_two_sided_pass=tau_pass, parent_upper_bound_pass=parent_bar,
                                   never_range=max(nev) - min(nev), never_range_pass=never_pass,
                                   split_median_vs_delay=split_tau)
    res['verdict'] = 'PASS' if ok else 'FAIL'
    with open(a.out, 'x') as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps({s: dict(tau=v['tau_acquired'], never_by_tercile=[v['by_tercile'][k]['never'] for k in range(3)],
                              acquired_by_tercile=[v['by_tercile'][k]['acquired'] for k in range(3)])
                      for s, v in res['strengths'].items()}, default=float), res['verdict'])


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='stage', required=True)
    s = sub.add_parser('run')
    s.add_argument('--manifest', type=Path, required=True)
    s.add_argument('--figure', required=True)
    s.add_argument('--experiment', nargs='*', default=None)
    s.add_argument('--out', type=Path, required=True)
    s = sub.add_parser('table')
    s.add_argument('--rows', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    dict(run=stage_run, table=stage_table)[a.stage](a)


if __name__ == '__main__':
    main()
