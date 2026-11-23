#!/usr/bin/env python3
"""EXPLORATORY refits of the pooled Cox (parent requests, 22 November 2026, after the registered results and the floor
test). Same networks, predictors, scales, clock and robust covariance as timing.stage_test, unless named.
  peak_event   event = first checkpoint where a curve rises 0.05 above its step-0 value (linear in log10(step + 1)
               between checkpoints), censored at the end otherwise; every acquired or never network of the pooled test.
               Two curves: acc_{T->t} (the end-state decoder, the parent's definition; a code learned and then lost may
               leave no trace in it) and acc_refit(t) (the decoder refitted at each checkpoint, which can see a code
               that is later lost). The registered fit is reported beside them.
  delay_zero   (a) the pooled model with a delay-0 indicator added and log2(1 + delay) set to 0 for delay-0 worlds
               (so the delay coefficient is estimated inside the delay > 0 worlds); (b) the registered model on the
               delay > 0 worlds only.
CLI: timing_explore2.py --split FILE --traj DIR --out FILE
"""
import argparse
import csv
import glob
import json
import math
from pathlib import Path

import numpy as np

from project7_retention.analysis.audit import timing as tm


def first_rise(steps, y, bar=0.05):
    x = np.log10(np.asarray(steps, float) + 1)
    y = np.asarray(y, float)
    lvl = y[0] + bar
    up = np.flatnonzero(y >= lvl)
    if not up.size:
        return None
    i = up[0]
    xc = x[i] if i == 0 else x[i - 1] + (lvl - y[i - 1]) * (x[i] - x[i - 1]) / (y[i] - y[i - 1])
    return float(10 ** xc - 1)


def fit(data, cols):
    from statsmodels.duration.hazard_regression import PHReg
    X = np.array([[d['x'][c] for c in cols] for d in data], float)
    sd = X.std(0)
    Z = (X - X.mean(0)) / np.where(sd > 0, sd, 1)
    dur = np.log10(np.array([d['t'] for d in data]) + 1)
    ev = np.array([d['e'] for d in data], int)
    wid = {w: i for i, w in enumerate(sorted({d['world'] for d in data}))}
    f = PHReg(dur, Z, status=ev).fit(groups=np.array([wid[d['world']] for d in data]))
    ci = f.conf_int()
    return dict(n_networks=len(data), events=int(ev.sum()), n_worlds=len(wid),
                coef={c: float(f.params[i]) for i, c in enumerate(cols)},
                ci95={c: [float(ci[i][0]), float(ci[i][1])] for i, c in enumerate(cols)},
                converged=bool(np.isfinite(f.params).all()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', type=Path, required=True)
    ap.add_argument('--traj', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    P = tm.predictors()
    rows = [r for r in csv.DictReader(open(a.split)) if r['figure'] in ('fig4', 'fig6') and r['cls'] in ('acquired', 'never')
            and P[r['world']]['all_defined'] and float(r['G0']) > 0]
    traj = {}
    for f in glob.glob(str(a.traj / 'trajectory_fig[46]*.jsonl')):
        for l in open(f):
            t = json.loads(l)
            traj[(t['world'], int(t['seed']))] = t
    cols = ['bound', 'G0', 'value', 'delay']
    res = dict(label='EXPLORATORY: requested after the registered results; not registered tests', peak_event={}, delay_zero={})
    base = []
    for r in rows:
        x = tm.transform(P[r['world']], float(r['G0']))
        base.append(dict(world=r['world'], x=x, t=float(r['split']) if r['cls'] == 'acquired' else float(r['end']),
                         e=int(r['cls'] == 'acquired'), seed=int(r['seed']), end=float(r['end'])))
    res['peak_event']['registered'] = fit(base, cols)
    for curve in ('acc_Tt', 'acc_refit'):
        d2, missing = [], 0
        for b in base:
            t = traj.get((b['world'], b['seed']))
            if t is None or not t['steps']:
                missing += 1
                continue
            tt = first_rise(t['steps'], t[curve])
            d2.append(dict(b, t=tt if tt is not None else b['end'], e=int(tt is not None)))
        res['peak_event'][curve] = dict(fit(d2, cols), networks_without_curve=missing,
                                        events_vs_registered=f"{sum(x['e'] for x in d2)} against {sum(x['e'] for x in base)}")
    d0 = []
    for b in base:
        dz = P[b['world']]['delay'] == 0
        x = dict(b['x'], delay_zero=float(dz), delay=0.0 if dz else b['x']['delay'])
        d0.append(dict(b, x=x))
    res['delay_zero']['indicator_model'] = fit(d0, ['bound', 'G0', 'value', 'delay_zero', 'delay'])
    res['delay_zero']['delay_gt0_only'] = fit([b for b in base if P[b['world']]['delay'] > 0], cols)
    res['delay_zero']['n_delay_zero_networks'] = int(sum(P[b['world']]['delay'] == 0 for b in base))
    with open(a.out, 'x') as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res)[:3500])


if __name__ == '__main__':
    main()
