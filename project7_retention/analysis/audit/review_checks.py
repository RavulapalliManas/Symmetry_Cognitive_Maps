#!/usr/bin/env python3
"""EXPLORATORY checks requested by the independent review (parent, ledger "Adversarial review", 22 Nov 2026).
split_inrange: split time against log2(1 + delay) among the in-range original networks (the T_timing_endstate_cohort
  rule on the original seeds: above the S* limit and inside the pooled clean-plant reference range, timing_cohort.
  endstate_inrange; 97 networks). Timing classes and split times from timing/split.csv (acquired: event at the split;
  never: censored at the end; present_at_start excluded, as in the registered tests). Kendall tau-b of log2(1 + delay)
  against split time with never networks tied last, and among acquired networks only; 95% world-cluster bootstrap
  (5,000, seed 0). Cox PH of log10(time + 1) on log2(1 + delay) alone (no post-outcome covariate), robust SE clustered
  by world. Note: selecting on the final S* range is itself conditioning on an end-state quantity.
CLI: review_checks.py split_inrange --split FILE --strength-rows DIR --clean-rows DIR --out FILE.json
Peak memory: the rows, under 0.2 GB.
"""
import argparse
import csv
import glob
import json
import math
from pathlib import Path

import numpy as np

from project7_retention.analysis.audit import timing as tm
from project7_retention.analysis.audit import timing_cohort as tco


def inrange_runs(strength, clean):
    rows = [dict(world=r['world'], run=r['run'], seed=r['seed'], real=r['real'], planted=clean[r['run']]['planted'])
            for r in strength if r['run'] in clean]
    Pm = np.array([[tco._log(r['planted'][repr(s)]['S_star']) for s in tco.REF_STRENGTHS] for r in rows])
    m = np.nanmedian(Pm, 0)
    out = []
    for r in rows:
        y = tco._log(r['real']['S_star'])
        if not r['real']['below_limit'] and r['real']['S'] > 0 and m.min() <= y <= m.max():
            out.append((r['world'], int(r['seed'])))
    return set(out)


def tau_b(x, y):
    from scipy.stats import kendalltau
    return float(kendalltau(x, y)[0])


def split_inrange(a):
    from statsmodels.duration.hazard_regression import PHReg
    strength = [json.loads(l) for f in sorted(glob.glob(str(a.strength_rows / 'strength_*.jsonl'))) for l in open(f)]
    clean = {json.loads(l)['run']: json.loads(l) for f in glob.glob(str(a.clean_rows / 'clean_*.jsonl')) for l in open(f)}
    keep = inrange_runs(strength, clean)
    P = tm.predictors()
    sp = [r for r in csv.DictReader(open(a.split)) if (r['world'], int(r['seed'])) in keep]
    cls_counts = {c: sum(r['cls'] == c for r in sp) for c in ('acquired', 'never', 'present_at_start')}
    d = [r for r in sp if r['cls'] in ('acquired', 'never')]
    x = np.array([tm.scale('delay', P[r['world']]['delay']) for r in d])
    t = np.array([float(r['split']) if r['cls'] == 'acquired' else math.inf for r in d])
    ev = np.array([r['cls'] == 'acquired' for r in d])
    worlds = np.array([r['world'] for r in d])
    tl = np.where(np.isfinite(t), t, np.nanmax(np.where(np.isfinite(t), t, np.nan)) * 10 + 1)   # never: tied last

    def stats(idx):
        idx = np.asarray(idx)
        a_ = idx[ev[idx]]
        return (tau_b(x[idx], tl[idx]) if len(set(x[idx])) > 1 else np.nan,
                tau_b(x[a_], t[a_]) if len(a_) > 2 and len(set(x[a_])) > 1 else np.nan)
    full = stats(np.arange(len(d)))
    wl = sorted(set(worlds))
    by = {w: np.flatnonzero(worlds == w) for w in wl}
    rng = np.random.default_rng(0)
    boot = np.array([stats(np.concatenate([by[w] for w in rng.choice(wl, len(wl))])) for _ in range(5000)])
    ci = lambda c: [float(np.nanpercentile(boot[:, c], 2.5)), float(np.nanpercentile(boot[:, c], 97.5))]  # noqa: E731
    dur = np.log10(np.where(ev, t, np.array([float(r['end']) for r in d])) + 1)
    gid = {w: i for i, w in enumerate(wl)}
    f = PHReg(dur, x[:, None], status=ev.astype(int)).fit(groups=np.array([gid[w] for w in worlds]))
    cc = f.conf_int()[0]
    res = dict(label='EXPLORATORY: independent-review check; not registered', n_in_range=len(keep),
               n_in_split=len(sp), class_counts=cls_counts, n_timed=len(d), events=int(ev.sum()), n_worlds=len(wl),
               delays=sorted({float(P[w]['delay']) for w in wl}),
               tau_never_tied_last=dict(tau=full[0], ci95=ci(0)), tau_acquired_only=dict(tau=full[1], ci95=ci(1),
                                                                                         n=int(ev.sum())),
               cox_delay_only=dict(coef_per_log2_unit=float(f.params[0]), ci95=[float(cc[0]), float(cc[1])],
                                   hazard_ratio=math.exp(float(f.params[0]))),
               direction='a positive tau means later splits with longer delay; a negative Cox coefficient means a lower '
                         'acquisition hazard (slower) with longer delay')
    if a.out.exists():
        raise FileExistsError(a.out)
    with open(a.out, 'x') as fo:
        json.dump(res, fo, indent=1)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='stage', required=True)
    s = sub.add_parser('split_inrange')
    s.add_argument('--split', type=Path, required=True)
    s.add_argument('--strength-rows', type=Path, required=True)
    s.add_argument('--clean-rows', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    dict(split_inrange=split_inrange)[a.stage](a)


if __name__ == '__main__':
    main()
