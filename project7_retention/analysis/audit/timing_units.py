#!/usr/bin/env python3
"""EXPLORATORY (parent request, 22 November 2026, after the registered tests): the pooled Cox value and delay
coefficients of test.json in natural units, and one refit with delay on a linear scale.
  units   test.json coefficients are per SD of the standardised predictors (timing.stage_test: network rows of the
          pooled test, population SD). Per log10 value: beta_v / SD(log10 value). Delay: per unit of log2(1 + delay)
          beta_d / SD(log2(1 + delay)) (one doubling of 1 + delay); per delay step at delay d: that value divided by
          (1 + d) ln 2, reported at the quartiles of delay over the pooled networks. Hazard ratios exp(.) beside.
          The SDs are recomputed from the same rows as stage_test; the coefficients are read from test.json.
  refit   the registered model refitted (same data; for its log partial likelihood) and the model with delay linear
          (standardised delay steps) in place of log2(1 + delay); AIC = -2 llf + 2 x 4 for each.
CLI: timing_units.py --split FILE --test FILE --out FILE
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from project7_retention.analysis.audit import timing as tm


def main():
    from statsmodels.duration.hazard_regression import PHReg
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', type=Path, required=True)
    ap.add_argument('--test', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    rows = list(csv.DictReader(open(a.split)))
    P = tm.predictors()
    data = [r for r in rows if r['figure'] in ('fig4', 'fig6') and r['cls'] in ('acquired', 'never')
            and P[r['world']]['all_defined'] and float(r['G0']) > 0]
    tr = [tm.transform(P[r['world']], float(r['G0'])) for r in data]
    X = np.array([[t[k] for k in ('bound', 'G0', 'value', 'delay')] for t in tr])
    sd = X.std(0)
    test = json.load(open(a.test))['pooled']
    beta = dict(zip(test['order'], test['coef']))
    ci = dict(zip(test['order'], test['ci95']))
    delays = np.array([P[r['world']]['delay'] for r in data], float)
    q = np.percentile(delays, [25, 50, 75])
    per_log2 = beta['delay'] / sd[3]
    per_log2_ci = [c / sd[3] for c in ci['delay']]
    units = dict(
        n_networks=len(data), sd_log10_value=float(sd[2]), sd_log2_delay=float(sd[3]),
        value_per_log10=dict(coef=beta['value'] / sd[2], ci95=[c / sd[2] for c in ci['value']],
                             hazard_ratio=math.exp(beta['value'] / sd[2])),
        delay_per_doubling_of_1_plus_delay=dict(coef=per_log2, ci95=per_log2_ci, hazard_ratio=math.exp(per_log2)),
        delay_per_step={f'at_delay_{d:.2f}': dict(coef=per_log2 / ((1 + d) * math.log(2)),
                                                  ci95=[c / ((1 + d) * math.log(2)) for c in per_log2_ci],
                                                  hazard_ratio=math.exp(per_log2 / ((1 + d) * math.log(2))))
                        for d in q},
        delay_quartiles=q.tolist())
    dur = np.log10(np.array([float(r['split']) if r['cls'] == 'acquired' else float(r['end']) for r in data]) + 1)
    ev = np.array([r['cls'] == 'acquired' for r in data], int)
    wid = {w: i for i, w in enumerate(sorted({r['world'] for r in data}))}
    grp = np.array([wid[r['world']] for r in data])
    out = dict(label='EXPLORATORY: requested after the registered results; not a registered test', units=units, refit={})
    for name, col in (('registered_log2_delay', X[:, 3]), ('linear_delay', delays)):
        Z = np.column_stack([X[:, :3], col])
        Z = (Z - Z.mean(0)) / Z.std(0)
        fit = PHReg(dur, Z, status=ev).fit(groups=grp)
        llf = float(PHReg(dur, Z, status=ev).fit().llf)
        c = fit.conf_int()
        out['refit'][name] = dict(llf=llf, aic=-2 * llf + 2 * Z.shape[1], delay_coef_per_sd=float(fit.params[3]),
                                  delay_ci95=[float(c[3][0]), float(c[3][1])],
                                  matches_test_json=bool(name != 'registered_log2_delay' or abs(fit.params[3] - beta['delay']) < 1e-6))
    out['refit']['aic_difference_linear_minus_log2'] = out['refit']['linear_delay']['aic'] - out['refit']['registered_log2_delay']['aic']
    with open(a.out, 'x') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out)[:3000])


if __name__ == '__main__':
    main()
