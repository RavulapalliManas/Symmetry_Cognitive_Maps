#!/usr/bin/env python3
"""C4R null calibration summary: how the four-room decoders read on codes with known room content.

Reads <dir>/selftest_seed_*.csv (room_decoding_block4.py --selftest --seed s; one path sample per seed).
With --steps-per-path 195 at selftest time, seed s gives exactly the states a network with seed s is
scored on; without it (200 states per path) the sample differs slightly (~200 vs ~206 paths). Writes <dir>/null_summary.csv: per code and
metric, mean, SD, min, max over seeds and the fraction within 0.25 +- 0.02. Then applies the declared
C4R rule (PREDICTIONS.txt) to synthetic "ensembles" of 8 seeds:
  network seeds    seeds 20-27 (the networks' path samples when run with --steps-per-path 195)
  random subsets   n_sub random 8-subsets of all seeds (rng 0); subsets overlap, so this is indicative
Rule: SUPPORTS if |mean - 0.25| <= 0.01 and two-sided Wilcoxon vs 0.25 p > 0.05; AGAINST if mean >= 0.26
and 8/8 above 0.25; else INCONCLUSIVE.
Peak memory: a few MB.
usage: c4r_null_summary.py --dir ~/symm/results/checks/c4r/null_calib
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

METRICS = ('gen', 'seen', 'path_logit', 'path_knn', 'block_logit',
           'path_logit_dwell_0_2', 'path_logit_dwell_3_9', 'path_logit_dwell_10_99')


def rule(x):
    m, p = x.mean(), wilcoxon(x - 0.25).pvalue
    if abs(m - 0.25) <= 0.01 and p > 0.05:
        return 'SUPPORTS'
    if m >= 0.26 and (x > 0.25).all():
        return 'AGAINST'
    return 'INCONCLUSIVE'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--n-sub', type=int, default=2000)
    a = ap.parse_args()
    d = Path(a.dir)
    t = pd.concat([pd.read_csv(p) for p in sorted(d.glob('selftest_seed_*.csv'))], ignore_index=True)
    rows = []
    for code, g in t.groupby('code'):
        for k in METRICS:
            x = g[k].to_numpy(float)
            rows.append({'code': code, 'metric': k, 'n_seeds': len(x), 'mean': round(x.mean(), 4),
                         'sd': round(x.std(ddof=1), 4), 'min': round(x.min(), 4), 'max': round(x.max(), 4),
                         'frac_within_0.25+-0.02': round(float(np.mean(np.abs(x - 0.25) <= 0.02)), 4)})
    s = pd.DataFrame(rows)
    s.to_csv(d / 'null_summary.csv', index=False)
    print(s.to_string(index=False))

    rng = np.random.default_rng(0)
    out = []
    for code in ('memoryless', 'path_id'):
        g = t[t.code == code].set_index('seed')
        x = g.loc[list(range(20, 28)), 'path_logit'].to_numpy(float)
        print(f'\n{code} on the network seeds 20-27: path_logit mean {x.mean():.4f} [{x.min():.4f}, {x.max():.4f}], '
              f'Wilcoxon p {wilcoxon(x - 0.25).pvalue:.4g}, rule -> {rule(x)}')
        allx = g['path_logit'].to_numpy(float)
        v = pd.Series([rule(allx[rng.choice(len(allx), 8, replace=False)]) for _ in range(a.n_sub)])
        fr = v.value_counts(normalize=True).round(4).to_dict()
        print(f'{code}, {a.n_sub} random 8-subsets of {len(allx)} seeds: {fr}')
        out.append({'code': code, 'seeds_20_27_mean': round(x.mean(), 4),
                    'seeds_20_27_wilcoxon_p': float(wilcoxon(x - 0.25).pvalue), 'seeds_20_27_rule': rule(x),
                    **{f'subsets_frac_{k}': fr.get(k, 0.0) for k in ('SUPPORTS', 'AGAINST', 'INCONCLUSIVE')}})
    pd.DataFrame(out).to_csv(d / 'null_rule.csv', index=False)


if __name__ == '__main__':
    main()
