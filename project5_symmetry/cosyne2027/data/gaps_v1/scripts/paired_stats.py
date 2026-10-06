#!/usr/bin/env python3
"""Paired roomaux - base_tr statistics, by seed, for every numeric column named on the command line.

Exact two-sided Wilcoxon signed-rank test (scipy, method='exact'); with n = 6 the smallest possible p is
2/64 = 0.03125. Columns with NaN in either arm drop that pair; n_pairs is counted with len().

usage: paired_stats.py IN.csv OUT.csv col [col ...]
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

src, dst, cols = sys.argv[1], sys.argv[2], sys.argv[3:]
d = pd.read_csv(src)
a = d[d.arm == 'roomaux'].set_index('seed')
b = d[d.arm == 'base_tr'].set_index('seed')
rows = []
for c in cols:
    x, y = a[c].astype(float), b[c].astype(float)
    seeds = [s for s in sorted(set(x.index) & set(y.index)) if np.isfinite(x[s]) and np.isfinite(y[s])]
    diff = np.array([x[s] - y[s] for s in seeds])
    if len(diff) and np.any(diff != 0):
        res = wilcoxon(diff, alternative='two-sided', method='exact')
        W, p = float(res.statistic), float(res.pvalue)
    else:
        W, p = np.nan, np.nan
    rows.append(dict(quantity=c, n_pairs=len(diff), mean_roomaux=float(np.mean([x[s] for s in seeds])) if seeds else np.nan,
                     mean_base_tr=float(np.mean([y[s] for s in seeds])) if seeds else np.nan,
                     mean_diff=float(diff.mean()) if len(diff) else np.nan,
                     median_diff=float(np.median(diff)) if len(diff) else np.nan,
                     min_diff=float(diff.min()) if len(diff) else np.nan, max_diff=float(diff.max()) if len(diff) else np.nan,
                     n_roomaux_greater=int((diff > 0).sum()), wilcoxon_W=W, wilcoxon_p_exact=p,
                     seeds=' '.join(map(str, seeds))))
pd.DataFrame(rows).to_csv(dst, index=False)
print(pd.DataFrame(rows).to_string())
