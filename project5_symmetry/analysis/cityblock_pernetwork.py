"""Per-network correlation of directional indices between fields of one unit, city-block maze.

Input: Report/data/cityblock.csv, one row per field: seed (network), unit, orient (H or V alley), di
(directional index of the field along its alley). For each network, every pair of fields of the same
unit is formed in both orders (so the correlation does not depend on an arbitrary order), and the
Pearson r of di_i against di_j is computed separately over same-orientation and orthogonal pairs.
Output: Report/data/cityblock_pernetwork.csv (one row per network) and, printed, the means and an exact
two-sided Wilcoxon signed-rank test of same against orthogonal. Pooled same-orientation r over all
networks is printed too. Memory: < 50 MB (41,779 fields).

    python3 analysis/cityblock_pernetwork.py
"""
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / 'Report/data/cityblock.csv')
rows, pooled = [], {'same': ([], []), 'orth': ([], [])}
for seed, g in d.groupby('seed'):
    pairs = {'same': ([], []), 'orth': ([], [])}
    n_units = 0
    for _, u in g.groupby('unit'):
        if len(u) < 2:
            continue
        n_units += 1
        recs = list(zip(u['orient'], u['di']))
        for (oa, da), (ob, db) in permutations(recs, 2):
            k = 'same' if oa == ob else 'orth'
            pairs[k][0].append(da); pairs[k][1].append(db)
            pooled[k][0].append(da); pooled[k][1].append(db)
    r = {k: pearsonr(*v)[0] if len(v[0]) > 2 else np.nan for k, v in pairs.items()}
    rows.append(dict(seed=seed, n_units_multi=n_units, n_same_pairs=len(pairs['same'][0]) // 2,
                     n_orth_pairs=len(pairs['orth'][0]) // 2, r_same=r['same'], r_orth=r['orth']))
out = pd.DataFrame(rows)
out.to_csv(ROOT / 'Report/data/cityblock_pernetwork.csv', index=False)
print(out.round(3).to_string(index=False))
print('networks', len(out), 'units with >=2 fields', out.n_units_multi.sum())
print('mean r_same %.3f  mean r_orth %.3f' % (out.r_same.mean(), out.r_orth.mean()))
print('same > orth in %d of %d networks' % ((out.r_same > out.r_orth).sum(), len(out)))
print('Wilcoxon exact two-sided p = %.4g' % wilcoxon(out.r_same, out.r_orth, method='exact').pvalue)
print('pooled r_same %.3f  pooled r_orth %.3f' % (pearsonr(*pooled['same'])[0], pearsonr(*pooled['orth'])[0]))
print('unique units in file', d.groupby(['seed', 'unit']).ngroups)
