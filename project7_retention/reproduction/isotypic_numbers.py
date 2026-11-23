#!/usr/bin/env python3
"""The manuscript's isotypic numbers from the two per-network tables (old: Report/data; new: recount).

    python -m project7_retention.reproduction.isotypic_numbers --symmetry CSV --hd CSV [--out JSON]

From the 17-network sweep (isotypic_symmetry.csv; full heading, k = 5, final checkpoints):
  RA C1 against C2: exact two-sided Mann-Whitney U and p (n = 5 and 5); odd power, the same test;
  RA mean per arena (S1, S2, S4).
From the 112-network sweep (isotypic_hd.csv):
  odd drop per arena = mean odd(parity) - mean odd(axis) (the manuscript's "flip" is parity);
  ratio = drop(C1) / drop(C4) (the "85% of the C4-sized effect");
  C1: odd(parity) against odd(axis), exact two-sided Mann-Whitney U and p (n = 10 and 10).
Memory: two small tables.
"""
import argparse
import json

import pandas as pd
from scipy.stats import mannwhitneyu


def numbers(sym: pd.DataFrame, hd: pd.DataFrame) -> dict:
    s = sym[sym.hd_mode == 'full']
    out = {}
    for col in ('RA', 'odd'):
        a, b = s[s.condition == 's1'][col], s[s.condition == 's2'][col]
        t = mannwhitneyu(a, b, alternative='two-sided', method='exact')
        out[f'{col}_c1_vs_c2'] = dict(U=float(t.statistic), p=float(t.pvalue), n1=len(a), n2=len(b))
    out['RA_mean'] = {c: float(g.RA.mean()) for c, g in s.groupby('condition')}
    out['RA_n'] = {c: int(len(g)) for c, g in s.groupby('condition')}
    drop = {}
    for c, g in hd.groupby('condition'):
        drop[c] = float(g[g.hd_mode == 'parity'].odd.mean() - g[g.hd_mode == 'axis'].odd.mean())
    out['odd_drop_parity_minus_axis'] = drop
    out['ratio_c1_over_c4'] = drop['s1'] / drop['s4']
    a, b = (hd[(hd.condition == 's1') & (hd.hd_mode == m)].odd for m in ('parity', 'axis'))
    t = mannwhitneyu(a, b, alternative='two-sided', method='exact')
    out['c1_odd_parity_vs_axis'] = dict(U=float(t.statistic), p=float(t.pvalue), n1=len(a), n2=len(b))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--symmetry', required=True)
    ap.add_argument('--hd', required=True)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    res = numbers(pd.read_csv(a.symmetry), pd.read_csv(a.hd))
    print(json.dumps(res, indent=1))
    if a.out:
        with open(a.out, 'x') as f:
            json.dump(res, f, indent=1)
