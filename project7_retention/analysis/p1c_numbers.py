#!/usr/bin/env python3
"""Numbers for the P1c paragraph (retention along a path; predictions/P1c.json) and the exploratory P1c-track,
from result files only.

Inputs (copies in reports/data/p1c/; originals on cpu-angad P1c_20261120/track_exploratory/ and P1c_20261120/):
  p1c_a.csv, p1c_b.csv   the 32 C4-arena networks: registered P1c columns (identical to the first run), the
                         path-tracking control and the exploratory P1c-track columns
  p1c_rooms.csv          the 8 translated-room networks (all ineligible: no side at wake)
Output: reports/data/p1c_numbers.csv (quantity, value), read by paper/numbers/gen_macros.py.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DATA = Path(__file__).resolve().parents[1] / 'reports' / 'data'


def main():
    c = pd.concat([pd.read_csv(DATA / 'p1c' / f) for f in ('p1c_a.csv', 'p1c_b.csv')])
    r = pd.read_csv(DATA / 'p1c' / 'p1c_rooms.csv')
    e = c[c.p1c_eligible]
    s = spearmanr(e.aliasing_gap, e.p1c_lambda)
    q = dict(n_all=len(c) + len(r), n_eligible=len(e), n_rooms_eligible=int(r.p1c_eligible.sum()),
             spearman=s.statistic, p_mant=s.pvalue / 10 ** math.floor(math.log10(s.pvalue)),
             p_exp=math.floor(math.log10(s.pvalue)))
    within = {h: spearmanr(g.aliasing_gap, g.p1c_lambda) for h, g in e.groupby('hd_mode')}
    within_t = {h: spearmanr(g.aliasing_gap, g.p1ct_lambda) for h, g in e.groupby('hd_mode')}
    q |= dict(within_min=min(v.statistic for v in within.values()), within_max=max(v.statistic for v in within.values()),
              within_p_min=min(v.pvalue for v in within.values()),
              track_within_min=min(v.statistic for v in within_t.values()),
              track_within_max=max(v.statistic for v in within_t.values()),
              track_within_p_min=min(v.pvalue for v in within_t.values()),
              n_per_encoding=int(e.groupby('hd_mode').size().min()), window=60)
    for h, g in e.groupby('hd_mode'):
        q |= {f'lambda_side_{h}': g.p1c_lambda.median(), f'lambda_track_{h}': g.p1c_lambda_track.median(),
              f'track_half_{h}': g.p1ct_half_life.median(), f'track_half_{h}_min': g.p1ct_half_life.min(),
              f'track_half_{h}_max': g.p1ct_half_life.max()}
    t = pd.DataFrame(dict(quantity=list(q), value=[float(v) for v in q.values()]))
    if not np.isfinite(t.value).all():
        raise ValueError('non-finite value')
    t.to_csv(DATA / 'p1c_numbers.csv', index=False, float_format='%.6g')
    print(t.to_string(index=False))


if __name__ == '__main__':
    main()
