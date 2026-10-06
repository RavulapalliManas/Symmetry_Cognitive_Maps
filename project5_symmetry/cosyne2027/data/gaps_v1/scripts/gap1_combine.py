#!/usr/bin/env python3
"""Concatenate gap1_parts/{arm}_s{seed}_summary.csv and _curve.csv into one table each (12 networks expected).
Episodes to criterion that never reached criterion are censored: written as max_eps + 1 = 1001 in the *_cens
columns (for the paired test) and left empty in the raw columns."""
import glob
from pathlib import Path

import pandas as pd

D = Path.home() / 'symm/results/cosyne_gaps_v1'
s = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(D / 'gap1_parts/*_s2?_summary.csv')))], ignore_index=True)
c = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(D / 'gap1_parts/*_s2?_curve.csv')))], ignore_index=True)
assert len(s) == 12 and sorted(s.arm.unique()) == ['base_tr', 'roomaux'], (len(s), s.arm.unique())
for k in [x for x in s.columns if x.startswith('eps_to_crit_')]:
    s[k + '_cens'] = s[k].fillna(1001)
for p, df in (('gap1_td_per_network.csv', s), ('gap1_td_curves.csv', c)):
    if (D / p).exists():
        raise SystemExit(f'{p} exists')
    df.to_csv(D / p, index=False)
print(len(s), 'networks;', len(c), 'curve rows')
