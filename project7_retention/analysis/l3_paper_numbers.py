#!/usr/bin/env python3
"""L3 numbers and panel draft for Part 3 of the paper (the clock result), from result files only.

Inputs (copies of the result files of record; the originals are on cpu-angad):
  reports/data/side_retention_per_network.csv   r2 record, side_retention_20261118_r2 (8 translated-room networks)
  reports/data/side_retention_curves.csv         r2 curves
  reports/data/L3_heldout_a3/                    L3_20261119/heldout_a3, derived_m4 on 10,000 held-out paths
Outputs:
  reports/data/L3_paper_numbers.csv   one row per quantity: median, min, max over networks, n (read by
                                      paper/numbers/gen_macros.py)
  reports/figures/L3_panel_clocks.png panel draft: retention against the two clocks; a network enters a bin
                                      only with at least MIN_SPLIT = 200 scored states (the count rule)

    python project7_retention/analysis/l3_paper_numbers.py
"""
from __future__ import annotations

import glob
from pathlib import Path

import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
DATA = ROOT / 'reports' / 'data'


def quantities():
    """dict name -> (per-network values, description)."""
    r2 = pd.read_csv(DATA / 'side_retention_per_network.csv')
    a3 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(DATA / 'L3_heldout_a3' / '*_summary.csv')))])
    a3 = a3[(a3.latent == 'derived_m4') & (a3.lag_def == 'amendment3_secondary')]
    if a3.seed.nunique() != len(a3):
        raise ValueError('more than one amendment-3 secondary row per network')
    later = r2.n_twoclock_later_view / (r2.n_twoclock_later_view + r2.n_twoclock_no_later_view)
    return {
        'half_room_paper_clock': (r2.half_room_old, 'room half-life, paper clock (r2)'),
        'half_side_secondary': (r2.half_side_discriminating_all, 'side half-life, last distinguishing view'),
        'half_side_primary': (r2.half_side_moved_all, 'side half-life, last belief update'),
        'ratio_side_primary_secondary': (r2.half_side_moved_all / r2.half_side_discriminating_all,
                                         'side half-life ratio, primary over secondary (per network)'),
        'frac_primary_later_view': (later, 'fraction of primary-clock steps with a distinguishing view after '
                                           'the last belief update'),
        'half_side_primary_no_later_view': (r2.half_twoclock_no_later_view,
                                            'side primary half-life on steps without a later distinguishing view'),
        'half_derived_m4_secondary': (a3.half_life, 'derived_m4 half-life, amendment-3 secondary lag, '
                                                    '10,000 held-out paths'),
    }


def table():
    rows = []
    for k, (v, desc) in quantities().items():
        v = np.asarray(v, float)
        if not np.isfinite(v).all():
            raise ValueError(f'{k}: non-finite value')
        rows.append(dict(quantity=k, median=np.median(v), min=v.min(), max=v.max(), n=len(v), description=desc))
    return pd.DataFrame(rows)


def panel(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    c = pd.read_csv(DATA / 'side_retention_curves.csv')
    from project7_retention.analysis.side_retention import MIN_SPLIT       # the count rule: 200 states per bin
    c = c[(c.label == 'side') & (c.cells == 'all') & (c.n_scored >= MIN_SPLIT)]
    a3 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(DATA / 'L3_heldout_a3' / '*_s2?.csv')))])
    a3 = a3[(a3.lag_def == 'amendment3_secondary') & (a3.n_scored >= MIN_SPLIT) & (a3.hi <= 64)]
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    for (clock, lab, col), d in ((('lag_discriminating', 'side, last distinguishing view', '#1f77b4'),
                                  c[c.clock == 'lag_discriminating']),
                                 (('lag_moved', 'side, last belief update', '#d62728'), c[c.clock == 'lag_moved'])):
        m = d.groupby('lo').agg(x=('lag_mean', 'median'), y=('rho_net_logit', 'median')).dropna()
        ax.plot(m.x, m.y, '-o', ms=3, c=col, label=lab)
    m = a3.groupby('lo').agg(x=('lag_mean', 'median'), y=('rho_net_logit', 'median')).dropna()
    ax.plot(m.x, m.y, '--s', ms=3, c='#1f77b4', alpha=.6, label='derived_m4, last distinguishing view')
    ax.axhline(0.5, c='k', lw=.5, ls=':')
    ax.set_xscale('symlog', linthresh=10)
    ax.set_xlabel('steps since the event (median of bin)')
    ax.set_ylabel('retention rho (median over 8 networks)')
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)


def main():
    t = table()
    out = DATA / 'L3_paper_numbers.csv'
    t.to_csv(out, index=False, float_format='%.6g')
    print(t.to_string(index=False))
    panel(ROOT / 'reports' / 'figures' / 'L3_panel_clocks.png')


if __name__ == '__main__':
    main()
