#!/usr/bin/env python3
"""Figure 4 (across the senses) from the scores of senses_retention.py. Reads only; draws one PNG.

usage: senses_figure4.py --out DIR --png PATH [--untrained-only]
  DIR holds scores/*.json (senses_retention.py score) and figure4_stats.json (senses_retention.py aggregate).

Panels (predictions/Y3_analysis_1.json, display):
  a  the design: oracle bound against oracle delay for every world (no network).
  b  centre: dq = q(trained) - q(untrained, same seed) against oracle delay, every sense pooled (Y3, Y3b2, S2):
     mean over seeds with the 95% t-interval, V5 beside each point, vision hollow and marked confounded, zero-value
     worlds (no payoff onset) at the right in a column "no payoff" (over all steps), the pooled slope and interval.
  c  Y3b2, matched scored bound: dq per seed (thin) and mean (thick); the concordance on the determined pairs.
  d  raw q: trained (colour) and untrained (grey), the quotient the map starts from.
With --untrained-only the panels show the untrained networks in place of trained ones (a dry run of the code).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project7_retention.analysis import senses_retention as sr  # noqa: E402

COL = dict(floor='tab:olive', odour='tab:purple', wall='tab:brown', vision='tab:blue', selfmotion='tab:gray',
           symmetric='black', touch='tab:orange')
MARK = dict(Y3='o', Y3b='s', S2='^')
NO_PAYOFF_X = 7.0          # log2(1 + delay) column for zero-value worlds


def world_means(df, y):
    from project7_retention.analysis.retention_l4 import _t_interval
    rows = []
    for (exp, world), g in df.groupby(['exp', 'world']):
        m, lo, hi = _t_interval(g[y].values)
        rows.append(dict(exp=exp, world=world, sense=g['sense'].iloc[0], delay=g['delay'].iloc[0],
                         logd=g['logd'].iloc[0], bound=g['bound'].iloc[0], V5=g['V5'].iloc[0], m=m, lo=lo, hi=hi,
                         n=int(np.isfinite(g[y]).sum())))
    import pandas as pd
    return pd.DataFrame(rows)


def main(argv=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--png', required=True)
    ap.add_argument('--untrained-only', action='store_true')
    a = ap.parse_args(argv)
    png = Path(a.png)
    if png.exists():
        raise FileExistsError(png)
    df = sr.table(a.out)
    if a.untrained_only:
        main_df = df[df['untrained']].assign(dq=lambda x: x['q'])
    else:
        main_df = sr.with_delta(df)
    base_df = df[df['untrained']]
    MARK.setdefault('Y3b2', 'D')
    fig, ax = plt.subplots(2, 2, figsize=(14, 11))
    label = 'untrained (dry run)' if a.untrained_only else 'trained, 80,000 updates'
    # a: the design
    for exp in ('Y3', 'Y3b2', 'S2'):
        w = df[(df['exp'] == exp)].drop_duplicates('world')
        x = np.where(np.isfinite(w['logd']), w['logd'], NO_PAYOFF_X)
        ax[0, 0].scatter(x, w['bound'], c=[COL.get(s, 'k') for s in w['sense']], marker=MARK[exp])
    ax[0, 0].set_title('a  design: oracle bound against oracle delay', loc='left')
    ax[0, 0].set_ylabel('oracle bound on the break')
    # b and d: pooled measure
    for panel, y, sets in ((ax[0, 1], 'dq', (('main', main_df, 1.0),)),
                           (ax[1, 1], 'q', (('main', main_df, 1.0), ('base', base_df, 0.35)))):
        for where, d, alpha in sets:
            if where == 'base' and a.untrained_only:
                continue
            d = d[d['exp'].isin(['Y3', 'Y3b2', 'S2'])]
            sc = d[(d['where'] == 'at_scored') & np.isfinite(d['logd'])]
            zv = d[(d['where'] == 'all_steps') & ~np.isfinite(d['logd'])]
            for part, xcol in ((world_means(sc, y), 'logd'), (world_means(zv, y), None)):
                for _, r in part.iterrows():
                    x = r['logd'] if xcol else NO_PAYOFF_X
                    conf = 'vision' in r['world'] and r['exp'] != 'S2'
                    c = COL.get(r['sense'], 'k') if where == 'main' else 'grey'
                    panel.errorbar(x, r['m'], yerr=[[r['m'] - r['lo']], [r['hi'] - r['m']]] if np.isfinite(r['lo']) else None,
                                   fmt=MARK[r['exp']], color=c, mfc='none' if conf else c, alpha=alpha, ms=7, capsize=2)
                    if where == 'main' and y == 'dq' and np.isfinite(r['m']):
                        panel.annotate(f"V5 {r['V5']:.1e}" + (' (confounded)' if conf else ''), (x, r['m']),
                                       textcoords='offset points', xytext=(5, 3), fontsize=6, color=c)
        panel.axvline(NO_PAYOFF_X - 0.5, color='grey', lw=0.5, ls=':')
        panel.set_ylabel({'dq': 'dq: share of the break kept, gained by learning', 'q': 'q = (R - c) / (B - c)'}[y])
    stats_f = Path(a.out) / ('figure4_stats_untrained.json' if a.untrained_only else 'figure4_stats.json')
    st = json.loads(stats_f.read_text()) if stats_f.exists() else {}
    e = st.get('pooled_slope') or {}
    if e.get('slope') is not None and np.isfinite(e['slope']):
        ax[0, 1].text(0.02, 0.02, f"pooled slope per doubling of 1 + delay: {e['slope']:.3f} "
                      f"[{e['ci95'][0]:.3f}, {e['ci95'][1]:.3f}], n = {e['n_seeds']} seeds", transform=ax[0, 1].transAxes,
                      fontsize=8)
    ax[0, 1].set_title(f'b  centre: the break kept against its delay, every sense ({label}; grey: untrained)', loc='left',
                       fontsize=9)
    ax[1, 1].set_title('d  raw q: trained (colour), untrained (grey): the quotient the map starts from', loc='left', fontsize=9)
    # c: Y3b2
    yb = main_df[(main_df['exp'] == 'Y3b2') & (main_df['where'] == 'at_scored')]
    for s, g in yb.groupby('seed'):
        g = g.sort_values('logd')
        ax[1, 0].plot(g['logd'], g['dq'], color='grey', lw=0.7)
    wm = world_means(yb, 'dq').sort_values('logd') if len(yb) else None
    if wm is not None and len(wm):
        ax[1, 0].plot(wm['logd'], wm['m'], color='k', lw=2)
        for _, r in wm.iterrows():
            conf = 'vision' in r['world']
            ax[1, 0].scatter(r['logd'], r['m'], s=70, color=COL.get(r['sense'], 'k'), facecolors='none' if conf else None, zorder=3)
            ax[1, 0].annotate(f"{r['sense']}  bound {r['bound']:.3f}  V5 {r['V5']:.1e}" + (' (confounded)' if conf else ''),
                              (r['logd'], r['m']), textcoords='offset points', xytext=(5, 4), fontsize=7)
    p = st.get('matched_pairs') or {}
    if p.get('tau') is not None:
        ax[1, 0].text(0.02, 0.02, f"concordance on the determined pairs: {p['tau']:.2f} [{p['ci95'][0]:.2f}, "
                      f"{p['ci95'][1]:.2f}], positive in {p['n_positive']} of {p['n_seeds']} seeds",
                      transform=ax[1, 0].transAxes, fontsize=8)
    ax[1, 0].set_title('c  control for information: Y3b2, scored bound 0.50 +- 0.01', loc='left', fontsize=9)
    ax[1, 0].set_ylabel('dq')
    for a_ in ax.ravel():
        ticks = [0, 1, 2, 3, 4, 5, NO_PAYOFF_X]
        a_.set_xticks(ticks)
        a_.set_xticklabels(['0', '1', '3', '7', '15', '31', 'no\npayoff'])
        a_.set_xlabel('oracle delay (mean secondary lag at the payoff onsets, steps; log2(1 + delay) axis)')
    for s, c in COL.items():
        ax[0, 0].scatter([], [], c=c, label=s)
    for e_, m in MARK.items():
        ax[0, 0].scatter([], [], c='k', marker=m, label=e_)
    ax[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle('Figure 4. Across the senses: what is kept follows the delay of the break, at matched information',
                 fontsize=11)
    fig.tight_layout()
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=130)
    print('wrote', png)


if __name__ == '__main__':
    main()
