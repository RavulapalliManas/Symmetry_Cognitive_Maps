#!/usr/bin/env python3
"""Phase 0 tables and figures from the per-network summaries of 4.1 and 4.3. No network is run.

4.1, probe artefact. The networks are unchanged, so for every measure the paired difference
(policy paths - shared probe paths, same network) is an artefact of the paths. Per policy and clock:
median, min and max of the difference over the 8 networks, and how many networks were finite.
The floor of a measure is the largest |median difference| over the 8 policies; the probe's spread
across networks (SD, ddof = 1) is listed beside it. Half-life: half_lag returns NaN when rho is below
0.5 in the first scored bin and inf when it never falls below 0.5; those are counted, not dropped.

4.3, room side. Same measures per side (6 = the shared probe of 4.1), plus eligible counts per bin.

Memory: a few hundred CSV rows. usage: phase0_aggregate.py --results DIR --out DIR
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

MEASURES = ['half_lag_net_logit', 'rho_tail_net_logit', 'rho_tail31_net_logit', 'A_net_logit', 'Q', 'phi',
            'loss_th0to5', 'tau_m_net_logit']
POLICIES = ['home_base_A_beta0.25', 'wall_follow_right', 'alternate_T5', 'alternate_T10', 'alternate_T15',
            'alternate_T30', 'alternate_T60', 'long_A60_short_B5']
BLUE, ORANGE, INK, INK2, GRID = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e', '#e1e0d9'


def load(results, part, kind):
    files = sorted((Path(results) / part).glob(f'*_{kind}.csv'))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def artefact_table(s):
    rows = []
    for clock, g in s.groupby('clock'):
        probe = g[g.pathset == 'probe_side6'].set_index('seed')
        for m in MEASURES:
            p = probe[m].replace([np.inf, -np.inf], np.nan)
            base = dict(clock=clock, measure=m, probe_median=p.median(), probe_sd=p.std(ddof=1),
                        probe_min=p.min(), probe_max=p.max(), probe_n_finite=int(p.notna().sum()))
            for pol in POLICIES:
                q = g[g.policy == pol].set_index('seed')[m]
                raw = q.reindex(probe.index)
                d = (raw.replace([np.inf, -np.inf], np.nan) - p).dropna()
                rows.append(base | dict(policy=pol, policy_median=raw.replace([np.inf, -np.inf], np.nan).median(),
                                        diff_median=d.median() if len(d) else np.nan,
                                        diff_min=d.min() if len(d) else np.nan, diff_max=d.max() if len(d) else np.nan,
                                        n_paired=int(len(d)), n_nan=int(raw.isna().sum()),
                                        n_inf=int(np.isinf(raw).sum())))
    t = pd.DataFrame(rows)
    floors = (t.assign(abs_med=t.diff_median.abs()).sort_values('abs_med', ascending=False)
              .groupby(['clock', 'measure'], as_index=False).first()
              [['clock', 'measure', 'policy', 'diff_median', 'probe_sd', 'probe_median']]
              .rename(columns={'policy': 'floor_policy', 'diff_median': 'floor_diff_median'}))
    return t, floors


def curves(b, key):
    b = b.copy()
    b['rho'] = b['rho_net_logit']
    agg = b.groupby([key, 'clock', 'lo', 'hi']).agg(lag=('lag_mean', 'median'), rho_median=('rho', 'median'),
                                                    rho_min=('rho', 'min'), rho_max=('rho', 'max'),
                                                    n_scored_median=('n_scored', 'median'),
                                                    n_networks=('rho', 'count')).reset_index()
    return agg.sort_values([key, 'clock', 'lo'])


def plot_policies(c, clock, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.6), sharex=True, sharey=True)
    probe = c[(c.pathset == 'probe_side6') & (c.clock == clock)]
    for ax, pol in zip(axes.ravel(), POLICIES):
        g = c[(c.policy == pol) & (c.clock == clock)]
        for d, col, lab in ((probe, BLUE, 'shared probe'), (g, ORANGE, 'policy paths')):
            ok = d.n_scored_median >= 50
            ax.fill_between(d.lag[ok], d.rho_min[ok], d.rho_max[ok], color=col, alpha=0.15, lw=0)
            ax.plot(d.lag[ok], d.rho_median[ok], color=col, lw=2, marker='o', ms=3, label=lab)
        ax.axhline(0.5, color=INK2, lw=0.8, ls=':')
        ax.axhline(0, color=GRID, lw=0.8)
        ax.set_title(pol.replace('_', ' '), fontsize=9, color=INK)
        ax.set_xscale('log'); ax.set_xlim(0.8, 200)
        ax.grid(color=GRID, lw=0.5)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel('lag (steps; ' + ('since the junction view' if clock == 'junction' else 'since room entry') + ')',
                      fontsize=8, color=INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel('retention rho', fontsize=8, color=INK2)
    fig.suptitle(f'4.1: retention of the same 8 networks on probe and policy paths ({clock} clock); '
                 'line = median, band = min-max over networks; bins with fewer than 50 scored states hidden',
                 fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_sides(c, clock, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ramp = {6: '#9ec5f4', 9: '#5b9ce6', 12: '#2a78d6', 18: '#174a8b'}   # one hue, light to dark
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for side, g in c[c.clock == clock].groupby('side'):
        ok = g.n_scored_median >= 50
        ax.plot(g.lag[ok], g.rho_median[ok], color=ramp.get(int(side), INK2), lw=2, marker='o', ms=3,
                label=f'side {int(side)}')
    ax.axhline(0.5, color=INK2, lw=0.8, ls=':'); ax.axhline(0, color=GRID, lw=0.8)
    ax.set_xscale('log'); ax.set_xlim(0.8, 200); ax.grid(color=GRID, lw=0.5)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.set_xlabel(f'lag (steps, {clock} clock)', fontsize=9, color=INK2); ax.set_ylabel('retention rho', fontsize=9, color=INK2)
    ax.legend(frameon=False, fontsize=8, title='room side (cells)', title_fontsize=8)
    ax.set_title('4.3: the same 8 networks in larger rooms, no training (median over networks)', fontsize=9, color=INK)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    s41, b41 = load(a.results, '41', 'summary'), load(a.results, '41', 'bins')
    if len(s41):
        s41.to_csv(out / 'phase0_41_per_network.csv', index=False)
        t, floors = artefact_table(s41)
        t.to_csv(out / 'phase0_41_artefact.csv', index=False)
        floors.to_csv(out / 'phase0_41_floors.csv', index=False)
        c = curves(b41, 'pathset').merge(s41[['pathset', 'policy']].drop_duplicates(), on='pathset')
        c.to_csv(out / 'phase0_41_curves.csv', index=False)
        for clock in ('junction', 'entry'):
            plot_policies(c, clock, out / f'phase0_41_retention_{clock}.png')
        occ = s41.groupby(['policy', 'clock'])[['occ_A', 'occ_B', 'occ_corridor', 'stay_mean_complete', 'n_elig',
                                                 'n_elig_lag_ge20', 'frac_room_B_ge099']].median().reset_index()
        occ.to_csv(out / 'phase0_41_paths.csv', index=False)
        print(f'4.1: {len(s41)} summaries, {s41.seed.nunique()} networks, {s41.pathset.nunique()} path sets')
    s43, b43 = load(a.results, '43', 'summary'), load(a.results, '43', 'bins')
    if len(s43):
        probe = s41[s41.pathset == 'probe_side6'] if len(s41) else pd.DataFrame()
        s = pd.concat([probe, s43], ignore_index=True)
        s.to_csv(out / 'phase0_43_per_network.csv', index=False)
        keep = ['half_lag_net_logit', 'rho_tail_net_logit', 'A_net_logit', 'Q', 'loss_th0to5', 'n_elig',
                'n_elig_lag_ge20', 'frac_room_B_ge099', 'tau_m_net_logit']
        tab = s.groupby(['side', 'clock'])[keep].agg(['median', 'min', 'max']).reset_index()
        tab.columns = ['_'.join(x).strip('_') for x in tab.columns]
        n_inf = s.groupby(['side', 'clock'])['half_lag_net_logit'].apply(lambda x: int(np.isinf(x).sum())).rename('n_half_inf')
        n_nan = s.groupby(['side', 'clock'])['half_lag_net_logit'].apply(lambda x: int(x.isna().sum())).rename('n_half_nan')
        tab = tab.merge(n_inf.reset_index(), on=['side', 'clock']).merge(n_nan.reset_index(), on=['side', 'clock'])
        tab.to_csv(out / 'phase0_43_sides.csv', index=False)
        bins = pd.concat([b41[b41.pathset == 'probe_side6'], b43], ignore_index=True) if len(b41) else b43
        c = curves(bins, 'side')
        c.to_csv(out / 'phase0_43_curves.csv', index=False)
        for clock in ('junction', 'entry'):
            plot_sides(c, clock, out / f'phase0_43_retention_{clock}.png')
        print(f'4.3: {len(s43)} summaries')


if __name__ == '__main__':
    main()
