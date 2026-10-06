#!/usr/bin/env python3
"""Cosyne 2027 abstract figure. Two colours: NAVY = prediction only, ORANGE = room rewarded or room differs.

  a  two identical rooms joined by a corridor; the junction is the only place where the inputs differ
  b  room decoding against steps since the rooms last differed in the input; ideal observer and memoryless floor
  c  long-lag retention against the room's payoff per knowable step (data/panel_c.csv from c_table.py)
  d  value readout on knowable steps (left); the two-cue-card lesion prediction (right)

Inputs (committed): Report/data/stage2_retention_bins.csv (main-text networks, translation, step 80000, n = 8),
cosyne2027/data/panel_c.csv, cosyne2027/data/gaps_v1/gap1_td_per_network.csv.
Output: fig_cosyne.pdf / .png next to this file. Memory < 200 MB.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
D = HERE.parent / 'Report/data'
NAVY, ORANGE, GREY = '#1f3b73', '#d9822b', '#8c8c8c'
plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7.2, 'axes.labelsize': 7, 'xtick.labelsize': 6.5,
                     'ytick.labelsize': 6.5, 'legend.fontsize': 6.5, 'font.family': 'sans-serif',
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
                     'axes.titlepad': 6})


def mid(lo, hi):
    return np.where(hi > 1000, lo * 1.5, (lo + hi) / 2)


def letter(ax, s, x):
    ax.text(x, 1.16, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='top')


def panel_a(ax):
    ax.set_xlim(0, 22); ax.set_ylim(0, 20); ax.set_aspect('equal'); ax.axis('off')
    for y0, name in ((11, 'room A'), (1, 'room B')):
        ax.add_patch(Rectangle((1, y0), 7, 7, fill=False, lw=1.3, color='k'))
        for (i, j), c in {(0, 0): NAVY, (0, 1): NAVY, (1, 0): NAVY, (4, 4): GREY, (4, 3): GREY}.items():
            ax.add_patch(Rectangle((1.5 + j, y0 + 5.5 - i), 1, 1, color=c, alpha=0.55, lw=0))
        ax.text(4.5, y0 + 7.5, name, ha='center', fontsize=6.8)
        ax.plot([8, 13], [y0 + 4.5, y0 + 4.5], color='k', lw=1.1)
    ax.plot([13, 13], [5.5, 15.5], color='k', lw=1.1)
    ax.plot([13, 19], [10.5, 10.5], color='k', lw=1.1)
    ax.plot(13, 10.5, marker='*', ms=11, color=ORANGE, mec='k', mew=0.4)
    ax.text(13.8, 9.6, 'junction', fontsize=6.5, va='top', color='k')
    ax.set_title('Identical rooms differ\nonly at the junction.', loc='left')


def panel_b(ax):
    b = pd.read_csv(D / 'stage2_retention_bins.csv')
    b = b[(b['mode'] == 'translation') & (b.step.astype(str) == '80000') & (b.tint == 0)].dropna(subset=['net_logit'])
    g = b.groupby(['lo', 'hi']).agg(R=('net_logit', 'mean'), sd=('net_logit', 'std'), F=('F', 'mean'),
                                     n=('seed', 'nunique')).reset_index()
    x = mid(g.lo, g.hi)
    ax.axhline(1.0, ls=':', color='k', lw=1, label='ideal observer')
    ax.plot(x, g.F, '--', color=GREY, lw=1.1, label='memoryless code')
    ax.plot(x, g.R, 'o-', color=NAVY, ms=3.2, lw=1.4, label=f'network, trained to predict (n = {g.n.max()})')
    ax.fill_between(x, g.R - g.sd, g.R + g.sd, color=NAVY, alpha=0.15, lw=0)
    ax.set_xscale('log'); ax.set_xticks([5, 10, 20, 50, 100]); ax.set_xticklabels(['5', '10', '20', '50', '100'])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel('steps since the rooms last differed in the input')
    ax.set_ylabel('room decoded from the network')
    ax.set_ylim(0.42, 1.06); ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0.0, 0.2))
    ax.set_title('The network forgets a room that an ideal observer keeps.', loc='left')


def panel_c(ax):
    c = pd.read_csv(HERE / 'data/panel_c.csv')
    rng = np.random.default_rng(1)
    for fam, col, mk, fc in (('prediction only', NAVY, 'o', NAVY), ('prediction, landmark', NAVY, 'o', 'none'),
                             ('room report', ORANGE, 's', ORANGE)):
        s = c[c.family == fam]
        ax.scatter(s.x * np.exp(rng.uniform(-0.08, 0.08, len(s))), s.y, s=13, edgecolors=col, facecolors=fc,
                   marker=mk, lw=0.8, alpha=0.85, label=fam.replace('prediction, landmark', 'prediction, landmark in B'),
                   zorder=3)
        m = s.groupby('arm').agg(x=('x', 'first'), y=('y', 'median')).set_index('x').y
        for xv, yv in m.items():
            ax.plot([xv / 1.3, xv * 1.3], [yv, yv], color='k', lw=1, zorder=4)
    ax.axhline(0, color=GREY, lw=0.6, ls='--')
    v = c[c.family == 'prediction only'].x.iloc[0]
    q = c[c.arm == 'room_p008'].x.iloc[0]
    ax.add_patch(FancyArrowPatch((v * 1.6, 0.4), (q / 1.6, 0.4), arrowstyle='<->', mutation_scale=7, lw=0.8,
                                 color='k'))
    ax.text(np.sqrt(v * q), 0.45, f'{q / v:.0f}\u00d7 larger', ha='center', fontsize=6.5)
    ax.text(q, 0.08, 'same 0.8%\nof steps', ha='center', fontsize=5.8, color=ORANGE)
    ax.set_xscale('log'); ax.set_ylim(-0.12, 1.12)
    ax.set_xlabel('loss saved per knowable step by remembering the room')
    ax.set_ylabel('room kept beyond 20 steps\n(fraction of ideal observer)')
    ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(0.0, 0.92))
    ax.set_title('At the same rate, a larger payoff\nkeeps the room (n = 4 to 6 per arm).', loc='left')


def panel_d(axl, axr):
    t = pd.read_csv(HERE / 'data/gaps_v1/gap1_td_per_network.csv')
    rng = np.random.default_rng(0)
    for i, (arm, col) in enumerate((('base_tr', NAVY), ('roomaux', ORANGE))):
        v = t[t.arm == arm].auc_cross_strat_know_final.values
        axl.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=13, color=col, lw=0)
        axl.plot([i - 0.22, i + 0.22], [v.mean()] * 2, color='k', lw=1)
    axl.axhline(0.5, ls='--', color=GREY, lw=0.8)
    axl.set_xticks([0, 1], ['predict\nonly', '+ room\nreport']); axl.set_xlim(-0.5, 1.5)
    axl.set_ylim(0.4, 1.03); axl.set_ylabel('value tells reward room\nfrom its twin (AUC)')
    axl.set_title('Value separates the\nrooms only if the room\nis kept (n = 6 each).', loc='left', x=-0.45)
    axr.set_xlim(-1.25, 2.05); axr.set_ylim(0, 2.35); axr.axis('off')
    for i in range(2):
        for j in range(2):
            on = (i == 1 and j == 1)
            axr.add_patch(Rectangle((j + 0.05, 1 - i + 0.05), 0.9, 0.9, facecolor=ORANGE if on else 'white',
                                    edgecolor='k', lw=0.8, alpha=0.85 if on else 1))
            axr.text(j + 0.5, 1 - i + 0.5, 'fields\nrepeat' if on else 'fields\ndiffer', ha='center',
                     va='center', fontsize=6.2)
    for j, hd in enumerate(('sham', 'lesion')):
        axr.text(j + 0.5, 2.06, hd, ha='center', fontsize=6.5)
    for i, cue in enumerate(('one cue card', 'two cue cards')):
        axr.text(-0.04, 1 - i + 0.5, cue.replace(' cue', '\ncue'), ha='right', va='center', fontsize=6.3)
    axr.set_title('Prediction, head-direction\nlesion: one of four\nconditions repeats fields.', loc='left', x=0.0)


def main():
    fig = plt.figure(figsize=(7.1, 5.0))
    top, bot = fig.add_gridspec(2, 1, height_ratios=[1.05, 1], hspace=0.62)
    gt = top.subgridspec(1, 2, width_ratios=[1, 2.6], wspace=0.32)
    gb = bot.subgridspec(1, 3, width_ratios=[1.75, 0.95, 1.15], wspace=0.55)
    a = fig.add_subplot(gt[0]); b = fig.add_subplot(gt[1])
    c = fig.add_subplot(gb[0]); dl = fig.add_subplot(gb[1]); dr = fig.add_subplot(gb[2])
    panel_a(a); panel_b(b); panel_c(c); panel_d(dl, dr)
    letter(a, 'a', -0.22); letter(b, 'b', -0.1); letter(c, 'c', -0.2); letter(dl, 'd', -0.62)
    fig.savefig(HERE / 'fig_cosyne.pdf', bbox_inches='tight')
    fig.savefig(HERE / 'fig_cosyne.png', dpi=200, bbox_inches='tight')


if __name__ == '__main__':
    main()
