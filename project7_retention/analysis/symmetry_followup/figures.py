#!/usr/bin/env python3
"""Figures of workstream P from the aggregate tables. usage: figures.py p1|clocks|p2|p3 (writes P/figures/P_*.png, overwriting
its own drawings only)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project7_retention.analysis.symmetry_followup import common as C  # noqa: E402

import json  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

F = C.P / 'figures'
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
BLUE, RED, GREY, GREEN = '#2166ac', '#b2182b', '#777777', '#1b7837'


def band(ax, x, df, col, color, label, ls='-'):
    g = df.groupby('lo')
    xs, m, lo, hi = [], [], [], []
    for k, q in g:
        if not np.isfinite(q[col]).sum() >= 6:
            continue
        a = C.tci(q[col]); xs.append(q[x].median()); m.append(a[0]); lo.append(a[1]); hi.append(a[2])
    ax.plot(xs, m, ls, color=color, marker='o', ms=3, lw=1.2, label=label)
    ax.fill_between(xs, lo, hi, color=color, alpha=0.18, lw=0)


def p1():
    d = C.P / 'p1'
    r = pd.read_csv(d / 'p1_ranges.csv')
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 6))
    for i, (g, t) in enumerate((('interior', 'room interior'), ('outside', 'door and corridor arm'))):
        q = r[(r.group == g) & (r.step == 80000) & (r.n_donor >= 200)].copy()
        q0 = r[(r.group == g) & (r.step == 0) & (r.n_donor >= 200)]
        ax = axs[i, 0]
        band(ax, 'value_lag_mean', q, 'natural_rho_logit', GREY, 'decoder, all states (Fig. 5 probe)')
        band(ax, 'value_lag_mean', q, 'value_rho_logit', BLUE, 'decoder, states with an ideal difference')
        band(ax, 'value_lag_mean', q, 'D', RED, 'twin swap minus same-room donor')
        band(ax, 'value_lag_mean', q0, 'D', RED, 'twin swap, step 0', '--')
        ax.set_title(t); ax.set_ylabel('fraction of the ideal'); ax.axhline(0, color='k', lw=0.5); ax.legend(frameon=False, fontsize=6)
        ax = axs[i, 1]
        for w, c in (('logit', BLUE), ('bin_logit', GREEN), ('bin_logit_c', '#762a83'), ('knn', '#e08214'), ('bin_knn', '#8c510a')):
            band(ax, 'value_lag_mean', q, f'natural_rho_{w}', c, w)
        ax.set_title('decoders, all states'); ax.axhline(0, color='k', lw=0.5); ax.legend(frameon=False, fontsize=6)
        ax = axs[i, 2]
        for c_, col in (('twin', RED), ('same', GREY), ('rand_iso', 'k'), ('rand_cov', '#999999'), ('twin_fresh', GREEN), ('same_fresh', '#a6dba0'), ('twin_posk', BLUE)):
            band(ax, 'value_lag_mean', q, f'F_{c_}', col, c_)
        ax.set_title('swap controls'); ax.axhline(0, color='k', lw=0.5); ax.legend(frameon=False, fontsize=6)
        for ax in axs[i]:
            ax.set_xscale('log'); ax.set_xlabel('steps since the last distinguishing input')
    fig.tight_layout(); fig.savefig(F / 'P_1_decoder_and_swap.png', dpi=200)


def clocks():
    df = pd.read_csv(C.P / 'p1_clocks/clocks_per_code.csv')
    order = ['trained', 'step0', 'leaky', 'window5', 'window10', 'window15', 'window20', 'esn0.9', 'esn0.99']
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    for j, c in enumerate(order):
        q = df[df.code == c]
        for k, (col, cc) in enumerate((('half_discriminating', BLUE), ('half_moved', RED), ('half_no_later_view', GREEN))):
            v = q[col].replace(np.inf, np.nan)
            axs[0].plot(np.full(len(q), j + (k - 1) * 0.22), v, 'o', color=cc, ms=3, label=col if j == 0 else None)
        axs[1].plot(np.full(len(q), j), q.ratio.replace(np.inf, np.nan), 'o', color='k', ms=3)
    for ax in axs:
        ax.set_xticks(range(len(order)), order, rotation=40)
    axs[0].set_ylabel('half-lag (steps)'); axs[0].legend(frameon=False, fontsize=6); axs[1].set_ylabel('belief clock / view clock'); axs[1].axhline(1, color=GREY, lw=0.5)
    fig.tight_layout(); fig.savefig(F / 'P_1_two_clocks_reference_codes.png', dpi=200)


def p2():
    c = pd.read_csv(C.P / 'p2/p2_cells.csv'); per = pd.read_csv(C.P / 'p2/p2_per_network.csv')
    fig, axs = plt.subplots(3, 4, figsize=(11, 7), sharex=True)
    for i, a in enumerate(('s1', 's2', 's4')):
        for j, h in enumerate(('full', 'parity', 'axis', 'const')):
            ax = axs[i, j]; q = c[(c.cond == a) & (c.hd == h)]
            r = q[q.kind == 'trained'].iloc[0]
            ms = [1, 2, 3, 5, 10, 20]
            ax.plot(ms, [r[f'w{m}'] for m in ms], '-o', color='k', ms=3, label='last m inputs (ideal)')
            ax.axhline(r.history, color='k', ls=':', lw=0.8, label='all inputs (ideal)')
            for kind, col in (('trained', RED), ('step0', BLUE)):
                v = per[(per.cond == a) & (per.hd == h) & (per.kind == kind)].acc
                ax.axhspan(v.min(), v.max(), color=col, alpha=0.3, lw=0); ax.axhline(v.mean(), color=col, lw=1, label=kind)
            ax.axhline(r.input_linear_decoder, color=GREY, ls='--', lw=0.8, label='linear decoder of the input')
            ax.set_xscale('log'); ax.set_title(f'{dict(s1="C1", s2="C2", s4="C4")[a]} {"flip" if h == "parity" else h}')
            ax.set_ylim(0.45, 1.02)
    axs[0, 0].legend(frameon=False, fontsize=6); axs[2, 0].set_xlabel('m'); axs[0, 0].set_ylabel('disambiguation')
    fig.tight_layout(); fig.savefig(F / 'P_2_limits.png', dpi=200)


def p3():
    t = pd.read_csv(C.P / 'p3/p3_silence_table.csv')
    cols = [('repetition', 'repetition'), ('disamb_block', 'disambiguation, paths held out'), ('fields_all', 'fields per unit'), ('spatial_info_all', 'spatial information (bits)'), ('mvl_median', 'mean vector length'), ('frac_directional', 'units above shuffle')]
    sty = dict(translation=('#2166ac', 'two rooms, translated'), rotation=('#b2182b', 'two rooms, rotated'), s1=('#777777', 'open C1'), s2=('#1b7837', 'open C2'), s4=('#762a83', 'open C4'))
    fig, axs = plt.subplots(2, 6, figsize=(16, 5))
    for i, m in enumerate(('silence', 'randomise')):
        for j, (c, lab) in enumerate(cols):
            ax = axs[i, j]
            for s, (col, name) in sty.items():
                q = t[(t['set'] == s) & ((t['mode'] == m) | ((t['mode'] == 'silence') & (t.frac == 0)))].sort_values('frac')
                ax.plot(q.frac, q[c], '-o', color=col, ms=2.5, label=name); ax.fill_between(q.frac, q[c + '_lo'], q[c + '_hi'], color=col, alpha=0.15, lw=0)
                if c == 'mvl_median' and s == 's1':
                    ax.plot(q.frac, q['mvl_shuffle_median'], ':', color='k', label='shuffle (C1)')
            ax.set_title(f'{lab} ({m})', fontsize=7); ax.set_xlabel('fraction of steps')
    axs[0, 0].legend(frameon=False, fontsize=6)
    fig.tight_layout(); fig.savefig(F / 'P_3_silence.png', dpi=200)


if __name__ == '__main__':
    F.mkdir(parents=True, exist_ok=True)
    dict(p1=p1, clocks=clocks, p2=p2, p3=p3)[sys.argv[1]]()
