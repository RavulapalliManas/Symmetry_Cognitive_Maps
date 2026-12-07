#!/usr/bin/env python3
"""Workstream Q figures from score_q3.json, score_q1.json, score_q2.json (copied to --src). Writes Q_q3.png, Q_q1.png, Q_q2.png to --out."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COL = dict(base_tr='#555555', roomaux='#d62728', t600='#1f77b4', room_p008='#f2b134', room_p040='#e8833a', room_p200='#c7522a', orig='#555555', L='#d62728', E='#1f77b4')
LAB = dict(base_tr='unchanged', roomaux='room report', t600='600-step', room_p008='report 0.8%', room_p040='report 4%', room_p200='report 20%', orig='original', L='cue weight up (L)', E='cue weight down (E)')
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})


def q3(d, out):
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2), layout='constrained')
    V = d['observer']['roll']['V']
    sets = ['roll', 'rest_roll', 'pol', 'rest_pol', 'unknown', 'outside']
    for j, (run, arms) in enumerate((('r3', ('base_tr', 'roomaux', 't600')), ('r5', ('base_tr', 'room_p008', 'room_p040', 'room_p200', 'roomaux')))):
        for i, arm in enumerate(arms):
            v = [[r[f'clean.l5.{s}'] for r in d['rows'] if r['run'] == run and r['arm'] == arm and r['step'] == 'final'] for s in sets]
            x = np.arange(len(sets)) + (i - len(arms) / 2) * 0.14
            for xx, vv in zip(x, v):
                ax[j].plot(np.full(len(vv), xx), vv, '.', color=COL[arm], ms=3)
                ax[j].plot(xx, np.mean(vv), '_', color=COL[arm], ms=10, mew=2)
        ax[j].set(xticks=range(len(sets)), xticklabels=['affected\n(movement)', 'rest', 'affected\n(policy)', 'rest', 'unknown\nroom', 'outside'], ylabel='five-view loss (clean)', yscale='log', title=f'run {run}')
    for arm in ('base_tr', 'roomaux', 't600', 'room_p008', 'room_p040', 'room_p200'):
        ax[2].plot([], [], 'o', color=COL[arm], label=LAB[arm])
    k = ['le10', 'l11_20', 'gt20']
    for run, arms in (('r3', ('base_tr', 'roomaux')), ('r5', ('base_tr', 'room_p008', 'room_p040', 'room_p200', 'roomaux'))):
        for i, arm in enumerate(arms):
            g = np.array([[r[f'clean.G.{n}'] for n in k] for r in d['rows'] if r['run'] == run and r['arm'] == arm and r['step'] == 'final'])
            ax[2].errorbar(np.arange(3) + 0.06 * i + (0.5 if run == 'r5' else 0) * 0, g.mean(0), g.std(0, ddof=1) / np.sqrt(len(g)), fmt='o-' if run == 'r3' else 's--', color=COL[arm], ms=3, lw=1)
    ax[2].axhline(0, color='k', lw=.5); ax[2].axhline(1, color='k', lw=.5, ls=':')
    ax[2].set(xticks=range(3), xticklabels=['lag ≤ 10', '11–20', '> 20'], ylabel='room part of the prediction G\n(0 forgetful, 1 exact observer)', title=f'affected steps (V = {V:.2e})')
    ax[2].legend(fontsize=6, frameon=False)
    fig.savefig(out / 'Q_q3.png', dpi=200); plt.close(fig)


def q1(d, out):
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.2), layout='constrained')
    for j, (fam, run, arms, step) in enumerate((('rooms', 'r3', ('base_tr', 'roomaux', 't600'), 'final'), ('rooms', 'r5', ('base_tr', 'room_p008', 'room_p040', 'room_p200', 'roomaux'), 'final'),
                                          ('y3', 'y3_wall_n1_r1', ('orig', 'L', 'E'), '80000'), ('y3', 'y3_odour_n1_r1', ('orig', 'L'), '80000'))):
        for arm in arms:
            rr = [r for r in d['rows'] if (r['fam'], r['run'], r['arm'], r['step']) == (fam, run, arm, step)]
            if not rr:
                continue
            L = sorted(set.intersection(*[set(r['curve']['lag']) for r in rr]))
            D = np.array([[dict(zip(r['curve']['lag'], r['curve']['d']))[l] for l in L] for r in rr])
            ax[j].plot(L, D.mean(0), '-', color=COL[arm], lw=1.5, label=LAB[arm])
            ax[j].fill_between(L, D.mean(0) - D.std(0, ddof=1), D.mean(0) + D.std(0, ddof=1), color=COL[arm], alpha=.15, lw=0)
        ax[j].set(xlabel='lag (steps)', ylabel="d' = 2 z(accuracy)", title=run, ylim=(-0.5, 7), yscale='linear')
        ax[j].axhline(0, color='k', lw=.5); ax[j].legend(fontsize=6, frameon=False)
    fig.savefig(out / 'Q_q1.png', dpi=200); plt.close(fig)


def q2(d, out):
    fig, ax = plt.subplots(2, 3, figsize=(10, 5.5), layout='constrained')
    for i, (tag, o) in enumerate(d['worlds'].items()):
        st = o['steps']
        for j, (nm, k) in enumerate((('cue-mode gain', 0), ('non-cue-mode gain', 1))):
            ax[i, j].plot(st, [v[k] for v in o['orig_mean']], '.-', color=COL['orig'], label='original'); ax[i, j].plot(st, [v[k] for v in o['L_mean']], '.-', color=COL['L'], label='arm L')
            c = o[('cue', 'noncue')[j]]
            ax[i, j].plot(np.array(st) / c['c'], [v[k] for v in o['orig_mean']], ':', color=COL['orig'], label=f"original, time / {c['c']:.2f} (p {c['p']:.3f})")
            ax[i, j].set(xscale='log', xlabel='updates', ylabel=nm, title=tag); ax[i, j].legend(fontsize=6, frameon=False)
        for arm in ('orig', 'L'):
            m = np.array([[c_['mean'] for c_ in p[:2]] for p in o['plane'][arm]], float)
            ax[i, 2].plot(m[:, 0], np.exp(m[:, 1]), '.-', color=COL[arm], label=LAB[arm])
        ax[i, 2].set(xlabel="d' at lags 1-5", ylabel='fitted T (steps)', yscale='log', title='path over training'); ax[i, 2].legend(fontsize=6, frameon=False)
    fig.savefig(out / 'Q_q2.png', dpi=200); plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--src', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
    s, o = Path(a.src), Path(a.out)
    for nm, f in (('q3', q3), ('q1', q1), ('q2', q2)):
        p = s / f'score_{nm}.json'
        if p.exists():
            f(json.loads(p.read_text()), o)
