"""Figures of workstream H from the result tables only.   python -I figures.py --res DIR --out DIR"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

X = np.array([0.75, 2.25, 4.5, 9.0, 18.0])          # bin centres; the last bin (12 s and later) is drawn at 18 s
XL = ['0-1.5', '1.5-3', '3-6', '6-12', '>12']
COL = {'5409': '#1b6ca8', '5414': '#d1495b', '5401': '#8d99ae', '5402': '#5c677d', '5405': '#b0a990', '5411': '#a3b18a', '5412': '#6d597a'}


def rows(p):
    return list(csv.DictReader(open(p)))


def f(r, k):
    try:
        return float(r[k])
    except (KeyError, ValueError):
        return np.nan


def curve(ax, r, label, lw=1.8, alpha=1.0, dx=0.0):
    y = np.array([f(r, f'a{b}') for b in range(5)]); lo = np.array([f(r, f'a{b}_lo') for b in range(5)]); hi = np.array([f(r, f'a{b}_hi') for b in range(5)])
    x = np.arange(5) + dx
    if np.isfinite(lo).all():
        ax.errorbar(x, y, [np.maximum(y - lo, 0), np.maximum(hi - y, 0)], color=COL[r['rat']], lw=lw, marker='o', ms=4, capsize=2, label=label, alpha=alpha)
    else:
        ax.plot(x, y, color=COL[r['rat']], lw=lw, marker='o', ms=4, label=label, alpha=alpha, ls=':')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--res', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); R, O = Path(a.res), Path(a.out); O.mkdir(parents=True, exist_ok=True)
    main_, early = rows(R / 'rats_main.csv'), rows(R / 'rats_early.csv')
    pl = rows(R / 'planted_summary.csv')
    fig, ax = plt.subplots(2, 3, figsize=(13, 7), sharex=False)
    for j, cfg in enumerate(('Parallel', 'Radial')):
        for g, i in (('sham', 0), ('unlabelled', 1)):
            x = ax[j, i]
            for k, r in enumerate(q for q in main_ if q['cfg'] == cfg and q['group'] == g):
                curve(x, r, f"{r['rat']} ({r['sessions']} sessions, {r['cells']} cells, {r['visits']} visits)", dx=0.06 * k)
                if g == 'sham':
                    x.plot(np.arange(5), [f(r, f'a{b}_nullhi') for b in range(5)], color=COL[r['rat']], lw=0.8, ls='--')
            if g == 'sham':
                for kind, ls in (('constant', '-'), ('decay5', '-.')):
                    y = np.mean([[f(p, f'a{b}') for b in range(5)] for p in pl if p['cfg'] == cfg and p['kind'] == kind], 0)
                    x.plot(np.arange(5), y, color='0.7', lw=1.5, ls=ls, label=f'planted {"constant" if kind == "constant" else "decay, 5 s"} code')
            x.axhline(0, color='k', lw=0.5); x.set_ylim(-0.6, 1.6); x.set_xticks(range(5)); x.set_xticklabels(XL); x.legend(fontsize=6.5)
            x.set_title(f'{cfg}, {"sham rats (published label)" if g == "sham" else "rats without a published label"}', fontsize=9)
            x.set_ylabel('identity strength alpha')
        x = ax[j, 2]
        for step, c in (('80000', '#2a9d8f'), ('0', '#e9c46a')):
            p = R / 'networks' / f'net_{"translation" if cfg == "Parallel" else "rotation"}_{step}.csv'
            if not p.exists():
                continue
            for cond, ls in (('rat', '-'), ('high', ':')):
                q = [r for r in rows(p) if r['cond'] == cond and r['train'] == 'all']
                A = np.array([[f(r, f'a{b}') for b in range(5)] for r in q])
                x.errorbar(np.arange(5), np.nanmean(A, 0), np.nanstd(A, 0, ddof=1) / np.sqrt(len(A)), color=c, ls=ls, marker='o', ms=4, capsize=2, label=f'{"trained" if step == "80000" else "step 0"}, {"rat yield" if cond == "rat" else "60 units, rates x 20"} (n = {len(A)})')
        x.axhline(0, color='k', lw=0.5); x.set_ylim(-0.6, 1.6); x.set_xticks(range(5)); x.set_xticklabels(['0-3', '4-7', '8-15', '16-31', '32+']); x.legend(fontsize=6.5)
        x.set_title(f'networks, {"translated" if cfg == "Parallel" else "rotated"} rooms (mean, s.e.m.)', fontsize=9); x.set_xlabel('steps since entry')
    ax[1, 0].set_xlabel('time since entry (s)'); ax[1, 1].set_xlabel('time since entry (s)')
    fig.suptitle('Compartment identity in place cells by time since entry: identity strength (1 = maps of other visits predict this visit in full). Dashed: 97.5% of label permutations. Bars: 95% over sessions', fontsize=9)
    fig.tight_layout(); fig.savefig(O / 'H_identity_curves.png', dpi=160); plt.close(fig)

    rp = rows(R / 'repetition_rats.csv'); fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for j, cfg in enumerate(('Parallel', 'Radial')):
        for r in rp:
            if r['cfg'] == cfg:
                c = '#1b6ca8' if r['group'] == 'sham' else '#d1495b' if r['group'] == 'lmn' else '0.6'
                ax[j].plot([1, 2, 3], [f(r, f'lag{k}') for k in (1, 2, 3)], color=c, marker='o', ms=4, label=f"{r['rat']} {r['group']}")
        if cfg == 'Parallel':
            ax[j].plot([1, 2, 3], [np.mean([.46, .60, .53]), np.mean([.43, .46]), .37], 'k--s', ms=4, label='Spiers 2015, Table 2')
        ax[j].set_title(f'{cfg}: map correlation by compartment distance', fontsize=9); ax[j].set_xticks([1, 2, 3]); ax[j].set_xlabel('compartments apart'); ax[j].set_ylim(-0.2, 1); ax[j].legend(fontsize=6)
    ng = R / 'net_gradient.csv'
    if ng.exists():
        nr = rows(ng)
        for tag, c in (('compartments_full', '#2a9d8f'), ('radial_full', '#6d597a')):
            for step, ls in (('final', '-'), ('0', ':')):
                q = [r for r in nr if r['tag'] == tag and r['step'] == step]
                if q:
                    y = [np.mean([np.mean([f(r, k) for k in ks]) for r in q]) for ks in (('r12', 'r23', 'r34'), ('r13', 'r24'), ('r14',))]
                    ax[2].plot([1, 2, 3], y, color=c, ls=ls, marker='o', ms=4, label=f'{tag}, {"trained" if step == "final" else "step 0"} (n = {len(q)})')
        ax[2].set_ylim(-0.2, 1.05); ax[2].set_xticks([1, 2, 3]); ax[2].set_title('four-compartment networks', fontsize=9); ax[2].legend(fontsize=6); ax[2].set_xlabel('compartments apart')
    fig.tight_layout(); fig.savefig(O / 'H_repetition_gradient.png', dpi=160); plt.close(fig)

    var = ('main', 'early', 'allspeed', 'nozone', 'nodir', 'nogain', 'allcells', 'late_exit')
    fig, ax = plt.subplots(2, 2, figsize=(11, 6))
    for j, cfg in enumerate(('Parallel', 'Radial')):
        for i, rat in enumerate(('5409', '5414')):
            for k, v in enumerate(var):
                r = [q for q in rows(R / f'rats_{v}.csv') if q['rat'] == rat and q['cfg'] == cfg]
                if r:
                    ax[j, i].plot(range(5), [f(r[0], f'a{b}') for b in range(5)], marker='o', ms=3, label=v, color=plt.cm.tab10(k))
            ax[j, i].axhline(0, color='k', lw=0.5); ax[j, i].set_title(f'{rat} {cfg}', fontsize=9); ax[j, i].set_xticks(range(5)); ax[j, i].set_xticklabels(XL); ax[j, i].set_ylabel('identity strength alpha')
    ax[0, 0].legend(fontsize=6); fig.suptitle('Sham rats: variants of the estimator', fontsize=9); fig.tight_layout(); fig.savefig(O / 'H_variants.png', dpi=160); plt.close(fig)


if __name__ == '__main__':
    main()
