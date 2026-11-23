#!/usr/bin/env python3
"""First result plots of A1-A5 (brief: reports/figures/early/<ID>.png), from twins.py result files only: the
oracle and the two rival models, before any network. Every plotted number is read from RESULTS/<name>.json;
the plot titles name the file and n.

    python project7_retention/analysis/twin_early.py --results DIR --out DIR
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

SHARED = (0, 0.25, 0.5, 0.75, 1.0)
A2 = ('compartments_full', 'compartments_const', 'radial_full', 'radial_const', 'odour_shared', 'odour_identity')
A4 = ('four_rooms_full', 'four_rooms_const')
A3 = (0, 5, 10, 20)


def load(results, name):
    p = Path(results) / f'{name}.json'
    return json.loads(p.read_text()) if p.exists() else None


def a1(results, out):
    d = load(results, 'a1')
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for pr, ls in (('rare', '-'), ('frequent', '--')):
        p = d['priors'][pr]
        for k, c in (('bayes', 'C0'), ('sr_rows', 'C1'), ('sr_eig', 'C2')):
            axes[0].plot(SHARED, p['sf'][k]['by_shared'], ls, color=c, marker='o', ms=3, label=f'{k} ({pr})')
        S = np.array([float(x) for x in np.round(np.add.outer(SHARED, (-0.1, -0.05, 0, 0.05, 0.1)).ravel(), 4)])
        axes[1].plot(S, p['end_of_track']['posterior_mean_by_morph'], ls, color='C0', label=f'posterior mean ({pr})')
    axes[1].plot([-0.1, 1.1], [-0.1, 1.1], ':', color='grey', lw=0.8)
    axes[0].set_xlabel('shared morph value')
    axes[0].set_ylabel('similarity fraction')
    axes[0].legend(fontsize=6)
    axes[1].set_xlabel('true morph S')
    axes[1].set_ylabel('oracle posterior mean at track end')
    axes[1].legend(fontsize=6)
    fig.suptitle(f"A1 models on imaging paths (results/a1.json, n = {d['n_trials']} trials)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / 'A1.png', dpi=150)
    plt.close(fig)


def a2(results, out):
    docs = {k: load(results, k) for k in A2}
    docs = {k: v for k, v in docs.items() if v}
    keys = list(docs)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    x = np.arange(len(keys))
    for j, (m, c) in enumerate((('bayes', 'C0'), ('sr_rows', 'C1'), ('sr_eig', 'C2'))):
        axes[0].bar(x + 0.27 * (j - 1), [docs[k]['models'][m]['repetition']['ordered'] for k in keys], 0.27,
                    color=c, label=m)
    axes[0].axhline(0.48, color='k', ls=':', lw=0.8, label='Spiers et al. 0.48 (n = 104 cells)')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(keys, rotation=30, fontsize=7, ha='right')
    axes[0].set_ylabel('floored repetition index')
    axes[0].legend(fontsize=6)
    axes[1].bar(x, [docs[k]['oracle']['bound_inside_compartments']['mean'] for k in keys], color='C7')
    for i, k in enumerate(keys):
        dl = docs[k]['oracle']['delay']['moved']['median']
        axes[1].text(i, 0.02, f"delay {dl:g}", rotation=90, fontsize=6, ha='center', va='bottom', color='w')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(keys, rotation=30, fontsize=7, ha='right')
    axes[1].set_ylabel('oracle bound on the compartment (inside)')
    fig.suptitle('A2 oracle and models (results/<world>.json; 200 paths x 1,000 steps each)', fontsize=9)
    fig.tight_layout()
    fig.savefig(out / 'A2.png', dpi=150)
    plt.close(fig)


def a3(results, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for i, e in enumerate(A3):
        d = load(results, f'a3_extend{e}')
        if not d:
            continue
        axes[0].plot(d['pv_correlation']['sr_rows'], color=f'C{i}', label=f'SR rows, extend {e}')
        axes[0].plot(d['pv_correlation']['bayes'], '--', color=f'C{i}', label=f'Bayes, extend {e}')
        axes[1].plot(d['oracle']['value1_by_bin'], color=f'C{i}', label=f'extend {e}')
    axes[0].set_xlabel('track bin (10 cm)')
    axes[0].set_ylabel('near-far population vector r')
    axes[0].legend(fontsize=5)
    axes[1].set_xlabel('track bin (10 cm)')
    axes[1].set_ylabel('oracle V1 of trial type (memory value)')
    axes[1].set_yscale('symlog', linthresh=1e-6)
    axes[1].legend(fontsize=6)
    fig.suptitle('A3 cue-delay track: models and oracle (results/a3_extend<e>.json; 200 paths x 1,000 steps)', fontsize=9)
    fig.tight_layout()
    fig.savefig(out / 'A3.png', dpi=150)
    plt.close(fig)


def a4(results, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for i, k in enumerate(A4):
        d = load(results, k)
        if not d:
            continue
        e = d['oracle']['bound_since_entry']
        axes[0].plot(e['mean'], color=f'C{i}', label=f"{k} (n at step 0: {e['n'][0]})")
        for j, m in enumerate(('bayes', 'sr_rows', 'sr_eig')):
            axes[1].bar(i + 0.27 * (j - 1), d['models'][m]['repetition']['ordered'], 0.27, color=f'C{j}',
                        label=m if i == 0 else None)
    axes[0].axhline(0.25, color='grey', ls=':', lw=0.8)
    axes[0].set_xlabel('steps since entering the box')
    axes[0].set_ylabel('oracle bound on the box')
    axes[0].legend(fontsize=6)
    axes[1].set_xticks(range(len(A4)))
    axes[1].set_xticklabels(A4, fontsize=7)
    axes[1].set_ylabel('floored repetition index (4 boxes)')
    axes[1].legend(fontsize=6)
    fig.suptitle('A4 four rooms: oracle and models (results/four_rooms_<hd>.json; 200 paths x 1,000 steps)', fontsize=9)
    fig.tight_layout()
    fig.savefig(out / 'A4.png', dpi=150)
    plt.close(fig)


def a5(results, out):
    rows = []
    for k in A2 + A4:
        d = load(results, k)
        if d:
            rows.append((k, d['oracle']['delay']['moved']['median'], d['oracle']['delay']['discriminating']['median'],
                         d['oracle']['bound_inside_compartments']['mean'], d['models']['bayes']['repetition']['ordered'],
                         d['oracle'].get('payoff_since_entry', {}).get('median', float('nan'))))
    a1d = load(results, 'a1')
    if a1d:
        for pr in ('rare', 'frequent'):
            q = a1d['priors'][pr]['oracle_training_paths']['morph']
            rows.append((f'morph_{pr}', q['delay']['moved']['median'], q['delay']['discriminating']['median'],
                         q['bound']['mean'], float('nan'), float('nan')))
    for e in A3:
        d = load(results, f'a3_extend{e}')
        if d:
            q = d['oracle']
            rows.append((f'cue_delay_{e}', q['delay']['moved']['median'], q['delay']['discriminating']['median'],
                         q['bound']['mean'], float('nan'), float('nan')))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, (k, dm, dd, b, _, pe) in enumerate(rows):
        ax.scatter([dd], [i], color='C1', s=14, label='discriminating lag (primary for A5)' if i == 0 else None)
        ax.scatter([dm], [i], color='C0', s=10, marker='x', label='moved lag' if i == 0 else None)
        ax.scatter([pe], [i], color='C2', s=10, marker='^', label='steps since entry at payoff' if i == 0 else None)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f'{r[0]} (bound {r[3]:.3f})' for r in rows], fontsize=6)
    ax.set_xscale('symlog', linthresh=1)
    ax.set_xlabel('oracle median delay to the payoff of the distinction at stake (steps)')
    ax.legend(fontsize=6)
    ax.set_title('A5 axis: every Part 5 world on the ideal observer\'s delay (results/*.json); networks to come',
                 fontsize=8)
    fig.tight_layout()
    fig.savefig(out / 'A5.png', dpi=150)
    plt.close(fig)
    (out / 'A5_axis.json').write_text(json.dumps([dict(world=r[0], delay_moved_median=r[1],
                                                       delay_discriminating_median=r[2], bound=r[3],
                                                       bayes_repetition=r[4], payoff_since_entry_median=r[5])
                                                  for r in rows], indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in (a1, a2, a3, a4, a5):
        f(a.results, out)
        print(out / f'{f.__name__.upper()}.png')


if __name__ == '__main__':
    main()
