"""Summarize completed pilot interpretation records; no model tensors loaded.

At most 12 JSON records and one figure are resident (< 256 MB plus imports).
Fold summaries are weighted by scored anchors. Networks receive equal weight.
Random draws are controls within a network, not independent network replicates.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def weighted(rows, key):
    weights = np.array([r['n_test'] for r in rows])
    return float(np.average([r[key] for r in rows], weights=weights))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--reference-dir', type=Path)
    args = parser.parse_args()
    records = []
    sources = []
    for path in sorted(args.root.glob('step_80000__*.json')):
        result = json.loads(path.read_text())
        if result.get('complete'):
            if args.reference_dir:
                reference = args.reference_dir/'step_80000'/'pilot'/result['condition']/f"seed_{result['network_seed']:02d}.csv"
                with reference.open() as stream:
                    old = list(csv.DictReader(stream))
                assert len(old) == len(result['original_clock'])
                for measured, prior in zip(result['original_clock'], old):
                    for key in ('lo', 'n_scored', 'R', 'F', 'path_null', 'B', 'lag'):
                        np.testing.assert_allclose(float(measured[key]), float(prior[key]),
                                                   rtol=0, atol=1e-10, equal_nan=True)
            records.append(result)
            sources.append(str(path))
    if not records:
        raise ValueError('no completed networks')
    assert len({(r['condition'], r['network_seed']) for r in records}) == len(records)
    networks = []
    for r in records:
        entry = dict(condition=r['condition'], seed=r['network_seed'],
                     n_room_steps_clock_changed=r['n_room_steps_clock_changed'],
                     original_clock=r['original_clock'], corrected_clock=r['corrected_clock'])
        interventions = r['interventions']
        entry['evaluation_seed'] = r['evaluation_seed']
        entry['matched_attempts'] = sum('energy_match_valid' in x for x in interventions)
        entry['matched_failures'] = sum(x.get('energy_match_valid') is False for x in interventions)
        entry['interventions'] = {}
        for label in ('intact', 'room', 'random', 'matched'):
            rows = [x for x in interventions if x.get('intervention', '').split('_')[0] == label]
            if label == 'matched':
                # Do not compare different held-out folds after dropping failed draws.
                if any(not x.get('energy_match_valid') for x in rows):
                    continue
            if not rows:
                continue
            entry['interventions'][label] = {key: weighted(rows, key) for key in
                ('prediction_loss', 'delta_loss', 'room_accuracy', 'position_r2', 'removed_energy')}
            entry['interventions'][label]['n_folds'] = len({x['fold'] for x in rows})
            entry['interventions'][label]['ranks'] = sorted({x['rank'] for x in rows})
        networks.append(entry)
    conditions = sorted({r['condition'] for r in records})
    summaries = []
    for condition in conditions:
        group = [n for n in networks if n['condition'] == condition]
        row = dict(condition=condition, n_networks=len(group),
                   clock_changes=[n['n_room_steps_clock_changed'] for n in group], interventions={}, decoding=[])
        for lo in (0, 3, 6, 11, 21, 41):
            bins = [b for n in group for b in n['corrected_clock'] if b['lo'] == lo and b.get('status') == 'ok']
            summary = dict(lo=lo, n_networks=len(bins))
            for kind in ('linear', 'nonlinear'):
                summary[kind] = {key: float(np.mean([b[kind][key] for b in bins])) if bins else None
                                 for key in ('R', 'F', 'path_null')}
            row['decoding'].append(summary)
        for label in ('intact', 'room', 'random', 'matched'):
            available = [n['interventions'][label] for n in group if label in n['interventions']]
            row['interventions'][label] = dict(n_networks=len(available))
            for key in ('prediction_loss', 'delta_loss', 'room_accuracy', 'position_r2', 'removed_energy'):
                values = [x[key] for x in available]
                row['interventions'][label][key] = dict(mean=float(np.mean(values)), values=values) if values else None
        summaries.append(row)
    report = dict(n_networks=len(networks), expected_networks=12, complete=len(networks) == 12,
                  original_clock_verified_against_prior=bool(args.reference_dir),
                  sources=sources, networks=networks, conditions=summaries,
                  limits=['Exploratory; shared evaluation paths across network seeds.',
                          'Random subspaces match rank, not removed energy.',
                          'Matched summaries require all planned matches valid; failures remain in raw records.',
                          'Position R2 is a weighted fold summary, not pooled R2.',
                          'Decoder failure does not prove absence of information.'])
    (args.root/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    fig, axes = plt.subplots(len(conditions), 4, figsize=(17, 3.6*len(conditions)), squeeze=False)
    colors = {'linear': '#0072B2', 'nonlinear': '#D55E00'}
    for row, condition in enumerate(conditions):
        group = [n for n in networks if n['condition'] == condition]
        for network in group:
            for clock, style in (('original_clock', '--'), ('corrected_clock', '-')):
                points = [x for x in network[clock] if x.get('status') == 'ok']
                values = [(x['linear']['R']-x['linear']['F']) if clock == 'corrected_clock' else x['R']-x['F'] for x in points]
                axes[row, 0].plot([x['lag'] for x in points], values, style, color=colors['linear'], alpha=.55)
            points = [x for x in network['corrected_clock'] if x.get('status') == 'ok']
            for kind in colors:
                axes[row, 1].plot([x['lag'] for x in points], [x[kind]['R']-x[kind]['F'] for x in points], color=colors[kind], alpha=.6)
            axes[row, 1].plot([x['lag'] for x in points], [x['nonlinear']['path_null']-x['nonlinear']['F'] for x in points], ':', color='gray', alpha=.45)
            intact = network['interventions'].get('intact')
            for index, label in enumerate(('room', 'random', 'matched')):
                item = network['interventions'].get(label)
                if item and intact:
                    color = {'room': colors['linear'], 'random': colors['nonlinear'], 'matched': '#009E73'}[label]
                    axes[row, 2].scatter(item['removed_energy'], item['delta_loss'], color=color)
                    axes[row, 3].scatter(index, item['position_r2']-intact['position_r2'], color=color)
        axes[row, 0].set_title(condition+f' (n={len(group)})', fontsize=10)
        for col in (0, 1):
            axes[row, col].axhline(0, color='black', linewidth=.7)
            axes[row, col].set_xlabel('Lag (steps)')
            axes[row, col].set_ylabel('Accuracy minus memoryless accuracy')
        axes[row, 1].set_xlabel('Steps since distinguishing input')
        axes[row, 2].set(xlabel='Mean removed squared norm', ylabel='Prediction MSE increase')
        axes[row, 3].set(xticks=[0, 1, 2], xticklabels=['Room', 'Random', 'Matched'], ylabel='Position R² change')
        axes[row, 3].axhline(0, color='black', linewidth=.7)
    axes[0, 0].plot([], [], '--', color=colors['linear'], label='Original clock')
    axes[0, 0].plot([], [], '-', color=colors['linear'], label='Corrected clock')
    axes[0, 0].legend(fontsize=8)
    for label, color in colors.items():
        axes[0, 1].plot([], [], color=color, label=label)
    axes[0, 1].plot([], [], ':', color='gray', label='Nonlinear path null')
    axes[0, 1].legend(fontsize=8)
    axes[0, 2].scatter([], [], color=colors['linear'], label='Room candidate')
    axes[0, 2].scatter([], [], color=colors['nonlinear'], label='Random draw mean')
    axes[0, 2].scatter([], [], color='#009E73', label='Training-energy matched mean')
    axes[0, 2].legend(fontsize=8)
    fig.suptitle(f'Pilot interpretation: {len(networks)}/12 networks. Exploratory; no threshold inference.')
    fig.tight_layout()
    for extension in ('png', 'pdf'):
        fig.savefig(args.root/('interpretation.'+extension), dpi=170)
    plt.close(fig)
    print(json.dumps(dict(n_networks=len(networks), complete=report['complete'], conditions=summaries), indent=2))


if __name__ == '__main__':
    main()
