"""Evaluate the declared predictions P1-P6 of torus-anchoring-A10G-v1 from torus_summary.json.

Reads only the archived summary; fits nothing. Seeds are the replicate unit;
every table reports n counted from the file. Writes torus_predictions.json.

    python scripts/evaluate_torus_predictions.py --summary torus_summary.json --out torus_predictions.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ANCHORED = 0.1


def stats(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    if not values:
        return {'n': 0}
    return {'n': len(values), 'mean': float(np.mean(values)), 'sd': float(np.std(values, ddof=1)) if len(values) > 1 else None,
            'min': float(np.min(values)), 'max': float(np.max(values))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text())
    jobs = summary['jobs']
    by = defaultdict(list)
    for j in jobs:
        by[(j['prior'], j['phase'], j['layout'])].append(j)
    out = {'denominator': summary['denominator'], 'planned': summary['planned']}

    out['final_loss'] = {f'{p}|{ph}|{l}': stats([j.get('final_loss') for j in v]) for (p, ph, l), v in sorted(by.items())}
    out['final_place_fraction'] = {f'{p}|{ph}|{l}': stats([j.get('final_place_fraction') for j in v])
                                   for (p, ph, l), v in sorted(by.items())}
    out['pv_source_to_target'] = {f'{p}|{l}': stats([j.get('pv_source_to_target') for j in v])
                                  for (p, ph, l), v in sorted(by.items()) if ph == 'transfer'}
    returns = {}
    for (p, ph, l), v in sorted(by.items()):
        if ph != 'transfer':
            continue
        source = {j['id']: j for j in jobs}
        returns[f'{p}|{l}'] = stats([j['return_source_loss'] - source[j['parent']]['final_loss']
                                     for j in v if j.get('return_source_loss') is not None])
    out['return_minus_source_loss'] = returns

    residuals = {}
    for (p, ph, l), v in sorted(by.items()):
        if p in ('torus', 'torus2'):
            for m in range(1 if p == 'torus' else 2):
                residuals[f'{p}|{ph}|{l}|module{m}'] = stats([j['anchoring'][m]['residual'] for j in v if j.get('anchoring')])
    out['anchoring_residual'] = residuals

    p1, p2, p3 = [], [], []
    for j in jobs:
        if j['prior'] not in ('torus', 'torus2'):
            continue
        for m, change in enumerate(j.get('anchoring_change') or []):
            anchored = change['residual_source'] < ANCHORED and change['residual_target'] < ANCHORED
            p1.append({'job': j['id'], 'module': m, 'anchored': anchored, 'scales': change['scales'],
                       'anisotropy': change['anisotropy'], 'reflection': change['reflection'],
                       'rotation_deg': change['rotation_deg'],
                       'holds': anchored and all(0.9 <= s <= 1.1 for s in change['scales']) and change['anisotropy'] < 0.1})
        if j['layout'] in ('ring', 'sham_ring') and j['phase'] in ('transfer', 'scratch'):
            for m, fit in enumerate(j.get('anchoring') or []):
                p2.append({'job': j['id'], 'module': m, 'residual': fit['residual'], 'winding': fit.get('winding'),
                           'anchored': fit['residual'] < ANCHORED,
                           'holds': None if fit['residual'] >= ANCHORED or fit.get('winding') is None
                           else bool(np.allclose(fit['winding'], 0, atol=1e-6))})
    out['P1_rigid_remapping'] = {'rows': p1, 'anchored': sum(r['anchored'] for r in p1), 'total': len(p1),
                                 'holds_among_anchored': sum(bool(r['holds']) for r in p1 if r['anchored'])}
    out['P2_winding'] = {'rows': p2, 'anchored': sum(r['anchored'] for r in p2), 'total': len(p2),
                         'zero_among_anchored': sum(r['holds'] is True for r in p2)}
    for prior in ('torus', 'torus2'):
        for phase in ('transfer', 'scratch'):
            sham = {j['seed']: j for j in by[(prior, phase, 'sham_ring')]}
            cut = {j['seed']: j for j in by[(prior, phase, 'cut_ring')]}
            for seed in sorted(set(sham) & set(cut)):
                a, b = sham[seed].get('anchoring'), cut[seed].get('anchoring')
                if a and b:
                    p3.append({'prior': prior, 'phase': phase, 'seed': seed,
                               'residual_sham': a[0]['residual'], 'residual_cut': b[0]['residual'],
                               'period_norm_sham': float(np.linalg.norm(np.linalg.inv(np.array(a[0]['L'])), 2)),
                               'period_norm_cut': float(np.linalg.norm(np.linalg.inv(np.array(b[0]['L'])), 2))})
    out['P3_sham_vs_cut'] = p3

    p4 = {}
    for phase in ('transfer', 'scratch'):
        for layout in ('ring', 'sham_ring', 'cut_ring'):
            rows = by[('none', phase, layout)]
            p4[f'none|{phase}|{layout}'] = {
                'h1_minus_null_mean': stats([j['h1_longest'] - float(np.mean(j['h1_null'])) for j in rows
                                             if j.get('h1_null')]),
                'upper_tail_rank': stats([j.get('h1_upper_tail_rank') for j in rows])}
    out['P4_population_loop'] = p4

    curves = defaultdict(list)
    for row in summary['curves']:
        curves[row['job']].append(row)
    p5 = []
    for job_id, rows in curves.items():
        rows = sorted(rows, key=lambda r: r['epoch'])
        if not rows[0]['anchoring_residual'] or rows[0]['phase'] != 'source':
            continue
        final_place = rows[-1]['place_fraction']
        anchor_epoch = next((r['epoch'] for r in rows if r['anchoring_residual'][0] < ANCHORED), None)
        place_epoch = next((r['epoch'] for r in rows if r['place_fraction'] >= 0.5 * final_place), None)
        p5.append({'job': job_id, 'anchor_epoch': anchor_epoch, 'half_place_epoch': place_epoch,
                   'residual_by_epoch': [(r['epoch'], r['anchoring_residual'][0]) for r in rows],
                   'place_by_epoch': [(r['epoch'], r['place_fraction']) for r in rows]})
    out['P5_order'] = p5

    p6 = {}
    for phase in ('source', 'transfer'):
        for layout in ('open', 'ring', 'sham_ring', 'cut_ring'):
            torus = {j['seed']: j for j in by[('torus', phase, layout)]}
            plane = {j['seed']: j for j in by[('plane', phase, layout)]}
            none = {j['seed']: j for j in by[('none', phase, layout)]}
            seeds = sorted(set(torus) & set(plane) & set(none))
            if seeds:
                p6[f'{phase}|{layout}'] = {
                    'torus_minus_plane_loss': stats([torus[s]['final_loss'] - plane[s]['final_loss'] for s in seeds]),
                    'torus_minus_none_loss': stats([torus[s]['final_loss'] - none[s]['final_loss'] for s in seeds]),
                    'torus_minus_plane_place': stats([torus[s]['final_place_fraction'] - plane[s]['final_place_fraction']
                                                      for s in seeds])}
    out['P6_prior_topology'] = p6

    savings = {}
    for prior in ('none', 'torus'):
        for layout in ('ring', 'sham_ring', 'cut_ring'):
            transfer = {j['seed']: j for j in by[(prior, 'transfer', layout)]}
            scratch = {j['seed']: j for j in by[(prior, 'scratch', layout)]}
            seeds = sorted(set(transfer) & set(scratch))
            savings[f'{prior}|{layout}'] = stats([transfer[s]['final_loss'] - scratch[s]['final_loss'] for s in seeds])
    out['transfer_minus_scratch_loss'] = savings
    args.out.write_text(json.dumps(out, indent=2) + '\n')


if __name__ == '__main__':
    main()
