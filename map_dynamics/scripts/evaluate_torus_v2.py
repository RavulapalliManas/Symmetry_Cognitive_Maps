"""Evaluate the declared predictions of torus-anchoring-A10G-v2 from torus_summary.json.

Reads only the archived summary; fits nothing. Seeds are the replicate unit and
every statistic reports n counted from the file. Writes torus_v2_predictions.json.

    python scripts/evaluate_torus_v2.py --summary torus_summary.json --out torus_v2_predictions.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ANCHORED = 0.1


def stats(values):
    values = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not values:
        return {'n': 0}
    return {'n': len(values), 'mean': float(np.mean(values)),
            'sd': float(np.std(values, ddof=1)) if len(values) > 1 else None,
            'min': float(np.min(values)), 'max': float(np.max(values))}


def condition(job):
    return f"{job.get('objects', 's1')}|m{job.get('mask', 0.0)}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text())
    jobs = summary['jobs']
    index = {j['id']: j for j in jobs}
    by = defaultdict(dict)
    for j in jobs:
        by[(condition(j), j['prior'], j['phase'], j['layout'])][j['seed']] = j
    conditions = sorted({condition(j) for j in jobs})
    out = {'denominator': summary['denominator'], 'planned': summary['planned'], 'conditions': conditions}

    curves = defaultdict(list)
    for row in summary['curves']:
        curves[row['job']].append(row)
    for rows in curves.values():
        rows.sort(key=lambda r: r['epoch'])

    def place_gain(job_id):
        rows = curves.get(job_id)
        return None if not rows else rows[-1]['place_fraction'] - rows[0]['place_fraction']

    table = {}
    for key, seeds in sorted(by.items()):
        jobs_here = list(seeds.values())
        residual = [j['anchoring'][0]['residual'] for j in jobs_here if j.get('anchoring')]
        table['|'.join(key)] = {
            'final_loss': stats([j.get('final_loss') for j in jobs_here]),
            'place_fraction': stats([j.get('final_place_fraction') for j in jobs_here]),
            'place_gain_over_epoch0': stats([place_gain(j['id']) for j in jobs_here]),
            'anchoring_residual': stats(residual),
            'anchored_seeds': sum(r < ANCHORED for r in residual),
            'pv_source_to_target': stats([j.get('pv_source_to_target') for j in jobs_here]),
            'return_minus_source_loss': stats([j['return_source_loss'] - index[j['parent']]['final_loss']
                                               for j in jobs_here if j.get('return_source_loss') is not None])}
    out['table'] = table

    out['P7_anchoring'] = {c: {'anchored_seeds': table.get(f'{c}|torus|source|open', {}).get('anchored_seeds'),
                               'residual': table.get(f'{c}|torus|source|open', {}).get('anchoring_residual')}
                           for c in conditions}

    p8 = {}
    for c in conditions:
        none = by.get((c, 'none', 'source', 'open'), {})
        for prior in ('plane', 'torus'):
            other = by.get((c, prior, 'source', 'open'), {})
            seeds = sorted(set(none) & set(other))
            diffs = [other[s]['final_loss'] - none[s]['final_loss'] for s in seeds]
            p8[f'{c}|{prior}_minus_none'] = stats(diffs)
        torus = by.get((c, 'torus', 'source', 'open'), {})
        plane = by.get((c, 'plane', 'source', 'open'), {})
        seeds = sorted(set(torus) & set(plane))
        p8[f'{c}|torus_minus_plane'] = stats([torus[s]['final_loss'] - plane[s]['final_loss'] for s in seeds])
        p8[f'{c}|torus_minus_plane_place'] = stats([torus[s]['final_place_fraction'] - plane[s]['final_place_fraction']
                                                    for s in seeds])
    out['P8_P6_prior_effects'] = p8

    p1, p2, p3 = [], [], []
    for j in jobs:
        if j['prior'] != 'torus':
            continue
        for change in j.get('anchoring_change') or []:
            if change['residual_source'] < ANCHORED and change['residual_target'] < ANCHORED:
                p1.append({'job': j['id'], 'scales': change['scales'], 'anisotropy': change['anisotropy'],
                           'rotation_deg': change['rotation_deg'], 'reflection': change['reflection'],
                           'holds': all(0.9 <= s <= 1.1 for s in change['scales']) and change['anisotropy'] < 0.1})
        if j['layout'] in ('ring', 'sham_ring') and j.get('anchoring'):
            fit = j['anchoring'][0]
            if fit['residual'] < ANCHORED and fit.get('winding') is not None:
                p2.append({'job': j['id'], 'winding': fit['winding'], 'zero': bool(np.allclose(fit['winding'], 0, atol=1e-6))})
    for c in conditions:
        sham = by.get((c, 'torus', 'transfer', 'sham_ring'), {})
        cut = by.get((c, 'torus', 'transfer', 'cut_ring'), {})
        for s in sorted(set(sham) & set(cut)):
            a, b = sham[s].get('anchoring'), cut[s].get('anchoring')
            if a and b and a[0]['residual'] < ANCHORED and b[0]['residual'] < ANCHORED:
                p3.append({'condition': c, 'seed': s, 'residual_sham': a[0]['residual'], 'residual_cut': b[0]['residual']})
    out['P1_rigid_remapping'] = {'anchored_pairs': len(p1), 'holds': sum(r['holds'] for r in p1), 'rows': p1}
    out['P2_winding'] = {'anchored': len(p2), 'zero': sum(r['zero'] for r in p2), 'rows': p2}
    out['P3_sham_vs_cut'] = p3

    p4 = {}
    for c in conditions:
        for prior in ('none', 'plane', 'torus'):
            sham = by.get((c, prior, 'transfer', 'sham_ring'), {})
            cut = by.get((c, prior, 'transfer', 'cut_ring'), {})
            ring = by.get((c, prior, 'transfer', 'ring'), {})
            seeds = sorted(set(sham) & set(cut))
            if not seeds:
                continue
            first = sham[seeds[0]]
            null_geo = np.mean(first['h1_null_geodesic']) - np.mean(cut[seeds[0]]['h1_null_geodesic'])
            null_euc = np.mean(first['h1_null_euclidean']) - np.mean(cut[seeds[0]]['h1_null_euclidean'])
            learned = [sham[s]['h1_longest'] - cut[s]['h1_longest'] for s in seeds]
            p4[f'{c}|{prior}'] = {
                'learned_sham_minus_cut': stats(learned),
                'learned_ring_minus_cut': stats([ring[s]['h1_longest'] - cut[s]['h1_longest'] for s in seeds if s in ring]),
                'null_geodesic_sham_minus_cut': float(null_geo),
                'null_euclidean_sham_minus_cut': float(null_euc),
                'learned_h1': {layout: stats([d[s]['h1_longest'] for s in seeds if s in d])
                               for layout, d in (('ring', ring), ('sham_ring', sham), ('cut_ring', cut))},
                'null_geodesic_h1': {layout: float(np.mean(d[seeds[0]]['h1_null_geodesic']))
                                     for layout, d in (('ring', ring), ('sham_ring', sham), ('cut_ring', cut)) if seeds[0] in d},
                'P4_holds': bool(np.mean(learned) < null_geo)}
    out['P4_connectivity'] = p4

    p5 = []
    for job_id, rows in curves.items():
        job = index[job_id]
        if job['prior'] != 'torus' or job['phase'] != 'source' or not rows[0]['anchoring_residual']:
            continue
        gain = rows[-1]['place_fraction'] - rows[0]['place_fraction']
        anchor_epoch = next((r['epoch'] for r in rows if r['anchoring_residual'][0] < ANCHORED), None)
        place_epoch = next((r['epoch'] for r in rows if gain > 0 and r['place_fraction'] - rows[0]['place_fraction'] >= 0.5 * gain), None)
        p5.append({'job': job_id, 'condition': condition(job), 'anchor_epoch': anchor_epoch, 'half_gain_epoch': place_epoch,
                   'residual_by_epoch': [(r['epoch'], r['anchoring_residual'][0]) for r in rows]})
    out['P5_order'] = p5
    args.out.write_text(json.dumps(out, indent=2) + '\n')


if __name__ == '__main__':
    main()
