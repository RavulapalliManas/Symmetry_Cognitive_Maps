"""Cross-phase summary and declared-prediction checks for the torus study.

Reads analysis/<job>/summary.json and *_maps.npy written by run_torus_study.py.
Computes, per seed: anchoring change source -> transfer (P1), winding (P2),
sham against cut anchoring (P3), rate-map H1 lifetime against unit shuffles (P4),
order of anchoring and place-unit development (P5), torus against plane (P6),
and population-vector correlation on shared cells. Writes torus_summary.json.
Peak memory: two rate-map arrays of 324 x 500 x 8 bytes and one ripser call on
at most 324 points.

    python scripts/summarize_torus_study.py --output /data/torus
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load(output):
    rows = {}
    for path in sorted((output / 'analysis').glob('*/summary.json')):
        for row in json.loads(path.read_text()):
            rows[(row['job'], row['file'])] = row
    return rows


def epoch_of(name):
    return int(name.split('_')[1].split('.')[0]) if name.startswith('checkpoint_') else None


def final_name(config, phase):
    epochs = config['training']['source_epochs' if phase == 'source' else 'target_epochs']
    return f'checkpoint_{epochs:03d}.npz'


def population_vector_correlation(maps_a, cells_a, maps_b, cells_b):
    index_b = {c: i for i, c in enumerate(cells_b)}
    shared = [(i, index_b[c]) for i, c in enumerate(cells_a) if c in index_b]
    a = maps_a[[i for i, _ in shared]]
    b = maps_b[[j for _, j in shared]]
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    denominator = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    valid = denominator > 0
    return float(np.mean((a * b).sum(1)[valid] / denominator[valid])), len(shared)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, default=ROOT / 'configs/protocols/torus_anchoring_A10G.yaml')
    parser.add_argument('--logged-only', action='store_true', help='Summarize only jobs present in status.jsonl')
    args = parser.parse_args()
    from map_dynamics.legacy import LegacyModules
    from map_dynamics.population_topology import persistence_summary
    from map_dynamics.torus_anchoring import decompose_change
    from map_dynamics.torus_study import build_world, jobs, smooth_field_population
    config = yaml.safe_load(args.protocol.read_text())
    legacy = LegacyModules(ROOT / 'legacy_reference')
    rows = load(args.output)
    status, unparseable = {}, 0
    for line in (args.output / 'status.jsonl').read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            unparseable += 1
            continue
        status[row['id']] = row['status']
    layouts = [config['source']] + [t for t in config['targets'] if t != config['source']]
    layout_worlds = {name: build_world(legacy, name, config['group']) for name in layouts}
    cells = {name: w.cells for name, w in layout_worlds.items()}
    null_cache = {}
    # Loop comparisons use only the cut ring's cells, so every layout's cloud has the same points.
    common = list(cells['cut_ring']) if 'cut_ring' in cells else None

    def restrict(maps, layout):
        index = {c: i for i, c in enumerate(cells[layout])}
        return maps[[index[c] for c in common]]

    def h1(maps):
        active = maps[:, maps.std(0) > 0]
        if active.shape[1] < 2:
            return None
        scaled = (active - active.mean(0)) / active.std(0)
        return persistence_summary(scaled, {'max_points': 512, 'n_shuffles': 1, 'maxdim': 1})['h1']['longest_lifetime']

    def null_h1(layout, metric):
        if (layout, metric) not in null_cache:
            rng = np.random.default_rng(1 if metric == 'geodesic' else 2)
            null_cache[(layout, metric)] = [h1(smooth_field_population(layout_worlds[layout], config['width'],
                                                                        config.get('null_sigma', 2.0), rng, metric,
                                                                        keep_cells=common))
                                            for _ in range(config.get('null_draws', 9))]
        return null_cache[(layout, metric)]
    planned = [j for j in jobs(config) if j['id'] in status] if args.logged_only else jobs(config)
    per_job, curves = [], []
    for job in planned:
        analysis = args.output / 'analysis' / job['id']
        entry = {**job, 'status': status.get(job['id'], 'not_logged'), 'analyzed': analysis.exists()}
        for (job_id, name), row in rows.items():
            if job_id == job['id'] and name.startswith('checkpoint_'):
                curves.append({'job': job_id, 'prior': job['prior'], 'seed': job['seed'], 'phase': job['phase'],
                               'layout': job['layout'], 'epoch': epoch_of(name), 'loss': row['loss'],
                               'place_fraction': row['place_fraction'],
                               'anchoring_residual': [f['residual'] for f in row.get('anchoring', [])],
                               'winding': [f.get('winding') for f in row.get('anchoring', [])]})
        final = rows.get((job['id'], final_name(config, job['phase'])))
        if final is None:
            per_job.append(entry)
            continue
        entry.update(final_loss=final['loss'], final_place_fraction=final['place_fraction'],
                     anchoring=final.get('anchoring'))
        maps_path = analysis / (final_name(config, job['phase']).replace('.npz', '_maps.npy'))
        maps = np.load(maps_path).astype(np.float64)
        if job['phase'] == 'transfer' and job['layout'] in ('ring', 'sham_ring', 'cut_ring'):
            entry['h1_longest'] = h1(restrict(maps, job['layout']))
            entry['h1_cells'] = len(common)
            entry['h1_null_geodesic'] = null_h1(job['layout'], 'geodesic')
            entry['h1_null_euclidean'] = null_h1(job['layout'], 'euclidean')
        if job['phase'] == 'transfer':
            source_rows = rows.get((job['parent'], final_name(config, 'source')))
            source_maps = np.load(args.output / 'analysis' / job['parent'] /
                                  final_name(config, 'source').replace('.npz', '_maps.npy')).astype(np.float64)
            entry['pv_source_to_target'], entry['pv_shared_cells'] = population_vector_correlation(
                source_maps, cells[config['source']], maps, cells[job['layout']])
            back = rows.get((job['id'], 'return_source.npz'))
            entry['return_source_loss'] = None if back is None else back['loss']
            if source_rows and source_rows.get('anchoring') and final.get('anchoring'):
                entry['anchoring_change'] = [
                    {**decompose_change(np.array(a['L']), np.array(b['L'])),
                     'offset_shift': ((np.array(b['offset']) - np.array(a['offset']) + 0.5) % 1 - 0.5).tolist(),
                     'residual_source': a['residual'], 'residual_target': b['residual']}
                    for a, b in zip(source_rows['anchoring'], final['anchoring'])]
        per_job.append(entry)
    summary = {'protocol': str(args.protocol), 'unparseable_status_lines': unparseable, 'denominator': {s: list(status.values()).count(s)
                                                              for s in sorted(set(status.values()))},
               'planned': len(planned), 'jobs': per_job, 'curves': curves}
    (args.output / 'torus_summary.json').write_text(json.dumps(summary, indent=2, default=float) + '\n')
    print(json.dumps(summary['denominator']), flush=True)


if __name__ == '__main__':
    main()
