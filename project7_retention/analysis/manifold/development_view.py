"""Embed replayed PCA coordinates and full-population measurements in the viewer."""
import csv
import json
from pathlib import Path

here = Path(__file__).resolve().parent
reports = here.parents[1] / 'reports'
data = reports / 'data'
stats = {}
with (data / 'development_geometry.csv').open() as f:
    for row in csv.DictReader(f):
        key = '_'.join(row[c] for c in ['room', 'seed', 'stage'])
        series = stats.setdefault(key, dict(shape=[], axis=[], gap=[]))
        for label, col in [('shape', 'shape_final'), ('axis', 'axis_final'), ('gap', 'gap')]:
            series[label].append(round(float(row[col]), 5))
delays = {}
with (data / 'development_delay.csv').open() as f:
    for row in csv.DictReader(f):
        key = '_'.join(row[c] for c in ['room', 'seed', 'motion'])
        delays.setdefault(key, []).append(round(float(row['shape']), 6))
assert len(delays) == 20 and all(len(v) == 7 for v in delays.values())
template = (here / 'development_view.html').read_text()
result = template.replace('/*DATA*/', (data / 'development_projection.json').read_text())
(reports / 'figures' / 'population_map_development.html').write_text(result.replace('/*STATS*/', json.dumps(stats)).replace('/*DELAYS*/', json.dumps(delays)))
