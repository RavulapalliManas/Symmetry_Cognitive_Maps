"""Reconstruct the native result and test a fixed early position readout at delay 32."""
import csv
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.stats import spearmanr

with open('development_native.csv') as f:
    native = {(int(r['seed']), int(r['cue_room'])): r for r in csv.DictReader(f)}
rows = []
for file in sorted(Path('development_native').glob('*.npz')):
    seed = int(file.stem.split('_s')[-1])
    with np.load(file) as data:
        xyz, z, labels = data['xyz'], data['centers'].astype(float), data['labels']
        for room in range(2):
            ref = native[(seed, room)]
            assert np.array_equal((labels[room] == room).sum((0, 1)), [int(ref['correct4']), int(ref['correct32'])])
            vals = []
            rho = []
            for heading in range(4):
                ids = np.flatnonzero(xyz[:, 2] == heading)
                for fold in (0, 1):
                    query = z[room, ids, fold, 1]
                    pair = []
                    for t in range(2):
                        templates = z[room, ids, 1 - fold, t]
                        nearest = cdist(query, templates).argmin(1)
                        distance = abs(xyz[ids, :2] - xyz[ids[nearest], :2]).sum(1)
                        pair.extend([(distance == 0).mean(), (distance <= 1).mean()])
                    vals.append(pair)
                    rho.append(spearmanr(pdist(query), pdist(z[room, ids, 1-fold, 0])).statistic)
            assert abs(np.mean(rho) - float(ref['shape'])) < 2e-6
            early, within_one, matched, matched_one = np.mean(vals, axis=0)
            rows.append(dict(seed=seed, cue_room=room, early_exact=early, early_within_one=within_one,
                             matched_exact=matched, matched_within_one=matched_one))
assert len(rows) == 10
with open('development_place_readout.csv', 'w') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
