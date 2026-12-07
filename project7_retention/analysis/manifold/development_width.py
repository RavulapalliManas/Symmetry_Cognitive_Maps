"""Reconstruct cross-time geometry at the preselected interval on new widths."""
import csv
from pathlib import Path

import numpy as np
from development_alignment import audit

rows = []
for file in sorted(Path('development_width').glob('*.npz')):
    with np.load(file) as data:
        assert list(data['step']) == [19356, 49850]
        maps = data['centers'].astype(float)
        for k, stage in enumerate(('arrival', 'turn16')):
            shape, axes = audit(maps[:, k], data['xyz'])
            rows.append(dict(width=maps.shape[-1], room=int(data['room']), seed=int(data['seed']),
                             stage=stage, shape=shape, axes=axes,
                             early_sha=data['sha'][0], late_sha=data['sha'][1]))
assert len(rows) == 40
with open('development_width.csv', 'w') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
