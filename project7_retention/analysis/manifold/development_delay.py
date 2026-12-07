"""Compare elapsed steps under constant versus turning sensory input at width 1,000."""
import csv
from pathlib import Path

import numpy as np
from development_alignment import audit

rows = []
for motion in ('stay', 'turn'):
    for f in sorted(Path('development_delay_' + motion).glob('*.npz')):
        with np.load(f) as data:
            assert list(data['step']) == [19356, 49850]
            maps = data['centers'].astype(float)
            for k, delay in enumerate(data['delays']):
                shape, axes = audit(maps[:, k], data['xyz'])
                rows.append(dict(seed=int(data['seed']), room=int(data['room']), motion=motion,
                                 delay=delay, shape=shape, axes=axes))
assert len(rows) == 140
with open('development_delay.csv', 'w') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
