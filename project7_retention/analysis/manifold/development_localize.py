"""Localize shape changes to training epoch, runtime, and room using saved delay maps."""
import csv
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.stats import rankdata

rows = []
for motion in ('stay', 'turn'):
    for file in sorted(Path('development_delay_' + motion).glob('*.npz')):
        with np.load(file) as data:
            xyz, z = data['xyz'], data['centers'].astype(float)
            # Dimensions: checkpoint, delay, room, pose, fold, unit.
            delta = z[:, :, 1] - z[:, :, 0]
            gap2 = (delta[:, :, :, 0] * delta[:, :, :, 1]).sum(-1).mean(-1)
            adj = (cdist(xyz[:, :2], xyz[:, :2], 'cityblock') == 1) & (xyz[:, 2, None] == xyz[None, :, 2])
            i, j = np.where(np.triu(adj))
            diff = z[:, :, :, i] - z[:, :, :, j]
            scale = (diff[:, :, :, :, 0] * diff[:, :, :, :, 1]).sum(-1).mean((2, 3))
            stats = np.zeros((2, 7, 2, 3))
            for h in range(4):
                points = z[:, :, :, xyz[:, 2] == h].swapaxes(3, 4)
                d = np.stack([pdist(x) for x in points.reshape(-1, 36, z.shape[-1])])
                r = rankdata(d, axis=-1)
                r -= r.mean(-1, keepdims=True)
                r /= np.linalg.norm(r, axis=-1, keepdims=True)
                r = r.reshape(2, 7, 2, 2, -1)
                for n, ref in enumerate((r[:, 1:2], r, r[::-1])):
                    stats[..., n] += (r * ref[:, :, :, ::-1]).sum(-1).mean(-1) / 4
            for t, epoch in enumerate(data['step']):
                for d, delay in enumerate(data['delays']):
                    for room in range(2):
                        within, reliability, between = stats[t, d, room]
                        rows.append(dict(weight=int(data['room']), seed=int(data['seed']), motion=motion,
                                         epoch=epoch, delay=delay, cue_room=room, within=within,
                                         repeat=reliability, between=between, gap=np.sqrt(max(0, gap2[t, d])/scale[t, d])))
with open('development_localize.csv', 'w') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
