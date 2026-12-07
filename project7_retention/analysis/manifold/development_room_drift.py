"""Dissect within-epoch deformation using a room vector estimated on disjoint cells."""
import csv
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr


def unit(x):
    return x / np.linalg.norm(x)


def corr(a, b, axis):
    if axis is not None:
        a = a - (a @ axis)[..., None] * axis
        b = b - (b @ axis)[..., None] * axis
    return spearmanr(pdist(a), pdist(b)).statistic


def measure(z, xyz, head):
    # z: two runtime delays, two rooms, poses, path halves, units
    parity = (((xyz[:, :2] - xyz[:, :2].min(0)) // 2).sum(1) % 2)
    acc = np.zeros((2, 4))
    cv = np.zeros(2)
    rng = np.random.default_rng(81135)
    for side in (0, 1):
        train = parity != side
        early = z[0].mean(2)
        axis = unit((early[1] - early[0])[train].mean(0))
        spatial = []
        for r in range(2):
            for h in range(4):
                local = early[r, train & (xyz[:, 2] == h)]
                spatial.extend(local - local.mean(0))
        _, _, v = np.linalg.svd(np.asarray(spatial), full_matrices=False)
        axes = (None, axis, rng.permutation(axis), v[0])
        for r in range(2):
            for h in range(4):
                idx = np.flatnonzero((~train) & (xyz[:, 2] == h))
                for f in (0, 1):
                    a, b = z[0, r, idx, f], z[1, r, idx, 1 - f]
                    for k, vec in enumerate(axes):
                        acc[r, k] += corr(a, b, vec) / 16
                    cv[r] += corr(z[1, r, idx, f], b, None) / 16
    logits = z @ head['weight'].numpy().astype(float).T + head['bias'].numpy()
    margins = logits[..., 1] - logits[..., 0]
    correct = (logits.argmax(-1) == np.arange(2)[None, :, None, None]).mean((2, 3))
    return acc, cv, correct, margins.mean((2, 3))


if __name__ == '__main__':
    with open('m7_door_width.csv') as f:
        index = {r['run']: Path(r['checkpoint']).parent for r in csv.DictReader(f) if r['door_lag'] == 'door_gt50'}
    rows = []
    for motion in ('turn', 'stay'):
        for f in sorted(Path('development_delay_' + motion).glob('*_w1_*.npz')):
            head = torch.load(index[f.stem] / 'ckpt_49850.pt', map_location='cpu', weights_only=False)['room_readout']
            with np.load(f) as data:
                assert data['step'][1] == 49850
                delays = list(data['delays'])
                z = data['centers'][1, [delays.index(4), delays.index(32)]].astype(float)
                stats, repeat, correct, margin = measure(z, data['xyz'], head)
                for r in range(2):
                    raw, removed, shuffled, spatial = stats[r]
                    rows.append(dict(motion=motion, seed=int(data['seed']), cue_room=r, full=raw,
                                     remove_room=removed, remove_shuffle=shuffled, remove_space_pc=spatial,
                                     repeat32=repeat[r], correct4=correct[0,r], correct32=correct[1,r],
                                     logit4=margin[0,r], logit32=margin[1,r]))
    with open('development_room_drift.csv', 'w') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
