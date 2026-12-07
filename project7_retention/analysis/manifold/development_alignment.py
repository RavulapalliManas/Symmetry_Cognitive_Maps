"""Does a common learned rotation generalize to held-out edges across the room split?"""
import csv
from pathlib import Path

import numpy as np
from scipy.linalg import null_space, orth
from scipy.spatial.distance import cdist, pdist
from scipy.stats import spearmanr


def cosine(x, y):
    return np.vdot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))


def fit(x, y, eps):
    # Thin factors avoid arbitrary 500-dimensional null-space completions.
    qx, rx = np.linalg.qr(x.T, mode='reduced')
    qy, ry = np.linalg.qr(y.T, mode='reduced')
    u, s, vt = np.linalg.svd(rx @ ry.T, full_matrices=False)
    keep = s > eps * s[0]
    return qx @ u[:, keep], qy @ vt[keep].T


def closest_rotation(a, b):
    # Preserve directions outside the union. Maximize trace on the free subspaces.
    basis = orth(np.column_stack([a, b]))
    left, right = basis.T @ a, basis.T @ b
    free_l, free_r = null_space(left.T), null_space(right.T)
    u, _, vt = np.linalg.svd(free_l.T @ free_r, full_matrices=False)
    q = left @ right.T + (free_l @ u) @ (free_r @ vt.T).T
    assert np.allclose(q.T @ q, np.eye(q.shape[0]), atol=1e-7)
    assert np.allclose(left.T @ q, right.T, atol=1e-7)
    return basis, q


def check():
    rng = np.random.default_rng(774)
    x = rng.normal(size=(50, 5)) @ rng.normal(size=(5, 18))
    y = x @ np.linalg.qr(rng.normal(size=(18, 18)))[0]
    a, b = fit(x[:30], y[:30], .001)
    assert np.allclose(x[30:] @ a @ b.T, y[30:])
    assert cosine(x[30:], y[30:]) < .6


def audit(z, xyz):
    # Independent reconstruction of the primary late similarity and separation.
    checks = []
    for heading in range(4):
        idx = np.flatnonzero(xyz[:, 2] == heading)
        adj = np.argwhere(np.triu(cdist(xyz[idx, :2], xyz[idx, :2], 'cityblock') == 1))
        for room in range(2):
            for fold in range(2):
                x = z[0, room, idx, fold]
                y = z[1, room, idx, 1 - fold]
                checks.append((spearmanr(pdist(x), pdist(y)).statistic,
                              cosine(x[adj[:, 0]] - x[adj[:, 1]], y[adj[:, 0]] - y[adj[:, 1]])))
    return np.mean(checks, axis=0)


def compare(z, xyz, eps):
    # time, room, pose, fold, unit. Train/test cells have no common endpoints.
    result = []
    rng = np.random.default_rng(778)
    parity = (((xyz[:, :2] - xyz[:, :2].min(0)) // 2).sum(1) % 2)
    adj = (cdist(xyz[:, :2], xyz[:, :2], 'cityblock') == 1) & (xyz[:, 2, None] == xyz[None, :, 2])
    for side in (0, 1):
        held = parity == side
        i, j = np.where(np.triu(adj & held[:, None] & held[None, :]))
        for f in (0, 1):
            train, test, shuffled = [], [], []
            for h in range(4):
                ids = np.flatnonzero((~held) & (xyz[:, 2] == h))
                perm = rng.permutation(len(ids))
                for r in range(2):
                    x = z[0, r, ids, f]
                    y = z[1, r, ids, 1 - f]
                    train.append(x - x.mean(0))
                    test.append(y - y.mean(0))
                    shuffled.append((y - y.mean(0))[perm])
            x, y = np.concatenate(train), np.concatenate(test)
            dx = (z[0, :, i, 1 - f] - z[0, :, j, 1 - f]).reshape(-1, z.shape[-1])
            dy = (z[1, :, i, f] - z[1, :, j, f]).reshape(-1, z.shape[-1])
            denominator = np.linalg.norm(dx) * np.linalg.norm(dy)
            scores = []
            for dest in (y, np.concatenate(shuffled)):
                a, b = fit(x, dest, eps)
                scores.append(np.vdot(dx @ a, dy @ b) / denominator)
                basis, q = closest_rotation(a, b)
                rotated = dx + ((dx @ basis) @ (q - np.eye(q.shape[0]))) @ basis.T
                scores.append(np.vdot(rotated, dy) / denominator)
            result.append([cosine(dx, dy), *scores])
    return np.mean(result, axis=0)


if __name__ == '__main__':
    check()
    rows = []
    for file in sorted(Path('development_maps').glob('*.npz')):
        with np.load(file) as data:
            times = list(data['step'])
            z = data['centers'][[times.index(19356), times.index(49850)]].astype(float)
            xyz = data['xyz']
            for k, stage in enumerate(('arrival', 'turn16')):
                shape, axis = audit(z[:, k], xyz)
                for eps in (.001, 1e-7):
                    direct, rotated, complete, shuffled, complete_shuffle = compare(z[:, k], xyz, eps)
                    rows.append(dict(seed=int(data['seed']), room=int(data['room']), stage=stage,
                                     cutoff=eps, shape_direct=shape, axis_direct=axis, identity=direct,
                                     aligned=rotated, shuffle=shuffled, completed=complete, completed_shuffle=complete_shuffle))
    with open('development_alignment.csv', 'w') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
