"""Cross-walk comparisons of maps across training. Run next to development_maps/."""
import csv
import json
from pathlib import Path

import numpy as np
import rh
from scipy.spatial.distance import cdist, pdist
from scipy.stats import rankdata


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-30)


def ranks(x):
    z = rankdata(x, axis=-1)
    return unit(z - z.mean(-1, keepdims=True))


def time_similarity(features):
    """Mean of the two cross-history correlations at corresponding room and heading."""
    a, b = features[:, :, 0], features[:, :, 1]
    cross = np.einsum('trd,srd->ts', a, b, optimize=True) / a.shape[1]
    return (cross + cross.T) / 2


def future_views(w, poses, backwards):
    transitions = w.nxt.copy()
    if backwards:
        opposite = w.nxt[1, w.nxt[1]]
        assert np.array_equal(opposite[opposite], np.arange(len(opposite)))
        transitions[2] = opposite[w.nxt[2, opposite]]
    values = w.view.astype(float)
    horizons = []
    for _ in range(5):
        values = sum(p * values[dest] for p, dest in zip(w.probs, transitions))
        horizons.append(values[poses])
    return np.concatenate(horizons, axis=1)


def errors(y, features, masks):
    # Predict each geometry separately. Columns of y correspond to checkpoints.
    total = np.zeros((3, y.shape[1]))
    for train, test in (masks, masks[::-1]):
        for j, columns in enumerate(([0, 1, 2, 3], [0, 1, 2, 3, 4], [0, 1, 2, 3, 5])):
            design = features[:, columns]
            weights = np.linalg.lstsq(design[train], y[train], rcond=None)[0]
            total[j] += ((y[test] - design[test] @ weights)**2).sum(0)
    return total


def geometry(z, xyz, views, forecasts, times):
    # Input: time, room, pose, history half, unit.
    nt = len(times)
    shape = np.zeros((nt, nt))
    axes = np.zeros_like(shape)
    near = np.zeros(nt)
    image_near = 0.
    image_shape = np.zeros(nt)
    shuffled = np.zeros(nt)
    errs = np.zeros((3, nt))
    edge_power = np.zeros(nt)
    gap_power = np.zeros(nt)
    warp_power = np.zeros(nt)
    pr = np.zeros(nt)
    rng = np.random.default_rng(732)
    for h in range(4):
        ids = np.flatnonzero(xyz[:, 2] == h)
        xy = xyz[ids, :2]
        geo = pdist(xy, 'cityblock')
        ii, jj = np.triu_indices(len(ids), 1)
        adj = cdist(xy, xy, 'cityblock') == 1
        i, j = ii[geo == 1], jj[geo == 1]
        x = z[:, :, ids].transpose(0, 1, 3, 2, 4).astype(float)
        diff = x[:, :, :, i, :] - x[:, :, :, j, :]
        axes += time_similarity(unit(diff.reshape(nt, 2, 2, -1))) / 4
        edge_power += (diff[:, :, 0] * diff[:, :, 1]).sum(-1).mean((1, 2)) / 4
        delta = x[:, 1] - x[:, 0]
        gap_power += (delta[:, 0] * delta[:, 1]).sum(-1).mean(-1) / 4
        # Residual relative to the global offset is computed below, across headings.
        image = pdist(views[ids], 'sqeuclidean')
        baseline = np.stack([np.ones(len(ii)), geo, pdist(xy), image,
                             *[pdist(f[ids], 'sqeuclidean') for f in forecasts]], axis=1)
        parity = xy.sum(1) % 2
        masks = [(parity[ii] == k) & (parity[jj] == k) for k in range(2)]
        image_dist = cdist(views[ids], views[ids])
        np.fill_diagonal(image_dist, np.inf)
        ties = np.isclose(image_dist, image_dist.min(1, keepdims=True), rtol=1e-10, atol=1e-12)
        image_near += ((ties * adj).sum(1) / ties.sum(1)).mean() / 4
        ds = np.array([pdist(v, 'sqeuclidean') for v in x.reshape(-1, len(ids), x.shape[-1])])
        ds = ds.reshape(nt, 2, 2, -1)
        rs = ranks(ds)
        shape += time_similarity(rs) / 4
        image_shape += (rs @ ranks(image)).mean((1, 2)) / 4
        pm = rng.permutation(len(ids))
        pairid = np.zeros((len(ids), len(ids)), int)
        pairid[ii, jj] = pairid[jj, ii] = np.arange(len(ii))
        shuffled += (rs[:, :, 0] * rs[-1, :, 1, :][:, pairid[pm[ii], pm[jj]]]).sum(-1).mean(1) / 4
        # Unbiased cross-half squared distance for independently sampled paths.
        cross = np.einsum('trpu,trqu->trpq', x[:, :, 0], x[:, :, 1], optimize=True)
        diag = np.diagonal(cross, axis1=-2, axis2=-1)
        cvd = diag[:, :, ii] + diag[:, :, jj] - cross[:, :, ii, jj] - cross[:, :, jj, ii]
        for r in range(2):
            errs += errors(cvd[:, r].T, baseline, masks)
        for t in range(nt):
            for r in range(2):
                mean = x[t, r].mean(0)
                mean -= mean.mean(0)
                gram = mean @ mean.T
                pr[t] += np.trace(gram)**2 / np.sum(gram**2) / 8
                dist = cdist(x[t, r, 0], x[t, r, 1])
                np.fill_diagonal(dist, np.inf)
                for d in (dist, dist.T):
                    ties = np.isclose(d, d.min(1, keepdims=True), rtol=1e-10, atol=1e-12)
                    near[t] += ((ties * adj).sum(1) / ties.sum(1)).mean() / 16
        # Instruments must distinguish a forward target from its reverse.
        for col in (4, 5):
            sanity = errors(baseline[:, col, None], baseline, masks)[:, 0]
            assert sanity[col - 3] < 1e-12 * sanity[0] and sanity[6 - col] > 1e-8 * sanity[0]
    delta = z[:, 1].astype(float) - z[:, 0]
    for parity in (0, 1):
        test = xyz[:, :2].sum(1) % 2 == parity
        residual = delta[:, test] - delta[:, ~test].mean(1, keepdims=True)
        warp_power += (residual[:, :, 0] * residual[:, :, 1]).sum(-1).mean(1) / 2
    vals = dict(near=near, image_near=np.repeat(image_near, nt), image_shape=image_shape,
                shape_final=shape[:, -1], axis_final=axes[:, -1], shuffle_final=shuffled,
                shape_repeat=shape.diagonal(), axis_repeat=axes.diagonal(), dim=pr,
                edge=np.sqrt(edge_power), gap=np.sqrt(np.maximum(0, gap_power) / edge_power),
                warp_squared_edges=warp_power / edge_power,
                forward_gain=1 - errs[1] / errs[0], backward_gain=1 - errs[2] / errs[0])
    return vals, shape, axes


def checks():
    rng = np.random.default_rng(824)
    x = rng.normal(size=(36, 16))
    orth = np.linalg.qr(rng.normal(size=(16, 16)))[0]
    rot, translated, perm = x @ orth, x + 3, x[rng.permutation(len(x))]
    ds = ranks(np.stack([pdist(v) for v in (x, rot, translated, perm)]))
    assert np.allclose((ds @ ds[0])[:3], 1) and abs(ds[3] @ ds[0]) < .5
    vectors = unit(np.stack([np.diff(v, axis=0).ravel() for v in (x, rot, translated)]))
    assert abs(vectors[0] @ vectors[1]) < .5 and np.isclose(vectors[0] @ vectors[2], 1)


def projection(z, xyz):
    ids = np.flatnonzero(xyz[:, 2] == 0)
    x = z[:, :, ids].mean(3).astype(float)
    x -= x.mean(axis=(1, 2), keepdims=True)
    pool = x.reshape(-1, x.shape[-1])
    _, basis = np.linalg.eigh(pool.T @ pool)
    coords = x @ basis[:, -3:][:, ::-1]
    fraction = (coords**2).sum((1, 2, 3)) / (x**2).sum((1, 2, 3))
    return dict(coords=coords.round(4).tolist(), captured=fraction.round(4).tolist())


if __name__ == '__main__':
    checks()
    w = rh.W()
    poses = np.flatnonzero((w.tab['ctype'] == 0) & (w.tab['label'] == 0))
    forecasts = [future_views(w, poses, backwards) for backwards in (False, True)]
    rows, matrices, viewer = [], {}, {}
    for f in sorted(Path('development_maps').glob('*.npz')):
        with np.load(f) as data:
            z, xyz, views, times = (data[k] for k in ('centers', 'xyz', 'views', 'step'))
            assert np.array_equal(views, w.view[poses]) and np.array_equal(xyz, w.world.pose[poses])
            seed, room = int(data['seed']), int(data['room'])
            hashes = data['sha']
        for k, stage in enumerate(('arrival', 'turn16')):
            vals, shape, axes = geometry(z[:, k], xyz, views, forecasts, times)
            key = f'{room}_{seed}_{stage}'
            matrices[key + '_shape'], matrices[key + '_axis'] = shape, axes
            viewer[key] = projection(z[:, k], xyz)
            for t, step in enumerate(times):
                rows.append(dict(room=room, seed=seed, stage=stage, step=step, sha=hashes[t],
                                 **{name: arr[t] for name, arr in vals.items()}))
        print(f.stem, flush=True)
    with open('development_geometry.csv', 'w') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed('development_matrices.npz', times=times, **matrices)
    with open('development_projection.json', 'w') as stream:
        json.dump(dict(xy=xyz[xyz[:, 2] == 0, :2].tolist(), times=times.tolist(), maps=viewer), stream,
                  separators=(',', ':'))
