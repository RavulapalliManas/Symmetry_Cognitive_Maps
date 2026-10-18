"""Detect and decode ring or toroidal state spaces that emerge in population activity.

Follows the persistent-cohomology approach used for grid-cell modules (Gardner et
al. 2022, Nature) and head-direction cells (Chaudhuri et al. 2019; Rybakken et al.
2019): standardize units, reduce with PCA, downsample to a bounded point cloud,
compute persistent cohomology over a prime field, count bars that outlive every
bar of a temporal-shift null, and decode circular coordinates from the longest H1
cocycles (de Silva, Morozov and Vejdemo-Johansson 2011). Nothing here is fed back
into a model: it reads activity only.

Reported bar counts are the number of bars above the null maximum, not certified
Betti numbers. A torus signature is one H0, two H1 and one H2 bar above the null.

The primary null is a population of smooth random fields sampled at the same
positions as the data, with matched within-position noise: it asks whether the
code has loops or voids beyond those of any smooth spatial map of the same space.
Ground truth (tests/test_emergence.py): a temporal-shift null, which destroys all
spatial structure, passed spurious loops in a flat arena (0.351 and 0.305 against
a null maximum of 0.23 after radius scaling); the smooth-field null passed none and
recovered the planted torus as two H1 bars and one H2 bar.

Settings against the field (verified 2026-10-18, map_dynamics/docs/SOURCES.md):
PCA to 6 components and Z47 coefficients as in Gardner et al. (2022) and Rybakken
et al. (2019). Deviations: furthest-point sampling to at most 400 points instead of
Gardner's fuzzy downsampling to 1,200 (H2 cost), and the smooth-field null as the
primary null; Gardner's time-roll null (a heuristic in their words) is reported too.

Memory: the cloud is at most max_points x n_components x 8 bytes; ripser holds an
O(max_points^2) distance matrix (500 points: 2 MB) and, for H2, combinatorial
workspace that grows with points; keep max_points <= 400 when maxdim is 2.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr


def radius_scaled(cloud):
    """Divide a cloud by its centred RMS radius so bar lengths compare across clouds."""
    cloud = np.asarray(cloud, dtype=float)
    radius = np.sqrt(((cloud - cloud.mean(0)) ** 2).sum(1).mean())
    return cloud / (radius if radius > 0 else 1.0)


def smooth_field_null(positions, n_units, sigma, rng, noise=0.0, n_features=300):
    """Smooth random fields at continuous positions (random Fourier features, Gaussian kernel)."""
    positions = np.asarray(positions, dtype=float)
    w = rng.normal(0, 1 / sigma, size=(n_features, positions.shape[1]))
    b = rng.uniform(0, 2 * np.pi, n_features)
    fields = np.cos(positions @ w.T + b) @ rng.normal(size=(n_features, n_units))
    return fields + noise * fields.std() * rng.standard_normal(fields.shape)


def within_cell_noise(activity, cells):
    """Fraction of z-scored variance that lies within cells (matched noise for cell nulls)."""
    activity = np.asarray(activity, dtype=float)
    keep = activity.std(0) > 0
    z = (activity[:, keep] - activity[:, keep].mean(0)) / activity[:, keep].std(0)
    counts = np.bincount(cells)
    means = np.zeros((len(counts), z.shape[1]))
    np.add.at(means, cells, z)
    means /= np.maximum(counts, 1)[:, None]
    return float(((z - means[cells]) ** 2).mean())


def cell_field_null(cell_fields, cells, rng, noise_fraction):
    """Null samples: each sample takes its cell's smooth field plus matched noise."""
    fields = np.asarray(cell_fields, dtype=float)
    fields = (fields - fields.mean(0)) / fields.std(0)
    signal = fields[cells]
    scale = np.sqrt(noise_fraction / max(1 - noise_fraction, 1e-6))
    return signal + scale * rng.standard_normal(signal.shape)


def reduce_population(activity, n_components, rng=None):
    """Z-score units with nonzero variance, then project on the leading principal axes."""
    activity = np.asarray(activity, dtype=float)
    keep = activity.std(0) > 0
    z = (activity[:, keep] - activity[:, keep].mean(0)) / activity[:, keep].std(0)
    _, _, vt = np.linalg.svd(z - z.mean(0), full_matrices=False)
    return z @ vt[:n_components].T


def downsample(points, max_points, rng, density_quantile=0.1, k=10):
    """Drop the sparsest points, then pick max_points by greedy furthest-point sampling.

    Returns the selected row indices. The density filter removes isolated points
    that would otherwise create short spurious bars.
    """
    points = np.asarray(points, dtype=float)
    n = len(points)
    if n > 4000:
        points_idx = rng.choice(n, 4000, replace=False)
    else:
        points_idx = np.arange(n)
    sub = points[points_idx]
    distance = np.sqrt(((sub[:, None] - sub[None]) ** 2).sum(-1))
    knn = np.sort(distance, axis=1)[:, min(k, len(sub) - 1)]
    dense = points_idx[knn <= np.quantile(knn, 1 - density_quantile)]
    chosen = [int(rng.choice(dense))]
    nearest = np.sqrt(((points[dense] - points[chosen[0]]) ** 2).sum(-1))
    while len(chosen) < min(max_points, len(dense)):
        nxt = int(np.argmax(nearest))
        chosen.append(int(dense[nxt]))
        nearest = np.minimum(nearest, np.sqrt(((points[dense] - points[dense[nxt]]) ** 2).sum(-1)))
    return np.array(chosen)


def cohomology(cloud, maxdim=2, coeff=47):
    from ripser import ripser
    return ripser(cloud, maxdim=maxdim, coeff=coeff, do_cocycles=True)


def lifetimes(diagram):
    finite = diagram[np.isfinite(diagram[:, 1])]
    return np.sort(finite[:, 1] - finite[:, 0])[::-1]


def bars_above_null(result, null_results):
    """Per dimension: bars longer than the longest bar of every null cloud."""
    out = {}
    for dim in range(len(result['dgms'])):
        observed = lifetimes(result['dgms'][dim])
        null_max = max((lifetimes(r['dgms'][dim])[:1].tolist() or [0.0])[0] for r in null_results)
        out[dim] = {'count': int((observed > null_max).sum()), 'null_max': float(null_max),
                    'top': observed[:3].tolist()}
    return out


def circular_coordinate(cloud, result, bar_rank=0, coeff=47, scale=0.9):
    """Circular coordinate in [0, 1) for each cloud point from the bar_rank-th longest H1 cocycle.

    Edges shorter than birth + scale * (death - birth) form the graph; the cocycle is
    lifted to integers in (-coeff/2, coeff/2]; f minimizes ||alpha - delta f||_2 and
    the coordinate is f mod 1 (de Silva, Morozov and Vejdemo-Johansson 2011). The
    default scale 0.9 follows Rybakken et al. (2019); Gardner et al. (2022) use 0.99
    of the second H1 bar.
    """
    diagram = result['dgms'][1]
    finite = np.flatnonzero(np.isfinite(diagram[:, 1]))
    order = finite[np.argsort(diagram[finite, 1] - diagram[finite, 0])[::-1]]
    index = order[bar_rank]
    birth, death = diagram[index]
    epsilon = birth + scale * (death - birth)
    cloud = np.asarray(cloud, dtype=float)
    n = len(cloud)
    distance = np.sqrt(((cloud[:, None] - cloud[None]) ** 2).sum(-1))
    i, j = np.nonzero(np.triu(distance < epsilon, k=1))
    alpha = np.zeros(len(i))
    position = {(a, b): e for e, (a, b) in enumerate(zip(i, j))}
    for high, low, value in result['cocycles'][1][index]:
        lifted = value if value <= coeff // 2 else value - coeff
        a, b = int(min(low, high)), int(max(low, high))
        sign = 1.0 if (int(high), int(low)) == (b, a) else -1.0
        if (a, b) in position:
            alpha[position[(a, b)]] += sign * lifted
    rows = np.repeat(np.arange(len(i)), 2)
    cols = np.column_stack([i, j]).ravel()
    vals = np.tile([-1.0, 1.0], len(i))
    delta = sparse.csr_matrix((vals, (rows, cols)), shape=(len(i), n))
    f = lsqr(delta, alpha, atol=1e-10, btol=1e-10)[0]
    return np.mod(f, 1.0), float(epsilon)


def extend_coordinate(cloud_points, coordinate, points):
    """Assign every point the coordinate of its nearest cloud point."""
    distance = ((np.asarray(points)[:, None] - np.asarray(cloud_points)[None]) ** 2).sum(-1)
    return coordinate[np.argmin(distance, axis=1)]
