"""Map geometry and topology of a population code: sRSA, isometry to the room or its quotient,
and the loop count of the position-conditioned manifold.

Ported from project5_symmetry at commit 500248b9 (the AWS bundle ships map_dynamics only):
  srsa                     evaluation/metrics.py srsa (Levenstein et al. 2024 Methods: Spearman
                           of cosine neural distance against Euclidean distance, all state pairs)
  images, quotient_metric, sham_images, neural_geodesic, stress, fold_coincidence
                           analysis/isometry_quotient.py and analysis/run_phase_decoding.py
  lifetimes, noise_floor, betti_from_gap, betti1
                           analysis/tda.py, verbatim
  spectral6                analysis/topology_robustness.py embeddings()['spectral6']
Changes: cells are passed as arrays rather than read from the legacy dataset; srsa subsamples
with a seeded generator; an order-4 sham group is added for the quarter-turn quotient; each
stress is the minimum over neighbour counts KNN, the same for every target and null. One k
fails one ground truth: k = 10 adds shortcuts to fields of width 1.5 cells (stress 0.40 against
0.13 at k = 5), and k = 5 fragments a quarter-turn fold, whose twins fill the nearest slots
(0.44 against 0.19 at k = 10). Codes with fields narrower than about 1.5 cells read as no map.

The loop count of position means is partly forced by sampling: any smooth map of the passable
cells reads b1 = 1 in the ring, and the neural geodesic follows the corridor because no cells
lie in the hole. Topology is read against the untrained network, the view input and the sham
layouts, never alone.

Calibration in the source repository (Report/data/b1_readout_groundtruth.csv): spectral6 +
betti1 with 16 shuffles gives the right b1 on 44 of 45 ideal place codes; PCA-6 on 15 of 45.

Memory: position means n_cells x width x 8 bytes (324 x 500: 1.3 MB); distance matrices
n_cells^2 x 8 bytes (0.8 MB); srsa on at most max_states states, (max_states^2) x 4 bytes
(2000: 16 MB).
"""
from __future__ import annotations

import numpy as np
from ripser import ripser
from scipy.stats import spearmanr

ARENA = 18
COEFF = 47
KNN = (5, 10, 15)
MARGIN = 0.15


def position_means(hidden, cell, n_cells, min_count=8):
    """Mean state per cell index; cells visited fewer than min_count times are dropped.
    Returns (means, kept cell indices)."""
    hidden, cell = np.asarray(hidden, float), np.asarray(cell)
    counts = np.bincount(cell, minlength=n_cells)
    sums = np.zeros((n_cells, hidden.shape[1]))
    np.add.at(sums, cell, hidden)
    keep = np.flatnonzero(counts >= min_count)
    return sums[keep] / counts[keep, None], keep


def srsa(hidden, positions, max_states=2000, seed=0):
    """Spearman r between cosine neural distances and Euclidean spatial distances, all pairs."""
    hidden, positions = np.asarray(hidden, float), np.asarray(positions, float)
    if len(hidden) > max_states:
        index = np.random.default_rng(seed).choice(len(hidden), max_states, replace=False)
        hidden, positions = hidden[index], positions[index]
    unit = hidden / np.maximum(np.linalg.norm(hidden, axis=1, keepdims=True), 1e-8)
    neural = np.clip(1.0 - unit @ unit.T, 0.0, 2.0)
    space = np.sqrt(((positions[:, None] - positions[None]) ** 2).sum(-1))
    iu = np.triu_indices(len(hidden), k=1)
    return float(spearmanr(neural[iu], space[iu]).statistic)


def rot90(xy, arena=ARENA):
    """Quarter turn on 1-based grid coordinates: (x, y) -> (y, N+1-x)."""
    return np.stack([xy[:, 1], (arena + 1) - xy[:, 0]], 1)


def images(cells, group, arena=ARENA):
    """(n, |G|, 2): the orbit of every cell, element 0 the identity."""
    if group == 'c2':
        return np.stack([cells, (arena + 1) - cells], 1)
    if group == 'c4':
        r1 = rot90(cells, arena)
        r2 = rot90(r1, arena)
        return np.stack([cells, r1, r2, rot90(r2, arena)], 1)
    raise ValueError(f'unknown group {group!r}')


def sham_images(cells, order, arena=ARENA):
    """A sham group of the same order that is not a symmetry of any room here: translation by
    half the arena (mod arena) in x for order 2, and in x and y (Z2 x Z2) for order 4.
    Any min-over-images metric shrinks long distances; only a real fold should beat the sham."""
    h = arena // 2
    shift = lambda d: ((cells - 1 + np.array(d)) % arena) + 1
    moves = [(0, 0), (h, 0)] if order == 2 else [(0, 0), (h, 0), (0, h), (h, h)]
    return np.stack([shift(d) for d in moves], 1)


def quotient_metric(cells, group=None):
    """d_{X/G}(x, y) = min over g of ||x - g.y||. group=None gives d_X."""
    cells = np.asarray(cells, float)
    if group is None:
        return np.linalg.norm(cells[:, None, :] - cells[None, :, :], axis=-1)
    if group in ('sham2', 'sham4'):
        orbit = sham_images(cells, int(group[-1])).astype(float)
    else:
        orbit = images(cells, group).astype(float)
    diff = cells[:, None, None, :] - orbit[None, :, :, :]
    return np.linalg.norm(diff, axis=-1).min(axis=2)


def neural_geodesic(means, k=10):
    """Geodesic distances on the k-nearest-neighbour graph over position means (Isomap)."""
    from sklearn.manifold import Isomap
    iso = Isomap(n_neighbors=min(k, len(means) - 1), n_components=2, metric='euclidean')
    iso.fit(means)
    return np.asarray(iso.dist_matrix_)


def stress(neural, target):
    """Kruskal stress-1 of the target metric against the neural one, with an optimal scale."""
    iu = np.triu_indices_from(neural, k=1)
    dn, dt = neural[iu], target[iu]
    ok = np.isfinite(dn) & np.isfinite(dt)
    dn, dt = dn[ok], dt[ok]
    a = float(dn @ dt / (dt @ dt)) if dt @ dt > 0 else 0.0
    return float(np.linalg.norm(dn - a * dt) / (np.linalg.norm(dn) + 1e-12))


def fold_coincidence(means, cells, group):
    """Median cosine between the mean state at a cell and at its first group image (the
    half-turn for c2, the quarter-turn for c4), after subtracting the mean over cells. Near 1
    means the orbit is one point. Uncentred, raw views read 0.986-0.998 in every room, s1
    included, because floor and wall pixels are shared by all views."""
    cells = np.asarray(cells, int)
    means = means - means.mean(0)
    index = {tuple(c): i for i, c in enumerate(cells)}
    orbit = images(cells, group).astype(int)
    cos = []
    for i in range(len(cells)):
        j = index.get(tuple(orbit[i, 1]))
        if j is None or j == i:
            continue
        u, v = means[i], means[j]
        cos.append(float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12)))
    return float(np.median(cos)) if cos else float('nan')


def lifetimes(X, maxdim=1, metric='euclidean', coeff=COEFF):
    """Sorted (descending) finite bar lifetimes per homology dimension."""
    dgms = ripser(np.asarray(X, dtype=float), maxdim=maxdim, coeff=coeff, metric=metric)['dgms']
    out = []
    for d in dgms:
        if len(d) == 0:
            out.append(np.array([]))
            continue
        finite = d[np.isfinite(d[:, 1])]
        lt = finite[:, 1] - finite[:, 0]
        out.append(np.sort(lt)[::-1])
    return out


def noise_floor(X, metric='euclidean', coeff=COEFF, n_shuffles=32, seed=0, percentile=99.0):
    """Longest H1 bar of a cloud with X's per-coordinate marginals and none of its structure."""
    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(seed)
    tops = []
    for _ in range(n_shuffles):
        Z = np.column_stack([rng.permutation(col) for col in X.T])
        lt = lifetimes(Z, maxdim=1, metric=metric, coeff=coeff)[1]
        tops.append(float(lt[0]) if len(lt) else 0.0)
    return float(np.percentile(tops, percentile))


def betti_from_gap(lt, max_betti=4, floor=0.0):
    """(betti, confidence) from the largest multiplicative gap among bars above floor."""
    lt = np.asarray(lt, dtype=float)
    lt = np.sort(lt[lt > 0])[::-1]
    if len(lt) == 0:
        return 0, float('inf')
    if floor > 0:
        if lt[0] <= floor:
            return 0, float(floor / max(lt[0], 1e-12))
        n_sig = min(int((lt > floor).sum()), max_betti)
        term = max(floor, lt[n_sig]) if n_sig < len(lt) else floor
        cand = np.concatenate([lt[:n_sig], [term]])
    else:
        cand = lt[:max_betti + 1]
    if len(cand) == 1:
        return 1, float('inf')
    ratios = cand[:-1] / np.maximum(cand[1:], 1e-12)
    b = int(np.argmax(ratios)) + 1
    return b, float(ratios[b - 1])


def betti1(X, metric='euclidean', n_shuffles=32, seed=0, percentile=99.0, max_betti=4, **kw):
    """Estimated b1 of a point cloud, with its confidence, against a shuffle floor."""
    lt = lifetimes(X, maxdim=1, metric=metric, **kw)[1]
    floor = (noise_floor(X, metric=metric, n_shuffles=n_shuffles, seed=seed,
                         percentile=percentile, **kw) if n_shuffles else 0.0)
    return betti_from_gap(lt, max_betti=max_betti, floor=floor)


def spectral6(means, seed=0):
    from sklearn.manifold import SpectralEmbedding
    return SpectralEmbedding(n_components=6, n_neighbors=min(12, len(means) - 1),
                             random_state=seed).fit_transform(means)


TARGETS = {'X': None, 'XG_c2': 'c2', 'XG_c4': 'c4', 'sham2': 'sham2', 'sham4': 'sham4'}


def map_geometry(means, cells, knn=KNN, seed=0, topology=True):
    """Isometry stresses of the neural geodesic against the room, its quotients, the sham
    groups and a position-shuffled null, each the minimum over knn; twin cosines; the
    spectral6 loop count; and the map class. cells: (n, 2) 1-based coordinates of the rows."""
    cells = np.asarray(cells, float)
    order = np.random.default_rng(seed).permutation(len(cells))
    metrics = {name: quotient_metric(cells, group) for name, group in TARGETS.items()}
    by_k = {}
    for k in knn:
        neural = neural_geodesic(means, k)
        row = {f'stress_{name}': stress(neural, d) for name, d in metrics.items()}
        row['stress_shuffled'] = stress(neural[np.ix_(order, order)], metrics['X'])
        by_k[str(k)] = row
    out = {'n_cells': int(len(cells)), 'by_k': by_k}
    out.update({key: min(row[key] for row in by_k.values()) for key in by_k[str(knn[0])]})
    out['fold_cos_c2'] = fold_coincidence(means, cells, 'c2')
    out['fold_cos_c4'] = fold_coincidence(means, cells, 'c4')
    out['map_class'] = classify(out)
    if topology:
        b, confidence = betti1(spectral6(means, seed), n_shuffles=16, seed=0)
        out['b1'], out['b1_confidence'] = int(b), float(confidence)
    return out


def classify(r, margin=MARGIN):
    """'full' if the room beats the shuffled null and both quotients by margin; 'folded_c4' or
    'folded_c2' if that quotient beats the room and its own sham by margin (c4 checked first,
    as the larger fold); otherwise 'none'."""
    for g, sham in (('c4', 'sham4'), ('c2', 'sham2')):
        q = r[f'stress_XG_{g}']
        if q < r['stress_X'] - margin and q < r[f'stress_{sham}'] - margin:
            return f'folded_{g}'
    if r['stress_X'] < r['stress_shuffled'] - margin and r['stress_X'] < min(r['stress_XG_c2'], r['stress_XG_c4']) - margin:
        return 'full'
    return 'none'
