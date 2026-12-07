"""Pure numpy measures of the geometry follow-up (EXPERIMENT_LEDGER.md section 40, workstream G).
No network and no torch here; every function has a known-answer test in
tests/project7_retention/test_geometry_followup.py.

G7  goal-distance readout: ridge, held-out cells, R^2 per goal, mean over goals.
G4  vision autocorrelation length along paths, in cells.
G2  (shape, partition) population-vector correlation matrix and the Spearman of two matrices.
Stats  t interval, Spearman, cluster bootstrap, exact permutation p.

Peak memory (stated before launch): ridge: X (n x d) float64, n <= 20,736 states, d = 500: 83 MB, plus the
d x d Gram matrices; autocorrelation: V (200 paths x 200 steps x D = 147) float32 = 23 MB plus the same
again centred; partition correlation: 90 blocks x 36 positions x d <= 500 float64 = 13 MB.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.stats import rankdata, t as t_dist

# ------------------------------------------------------------------ stats


def t_ci(v, level: float = 0.95) -> dict:
    v = np.asarray([x for x in np.asarray(v, float).ravel() if np.isfinite(x)])
    n = len(v)
    if n == 0:
        return dict(n=0, mean=float('nan'), lo=float('nan'), hi=float('nan'))
    m = float(v.mean())
    if n < 2:
        return dict(n=n, mean=m, lo=float('nan'), hi=float('nan'))
    h = float(t_dist.ppf(0.5 + level / 2, n - 1) * v.std(ddof=1) / np.sqrt(n))
    return dict(n=n, mean=m, lo=m - h, hi=m + h)


def spearman(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float('nan')
    rx, ry = rankdata(x[ok]), rankdata(y[ok])
    if rx.std() == 0 or ry.std() == 0:
        return float('nan')
    return float(np.corrcoef(rx, ry)[0, 1])


def cluster_bootstrap_spearman(x, y, clusters, n_boot: int = 2000, seed: int = 0) -> dict:
    """Spearman of (x, y) and a 95% percentile interval from resampling whole clusters (world conditions) with
    replacement: the unit of replication that the world sets, not the network."""
    x, y, c = np.asarray(x, float), np.asarray(y, float), np.asarray(clusters)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, c = x[ok], y[ok], c[ok]
    labels = np.unique(c)
    members = {k: np.flatnonzero(c == k) for k in labels}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        pick = rng.choice(labels, len(labels), replace=True)
        idx = np.concatenate([members[k] for k in pick])
        out.append(spearman(x[idx], y[idx]))
    out = np.array([o for o in out if np.isfinite(o)])
    lo, hi = (np.percentile(out, [2.5, 97.5]) if len(out) else (float('nan'), float('nan')))
    return dict(rho=spearman(x, y), n=int(len(x)), n_clusters=int(len(labels)), lo=float(lo), hi=float(hi),
                n_boot_valid=int(len(out)))


def exact_permutation_p(x, y, two_sided: bool = False) -> dict:
    """Exact permutation p of the Spearman rho of n <= 8 paired values (all n! orderings of y)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if n > 8:
        raise ValueError('exact permutation only for n <= 8')
    obs = spearman(x, y)
    vals = np.array([spearman(x, y[list(p)]) for p in itertools.permutations(range(n))])
    p = float(np.mean(np.abs(vals) >= abs(obs) - 1e-12)) if two_sided else float(np.mean(vals >= obs - 1e-12))
    return dict(rho=obs, n=n, p=p, n_perm=int(len(vals)))


# ------------------------------------------------------------------ G7: goal-distance readout
def goal_cells(n_cells: int, n_goals: int = 20, seed: int = 0) -> np.ndarray:
    """Goal cell indices (into the sorted unique cells): n_goals drawn without replacement with default_rng(seed)."""
    return np.sort(np.random.default_rng(seed).choice(n_cells, min(n_goals, n_cells), replace=False))


def goal_targets(pose_xy: np.ndarray, goals: np.ndarray):
    """Targets (N, n_goals): shortest 4-connected path length between each state's cell and each goal cell; inf if
    unreachable. Also returns the cell index of every state. Uses geometry_g3.cell_graph (the geodesic of G3)."""
    from scipy.sparse.csgraph import shortest_path
    from project7_retention.analysis import geometry_g3 as g3
    cells, inv = np.unique(pose_xy, axis=0, return_inverse=True)
    inv = inv.ravel()
    D = shortest_path(g3.cell_graph(cells), directed=False, unweighted=True, indices=goals)      # (goals, cells)
    return D.T[inv], inv


def ridge_cv_r2(X: np.ndarray, Y: np.ndarray, groups: np.ndarray, n_folds: int = 5, alpha: float = 100.0,
                seed: int = 0) -> dict:
    """Held-out R^2 of a ridge readout of every column of Y from X.

    Folds: the unique values of `groups` (cells; every heading of a cell stays in one fold) are shuffled with
    default_rng(seed) and dealt into n_folds. X is standardised with train-fold mean and sd (sd < 1e-8 -> the
    column is dropped), alpha is the ridge penalty on standardised columns, Y is centred on the train fold.
    R^2 per column = 1 - SSE / SST over all held-out rows with a finite target (SST about the mean of those rows).
    Returns r2 (per column), mean_r2 and n per column."""
    n, d = X.shape
    X = np.asarray(X, float)
    u = np.unique(groups)
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(rng.permutation(u), np.arange(len(u)) % n_folds))
    fold = np.array([fold_of[g] for g in groups])
    fin = np.isfinite(Y)
    pred = np.full(Y.shape, np.nan)
    for f in range(n_folds):
        te, tr = fold == f, fold != f
        mu, sd = X[tr].mean(0), X[tr].std(0)
        use = sd > 1e-8
        Xtr = (X[tr][:, use] - mu[use]) / sd[use]
        Xte = (X[te][:, use] - mu[use]) / sd[use]
        G = Xtr.T @ Xtr + alpha * np.eye(Xtr.shape[1])
        if fin[tr].all():
            ym = Y[tr].mean(0)
            W = np.linalg.solve(G, Xtr.T @ (Y[tr] - ym))
            pred[te] = Xte @ W + ym
        else:
            for j in range(Y.shape[1]):
                m = tr & fin[:, j]
                mu_j = X[m].mean(0)
                Xj = (X[m][:, use] - mu_j[use]) / sd[use]
                ym = Y[m, j].mean()
                Gj = Xj.T @ Xj + alpha * np.eye(Xj.shape[1])
                W = np.linalg.solve(Gj, Xj.T @ (Y[m, j] - ym))
                pred[te, j] = ((X[te][:, use] - mu_j[use]) / sd[use]) @ W + ym
    r2, cnt = [], []
    for j in range(Y.shape[1]):
        m = fin[:, j] & np.isfinite(pred[:, j])
        y, p = Y[m, j], pred[m, j]
        sst = float(((y - y.mean()) ** 2).sum())
        r2.append(1.0 - float(((y - p) ** 2).sum()) / sst if sst > 0 else float('nan'))
        cnt.append(int(m.sum()))
    r2 = np.array(r2)
    return dict(r2=r2, mean_r2=float(np.nanmean(r2)) if np.isfinite(r2).any() else float('nan'), n=cnt)


def g7_readout(M: np.ndarray, states: np.ndarray, targets: np.ndarray, cell_of_state: np.ndarray,
               alphas=(100.0,), shuffle_seed: int = 1) -> dict:
    """G7 primary for one network. M: (n_kept, H) per-state mean codes of the states `states`; targets (N, goals),
    cell_of_state (N,). Returns the R^2 at each alpha, and the same with the rows of M permuted over states
    (shuffled-readout control, default_rng(shuffle_seed))."""
    Y, g = targets[states], cell_of_state[states]
    out = {}
    for a in alphas:
        out[f'r2_alpha{a:g}'] = ridge_cv_r2(M, Y, g, alpha=a)['mean_r2']
        Ms = M[np.random.default_rng(shuffle_seed).permutation(len(M))]
        out[f'r2_shuffled_alpha{a:g}'] = ridge_cv_r2(Ms, Y, g, alpha=a)['mean_r2']
    out['n_states'] = int(len(states))
    out['n_goals'] = int(targets.shape[1])
    return out


# ------------------------------------------------------------------ G4: vision autocorrelation length
def autocorr_length(V: np.ndarray, xy: np.ndarray, hd: np.ndarray, lags=range(1, 151), r_max: int = 60,
                    same_heading: bool = True, min_pairs: int = 30) -> dict:
    """Spatial autocorrelation length of the view along paths, in cells.

    V (P, T, D) mean views at each step, xy (P, T, 2) cell coordinates, hd (P, T) heading. mu is the mean of V
    over all steps, var = mean |V - mu|^2. For every lag tau and path step t the pair (t, t + tau) contributes
    C = (V_t - mu).(V_{t+tau} - mu) / var to the bin round(|xy_{t+tau} - xy_t|), restricted to equal headings when
    same_heading. The length is the first bin (count >= min_pairs) where the binned mean falls below 1/e, by linear
    interpolation from the previous bin; nan when it never does (flag crossed = False). The temporal length is the
    same on the lag axis, all pairs: steps until the mean over t of C falls below 1/e."""
    P, T, D = V.shape
    mu = V.reshape(-1, D).mean(0)
    Vc = (V - mu).astype(np.float32)
    var = float((Vc.astype(np.float64) ** 2).sum(-1).mean())
    sums, cnts = np.zeros(r_max + 1), np.zeros(r_max + 1)
    ct, ct_lags = [], []
    for tau in lags:
        if tau >= T:
            break
        dot = (Vc[:, :-tau] * Vc[:, tau:]).sum(-1) / var                          # (P, T - tau)
        ct.append(float(dot.mean()))
        ct_lags.append(tau)
        r = np.linalg.norm((xy[:, tau:] - xy[:, :-tau]).astype(float), axis=-1)
        keep = (hd[:, tau:] == hd[:, :-tau]) if same_heading else np.ones_like(dot, bool)
        b = np.rint(r[keep]).astype(int)
        w = dot[keep]
        ok = b <= r_max
        np.add.at(sums, b[ok], w[ok])
        np.add.at(cnts, b[ok], 1)
    good = cnts >= min_pairs
    rr = np.flatnonzero(good)
    C = sums[good] / cnts[good]
    thr = 1.0 / np.e
    length, crossed = float('nan'), False
    for i in range(len(C)):
        if C[i] < thr:
            if i == 0:
                length = float(rr[0])
            else:
                f = (C[i - 1] - thr) / (C[i - 1] - C[i])
                length = float(rr[i - 1] + f * (rr[i] - rr[i - 1]))
            crossed = True
            break
    tl, tcrossed = float('nan'), False
    for i, c in enumerate(ct):
        if c < thr:
            if i == 0:
                tl = float(ct_lags[0])
            else:
                f = (ct[i - 1] - thr) / (ct[i - 1] - c)
                tl = float(ct_lags[i - 1] + f * (ct_lags[i] - ct_lags[i - 1]))
            tcrossed = True
            break
    return dict(length_cells=length, crossed=crossed, length_steps=tl, crossed_steps=tcrossed,
                bins=rr.tolist(), C=C.tolist(), n_pairs=int(cnts.sum()), var=var,
                max_bin_with_pairs=int(rr.max()) if len(rr) else -1)


# ------------------------------------------------------------------ G2: (shape, partition) PV correlation
def cell_means(pose_xy: np.ndarray, sums: np.ndarray, counts: np.ndarray, min_visits: int = 5):
    """Per-cell mean over headings of per-state sums: (cells (n, 2), F (n, d)) with NaN rows for cells with fewer
    than min_visits visits in total. counts = ones gives the unweighted mean over headings."""
    cells, inv = np.unique(pose_xy, axis=0, return_inverse=True)
    inv = inv.ravel()
    S = np.zeros((len(cells), sums.shape[1]))
    C = np.zeros(len(cells))
    np.add.at(S, inv, sums)
    np.add.at(C, inv, counts)
    F = S / np.maximum(C, 1)[:, None]
    F[C < min_visits] = np.nan
    return cells, F


def lee_block_index(cells: np.ndarray, block: int = 19, part: int = 6, cols: int = 5, n_shapes: int = 10):
    """For cells (col, row) of the 'all' lee_shapes world: (block id = shape * 9 + partition, position id within
    the 6 x 6 partition). Shape i sits at offset ((i // cols) * block, (i % cols) * block) in (row, col).
    Partition = (local row // 6) * 3 + local col // 6, position = (local row % 6) * 6 + local col % 6."""
    col, row = cells[:, 0], cells[:, 1]
    shape = ((row - 1) // block) * cols + (col - 1) // block
    lr, lc = (row - 1) % block, (col - 1) % block
    ok = (lr < 3 * part) & (lc < 3 * part) & (shape < n_shapes)
    pid = (lr // part) * 3 + lc // part
    pos = (lr % part) * part + lc % part
    return np.where(ok, shape * 9 + pid, -1), np.where(ok, pos, -1)


def partition_pv_corr(F: np.ndarray, block_id: np.ndarray, pos_id: np.ndarray, n_blocks: int = 90,
                      n_pos: int = 36) -> dict:
    """(n_blocks x n_blocks) population-vector correlation between partitions: for partitions a and b and every
    aligned position u (same offset inside the 6 x 6 partition) the Pearson correlation over features of F at the
    cell (a, u) and the cell (b, u); the matrix entry is the mean over the positions where both cells have a
    finite, non-constant vector. NaN where a partition is blocked or no position is shared."""
    d = F.shape[1]
    B = np.full((n_blocks, n_pos, d), np.nan)
    ok = (block_id >= 0) & np.isfinite(F).all(1)
    B[block_id[ok], pos_id[ok]] = F[ok]
    Z = B - B.mean(-1, keepdims=True)
    nrm = np.sqrt((Z ** 2).sum(-1, keepdims=True))
    good = np.isfinite(nrm[..., 0]) & (nrm[..., 0] > 1e-12)
    Z = np.where(good[..., None], Z / np.where(nrm > 1e-12, nrm, 1.0), 0.0)
    num = np.einsum('aud,bud->ab', Z, Z)
    den = good.astype(float) @ good.astype(float).T
    R = np.where(den > 0, num / np.maximum(den, 1), np.nan)
    present = np.zeros(n_blocks, bool)
    present[np.unique(block_id[ok])] = True
    R[~present] = np.nan
    R[:, ~present] = np.nan
    return dict(R=R, n_positions=den)


def matrix_spearman(A: np.ndarray, B: np.ndarray, block_shape: np.ndarray | None = None, cross_only: bool = False) -> float:
    """Spearman between the off-diagonal upper triangles of two square matrices over entries finite in both;
    cross_only keeps pairs of partitions from different shapes (block_shape = shape index of each block)."""
    iu = np.triu_indices(A.shape[0], 1)
    a, b = A[iu], B[iu]
    if cross_only:
        keep = block_shape[iu[0]] != block_shape[iu[1]]
        a, b = a[keep], b[keep]
    return spearman(a, b)
