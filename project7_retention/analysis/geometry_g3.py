#!/usr/bin/env python3
"""G3 (graded predictive distance, master spec Part 8 Group G, rule R1) on networks that already
exist, and the geometric descriptors of the G1, G4 and G5 worlds. No training.

Places. A place is a Markov state of the world (cell and heading); the network side of a place is
the mean hidden state over every visit to it (repeated visits are averaged, never overwritten).

Oracle distances between states s and s' (P: the policy matrix of the random walk, N x N):
  pred_aggH  D_H = sqrt(mean over k = 1..H of pred_k^2), H = max(KS) = 5: the distance a learner trained on
             horizons 1..H with equal weight sees (theory/geometry/NOTES.md, section 2). Added 2026-11-20 after
             the registered G3 verdict; exploratory.
  pred_k     the predictive distance: the linear-kernel maximum mean discrepancy between the
             distributions of the observation k steps ahead, || (e_s - e_s') P^k O ||, O the (N, D)
             stack of `mean()` of every state channel (vision and head direction, the inputs the
             network receives). It is the distance between the predicted mean observations, the
             quantity a squared-error predictor is trained on. k = 0 is the distance between current
             mean observations (the observation-only control).
  predv_k    pred_k with the predicted channels only (vision): the network's loss target.
  tv_k       total variation between the distributions of the emission code (equal mean rows in
             every state channel) k steps ahead: 1/2 || (e_s - e_s') P^k L ||_1, L the one-hot codes.
             Exact for noise-free channels; with Gaussian noise it treats every different mean as
             fully distinguishable, so it is a secondary measure.
  euclid     Euclidean distance between cells (the spatial distance of sRSA).
  geodesic   shortest 4-connected path between cells on the floor (the distance of geodesic sRSA,
             project5_symmetry/analysis/run_tda.py: BFS on unit edges).
  graph      shortest path in the state transition graph (an edge s -> s' when the policy reaches s'
             from s in one step with probability > 0), the mean of the two directions.
  sr         Euclidean distance between rows of the successor representation M = (I - gamma P)^-1,
             gamma = SR_GAMMA = 0.8 (expected horizon 5 steps, the training horizon).

Network distances: Euclidean (the neural metric of geodesic sRSA) and cosine (that of sRSA)
between per-state mean hidden states, over states with at least MIN_VISITS visits. The rank
correlation is Spearman's rho over all pairs of kept states with a finite oracle distance.

Inputs. The network runs on its own training store (as run_spectrum.py and the L3 analyses do), the
paths in the order torch.randperm(len(store), seed 0), the first --n-paths; the hidden state at step
t is paired with the state at step t (run_spectrum.collect's alignment). The store step is mapped to
a world state by (col, row, heading); every mapped state's view is checked against the stored view.

Peak memory (stated before launch): the distance matrices, about 12 condensed float64 arrays of
N (N - 1) / 2 values and 4 dense N x N arrays: N = 1,296 (the 18 x 18 arena) gives 81 MB and
54 MB; the ranks of one network, 4 condensed arrays (27 MB); the hidden-state sums N x 500 x 8 = 5 MB;
one batch of BATCH paths of 201 x 147 inputs and 201 x 500 hidden states (BATCH = 50: 50 MB);
torch and the model about 400 MB. Below 1 GB for N <= 1,296. The descriptors: the visibility test
runs per source cell over all target cells (n_floor x SAMPLES booleans); the visibility matrix and its
square are n_floor^2 x 4 bytes, 107 MB for the 72 x 72 arena (5,184 cells).

usage:
  geometry_g3.py list     --out DIR                       networks.json from ROOTS
  geometry_g3.py worlds   --out DIR --list FILE           oracle distances and synthetic checks
  geometry_g3.py networks --out DIR --list FILE [--lane i --lanes n]   score networks
  geometry_g3.py aggregate --out DIR --list FILE          the registered verdicts
  geometry_g3.py describe --out DIR --worlds FILE         descriptors of the G worlds
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

KS = (0, 1, 5)
SR_GAMMA = 0.8
MIN_VISITS = 10
N_PATHS = 1000
BATCH = 50
SYN_NOISE = 0.01
NET_METRICS = ('euclidean', 'cosine')
BASELINES = ('euclid', 'geodesic', 'graph', 'sr')
STORE_ROOT = '~/symm/scratch/p7_x0/data/data'
HD_MODES = ('full', 'axis', 'parity', 'const')


# ================================================================ oracle distances
def random_walk_probs(world) -> np.ndarray:
    from project7_retention.policies import RandomWalk
    p = RandomWalk().p
    if p[world.A:].any():
        raise ValueError('the random walk takes an action the world does not have')
    return np.asarray(p[:world.A], float)


def channel_stack(world, names) -> np.ndarray:
    return np.hstack([np.asarray(world.channels[n].mean(), float).reshape(world.N, -1) for n in names])


def cell_geodesic(cells: np.ndarray) -> np.ndarray:
    """(n, n) shortest 4-connected path lengths between the cells (col, row); inf if unreachable."""
    return shortest_path(cell_graph(cells), directed=False, unweighted=True)


def world_distances(world, probs, ks=KS, gamma=SR_GAMMA) -> dict:
    """name -> condensed (N (N - 1) / 2,) float64 distance over all state pairs (module docstring)."""
    from project7_retention.pomdp import derived
    N = world.N
    P = world.policy_matrix(probs)
    out = {}
    stacks = {'pred': channel_stack(world, sorted(world.channels)),
              'predv': channel_stack(world, derived.channel_names(world))}
    code = derived.emission_code(world, sorted(world.channels))
    L = np.eye(code.max() + 1)[code]
    for name, Q in (*stacks.items(), ('tv', L)):
        agg = None
        for k in range(max(ks) + 1):
            if k in ks:
                out[f'{name}_k{k}'] = (0.5 * pdist(Q, 'cityblock') if name == 'tv' else pdist(Q))
            if name == 'pred' and k >= 1:                  # D_H, H = max(ks): the training-loss aggregate
                sq = pdist(Q, 'sqeuclidean')
                agg = sq if agg is None else agg + sq
            Q = P @ Q
        if name == 'pred':
            out[f'pred_agg{max(ks)}'] = np.sqrt(agg / max(ks))
    cells, inv = np.unique(world.pose[:, :2], axis=0, return_inverse=True)
    inv = inv.ravel()
    out['euclid'] = pdist(world.pose[:, :2].astype(float))
    G = cell_geodesic(cells)[np.ix_(inv, inv)]
    out['geodesic'] = squareform(G, checks=False)
    E = (P > 0).astype(float)
    E.setdiag(0)
    E.eliminate_zeros()
    D = shortest_path(E, directed=True, unweighted=True)
    out['graph'] = squareform(0.5 * (D + D.T), checks=False)
    M = np.linalg.inv(np.eye(N) - gamma * P.toarray())
    out['sr'] = pdist(M)
    return out


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float('nan')
    rx, ry = rankdata(x[ok]), rankdata(y[ok])
    if rx.std() == 0 or ry.std() == 0:
        return float('nan')
    return float(np.corrcoef(rx, ry)[0, 1])


def subset(cond: np.ndarray, N: int, keep: np.ndarray) -> np.ndarray:
    """The condensed distance restricted to the states `keep` (sorted indices)."""
    if len(keep) == N:
        return cond
    return squareform(squareform(cond, checks=False)[np.ix_(keep, keep)], checks=False)


def world_pair_table(dist: dict) -> dict:
    """Spearman between oracle distances over the state pairs where both are finite: how far the
    hypotheses differ in this world."""
    names = list(dist)
    fin = np.all([np.isfinite(dist[n]) for n in names], 0)
    ranks = {n: rankdata(dist[n][fin]) for n in names}
    return {a: {b: float(np.corrcoef(ranks[a], ranks[b])[0, 1]) for b in names} for a in names}


# ================================================================ synthetic codes
def place_code(world, units=200, width=3.0, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    xy = world.pose[:, :2].astype(float)
    centres = xy[rng.integers(len(xy), size=units)] + rng.uniform(-0.5, 0.5, (units, 2))
    return np.exp(-((xy[:, None] - centres[None]) ** 2).sum(-1) / (2 * width ** 2))


def synthetic_codes(world, probs, k=5, seed=0) -> dict:
    """Per-state codes with a known answer. 'predictive': the k-step predicted mean observation of
    every state channel (pred_k is its Euclidean distance) plus Gaussian noise whose expected
    contribution to a distance is SYN_NOISE times the median distance; 'shuffled':
    its rows permuted over states; 'place': Gaussian place fields on the cell (euclid should win);
    'predictive_tanh': the predictive code through a random 500-unit tanh layer (a nonlinear
    embedding, reported without a bar)."""
    rng = np.random.default_rng(seed)
    P = world.policy_matrix(probs)
    Q = channel_stack(world, sorted(world.channels))
    for _ in range(k):
        Q = P @ Q
    pred = Q + rng.normal(0, SYN_NOISE * np.median(pdist(Q)) / np.sqrt(2 * Q.shape[1]), Q.shape)
    W = rng.normal(0, 1 / np.sqrt(Q.shape[1]), (Q.shape[1], 500))
    Z = Q @ W
    tanh = np.tanh((Z - Z.mean(0)) / Z.std(0).clip(1e-12))
    return dict(predictive=pred, shuffled=pred[rng.permutation(len(pred))], place=place_code(world, seed=seed),
                predictive_tanh=tanh)


def rank_table(dist: dict, N: int, keep: np.ndarray) -> dict:
    """name -> (finite mask, ranks of the finite values) of every oracle distance over the pairs of
    the states `keep`."""
    out = {}
    for name, d in dist.items():
        x = subset(d, N, keep)
        ok = np.isfinite(x)
        out[name] = (ok, rankdata(x[ok]))
    return out


def score_code(M: np.ndarray, table: dict, metrics=NET_METRICS) -> dict:
    """Spearman rho of every (network metric, oracle distance) pair for per-state codes M (rows in
    the order of the table's states)."""
    out = {}
    for metric in metrics:
        dn = pdist(M, metric)
        full = rankdata(dn)
        for name, (ok, rd) in table.items():
            rx = full if ok.all() else rankdata(dn[ok])
            good = np.isfinite(dn[ok]).all() and rx.std() > 0 and rd.std() > 0
            out[f'{metric}:{name}'] = float(np.corrcoef(rx, rd)[0, 1]) if good else float('nan')
    return out


# ================================================================ boundary-vector cells (G1, G2 competitor)
# Allocentric boundary-vector cells in the form of Hartley et al. 2000 (Hippocampus 10: 369-379): a cell with
# preferred distance d_i and direction phi_i responds to a boundary at distance r in direction theta with
# exp(-(r - d_i)^2 / 2 s_r^2) / sqrt(2 pi s_r^2) x exp(-(theta - phi_i)^2 / 2 s_a^2) / sqrt(2 pi s_a^2),
# s_r = (d_i / BVC_BETA + 1) BVC_SIGMA0, integrated over theta. Parameters in cells at 0.1 m per cell (decision
# D1): beta 1,830 mm and sigma0 122 mm become 18.3 and 1.22 cells; s_a = 0.2 rad. These values are as recalled
# from the BVC literature and are to be checked against Hartley et al. 2000 before the paper. Here theta is
# sampled at BVC_RAYS directions and r is the distance from the cell centre to the first wall cell on the ray.
BVC_BETA, BVC_SIGMA0, BVC_SIGMA_A, BVC_RAYS, BVC_N = 18.3, 1.22, 0.2, 64, 200


def wall_distances(cells: np.ndarray, rays: int = BVC_RAYS, step: float = 0.05, r_max: float = 200.0) -> np.ndarray:
    """(n_cells, rays): distance from each floor-cell centre (col, row) to the first non-floor cell along each
    direction theta_j = 2 pi j / rays (theta = 0 points east, increasing toward south in (col, row))."""
    grid = np.zeros(tuple(cells.max(0) + 2), bool)
    grid[cells[:, 0], cells[:, 1]] = True
    th = 2 * np.pi * np.arange(rays) / rays
    u = np.stack([np.cos(th), np.sin(th)], 1)
    out = np.full((len(cells), rays), r_max)
    t = np.arange(step, r_max, step)
    for i, x in enumerate(cells.astype(float)):
        pts = np.floor(x[None, None] + t[None, :, None] * u[:, None, :] + 0.5).astype(int)    # (rays, L, 2)
        inside = (pts[..., 0] >= 0) & (pts[..., 1] >= 0) & (pts[..., 0] < grid.shape[0]) & (pts[..., 1] < grid.shape[1])
        hit = ~inside
        hit[inside] = ~grid[pts[..., 0][inside], pts[..., 1][inside]]
        first = hit.argmax(1)
        out[i] = np.where(hit.any(1), t[first], r_max)
    return out


def bvc_code(world, n: int = BVC_N, seed: int = 0, d_max: float = 12.0) -> np.ndarray:
    """(N, n) responses of n allocentric BVCs (heading-independent: equal for the four headings of a cell).
    Preferred distances uniform in [0.5, d_max] cells, directions uniform on the circle (default_rng(seed))."""
    rng = np.random.default_rng(seed)
    d, phi = rng.uniform(0.5, d_max, n), rng.uniform(0, 2 * np.pi, n)
    cells, inv = np.unique(world.pose[:, :2], axis=0, return_inverse=True)
    R = wall_distances(cells)
    th = 2 * np.pi * np.arange(R.shape[1]) / R.shape[1]
    sr = (d / BVC_BETA + 1) * BVC_SIGMA0
    dang = np.angle(np.exp(1j * (th[:, None] - phi[None])))                      # (rays, n)
    ga = np.exp(-dang ** 2 / (2 * BVC_SIGMA_A ** 2)) / np.sqrt(2 * np.pi * BVC_SIGMA_A ** 2)
    gr = np.exp(-(R[:, :, None] - d[None, None]) ** 2 / (2 * sr ** 2)) / np.sqrt(2 * np.pi * sr ** 2)  # (cells, rays, n)
    F = (gr * ga[None]).sum(1) * (2 * np.pi / R.shape[1])
    return F[inv.ravel()]


# ================================================================ conditions and networks
def world_for(meta: dict, path: str) -> tuple:
    """(family, params, hd_mode, condition id) of a checkpoint, from its metadata and path."""
    parts = Path(path).parts
    from project7_retention.pomdp import layouts
    if meta.get('group') == 'weakbreak':
        tint, sigma = float(meta['tint']), float(meta['sigma'])
        return 'rooms', dict(mode='translation', side=layouts.FAMILIES['rooms']['defaults']['side'],
                             tint_b=tint, vision_sigma=sigma), 'full', f"weakbreak_{meta['store'].split('/')[-1]}"
    if meta.get('group') == 'compartment':
        mode = meta['mode']
        arm = meta.get('arm', 'base_tr' if mode == 'translation' else 'base_rot')
        return 'rooms', dict(mode=mode, side=6), 'full', f'rooms_{mode}_{arm}'
    cond = meta.get('condition') or next((p for p in parts if p in ('s1', 's2', 's4')), None)
    hd = meta.get('hd_mode') or next((p for p in parts if p in HD_MODES), 'full')
    if cond is None:
        raise ValueError(f'cannot identify the world of {path}')
    return 'arena', dict(symmetry=cond, hd=hd), hd, f'arena_{cond}_{hd}'


def store_for(meta: dict, path: str) -> str:
    if meta.get('group') in ('weakbreak', 'compartment'):
        return meta['store']
    parts = Path(path).parts
    cond = meta.get('condition') or next(p for p in parts if p in ('s1', 's2', 's4'))
    return f'symmetry/{cond}'


def collect_means(ck, store_dir, world, hd_mode, n_paths=N_PATHS, seed=0, beat=None):
    """(sums (N, H), counts (N,), view check dict) over the first n_paths store paths."""
    import torch
    from project5_symmetry.analysis.room_decoding_block4 import LazyTrajectoryDataset
    from project5_symmetry.analysis.run_spectrum import model_from_checkpoint
    from project5_symmetry.environments.hd_encodings import apply_hd
    model = model_from_checkpoint(ck, torch.device('cpu'))
    ds = LazyTrajectoryDataset(str(store_dir))
    order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))[:n_paths]
    index = {tuple(x): i for i, x in enumerate(world.pose.tolist())}
    view = world.channels['vision'].mean()
    H = model.rnn.cell.hidden_size
    sums, counts = np.zeros((world.N, H)), np.zeros(world.N, np.int64)
    vmax, vsum, vn, unmapped = 0.0, 0.0, 0, 0
    torch.manual_seed(seed)
    with torch.no_grad():
        for b in range(0, len(order), BATCH):
            items = [ds[int(j)] for j in order[b:b + BATCH]]
            obs = torch.stack([it[0] for it in items])
            act = apply_hd(torch.stack([it[1] for it in items]), hd_mode)
            _, h, _ = model(obs, act)
            h = h.numpy()
            for (o, _, pos, hd), hh in zip(items, h):
                T = hh.shape[0]
                key = np.concatenate([pos.numpy()[:T].astype(int), hd.numpy()[:T, None].astype(int)], 1)
                S = np.array([index.get(tuple(x), -1) for x in key.tolist()])
                unmapped += int((S < 0).sum())
                ok = S >= 0
                d = np.abs(o.numpy()[:T][ok] - view[S[ok]])
                vmax, vsum, vn = max(vmax, float(d.max(initial=0))), vsum + float(d.sum()), vn + d.size
                np.add.at(sums, S[ok], hh[ok])
                np.add.at(counts, S[ok], 1)
            if beat:
                beat(f'paths {b + len(items)} of {len(order)}')
    return sums, counts, dict(view_max_abs_diff=vmax, view_mean_abs_diff=vsum / max(vn, 1), unmapped_steps=unmapped,
                              steps=int(counts.sum()), paths=int(len(order)))


# ================================================================ geometric descriptors
def floor_cells(world) -> np.ndarray:
    return np.unique(world.pose[:, :2], axis=0)          # (n, 2) col, row


def cell_graph(cells: np.ndarray) -> sp.csr_matrix:
    """4-neighbour adjacency of the floor cells (col, row)."""
    idx = {tuple(c): i for i, c in enumerate(cells.tolist())}
    rows, cols = [], []
    for i, (c, r) in enumerate(cells.tolist()):
        for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            j = idx.get((c + dc, r + dr))
            if j is not None:
                rows.append(i)
                cols.append(j)
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(cells),) * 2)


def visible(cells: np.ndarray, samples_per_cell: int = 8) -> np.ndarray:
    """(n, n) bool: the straight segment between two floor-cell centres stays on the floor. The
    segment is tested at `samples_per_cell` points per cell of length; a point is on the floor when
    any cell whose closed unit square contains it is floor (so a segment through the shared corner of
    two floor cells passes). A floor that fills its bounding rectangle is convex: all visible."""
    n = len(cells)
    lo_c, hi_c = cells.min(0), cells.max(0)
    if n == int(np.prod(hi_c - lo_c + 1)):
        return np.ones((n, n), bool)
    grid = np.zeros(tuple(hi_c + 2), bool)
    grid[cells[:, 0], cells[:, 1]] = True
    V = np.zeros((n, n), bool)
    xy = cells.astype(float)
    for i in range(n):
        d = xy - xy[i]
        L = int(np.ceil(np.abs(d).max() * samples_per_cell)) + 1
        pts = xy[i][None, None] + np.linspace(0, 1, L)[None, :, None] * d[:, None, :]
        lo, hi = np.floor(pts + 0.5 - 1e-9).astype(int), np.floor(pts + 0.5 + 1e-9).astype(int)
        on = (grid[lo[..., 0], lo[..., 1]] | grid[lo[..., 0], hi[..., 1]]
              | grid[hi[..., 0], lo[..., 1]] | grid[hi[..., 0], hi[..., 1]])
        V[i] = on.all(1)
    return V & V.T


def descriptors(world) -> dict:
    """Geometric descriptors of the floor (cells, 4-neighbourhood):
    corridor fraction  floor cells with exactly 2 floor neighbours / floor cells
    dead ends          floor cells with exactly 1 floor neighbour; junctions: 3 or more
    loop count         first Betti number of the floor as a union of closed unit squares:
                       E - V + C - (number of 2 x 2 all-floor blocks)
    visibility graph   (Turner et al. 2001) mean isovist fraction (visible floor cells / floor cells),
                       mean clustering coefficient, mean visual step depth (shortest path in the
                       visibility graph, averaged over ordered pairs)
    tortuosity         mean geodesic / Euclidean over pairs of distinct cells."""
    cells = floor_cells(world)
    n = len(cells)
    floor = {tuple(c) for c in cells.tolist()}
    deg = np.array([sum((c + dc, r + dr) in floor for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)))
                    for c, r in cells.tolist()])
    E = int(deg.sum() // 2)
    G = cell_geodesic(cells)
    C = int(connected_components(cell_graph(cells), directed=False)[0])
    blocks = sum(all((c + a, r + b) in floor for a in (0, 1) for b in (0, 1)) for c, r in floor)
    V = visible(cells)
    np.fill_diagonal(V, False)
    k = V.sum(1)
    A = V.astype(np.float32)
    tri = np.einsum('ij,ij->i', A @ A, A)
    clust = np.where(k > 1, tri / np.maximum(k * (k - 1), 1), 0.0)
    reach, frontier, depth_sum, depth = np.eye(n, dtype=bool), np.eye(n, dtype=bool), 0.0, 0
    while frontier.any():
        depth += 1
        new = ((frontier.astype(np.float32) @ A) > 0) & ~reach
        depth_sum += depth * new.sum()
        reach |= new
        frontier = new
    iu = np.triu_indices(n, 1)
    eu = np.sqrt(((cells[:, None] - cells[None]) ** 2).sum(-1))[iu]
    return dict(floor_cells=n, states=int(world.N), corridor_fraction=float((deg == 2).mean()),
                dead_ends=int((deg == 1).sum()), junctions=int((deg >= 3).sum()),
                loop_count=int(E - n + C - blocks), components=C,
                isovist_fraction=float((k + 1).mean() / n), visual_clustering=float(clust.mean()),
                visual_mean_depth=float(depth_sum / max(reach.sum() - n, 1)),
                visibility_complete=bool(reach.all()), tortuosity=float(np.mean(G[iu] / eu)),
                bounding_box=[int(cells[:, 0].max()), int(cells[:, 1].max())])


# ================================================================ jobs
def maxrss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20


def _beat(path):
    from project7_retention.analysis.retention_l4 import Heartbeat
    return Heartbeat(path, every=60)


ROOTS = (('j3_comp', '~/symm/scratch/p7_side_inputs/runs_l40s/j3_comp/compartment/translation', 'ckpt_80000.pt'),
         ('x01', '~/symm/results/project7/X0.1_20261119/merged', 'ckpt_final.pt'),
         ('fold', '~/symm/data/fold_checkpoints', 'ckpt_final.pt'))


def job_list(a):
    """The network list: every checkpoint of ROOTS with its world, store, horizon k and seed. The L4
    runs (runs/L4, gpu_mirror_61130084) are not under ROOTS and are refused if they appear."""
    import torch
    nets = []
    for source, root, name in ROOTS:
        for path in sorted(Path(root).expanduser().rglob(name)):
            if 'L4' in path.parts or 'gpu_mirror_61130084' in path.parts:
                raise SystemExit(f'an L4 network is under {root}: {path}')
            meta = torch.load(path, map_location='cpu', weights_only=False)['meta']
            fam, params, hd, cond = world_for(meta, str(path))
            seed = meta.get('seed')
            if seed is None:
                seed = int(next(p for p in path.parts if p.startswith('seed_')).split('_')[1])
            k = int(meta['k'])
            sub = '_'.join(path.relative_to(Path(root).expanduser()).parts[:-1]).replace('/', '_')
            nets.append(dict(id=f'{source}__{sub}', source=source, condition=f'{cond}_k{k}', k=k, seed=int(seed),
                             family=fam, params=params, hd_mode=hd, store=store_for(meta, str(path)), path=str(path),
                             world_key=f'{fam}:{json.dumps(params, sort_keys=True)}'))
    ids = [n['id'] for n in nets]
    if len(set(ids)) != len(ids):
        raise SystemExit('two networks share an id')
    Path(a.out).expanduser().mkdir(parents=True, exist_ok=True)
    (Path(a.out).expanduser() / 'networks.json').open('x').write(json.dumps(nets, indent=1))
    print(len(nets), 'networks')


def job_worlds(a):
    """Oracle distances, their pair table, and the synthetic checks for every world condition of
    the network list (weakbreak worlds read from the list)."""
    from project7_retention.pomdp import layouts
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    hb = _beat(out / 'heartbeat_worlds.txt')
    nets = json.loads(Path(a.list).read_text())
    worlds = {}
    for n in nets:
        worlds.setdefault(n['world_key'], (n['family'], n['params']))
    rows = []
    for wid, (fam, params) in sorted(worlds.items()):
        hb.beat(f'world {wid}', force=True)
        w = layouts.make(fam, **params)
        probs = random_walk_probs(w)
        dist = world_distances(w, probs)
        table = rank_table(dist, w.N, np.arange(w.N))
        syn = {name: score_code(M, table, metrics=('euclidean',)) for name, M in synthetic_codes(w, probs).items()}
        rows.append(dict(world_key=wid, family=fam, params=params, spec_hash=w.spec_hash(), N=w.N,
                         pairs=int(len(dist['euclid'])), finite_graph_pairs=int(np.isfinite(dist['graph']).sum()),
                         pair_table=world_pair_table(dist), synthetic=syn,
                         ties_pred_k5_zero=int((dist['pred_k5'] < 1e-12).sum()),
                         ties_pred_k1_zero=int((dist['pred_k1'] < 1e-12).sum())))
        del dist
    doc = dict(created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), settings=_settings(), worlds=rows,
               maxrss_gb=maxrss_gb(), script_sha256=_sha(Path(__file__)))
    (out / 'worlds.json').open('x').write(json.dumps(doc, indent=1, default=_json))
    hb.beat('done', force=True)
    (out / 'DONE_worlds').write_text('done\n')


def job_networks(a):
    import torch
    from project7_retention.pomdp import layouts
    torch.set_num_threads(4)
    out = Path(a.out).expanduser()
    (out / 'parts').mkdir(parents=True, exist_ok=True)
    hb = _beat(out / f'heartbeat_lane{a.lane}.txt')
    nets = json.loads(Path(a.list).read_text())
    mine = [n for i, n in enumerate(nets) if i % a.lanes == a.lane]
    mine.sort(key=lambda n: (out / 'parts' / f"{n['id']}.json").exists())      # unscored networks first (stable)
    cache = {}
    for i, n in enumerate(mine):
        dest, codes = out / 'parts' / f"{n['id']}.json", out / 'parts' / f"{n['id']}_codes.npz"
        if dest.exists() and (codes.exists() or not a.save_codes):
            continue
        hb.beat(f"net {i + 1} of {len(mine)} {n['id']}", force=True)
        if n['world_key'] not in cache:
            cache.clear()
            w = layouts.make(n['family'], **n['params'])
            cache[n['world_key']] = (w, world_distances(w, random_walk_probs(w)))
        w, dist = cache[n['world_key']]
        ck = torch.load(n['path'], map_location='cpu', weights_only=False)
        sums, counts, check = collect_means(ck, Path(STORE_ROOT).expanduser() / n['store'], w, n['hd_mode'],
                                            a.n_paths, beat=lambda m: hb.beat(f"net {i + 1} {n['id']} {m}"))
        keep = np.flatnonzero(counts >= MIN_VISITS)
        M = sums[keep] / counts[keep, None]
        if a.save_codes:
            np.savez_compressed(codes, keep=keep, counts=counts, means=M.astype(np.float32), spec_hash=w.spec_hash())
        if dest.exists():
            del ck, sums, counts, M
            continue
        rho = score_code(M, rank_table(dist, w.N, keep))
        row = dict(**{k: n[k] for k in ('id', 'source', 'condition', 'world_key', 'k', 'seed', 'path', 'store', 'hd_mode')},
                   step=str(ck.get('step')), spec_hash=w.spec_hash(), N=w.N, states_kept=int(len(keep)),
                   min_visits=MIN_VISITS, visits_median=float(np.median(counts[keep])) if len(keep) else 0.0,
                   check=check, rho=rho, maxrss_gb=maxrss_gb())
        dest.open('x').write(json.dumps(row, default=_json))
        del ck, sums, counts, M
    hb.beat('done', force=True)
    (out / f'DONE_lane{a.lane}').write_text('done\n')


# ================================================================ the registered rules
# predictions/G3_predictive_distance.json (content_sha256 6a4346af608379ec...), applied as written.
GATE_VIEW, GATE_KEPT, SHARE, ALPHA, PROGRAM_SHARE, PROGRAM_BASELINE = 1e-6, 0.8, 0.8, 0.05, 0.75, 0.5


def network_measures(row: dict, metric: str = 'euclidean') -> dict:
    r = row['rho']
    best = max(r[f'{metric}:{b}'] for b in BASELINES)
    return dict(delta=r[f'{metric}:pred_k5'] - best, delta_k1=r[f'{metric}:pred_k1'] - best,
                delta_obs=r[f'{metric}:pred_k5'] - r[f'{metric}:pred_k0'],
                best_baseline=max(BASELINES, key=lambda b: r[f'{metric}:{b}']))


def passes_gates(row: dict) -> bool:
    c = row['check']
    return c['unmapped_steps'] == 0 and c['view_max_abs_diff'] <= GATE_VIEW and row['states_kept'] >= GATE_KEPT * row['N']


def condition_verdict(values) -> dict:
    """'predictive', 'baseline' or 'mixed' for one condition's per-network values (registered rule)."""
    from scipy.stats import binomtest
    v = np.asarray(values, float)
    n, pos, neg = len(v), int((v > 0).sum()), int((v < 0).sum())
    out = dict(n=n, positive=pos, negative=neg, median=float(np.median(v)) if n else float('nan'))
    if n >= 5:
        out['p_positive'] = binomtest(pos, n, 0.5, alternative='greater').pvalue
        out['p_negative'] = binomtest(neg, n, 0.5, alternative='greater').pvalue
        ok_pos, ok_neg = out['p_positive'] < ALPHA, out['p_negative'] < ALPHA
        out['label'] = ''
    else:
        ok_pos = ok_neg = True
        out['label'] = 'n < 5, no test'
    out['verdict'] = ('predictive' if n and pos / n >= SHARE and ok_pos else
                      'baseline' if n and neg / n >= SHARE and ok_neg else 'mixed')
    return out


def program_verdict(conds: dict) -> dict:
    """R1 over the conditions given (registered: those with k >= 1)."""
    from scipy.stats import wilcoxon
    v = [c['verdict'] for c in conds.values()]
    med = np.array([c['median'] for c in conds.values()])
    share_p, share_b = v.count('predictive') / len(v), v.count('baseline') / len(v)
    if share_p >= PROGRAM_SHARE and share_b == 0:
        verdict = 'supported'
    elif share_b >= PROGRAM_BASELINE or np.median(med) <= 0:
        verdict = 'not supported'
    else:
        verdict = 'mixed'
    return dict(verdict=verdict, n_conditions=len(v), predictive=v.count('predictive'), baseline=v.count('baseline'),
                mixed=v.count('mixed'), median_of_condition_medians=float(np.median(med)),
                wilcoxon_p_greater=float(wilcoxon(med, alternative='greater').pvalue) if len(med) > 1 else float('nan'))


def verdicts(rows: list, key: str, metric: str = 'euclidean') -> dict:
    by = {}
    for r in rows:
        by.setdefault(r['condition'], []).append(network_measures(r, metric)[key])
    conds = {c: condition_verdict(v) for c, v in sorted(by.items())}
    k_of = {r['condition']: r['k'] for r in rows}
    return dict(conditions=conds, program=program_verdict({c: v for c, v in conds.items() if k_of[c] >= 1}))


def job_aggregate(a):
    out = Path(a.out).expanduser()
    rows = [json.loads(p.read_text()) for p in sorted((out / 'parts').glob('*.json'))]
    nets = json.loads(Path(a.list).read_text())
    missing = sorted({n['id'] for n in nets} - {r['id'] for r in rows})
    good = [r for r in rows if passes_gates(r)]
    failed = [dict(id=r['id'], check=r['check'], states_kept=r['states_kept'], N=r['N']) for r in rows if not passes_gates(r)]
    table = []
    for r in rows:
        m, mc = network_measures(r), network_measures(r, 'cosine')
        table.append(dict(id=r['id'], source=r['source'], condition=r['condition'], k=r['k'], seed=r['seed'],
                          passes_gates=passes_gates(r), states_kept=r['states_kept'], N=r['N'],
                          visits_median=r['visits_median'], view_max_abs_diff=r['check']['view_max_abs_diff'],
                          **m, delta_cosine=mc['delta'], **{f'rho_{k}': v for k, v in r['rho'].items()}))
    with (out / 'g3_networks.csv').open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    s2 = {}
    for hd in HD_MODES:
        arm = {k: [network_measures(r)['delta_obs'] for r in good if r['condition'] == f'arena_s2_{hd}_k{k}'] for k in (0, 1, 5)}
        s2[hd] = dict(median_k0=float(np.median(arm[0])), median_k1=float(np.median(arm[1])), median_k5=float(np.median(arm[5])),
                      n=[len(arm[k]) for k in (0, 1, 5)], k5_above_k0=bool(np.median(arm[5]) > np.median(arm[0])))
    doc = dict(registration='predictions/G3_predictive_distance.json', content_sha256='6a4346af608379ec4dc2ae930e018c71ae23025380dcb06e5d963b927dcad525',
               n_listed=len(nets), n_scored=len(rows), n_missing=len(missing), missing=missing, n_failed_gates=len(failed),
               failed_gates=failed, n_used=len(good),
               primary=verdicts(good, 'delta'), S1_k1=verdicts(good, 'delta_k1'), S2_beyond_current_view=verdicts(good, 'delta_obs'),
               S3_training_horizon=dict(per_hd=s2, count_k5_above_k0=sum(v['k5_above_k0'] for v in s2.values())),
               exploratory_cosine=verdicts(good, 'delta', 'cosine'), script_sha256=_sha(Path(__file__)))
    (out / 'g3_verdict.json').open('x').write(json.dumps(doc, indent=1, default=_json))
    print(json.dumps(dict(primary=doc['primary']['program'], S1=doc['S1_k1']['program'],
                          S2=doc['S2_beyond_current_view']['program'], S3=doc['S3_training_horizon']['count_k5_above_k0'],
                          n_used=len(good), n_failed=len(failed), n_missing=len(missing)), indent=1, default=_json))


# ================================================================ full-paper brief G3: partial and held-out
PARTIAL_CONTROLS = ('euclid', 'geodesic', 'visual')     # visual: plain visual similarity, predv_k0


def residual_ranks(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Residual of y on [1, X] by least squares (ranks in, ranks out)."""
    A = np.column_stack([np.ones(len(y)), X])
    return y - A @ np.linalg.lstsq(A, y, rcond=None)[0]


def partial_spearman(net: np.ndarray, target: np.ndarray, controls: np.ndarray) -> float:
    """Partial Spearman: Pearson correlation of the rank residuals after regressing out the ranks of the
    controls (columns of `controls`) from both."""
    rn, rt = rankdata(net), rankdata(target)
    rc = np.column_stack([rankdata(c) for c in controls.T])
    a, b = residual_ranks(rn, rc), residual_ranks(rt, rc)
    return float(np.corrcoef(a, b)[0, 1])


def network_partials(M: np.ndarray, dist: dict, keep: np.ndarray, N: int, max_pairs: int = 400_000, seed: int = 0) -> dict:
    """Partial Spearman of the Euclidean network distance with pred_k5 (and pred_k1) given euclid, geodesic and
    visual similarity, and of each control given pred_k5; on at most max_pairs random pairs (memory)."""
    dn = pdist(M)
    d = {k: subset(v, N, keep) for k, v in dist.items() if k in ('pred_k5', 'pred_k1', 'pred_agg5', 'euclid', 'geodesic', 'predv_k0', 'sr')}
    d['visual'] = d.pop('predv_k0')
    ok = np.all([np.isfinite(v) for v in d.values()], 0)
    idx = np.flatnonzero(ok)
    if len(idx) > max_pairs:
        idx = np.sort(np.random.default_rng(seed).choice(idx, max_pairs, replace=False))
    C = np.column_stack([d[c][idx] for c in PARTIAL_CONTROLS])
    out = {f'{t}|controls': partial_spearman(dn[idx], d[t][idx], C) for t in ('pred_k5', 'pred_k1', 'pred_agg5')}
    sr = d['sr'][idx][:, None]
    for t in ('pred_k5', 'pred_agg5', 'pred_k1'):         # the SR, strongest competitor on the existing networks
        out[f'{t}|controls,sr'] = partial_spearman(dn[idx], d[t][idx], np.hstack([C, sr]))
    out['sr|pred_agg5,controls'] = partial_spearman(dn[idx], d['sr'][idx], np.column_stack([C, d['pred_agg5'][idx]]))
    for i, c in enumerate(PARTIAL_CONTROLS):
        others = np.column_stack([d['pred_k5'][idx]] + [C[:, j] for j in range(C.shape[1]) if j != i])
        out[f'{c}|pred_k5,others'] = partial_spearman(dn[idx], d[c][idx], others)
    out['pairs'] = int(len(idx))
    return out


def heldout_family_fit(rows: list) -> dict:
    """Leave-one-family-out: per network the rank-standardised regression weights of network distance on
    (pred_k5, euclid, geodesic, visual) are averaged over the other families' networks; the held-out network's
    distance is predicted with those weights, by the full model and by the model without pred_k5. Reported:
    the per-network Spearman of each prediction, and the difference (full minus spatial-and-visual)."""
    fams = sorted({r['family'] for r in rows})
    out = {}
    for f in fams:
        train = [r for r in rows if r['family'] != f]
        test = [r for r in rows if r['family'] == f]
        if not train or not test:
            continue
        wf = np.mean([r['beta_full'] for r in train], 0)
        ws = np.mean([r['beta_spatial'] for r in train], 0)
        out[f] = dict(weights_full=wf.tolist(), weights_spatial=ws.tolist(), n_test=len(test),
                      per_network=[dict(id=r['id'], full=float(np.corrcoef(r['y'], r['Z'] @ wf)[0, 1]),
                                        spatial=float(np.corrcoef(r['y'], r['Z'][:, 1:] @ ws)[0, 1])) for r in test])
        for x in out[f]['per_network']:
            x['gain'] = x['full'] - x['spatial']
        out[f]['median_gain'] = float(np.median([x['gain'] for x in out[f]['per_network']]))
    return out


def job_partial(a):
    """Partial correlations and the held-out-family fit from parts/<id>_codes.npz (one network at a time)."""
    from project7_retention.pomdp import layouts
    out = Path(a.out).expanduser()
    hb = _beat(out / 'heartbeat_partial.txt')
    nets = json.loads(Path(a.list).read_text())
    rows, fits, cache = [], [], {}
    for i, n in enumerate(nets):
        f = out / 'parts' / f"{n['id']}_codes.npz"
        if not f.exists():
            continue
        hb.beat(f"net {i + 1} of {len(nets)}", force=True)
        if n['world_key'] not in cache:
            cache.clear()
            w = layouts.make(n['family'], **n['params'])
            cache[n['world_key']] = (w, world_distances(w, random_walk_probs(w)))
        w, dist = cache[n['world_key']]
        z = np.load(f)
        keep, M = z['keep'], z['means'].astype(float)
        part = network_partials(M, dist, keep, w.N)
        rows.append(dict(id=n['id'], condition=n['condition'], family=n.get('family_label', n['family']), k=n['k'], **part))
        # standardised rank regression on a fixed pair sample, for the held-out-family fit
        dn = pdist(M)
        cols = [subset(dist[c], w.N, keep) for c in ('pred_k5', 'euclid', 'geodesic', 'predv_k0')]
        ok = np.flatnonzero(np.all([np.isfinite(c) for c in cols], 0))
        idx = np.sort(np.random.default_rng(1).choice(ok, min(len(ok), 100_000), replace=False))
        zs = lambda v: (rankdata(v) - (len(v) + 1) / 2) / (len(v) / np.sqrt(12))   # noqa: E731
        y = zs(dn[idx])
        Z = np.column_stack([zs(c[idx]) for c in cols])
        fits.append(dict(id=n['id'], family=rows[-1]['family'], y=y, Z=Z,
                         beta_full=np.linalg.lstsq(Z, y, rcond=None)[0], beta_spatial=np.linalg.lstsq(Z[:, 1:], y, rcond=None)[0]))
    with (out / 'g3_partial.csv').open('x', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    held = heldout_family_fit(fits)
    (out / 'g3_heldout.json').open('x').write(json.dumps(dict(families=held, n_networks=len(fits), maxrss_gb=maxrss_gb(),
                                                              script_sha256=_sha(Path(__file__))), indent=1, default=_json))
    hb.beat('done', force=True)


def job_plot(a):
    """Early figure: per condition, the median rho of each oracle distance with the network distance (Euclidean),
    networks as points."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    out = Path(a.out).expanduser()
    d = pd.read_csv(out / 'g3_networks.csv')
    names = [('pred_k0', 'current view', 'tab:gray'), ('pred_k1', 'predictive k=1', 'tab:cyan'),
             ('pred_k5', 'predictive k=5', 'tab:blue'), ('euclid', 'Euclidean', 'tab:red'),
             ('geodesic', 'geodesic', 'tab:orange'), ('graph', 'transition graph', 'tab:brown'), ('sr', 'SR (0.8)', 'tab:green')]
    conds = sorted(d.condition.unique(), key=lambda c: (not c.startswith('arena'), c))
    fig, ax = plt.subplots(figsize=(14, 5.5))
    w = 0.8 / len(names)
    for j, (key, label, col) in enumerate(names):
        for i, c in enumerate(conds):
            v = d.loc[d.condition == c, f'rho_euclidean:{key}'].to_numpy()
            x = i + (j - len(names) / 2) * w
            ax.scatter(np.full(len(v), x), v, s=4, color=col, alpha=0.5)
            ax.hlines(np.median(v), x - w / 2, x + w / 2, color=col, lw=2, label=label if i == 0 else None)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([c.replace('weakbreak_', 'wb_').replace('rooms_translation', 'rooms_tr').replace('rooms_rotation', 'rooms_rot')
                        for c in conds], rotation=70, fontsize=7)
    ax.set_ylabel('Spearman rho with network distance')
    ax.set_title(f'G3 on {len(d)} existing networks: arena networks follow the current view and the SR; '
                 'room networks follow the 5-step predictive distance (registered verdict: R1 not supported)', fontsize=9)
    ax.legend(fontsize=7, ncol=7, loc='lower left')
    fig.tight_layout()
    dest = out / 'figures' / 'early' / 'G3.png'
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=130)
    print(dest)


# ================================================================ owner check (priority update, 20 November 2026)
def vif(target: np.ndarray, others: list) -> float:
    """Variance inflation factor of `target` among rank-transformed predictors: 1 / (1 - R^2) of the target's ranks
    regressed on the others' ranks."""
    y = rankdata(target)
    X = np.column_stack([np.ones(len(y))] + [rankdata(o) for o in others])
    r = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    r2 = 1 - r.var() / y.var()
    return float(1 / max(1 - r2, 1e-12))


def t_interval(v, level=0.95) -> dict:
    from scipy.stats import t
    v = np.asarray(v, float)
    n, m = len(v), float(np.mean(v))
    half = float(t.ppf(0.5 + level / 2, n - 1) * np.std(v, ddof=1) / np.sqrt(n)) if n > 1 else float('nan')
    return dict(n=n, mean=m, lo=m - half, hi=m + half)


def job_collinearity(a):
    """Per world condition: Spearman between predictive distance (k = 1, 5; and D_5) and view similarity (vision only,
    and all channels), the SR and Euclidean distance, over the state pairs the networks were scored on (all states of
    the world when every network kept all of them), and the VIF of each predictive distance among {view, SR} and among
    every G3 predictor. Then, per room condition, the G3 effect sizes with 95% t-intervals over networks."""
    import pandas as pd
    from project7_retention.pomdp import layouts
    out = Path(a.out).expanduser()
    hb = _beat(out / 'heartbeat_collinearity.txt')
    nets = json.loads(Path(a.list).read_text())
    table = pd.read_csv(out / 'g3_networks.csv')
    worlds = {}
    for n in nets:
        worlds.setdefault(n['world_key'], (n['family'], n['params'], set()))[2].add(n['condition'])
    rows = []
    for wk, (fam, params, conds) in sorted(worlds.items()):
        hb.beat(f'world {wk}', force=True)
        w = layouts.make(fam, **params)
        sel = table[table.condition.isin(conds)]
        all_kept = bool((sel.states_kept == sel.N).all())
        d = world_distances(w, random_walk_probs(w))
        r = {}
        for t in ('pred_k1', 'pred_k5', 'pred_agg5'):
            for v in ('predv_k0', 'pred_k0', 'sr', 'euclid'):
                r[f'rho({t},{v})'] = spearman(d[t], d[v])
            r[f'vif({t}|view,sr)'] = vif(d[t], [d['predv_k0'], d['sr']])
            r[f'vif({t}|all)'] = vif(d[t], [d[k] for k in ('predv_k0', 'euclid', 'geodesic', 'graph', 'sr')])
        r['rho(predv_k0,sr)'] = spearman(d['predv_k0'], d['sr'])
        rows.append(dict(world_key=wk, conditions=';'.join(sorted(conds)), N=w.N, pairs=int(len(d['euclid'])),
                         networks_kept_all_states=all_kept, **r))
        del d
    with (out / 'g3_collinearity.csv').open('x', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    part = pd.read_csv(out / 'g3_partial.csv')
    eff = {}
    room = sorted(c for c in table.condition.unique() if not c.startswith('arena'))
    for c in room + ['rooms_all_k5']:
        tsel = table[table.condition.isin(room)] if c == 'rooms_all_k5' else table[table.condition == c]
        psel = part[part.condition.isin(room)] if c == 'rooms_all_k5' else part[part.condition == c]
        eff[c] = dict(
            delta=t_interval(tsel['delta']),
            pred5_minus_view=t_interval(tsel['rho_euclidean:pred_k5'] - tsel['rho_euclidean:predv_k0']),
            pred5_minus_sr=t_interval(tsel['rho_euclidean:pred_k5'] - tsel['rho_euclidean:sr']),
            partial_pred5_given_view_euclid_geodesic=t_interval(psel['pred_k5|controls']),
            partial_pred5_given_view_euclid_geodesic_sr=t_interval(psel['pred_k5|controls,sr']),
            partial_view_given_pred5_others=t_interval(psel['visual|pred_k5,others']))
    (out / 'g3_rooms_effect.json').open('x').write(json.dumps(dict(
        effects=eff, unit='network (independent training run)', interval='two-sided 95% t-interval over networks',
        note='weakbreak and rooms_all pool networks of different worlds; rooms_all_k5 pools every room condition',
        script_sha256=_sha(Path(__file__)), maxrss_gb=maxrss_gb()), indent=1, default=_json))
    hb.beat('done', force=True)


def job_plot5(a):
    """Early figure 5: (a) collinearity of predictive distance with view similarity per world condition; (b) the room
    effects with 95% intervals over networks."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    out = Path(a.out).expanduser()
    c = pd.read_csv(out / 'g3_collinearity.csv')
    c['label'] = c.conditions.str.split(';').str[0].str.replace(r'_k\d$', '', regex=True)
    c['arena'] = c.label.str.startswith('arena')
    c = c.sort_values(['arena', 'label'], ascending=[False, True])
    e = json.loads((out / 'g3_rooms_effect.json').read_text())['effects']
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(width_ratios=[1.4, 1]))
    x = np.arange(len(c))
    ax[0].plot(x, c['rho(pred_k1,predv_k0)'], 'o', color='tab:cyan', label='predictive k = 1 vs view')
    ax[0].plot(x, c['rho(pred_k5,predv_k0)'], 'o', color='tab:blue', label='predictive k = 5 vs view')
    ax[0].plot(x, c['rho(pred_k5,sr)'], 's', color='tab:green', ms=4, label='predictive k = 5 vs SR')
    ax[0].axhline(0.9, color='k', lw=0.8, ls='--')
    ax[0].text(0, 0.915, 'collinear above 0.9: cannot distinguish', fontsize=7)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(c.label.str.replace('weakbreak_', 'wb_'), rotation=70, fontsize=7)
    ax[0].set_ylabel('Spearman rho over all place pairs (oracle)')
    ax[0].set_title('a  Can the test tell predictive distance from view similarity?', fontsize=9, loc='left')
    ax[0].legend(fontsize=7)
    keys = [('delta', 'predictive k=5 minus best baseline'), ('pred5_minus_view', 'predictive k=5 minus view'),
            ('partial_pred5_given_view_euclid_geodesic_sr', 'partial: predictive | view, Eucl., geod., SR'),
            ('partial_view_given_pred5_others', 'partial: view | predictive, others')]
    conds = ['rooms_translation_base_tr_k5', 'rooms_rotation_base_rot_k5', 'rooms_translation_roomaux_k5', 'rooms_all_k5']
    for j, (k, lab) in enumerate(keys):
        for i, cn in enumerate(conds):
            v = e[cn][k]
            y = i + (j - 1.5) * 0.18
            ax[1].errorbar(v['mean'], y, xerr=[[v['mean'] - v['lo']], [v['hi'] - v['mean']]], fmt='o', ms=3,
                           color=f'C{j}', label=lab if i == 0 else None)
    ax[1].axvline(0, color='k', lw=0.8)
    ax[1].set_yticks(range(len(conds)))
    ax[1].set_yticklabels([f"{cn.replace('_k5', '')} (n = {e[cn]['delta']['n']})" for cn in conds], fontsize=7)
    ax[1].set_xlabel('effect (mean, 95% t-interval over networks)')
    ax[1].set_title('b  Rooms: predictive distance beyond view similarity', fontsize=9, loc='left')
    ax[1].legend(fontsize=6, loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2)
    fig.tight_layout()
    dest = out / 'figures' / 'early' / 'G3_fig5.png'
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=130)
    print(dest)

# ================================================================ figure 5: trainer networks (G1, G4; cohort A)
# Added 21 November 2026 for predictions/cohortA_fig5.json. Nothing above this line changed.
SUB_STATES = 1500        # oracle distances on at most this many states per world (pairs: SUB_STATES^2 / 2)
SUB_SEED = 0
VISITS_TARGET = 30       # held-out paths per network: enough for this mean number of visits per state
PATHS_MIN, PATHS_MAX = 200, 3000
SI_THRESH = 0.3          # project5_symmetry/analysis/field_stats.py default
COLLINEAR = 0.9          # owner rule: rho(predictive, view) above this reads "cannot distinguish"


def world_distances_subset(world, probs, idx, ks=KS, gamma=SR_GAMMA, chunk=250) -> dict:
    """The distances of world_distances restricted to the states idx (sorted), without any N x N array:
    predictive (pred_k, predv_k, pred_agg) from P^k O on all states; geodesic from BFS out of the cells of idx;
    graph from BFS out of idx in both directions; SR rows from a sparse LU of (I - gamma P)^T. No tv_k.
    Memory: the SR rows len(idx) x N x 8 bytes (1,500 x 20,736: 249 MB); graph rows and SR right-hand sides are made
    `chunk` states at a time (chunk x N x 8: 41 MB). The chunking does not change any value (tested)."""
    from scipy.sparse.linalg import splu
    from project7_retention.pomdp import derived
    idx = np.asarray(idx)
    P = world.policy_matrix(probs)
    out = {}
    for name, Q in (('pred', channel_stack(world, sorted(world.channels))),
                    ('predv', channel_stack(world, derived.channel_names(world)))):
        agg = None
        for k in range(max(ks) + 1):
            if k in ks:
                out[f'{name}_k{k}'] = pdist(Q[idx])
            if name == 'pred' and k >= 1:
                sq = pdist(Q[idx], 'sqeuclidean')
                agg = sq if agg is None else agg + sq
            Q = P @ Q
        if name == 'pred':
            out[f'pred_agg{max(ks)}'] = np.sqrt(agg / max(ks))
    out['euclid'] = pdist(world.pose[idx, :2].astype(float))
    cells, inv = np.unique(world.pose[:, :2], axis=0, return_inverse=True)
    inv = inv.ravel()
    ci = np.unique(inv[idx])
    Gc = shortest_path(cell_graph(cells), directed=False, unweighted=True, indices=ci)   # (len(ci), n_cells)
    row = {c: r for r, c in enumerate(ci)}
    G = Gc[[row[c] for c in inv[idx]]][:, inv[idx]]
    out['geodesic'] = squareform(G, checks=False)
    E = (P > 0).astype(float)
    E.setdiag(0)
    E.eliminate_zeros()
    D = np.empty((len(idx), len(idx)))
    for lo in range(0, len(idx), chunk):                    # chunk x N rows at a time (21 November 2026: memory)
        D[lo:lo + chunk] = shortest_path(E, directed=True, unweighted=True, indices=idx[lo:lo + chunk])[:, idx]
    out['graph'] = squareform(0.5 * (D + D.T), checks=False)
    del D
    lu = splu((sp.identity(world.N, format='csc') - gamma * P.T.tocsc()))
    M = np.empty((len(idx), world.N))                       # rows of (I - gamma P)^-1 for the states idx
    for lo in range(0, len(idx), chunk):
        cols = idx[lo:lo + chunk]
        rhs = np.zeros((world.N, len(cols)))
        rhs[cols, np.arange(len(cols))] = 1.0
        M[lo:lo + len(cols)] = lu.solve(rhs).T
    del lu
    out['sr'] = pdist(M)
    return out


def subset_states(world, n=SUB_STATES, seed=SUB_SEED) -> np.ndarray:
    if world.N <= n:
        return np.arange(world.N)
    return np.sort(np.random.default_rng([seed, world.N]).choice(world.N, n, replace=False))


def n_paths_for(world, T=200, k=5) -> int:
    return int(np.clip(np.ceil(VISITS_TARGET * world.N / (T - k)), PATHS_MIN, PATHS_MAX))


def collect_trained(run_dir, world, n_paths: int, T: int = 200, step='final', batch: int = 25, beat=None):
    """Per-state sums and counts of one train.py network on held-out paths of its own training policy
    (symmetry_part1.collect's paths, encoding and forward pass, accumulated batch by batch instead of held).
    Returns sums (N, H), counts (N,), and the policy read from the run config. A config without `policy` is an
    error, not a default."""
    import torch
    from project7_retention.analysis.symmetry_part1 import load_network
    from project7_retention.training import bridge
    core, cfg = load_network(Path(run_dir), step)
    if world.spec_hash() != cfg['spec_hash']:
        raise ValueError('world spec_hash differs from the network config')
    if 'policy' not in cfg:
        raise ValueError(f'{run_dir}: config.json has no policy; the held-out policy cannot be chosen')
    pol = cfg['policy']
    lay = bridge.layout(world)
    if pol == 'random_walk':
        st, ac = bridge.paths(world, n_paths, T, (bridge.HELDOUT_STREAM,))
    else:
        from project7_retention import rodent
        st, ac = rodent.policy_paths(world, n_paths, T, (bridge.HELDOUT_STREAM,), policy=pol)
    sums, counts, hmin = None, np.zeros(world.N, np.int64), np.inf
    torch.manual_seed(0)
    with torch.no_grad():
        for lo in range(0, n_paths, batch):
            enc = bridge.encode(world, lay, st[lo:lo + batch], ac[lo:lo + batch], bridge.HELDOUT_STREAM, lo // batch)
            parts = []
            if enc['u8'] is not None:
                parts.append(enc['u8'].astype(np.float32) * np.float32(1 / 255))
            if enc['extra'] is not None:
                parts.append(enc['extra'])
            _, h, _ = core(torch.from_numpy(np.concatenate(parts, -1)), torch.from_numpy(enc['act']))
            h = h.numpy().astype(np.float64)
            s = st[lo:lo + batch, :h.shape[1]].ravel()
            hh = h.reshape(-1, h.shape[-1])
            if sums is None:
                sums = np.zeros((world.N, hh.shape[1]))
            np.add.at(sums, s, hh)
            counts += np.bincount(s, minlength=world.N)
            hmin = min(hmin, float(hh.min()))
            if beat:
                beat(f'paths {lo + batch} of {n_paths}')
    return sums, counts, dict(heldout_policy=pol, n_paths=int(n_paths), T=int(T), hidden_min=hmin,
                              config_seed=cfg.get('seed'), config_world=cfg.get('world'), n_steps=cfg.get('n_steps'))


def cell_maps(world, sums, counts):
    """Per-unit rate maps over cells, all headings pooled (visit-weighted means): maps (units, rows, cols) indexed
    [unit, row - 1, col - 1] over the bounding box, occupancy (rows, cols)."""
    c, r = world.pose[:, 0], world.pose[:, 1]
    R, C = int(r.max()), int(c.max())
    flat = (r - 1) * C + (c - 1)
    acc = np.zeros((R * C, sums.shape[1]))
    np.add.at(acc, flat, sums)
    occ = np.bincount(flat, weights=counts, minlength=R * C)
    maps = (acc / np.maximum(occ[:, None], 1.0)).T.reshape(-1, R, C)
    return maps, occ.reshape(R, C)


def unit_fields(m, mask, peak_frac=0.5, min_area=3):
    """Fields of one map with the rule of field_stats.count_fields (smoothing sigma 0.9, half peak, at least
    min_area cells): a list of (rows, cols) index arrays, one per field."""
    from scipy.ndimage import label
    from project5_symmetry.analysis.field_stats import _smooth
    ms = _smooth(m, mask)
    peak = ms.max()
    if peak <= 0:
        return []
    lab, n = label((ms >= peak_frac * peak) & ~mask)
    return [np.nonzero(lab == i) for i in range(1, n + 1) if (lab == i).sum() >= min_area]


def field_measures(maps, occ, barrier_rows=None, barrier_cols=None) -> dict:
    """G1 per network. Spatially tuned unit: Skaggs information (rate_maps.spatial_information) > SI_THRESH and
    at least one field. Elongation of a unit: row extent / column extent of its largest field (rows are the axis
    the G1 boxes stretch). Second field across a barrier: the unit has one field entirely in rows above the
    barrier row and another entirely below it, both overlapping the barrier's columns. barrier_rows: the 0-based
    barrier row (an int) of the barrier box, applied to the open box as the control."""
    from project5_symmetry.analysis.rate_maps import spatial_information
    mask = occ == 0
    si = spatial_information(maps, occ)
    elong, area, nfield, dup = [], [], [], []
    for u in np.flatnonzero(si > SI_THRESH):
        f = unit_fields(maps[u], mask)
        if not f:
            continue
        big = max(f, key=lambda x: len(x[0]))
        elong.append((np.ptp(big[0]) + 1) / (np.ptp(big[1]) + 1))
        area.append(float(np.mean([len(x[0]) for x in f])))
        nfield.append(len(f))
        if barrier_rows is not None:
            cols = set(range(barrier_cols[0], barrier_cols[1] + 1))
            above = any(x[0].max() < barrier_rows and cols & set(x[1].tolist()) for x in f)
            below = any(x[0].min() > barrier_rows and cols & set(x[1].tolist()) for x in f)
            dup.append(above and below)
    n = len(elong)
    return dict(n_tuned=n, n_units=int(maps.shape[0]),
                median_elongation=float(np.median(elong)) if n else float('nan'),
                median_log2_elongation=float(np.median(np.log2(elong))) if n else float('nan'),
                median_field_area=float(np.median(area)) if n else float('nan'),
                mean_fields=float(np.mean(nfield)) if n else float('nan'),
                frac_second_field_across_barrier=float(np.mean(dup)) if dup else float('nan'))


def g3_from_codes(M, d: dict) -> dict:
    """The figure-5 G3 measures from per-state codes M (rows = the states of d's pairs): Spearman of Euclidean
    network distance with every oracle distance; the partial of G3_rooms.json; the view control."""
    dn = pdist(M)
    rn = rankdata(dn)
    rho = {k: float(np.corrcoef(rn, rankdata(v))[0, 1]) for k, v in d.items()}
    C = np.column_stack([d['predv_k0'], d['euclid'], d['geodesic']])
    part = {f'{t}|view,euclid,geodesic,sr': partial_spearman(dn, d[t], np.column_stack([C, d['sr']]))
            for t in ('pred_k5', 'pred_k1', 'pred_agg5')}
    part['pred_k5|view,euclid,geodesic'] = partial_spearman(dn, d['pred_k5'], C)
    part['view|pred_k5,euclid,geodesic,sr'] = partial_spearman(dn, d['predv_k0'], np.column_stack([d['pred_k5'], d['euclid'], d['geodesic'], d['sr']]))
    return dict(rho=rho, partial=part, view_control=rho['pred_k5'] - rho['predv_k0'], pairs=int(len(dn)))


def world_collinearity(d: dict) -> dict:
    """The owner's companion check on the scored pairs: rho of predictive distance with view similarity and the
    SR, and the VIF of each predictive distance among view similarity and the SR."""
    out = {}
    rk = {k: rankdata(v) for k, v in d.items()}
    for t in ('pred_k1', 'pred_k5', 'pred_agg5'):
        out[f'rho({t},view)'] = float(np.corrcoef(rk[t], rk['predv_k0'])[0, 1])
        out[f'rho({t},sr)'] = float(np.corrcoef(rk[t], rk['sr'])[0, 1])
        out[f'vif({t}|view,sr)'] = vif(d[t], [d['predv_k0'], d['sr']])
    out['cannot_distinguish_k5'] = bool(out['rho(pred_k5,view)'] > COLLINEAR)
    out['cannot_distinguish_k1'] = bool(out['rho(pred_k1,view)'] > COLLINEAR)
    return out


def _parse_seeds(text):
    lo, _, hi = text.partition('-')
    return set(range(int(lo), int(hi or lo) + 1))


def match_runs(runs_glob: str, prediction_files, seeds: set, step: str = 'final') -> list:
    """(run_dir, config, (experiment, tag, document)) for every train.py run under runs_glob whose config world tag
    and spec_hash both equal an entry of the prediction files and whose seed is in `seeds`. Entries are keyed by
    (spec_hash, tag): a world and its _timescaled twin share a spec_hash. Fixed 21 November 2026 (the first version
    keyed by spec_hash alone and lost the base tag of every world with a _timescaled twin)."""
    import glob
    entries = {}
    for pf in prediction_files:
        for tag, e in json.loads(Path(pf).read_text())['entries'].items():
            entries[(e['document']['spec_hash'], tag)] = (Path(pf).stem, tag, e['document'])
    out = []
    for c in sorted({Path(x) for root in glob.glob(str(Path(runs_glob).expanduser())) for x in Path(root).rglob('config.json')}):
        cfg = json.loads(c.read_text())
        e = entries.get((cfg.get('spec_hash'), cfg.get('world')))
        if e and int(cfg.get('seed', -1)) in seeds and (c.parent / f'ckpt_{step}.pt').exists():
            out.append((c.parent, cfg, e))
    return out


def fig5_world_cache(doc: dict, path: Path) -> dict:
    """Oracle distances, state subset and collinearity of one world (bridge.world_from_entry document), computed
    without loading any network and written to path (npz, never overwritten). Returns what it wrote."""
    from project7_retention.training import bridge
    w = bridge.world_from_entry(doc)
    idx = subset_states(w)
    d = world_distances_subset(w, random_walk_probs(w), idx)
    coll = world_collinearity(d)
    with open(path, 'xb') as f:
        np.savez(f, idx=idx, N=w.N, spec_hash=w.spec_hash(), collinearity=json.dumps(coll),
                 keys=json.dumps(sorted(d)), **{f'd_{k}': v for k, v in d.items()})
    return dict(idx=idx, d=d, coll=coll)


def load_world_cache(path: Path, spec_hash: str):
    z = np.load(path)
    if str(z['spec_hash']) != spec_hash:
        raise ValueError(f'{path}: cached world is not {spec_hash}')
    d = {k: z[f'd_{k}'] for k in json.loads(str(z['keys']))}
    return z['idx'], d, json.loads(str(z['collinearity']))


def job_fig5_worlds(a):
    """Step 1 of fig5 (21 November 2026, memory): one cache per world of the matched runs, in OUT/worlds/, in a
    process that loads no network. Writes OUT/DONE_fig5_worlds at the end."""
    out = Path(a.out).expanduser()
    (out / 'worlds').mkdir(parents=True, exist_ok=True)
    hb = _beat(out / 'heartbeat_fig5_worlds.txt')
    runs = match_runs(a.runs, a.predictions, _parse_seeds(a.seeds), a.step)
    if not runs:
        raise SystemExit('no network matches the prediction entries (tag and spec_hash) and seeds under --runs')
    done = set()
    for _, cfg, (_, tag, doc) in runs:
        h = cfg['spec_hash']
        if h in done or (out / 'worlds' / f'{h}.npz').exists():
            done.add(h)
            continue
        hb.beat(f'world {tag}', force=True)
        fig5_world_cache(doc, out / 'worlds' / f'{h}.npz')
        done.add(h)
    (out / 'fig5_worlds.json').write_text(json.dumps(dict(worlds=sorted(done), maxrss_gb=maxrss_gb()), indent=1))
    hb.beat('done', force=True)
    (out / 'DONE_fig5_worlds').write_text('done\n')


def job_fig5(a):
    """Score every train.py network matched by match_runs; one JSON part per network in OUT/parts/. Lanes split
    the list."""
    import torch
    from project7_retention.training import bridge
    torch.set_num_threads(4)
    out = Path(a.out).expanduser()
    (out / 'parts').mkdir(parents=True, exist_ok=True)
    hb = _beat(out / f'heartbeat_fig5_lane{a.lane}.txt')
    runs = match_runs(a.runs, a.predictions, _parse_seeds(a.seeds), a.step)
    if not runs:
        raise SystemExit('no network matches the prediction entries (tag and spec_hash) and seeds under --runs')
    (out / f'runs_lane{a.lane}_of{a.lanes}.json').write_text(json.dumps([str(r) for r, _, _ in runs], indent=0))
    runs = [r for i, r in enumerate(runs) if i % a.lanes == a.lane]
    cache = {}                                            # (the full matched list is written before the lane split)
    for i, (rd, cfg, (exp, tag, doc)) in enumerate(runs):
        nid = f"{exp}__{cfg['world']}__seed{cfg['seed']}__{cfg.get('n_steps')}"
        dest = out / 'parts' / f'{nid}.json'
        if dest.exists():
            continue
        hb.beat(f'net {i + 1} of {len(runs)} {nid}', force=True)
        if cfg['spec_hash'] not in cache:
            cache.clear()
            w = bridge.world_from_entry(doc)
            wc = out / 'worlds' / f"{cfg['spec_hash']}.npz"
            if not wc.exists():
                raise SystemExit(f'{wc} missing: run the fig5_worlds step first (21 November 2026, memory)')
            idx, d, coll = load_world_cache(wc, cfg['spec_hash'])
            cache[cfg['spec_hash']] = (w, idx, d, coll)
        w, idx, d, coll = cache[cfg['spec_hash']]
        sums, counts, info = collect_trained(rd, w, n_paths_for(w), step=a.step, beat=lambda m: hb.beat(f'{nid} {m}'))
        ok = counts[idx] >= MIN_VISITS
        keep = idx[ok]
        dk = {k: squareform(squareform(v, checks=False)[np.ix_(ok, ok)], checks=False) for k, v in d.items()} if not ok.all() else d
        g3 = g3_from_codes(sums[keep] / counts[keep, None], dk)
        maps, occ = cell_maps(w, sums, counts)
        bar = None
        p = doc['params']
        if p.get('family') == 'box' and p.get('height') == 18 and p.get('width') == 18:
            b = 8                                                       # the barrier of g1_barrier_18 (G1.json)
            brow = (18 + 1) // 2 - 1                                    # 0-based; layouts.box_cells puts it here
            c0 = (18 - b) // 2                                          # 0-based first barrier column
            bar = (brow, (c0, c0 + b - 1))                              # also the control region of g1_box_18
        fm = field_measures(maps, occ, *(bar if bar else (None, None)))
        row = dict(id=nid, experiment=exp, tag=tag, world=cfg['world'], seed=int(cfg['seed']),
                   run=str(rd), spec_hash=cfg['spec_hash'], N=w.N, scored_states=int(len(keep)), subset_states=int(len(idx)),
                   **info, g3=g3, collinearity=coll, fields=fm, maxrss_gb=maxrss_gb())
        dest.open('x').write(json.dumps(row, default=_json))
        del sums, counts, maps
    hb.beat('done', force=True)
    (out / f'DONE_fig5_lane{a.lane}').write_text('done\n')


def job_fig5_summary(a):
    """The outcomes of predictions/cohortA_fig5.json for the networks in OUT/parts (one seed set per OUT)."""
    from collections import defaultdict
    out = Path(a.out).expanduser()
    rows = [json.loads(p.read_text()) for p in sorted((out / 'parts').glob('*.json'))]
    by = defaultdict(dict)
    for r in rows:
        by[r['tag']][r['seed']] = r
    by = dict(by)                      # a plain dict: an absent tag is not created by a lookup
    get = lambda t: by.get(t, {})      # noqa: E731
    res = {}
    # O1: G3_rooms.json, per G4 room world at 80,000 updates
    for tag in ('g4_rooms_x1', 'g4_rooms_x2', 'g4_rooms_x4'):
        v = [r['g3']['partial']['pred_k5|view,euclid,geodesic,sr'] for r in get(tag).values()]
        c = [r['g3']['view_control'] for r in get(tag).values()]
        res[f'O1_{tag}'] = dict(primary=t_interval(v) if len(v) > 1 else None, view_control=t_interval(c) if len(c) > 1 else None,
                                collinearity=next(iter(get(tag).values()))['collinearity'] if get(tag) else None)
        if len(v) > 1:
            res[f'O1_{tag}']['pass'] = bool(res[f'O1_{tag}']['primary']['lo'] > 0 and res[f'O1_{tag}']['view_control']['lo'] > 0)
    res['O1_all_three_pass'] = all(res.get(f'O1_{t}', {}).get('pass', False) for t in ('g4_rooms_x1', 'g4_rooms_x2', 'g4_rooms_x4'))

    def paired(t1, t0, key):
        s = sorted(set(get(t1)) & set(get(t0)))
        return [by[t1][x]['fields'][key] - by[t0][x]['fields'][key] for x in s], s
    for name, t1, t0, key in (('O2_elongation_a4_minus_a1', 'g1_box_a4', 'g1_box_a1', 'median_log2_elongation'),
                              ('O2b_elongation_a2_minus_a1', 'g1_box_a2', 'g1_box_a1', 'median_log2_elongation'),
                              ('O2c_elongation_b2_minus_a1', 'g1_box_b2', 'g1_box_a1', 'median_log2_elongation'),
                              ('O3_second_field_barrier_minus_open', 'g1_barrier_18', 'g1_box_18', 'frac_second_field_across_barrier')):
        v, s = paired(t1, t0, key)
        v = [x for x in v if np.isfinite(x)]
        res[name] = dict(interval=t_interval(v) if len(v) > 1 else None, seeds=s)
        if len(v) > 1 and not name.startswith(('O2b', 'O2c')):
            res[name]['pass'] = bool(res[name]['interval']['lo'] > 0)
    for tag, r in sorted(by.items()):
        if tag.startswith(('g1_', 'g4_arena')):
            coll = next(iter(r.values()))['collinearity']
            v = [x['g3']['partial']['pred_k5|view,euclid,geodesic,sr'] for x in r.values()]
            res[f'C_{tag}'] = dict(collinearity=coll, g3_partial=t_interval(v) if len(v) > 1 else None,
                                   report='cannot distinguish' if coll['cannot_distinguish_k5'] else 'distinguishable')
    for tag, r in sorted(by.items()):
        if tag.startswith('g4_'):
            fa = [x['fields']['median_field_area'] for x in r.values() if np.isfinite(x['fields']['median_field_area'])]
            res[f'G4_field_area_{tag}'] = t_interval(fa) if len(fa) > 1 else None
    doc = dict(registration='predictions/cohortA_fig5.json', n_networks=len(rows),
               seeds=sorted({r['seed'] for r in rows}), outcomes=res, script_sha256=_sha(Path(__file__)))
    (out / 'fig5_summary.json').open('x').write(json.dumps(doc, indent=1, default=_json))
    print(json.dumps({k: (v.get('pass') if isinstance(v, dict) else v) for k, v in res.items()}, indent=1, default=_json))


def job_describe(a):
    from project7_retention.pomdp import layouts
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    hb = _beat(out / 'heartbeat_describe.txt')
    rows = []
    for spec in json.loads(Path(a.worlds).read_text()):
        hb.beat(f"world {spec['tag']}", force=True)
        w = layouts.make(spec['family'], **spec['params'])
        sheet = Path(a.sheets).expanduser() / f'{w.spec_hash()}.json' if a.sheets else None
        rows.append(dict(tag=spec['tag'], group=spec['group'], family=spec['family'], params=spec['params'],
                         spec_hash=w.spec_hash(), sheet_exists=bool(sheet and sheet.exists()), **descriptors(w)))
        del w
    with (out / 'descriptors.csv').open('x', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    (out / 'descriptors.json').open('x').write(json.dumps(dict(rows=rows, maxrss_gb=maxrss_gb(),
                                                               script_sha256=_sha(Path(__file__))), indent=1, default=_json))
    hb.beat('done', force=True)


def _settings():
    return dict(ks=KS, sr_gamma=SR_GAMMA, min_visits=MIN_VISITS, n_paths=N_PATHS, batch=BATCH, syn_noise=SYN_NOISE,
                net_metrics=NET_METRICS, baselines=BASELINES, policy='policies.RandomWalk')


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('job', choices=('list', 'worlds', 'networks', 'aggregate', 'partial', 'plot', 'collinearity', 'plot5', 'fig5_worlds', 'fig5', 'fig5_summary', 'describe'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--list')
    ap.add_argument('--worlds')
    ap.add_argument('--sheets', default='')
    ap.add_argument('--lane', type=int, default=0)
    ap.add_argument('--lanes', type=int, default=1)
    ap.add_argument('--n-paths', type=int, default=N_PATHS)
    ap.add_argument('--runs')
    ap.add_argument('--predictions', nargs='+', default=[])
    ap.add_argument('--seeds', default='20-24')
    ap.add_argument('--step', default='final')
    ap.add_argument('--save-codes', action='store_true', help='also write parts/<id>_codes.npz (per-state means, float32)')
    a = ap.parse_args(argv)
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    dict(list=job_list, worlds=job_worlds, networks=job_networks, aggregate=job_aggregate, partial=job_partial,
         plot=job_plot, collinearity=job_collinearity, plot5=job_plot5, fig5_worlds=job_fig5_worlds, fig5=job_fig5, fig5_summary=job_fig5_summary,
         describe=job_describe)[a.job](a)


if __name__ == '__main__':
    main()
