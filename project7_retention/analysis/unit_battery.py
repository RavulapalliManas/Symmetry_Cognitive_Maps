#!/usr/bin/env python3
"""Unit-type and population-structure battery for trained networks (full-paper brief, L3/analysis stream).

Per unit, on wake states (hidden state, cell, heading):
  place     Skaggs information, bits per unit activity (the formula of a2_spatial_info_shuffle.skaggs; the test
            checks that the two agree), on the heading-balanced rate map: the rate of a cell is the mean of its
            per-heading rates. Without the balance, a pure head-direction unit passed the place score in 40 of
            40 synthetic units, because the random walk visits wall cells with biased headings.
  hd        resultant-vector length over the four headings (the formula of cell_types.hd_rayleigh) on the
            cell-balanced tuning curve: the rate at a heading is the mean of its per-cell rates
  border    Solstad et al. (2008) border score (cM - dm) / (cM + dm): fields are connected regions above 0.3 of
            the peak with at least MIN_FIELD cells; cM is the largest fraction of one wall covered by one field;
            dm is the rate-weighted mean distance of field cells to the nearest wall over half the shorter side
  grid      gridness of the rate-map autocorrelogram (orphan_metrics.gridness; 18 x 18 arena only)
A unit passes a score when it exceeds the 95th percentile of that score pooled over all units and N_SHUF
circular shifts of the activity against cell and heading (each shift at least MIN_SHIFT steps), as in
Langston et al. (2010) and Boccara et al. (2010). a2_spatial_info_shuffle uses a per-unit 95th percentile;
the pooled rule is used here for every score so that the four counts share one convention.

Population, per network:
  pr        participation ratio of the covariance spectrum of the wake states
  betti1    tda.betti1 on the cell-mean population vectors (PCA-whitened to 6 dimensions, shuffle floor);
            betti1_valid counts a loop only when its gap confidence is at least B1_CONF. Known answers (place codes
            on the 18 x 18 arena, unfolded, C2- and C4-folded, folded plus 0.1, 0.3, 0.6 of the unfolded code, and
            a square loop): raw betti1 read a loop in 18 of 27 no-loop codes (seeds 0-2) and 29 of 54 (seeds
            3-8); their confidence was at most 1.67, the loops' at least 2.57. The threshold was set on seeds 0-2
            and fixed before seeds 3-8, where it gave 0 of 54 false loops and 6 of 6 loops.
  room      for the two-room world: the differing subspace of stage2_subspace (dimensions holding 0.90 of the
            variance of room A minus room B at matched local cells, and its participation ratio)

Peak memory per network: 20,000 x 500 x 4 B states (40 MB), one shifted copy (40 MB), maps 500 x cells x 8 B
(1.3 MB at 324 cells), the pooled null 4 x 100 x 500 x 8 B; torch 0.4 GB. Bound 0.8 GB.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import csv  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.ndimage import label  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

N_SHUF = 100
MIN_SHIFT = 200
PCT = 95.0
MIN_FIELD = 3
FIELD_FRAC = 0.3
SCORES = ('place', 'hd', 'border', 'grid')
B1_CONF = 2.0      # betti1 counts a loop only at gap confidence >= B1_CONF (validated 20 Nov 2026, see population)


def grid_shape(pos):
    """(rows, cols) of the smallest map holding every position; positions are (col, row), 1-based."""
    pos = np.asarray(pos, int)
    return int(pos[:, 1].max()), int(pos[:, 0].max())


def cell_of(pos, shape):
    pos = np.asarray(pos, int)
    return (pos[:, 1] - 1) * shape[1] + (pos[:, 0] - 1)


def skaggs(H, idx, n_cells):
    """(units,) Skaggs bits per unit activity over the visited cells; H (T, U) non-negative."""
    n = np.bincount(idx, minlength=n_cells).astype(float)
    S = np.zeros((n_cells, H.shape[1]))
    np.add.at(S, idx, H)
    seen = n > 0
    return skaggs_tc(S[seen] / n[seen, None], n[seen] / n.sum())


def skaggs_tc(tc, p):
    """Skaggs bits of tuning curves tc (cells, U) under occupancy p (cells,)."""
    mean = p @ tc
    ratio = np.divide(tc, mean, out=np.zeros_like(tc), where=mean > 0)
    logr = np.log2(ratio, out=np.zeros_like(ratio), where=ratio > 0)
    return (p[:, None] * ratio * logr).sum(0)


def rayleigh(means):
    """Resultant length of (U, 4) heading tuning curves, min-subtracted (cell_types.hd_rayleigh's formula)."""
    from project5_symmetry.analysis.cell_types import _HEADING_ANGLE
    m = means - means.min(1, keepdims=True)
    den = m.sum(1)
    R = np.abs(m @ np.exp(1j * _HEADING_ANGLE)) / np.where(den > 1e-9, den, 1.0)
    R[den <= 1e-9] = 0.0
    return R


def balanced(H, idx, hd, n_cells):
    """Heading-balanced rate per cell (n_cells, U; NaN where unvisited), cell occupancy (n_cells,) and the
    cell-balanced heading tuning (U, 4)."""
    key = idx * 4 + np.asarray(hd, int)
    n = np.bincount(key, minlength=n_cells * 4).astype(float)
    S = np.zeros((n_cells * 4, H.shape[1]))
    np.add.at(S, key, H)
    T = np.where(n[:, None] > 0, S / np.maximum(n, 1)[:, None], np.nan).reshape(n_cells, 4, -1)
    with np.errstate(invalid='ignore'), __import__('warnings').catch_warnings():
        __import__('warnings').simplefilter('ignore', RuntimeWarning)
        place = np.nanmean(T, 1)
        head = np.nanmean(T, 0).T
    return place, n.reshape(n_cells, 4).sum(1), head


def border_score(m, occ):
    """Solstad et al. (2008) border score of one rate map; -1 without a field."""
    m = np.where(occ > 0, m, 0.0)
    peak = m.max()
    if peak <= 0:
        return -1.0
    lab, k = label(m > FIELD_FRAC * peak)
    fields = [lab == i for i in range(1, k + 1) if (lab == i).sum() >= MIN_FIELD]
    if not fields:
        return -1.0
    R, C = m.shape
    walls = [np.s_[0, :], np.s_[-1, :], np.s_[:, 0], np.s_[:, -1]]
    vis = occ > 0
    cm = max(f[w][vis[w]].mean() if vis[w].any() else 0.0 for f in fields for w in walls)
    rr, cc = np.mgrid[:R, :C]
    dist = np.minimum.reduce([rr + 0.5, cc + 0.5, R - rr - 0.5, C - cc - 0.5]) / (min(R, C) / 2)
    inf = np.any(fields, axis=0)
    w = m[inf]
    dm = float((w * dist[inf]).sum() / w.sum())
    return float((cm - dm) / (cm + dm))


def unit_scores(H, pos, hd, shape=None, grid=True):
    """dict score -> (U,) array."""
    from project5_symmetry.analysis.orphan_metrics import gridness
    shape = shape or grid_shape(pos)
    place, occ, head = balanced(H, cell_of(pos, shape), hd, shape[0] * shape[1])
    seen = occ > 0
    maps = np.nan_to_num(place).T.reshape(-1, *shape)
    occ = occ.reshape(shape)
    out = dict(place=skaggs_tc(place[seen], occ.ravel()[seen] / occ.sum()), hd=rayleigh(head),
               border=np.array([border_score(m, occ) for m in maps]))
    out['grid'] = (np.array([gridness(m) for m in maps]) if grid and shape == (18, 18)
                   else np.full(H.shape[1], np.nan))
    return out


def classify(H, pos, hd, n_shuf=N_SHUF, pct=PCT, seed=0, grid=True):
    """Scores, pooled shuffle thresholds and pass masks of every unit. H is shifted to be non-negative per unit,
    as Skaggs information and the field threshold of the border score need."""
    H = np.asarray(H, float)
    H = H - H.min(0)
    shape = grid_shape(pos)
    obs = unit_scores(H, pos, hd, shape, grid)
    rng = np.random.default_rng(seed)
    null = {k: [] for k in SCORES}
    for s in rng.integers(MIN_SHIFT, len(H) - MIN_SHIFT, size=n_shuf):
        sh = unit_scores(np.roll(H, int(s), axis=0), pos, hd, shape, grid)
        for k in SCORES:
            null[k].append(sh[k])
    thr = {k: float(np.nanpercentile(np.concatenate(null[k]), pct)) if np.isfinite(obs[k]).any() else np.nan
           for k in SCORES}
    active = H.std(0) > 0
    passed = {k: active & (obs[k] > thr[k]) for k in SCORES}
    return obs, thr, passed


def population(H, pos, room=None, loc=None, size=None, seed=0):
    """Participation ratio of the state covariance, betti1 of the cell-mean cloud, room differing subspace."""
    from project5_symmetry.analysis.stage2_subspace import differing_subspace, participation_ratio
    from project5_symmetry.analysis.tda import betti1, prepare
    H = np.asarray(H, float)
    lam = np.clip(np.linalg.eigvalsh(np.cov(H, rowvar=False)), 0, None)
    shape = grid_shape(pos)
    idx = cell_of(pos, shape)
    keys, inv = np.unique(idx, return_inverse=True)
    M = np.zeros((len(keys), H.shape[1]))
    np.add.at(M, inv.ravel(), H)
    M /= np.bincount(inv.ravel())[:, None]
    b1, conf = betti1(prepare(M, seed=seed), seed=seed)
    out = dict(pr=participation_ratio(lam), betti1=int(b1), betti1_conf=float(conf),
               betti1_valid=int(b1) if conf >= B1_CONF else 0, n_cells=len(keys))
    if room is not None:
        m = room >= 0
        key = loc[m, 0] * size + loc[m, 1]
        _, rl, dims, n = differing_subspace(H[m], room[m], key, size * size)
        out |= dict(room_dims90=dims[.90], room_pr=participation_ratio(rl), room_keys=n)
    return out


def main(argv=None):
    import torch
    from project5_symmetry.analysis.cell_types import collect_hd
    from project5_symmetry.analysis.room_decoding_block4 import LazyTrajectoryDataset
    from project5_symmetry.analysis.run_spectrum import identify, model_from_checkpoint
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpts', nargs='+', required=True)
    ap.add_argument('--data-root', required=True, help='folder holding one trajectory store per condition')
    ap.add_argument('--mode', default=None, help="'translation' for the two-room networks")
    ap.add_argument('--n-states', type=int, default=20_000)
    ap.add_argument('--out', required=True)
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(f'{out} exists')
    out.parent.mkdir(parents=True, exist_ok=True)
    hb = out.with_suffix('.heartbeat.txt')
    rows, ds = [], {}
    for n, p in enumerate(a.ckpts, 1):
        p = Path(p)
        ck = torch.load(p, map_location='cpu', weights_only=False)
        meta = ck['meta']
        if a.mode == 'translation':
            cond, hd_mode, seed = 'translation', 'full', int(meta.get('seed', p.parent.name.split('_')[-1]))
        else:
            cond, hd_mode, seed = identify(p, meta)
        if cond not in ds:
            ds[cond] = LazyTrajectoryDataset(str(Path(a.data_root) / cond))
        model = model_from_checkpoint(ck, torch.device('cpu'))
        t0 = time.time()
        torch.manual_seed(seed)      # the model draws its initial hidden state from torch's global generator
        H, P, HD = collect_hd(model, ds[cond], hd_mode, a.n_states, torch.device('cpu'), seed=0)
        obs, thr, passed = classify(H, P, HD, seed=seed)
        room = loc = size = None
        if a.mode == 'translation':
            from project5_symmetry.analysis.run_compartments import SIZE, label_rooms
            room, loc = label_rooms(P, 'translation')
            size = SIZE
        pop = population(H, P, room, loc, size, seed=seed)
        row = dict(checkpoint=str(p), condition=cond, hd_mode=hd_mode, seed=seed, step=ck.get('step'),
                   n_states=len(H), n_units=H.shape[1], h_min=float(H.min()))
        for k in SCORES:
            row |= {f'{k}_thr': thr[k], f'{k}_frac': float(passed[k].mean()) if np.isfinite(thr[k]) else np.nan,
                    f'{k}_median': float(np.nanmedian(obs[k]))}
        row |= pop | dict(seconds=round(time.time() - t0, 1),
                          peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        rows.append(row)
        hb.write_text(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} pid {os.getpid()} {n}/{len(a.ckpts)} {p}\n")
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k != 'checkpoint'}, flush=True)
        del model, ck, H
    with open(out, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    hb.write_text(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} pid {os.getpid()} done\n")


if __name__ == '__main__':
    main()
