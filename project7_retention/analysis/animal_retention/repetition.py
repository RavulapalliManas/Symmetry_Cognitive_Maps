"""Repetition (mean map correlation between compartments) and its between-compartment distance gradient, per rat and
layout. Trajectory rats: maps of harland_partner.load_traj_block; map rats (5419, 5420): the deposited maps.
Pairs: peak above 1 Hz in one or both compartments (Grieves 2016; Harland 2017 uses place cells and the mean over pairs,
then over cells, then per animal). Bins unvisited in either map are left out. No threshold.

    python -I repetition.py --raw DIR --out DIR"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project5_symmetry.analysis import harland_partner as HP  # noqa: E402

PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def pair_r(maps):
    out = []
    act = [np.isfinite(m).any() and np.nanmax(m) > 1.0 for m in maps]
    for a, b in PAIRS:
        ok = np.isfinite(maps[a]) & np.isfinite(maps[b])
        x, y = maps[a][ok], maps[b][ok]
        out.append(np.corrcoef(x, y)[0, 1] if (act[a] or act[b]) and ok.sum() >= 3 and x.std() > 0 and y.std() > 0 else np.nan)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--raw', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); cells = []
    blocks = [(HP.load_traj_block(*s), 'traj') for s in HP.list_traj_sessions(a.raw)] + [(HP.load_map_block(*s), 'map') for s in HP.list_map_sessions(a.raw)]
    for blk, src in blocks:
        for c in blk['cells']:
            if HP.is_place_cell(c, src):
                cells.append((blk['rat'], blk['date'], blk['cfg'], src, c['cell'], *pair_r(c['maps'])))
    with open(out / 'repetition_cells.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['rat', 'date', 'cfg', 'source', 'cell'] + [f'r{i+1}{j+1}' for i, j in PAIRS]); w.writerows(cells)
    rng = np.random.default_rng(41); rows = []
    for rat in sorted({c[0] for c in cells}):
        for cfg in ('Parallel', 'Radial'):
            q = [c for c in cells if c[0] == rat and c[2] == cfg]
            if not q:
                continue
            R = np.array([c[5:] for c in q], float); m = np.nanmean(R, 1); days = np.array([c[1] for c in q]); ud = np.unique(days)
            lag = np.array([j - i for i, j in PAIRS])
            g = [np.nanmean(R[:, lag == k], 1) for k in (1, 2, 3)]
            boot = []
            for _ in range(2000):
                pick = np.concatenate([np.flatnonzero(days == d) for d in rng.choice(ud, len(ud))]) if len(ud) > 1 else rng.integers(0, len(m), len(m))
                boot.append([np.nanmean(m[pick]), np.nanmean(g[0][pick]) - np.nanmean(g[2][pick])])
            boot = np.array(boot)
            rows.append(dict(rat=rat, cfg=cfg, group=HP.GROUP.get(rat, 'unlabelled'), source=q[0][3], n_sessions=len(ud), n_cells=len(q), n_cells_r=int(np.isfinite(m).sum()), r_mean=np.nanmean(m), r_lo=np.quantile(boot[:, 0], .025), r_hi=np.quantile(boot[:, 0], .975),
                             lag1=np.nanmean(g[0]), lag2=np.nanmean(g[1]), lag3=np.nanmean(g[2]), grad_1minus3=np.nanmean(g[0]) - np.nanmean(g[2]), grad_lo=np.quantile(boot[:, 1], .025), grad_hi=np.quantile(boot[:, 1], .975),
                             **{f'r{i+1}{j+1}': np.nanmean(R[:, k]) for k, (i, j) in enumerate(PAIRS)}))
    with open(out / 'repetition_rats.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print({k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})


if __name__ == '__main__':
    main()
