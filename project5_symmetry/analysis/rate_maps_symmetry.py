#!/usr/bin/env python3
"""Rotational symmetry of the stored example rate maps, and the units shown in fig_matched panel b.

Reads Report/data/rate_maps.npz (keys <cond>__maps (n, 18, 18), <cond>__occ (18, 18)). For each unit:
  half-turn correlation r2 = corr(map - mean, rot180(map) - mean)
  quarter-turn correlation r4 = mean over the 90, 180, 270 degree rotations of the same correlation
(the definitions of _fold_corr in make_paper_figures.py).

Place cells use the paper's criterion (Methods, 'Single units'), with the code the paper uses:
analysis/cell_properties.py marks a unit as a place cell when Skaggs spatial information
(cell_properties._skaggs, over visited cells weighted by occupancy) is >= 0.3 and the unit has >= 1
field (field_stats.count_fields: a contiguous region above 50% of the smoothed map's peak covering
>= 3 cells; unvisited cells masked). Both functions are imported, not re-implemented.

Display selection (select_units): rank the place cells by |r2 - median r2 of the place cells of that
condition| and take the closest n; ties are broken by higher spatial information. If fewer than n
units are place cells, the remaining slots are filled from all units by closeness to the all-unit
median, and the returned flag says so.

Memory: one condition at a time, 40 x 18 x 18 float32 (52 kB).
    python3 analysis/rate_maps_symmetry.py --npz Report/data/rate_maps.npz --out Report/data/rate_maps_symmetry.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from project5_symmetry.analysis.cell_properties import _skaggs  # noqa: E402
from project5_symmetry.analysis.field_stats import count_fields  # noqa: E402

CONDS = ['s1_axis', 's2_parity', 's2_axis', 's4_const', 's1_full', 's2_full', 's2_const', 's4_full']
SI_MIN, FIELDS_MIN = 0.3, 1          # cell_properties.py: place = (si >= 0.3) & (nf >= 1)


def fold_corr(m, order):
    a = (m - m.mean()).ravel()
    js = (2,) if order == 2 else (1, 2, 3)
    return float(np.mean([np.corrcoef(a, (np.rot90(m, j) - m.mean()).ravel())[0, 1] for j in js]))


def unit_stats(maps, occ):
    """Per unit: r2, r4, Skaggs SI, field count, place-cell flag."""
    maps = np.asarray(maps, float)
    vis = np.asarray(occ) > 0
    p = occ[vis] / occ[vis].sum()
    si = _skaggs(maps[:, vis], p)
    nf = np.array([count_fields(m, ~vis)[0] for m in maps])
    r2 = np.array([fold_corr(m, 2) for m in maps])
    r4 = np.array([fold_corr(m, 4) for m in maps])
    place = (si >= SI_MIN) & (nf >= FIELDS_MIN)
    return r2, r4, si, nf, place


def select_units(maps, occ, n=3):
    """Return (indices, r2 of those indices, place-cell median, filled_from_all_units flag)."""
    r2, _, si, _, place = unit_stats(maps, occ)
    pool = np.flatnonzero(place)
    med_pc = float(np.median(r2[pool])) if pool.size else float('nan')
    pick = sorted(pool, key=lambda i: (abs(r2[i] - med_pc), -si[i]))[:n]
    filled = len(pick) < n
    if filled:
        med_all = float(np.median(r2))
        rest = sorted((i for i in range(len(maps)) if i not in pick),
                      key=lambda i: (abs(r2[i] - med_all), -si[i]))
        pick += rest[:n - len(pick)]
    pick = [int(i) for i in pick]
    return pick, [float(r2[i]) for i in pick], med_pc, filled


def _q(v):
    return [float(x) for x in np.percentile(v, [50, 25, 75])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', default='Report/data/rate_maps.npz')
    ap.add_argument('--out', default='Report/data/rate_maps_symmetry.csv')
    a = ap.parse_args()
    d = np.load(a.npz)
    rows = []
    for c in CONDS:
        if f'{c}__maps' not in d.files:
            print(f'missing {c}'); continue
        maps, occ = d[f'{c}__maps'], d[f'{c}__occ']
        r2, r4, si, nf, place = unit_stats(maps, occ)
        if f'{c}__si' in d.files:                     # the stored SI must be the same quantity
            assert np.allclose(si, d[f'{c}__si'], atol=1e-3), c
        pick, pr2, _, filled = select_units(maps, occ)
        ma, la, ha = _q(r2)
        mp, lp, hp = _q(r2[place]) if place.any() else (float('nan'),) * 3
        rows.append({'condition': c, 'n_units': len(maps), 'n_placecells': int(place.sum()),
                     'half_median_all': ma, 'half_q25_all': la, 'half_q75_all': ha,
                     'half_median_placecell': mp, 'half_q25_placecell': lp, 'half_q75_placecell': hp,
                     'quarter_median_all': float(np.median(r4)),
                     'quarter_median_placecell': float(np.median(r4[place])) if place.any() else float('nan'),
                     'shown_units': ' '.join(str(i) for i in pick),
                     'shown_half_r': ' '.join(f'{v:.4f}' for v in pr2),
                     'shown_filled_from_all_units': int(filled)})
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.4f}' if isinstance(v, float) else v) for k, v in r.items()})
    print(f'wrote {a.out} ({len(rows)} rows)')


if __name__ == '__main__':
    main()
