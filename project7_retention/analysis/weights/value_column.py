#!/usr/bin/env python3
"""Descriptive value-magnitude column for the hold tables (parent request, 22 Nov 2026): per world, from the oracle
file the table used (oracle_all_<tag>.npz), the p90 over anchors of
  dqq = sum over horizons and outputs of (q_twin - q)^2   (the weight of each anchor in F = sum proj / sum dqq), and
  V   = mean over horizons and outputs of (q - q_reset)^2 (latch.py value_V: the latent's predictive value).
Writes <table stem>_value.csv beside the table, with the table's own columns first; the table file is not changed.

usage: value_column.py TABLE.json [TABLE.json ...]   (latch hold_table.json or ideal_ratio ideal_table.json)
Peak memory: one oracle npz at a time (value_dq up to 24,000 x 5 x 160 float32 = 77 MB).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

KEEP = ('world', 'n', 'required_median', 'required_p90', 'rho_at_median', 'rho_at_p90', 'L_half', 'cls', 'F_at_median',
        'F_ideal_at_median')


def stats(npz):
    z = np.load(npz)
    dqq = (z['value_dq'].astype(np.float64) ** 2).sum((1, 2))
    return dict(n_anchors=int(len(dqq)), dqq_p90=float(np.quantile(dqq, 0.9)), dqq_median=float(np.median(dqq)),
                V_p90=float(np.quantile(z['value_V'], 0.9)))


def main(argv=None):
    for f in map(Path, sys.argv[1:] if argv is None else argv):
        doc = json.loads(f.read_text())
        out = f.with_name(f.stem + '_value.csv')
        if out.exists():
            raise FileExistsError(out)
        tab = doc['table']
        rows = []
        for r in tab:
            if 'oracle_file' in r:
                npz = Path(r['oracle_file']).with_suffix('.npz')
            else:
                npz = Path(r['ideal_file']).parent.parent / f"oracle_all_{r['world']}.npz"
            row = {k: r[k] for k in KEEP if k in r}
            row |= stats(npz) | dict(oracle_npz=str(npz.resolve()))
            rows.append(row)
        keys = list(rows[0])
        with open(out, 'x', newline='') as fh:
            w = csv.DictWriter(fh, keys)
            w.writeheader()
            w.writerows(rows)
        for row in rows:
            print(out.name, {k: (f'{v:.3g}' if isinstance(v, float) else v) for k, v in row.items() if k != 'oracle_npz'})


if __name__ == '__main__':
    main()
