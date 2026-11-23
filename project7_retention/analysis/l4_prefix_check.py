#!/usr/bin/env python3
"""Prefix check of the held-out stream (parent review, 20 November 2026): the first n paths of a larger held-out set
are the n-path set. For each world with caches at both counts (DIR/n<small>/cache_<tag>.npz and DIR/n<large>/...),
every kept step of the larger cache whose path index is below <small> must equal the smaller cache's kept steps
exactly: path index, step, state, oracle lag and within-twin bound (the lag and the bound depend on the
observations, so equal values mean equal paths and equal observation noise), in the same order.
Prints one line per world and set and exits 1 on any difference.

    python project7_retention/analysis/l4_prefix_check.py --dir <counts dir> --small 10000 --large 20000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

FIELDS = ('tid', 'step', 'state', 'lag', 'B')


def compare(small, large, n_small):
    """(sets compared, kept steps compared, sets that differ) of two cache npz dicts."""
    sets = sorted({k.split('__')[0] for k in small if k.endswith('__tid')})
    bad, n = [], 0
    for s in sets:
        m = large[f'{s}__tid'] < n_small
        for f in FIELDS:
            a, b = small[f'{s}__{f}'], large[f'{s}__{f}'][m]
            if a.shape != b.shape or not np.array_equal(a, b):
                bad.append(f'{s}:{f}')
        n += int(m.sum())
    return sets, n, bad


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--small', type=int, default=10_000)
    ap.add_argument('--large', type=int, default=20_000)
    a = ap.parse_args(argv)
    d = Path(a.dir)
    ok = True
    worlds = sorted(f.name[len('cache_'):-len('.npz')] for f in (d / f'n{a.large}').glob('cache_*.npz'))
    for w in worlds:
        fs = d / f'n{a.small}' / f'cache_{w}.npz'
        if not fs.exists():
            continue
        sets, n, bad = compare(dict(np.load(fs)), dict(np.load(d / f'n{a.large}' / f'cache_{w}.npz')), a.small)
        ok &= not bad
        print(f'{w}: {len(sets)} sets, {n} kept steps with path index < {a.small}: '
              f'{"identical" if not bad else "DIFFER " + ", ".join(bad)}', flush=True)
    print('PREFIX CHECK', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
