#!/usr/bin/env python3
"""Exploratory (parent ledger 'Hold vs world statistics', 22 Nov 2026): all-steps F of the Y3 networks split by whether
the latent class changes on the actual path between the cue step and the anchor (a quadrant crossing: the Y3 latent
changes deterministically given latent, action and pose). Reads latch_split.py --save-anchors files
(anchors_<tag>_s<seed>_c80000.npz: path, t, lag, proj, dqq, cross) and writes DIR/crossing_split.json.

Per network and lag bin (causal bins, lag >= 1): F = sum proj / sum dqq over the matched anchors (finite proj) with and
without a crossing; reported where a split holds >= MIN anchors. Reading (stated before the data): F much higher without
a crossing at matched lag -> the networks hold but fail to update at crossings (tracking failure); F low in both ->
they do not hold.
Peak memory: one npz at a time (at most 24,000 anchors). Under 0.2 GB.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from project7_retention.analysis.weights import jacobian_retention as jr  # noqa: E402

MIN = 200


def main(argv=None):
    from project7_retention.analysis import causal_geometry as cg
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    fs = out / 'crossing_split.json'
    if fs.exists():
        raise FileExistsError(fs)
    nets = []
    for f in sorted(out.glob('anchors_y3*_c80000.npz')):
        z = dict(np.load(f))
        ok = np.isfinite(z['proj'])
        row = dict(file=str(f), n_matched=int(ok.sum()), frac_cross=float(z['cross'][ok].mean()), bins=[])
        for lo, hi in cg.bins():
            if lo < 1:
                continue
            b = ok & (z['lag'] >= lo) & (z['lag'] <= hi)
            e = dict(lo=lo, hi=hi)
            for nm, m in (('no_cross', b & ~z['cross']), ('cross', b & z['cross'])):
                n = int(m.sum())
                e[f'n_{nm}'] = n
                e[f'F_{nm}'] = float(z['proj'][m].sum() / z['dqq'][m].sum()) if n >= MIN and z['dqq'][m].sum() > 0 else np.nan
            row['bins'].append(e)
        nets.append(row)
    with open(fs, 'x') as fh:
        json.dump(jr._jsonable(dict(networks=nets, min_anchors=MIN, script_sha256=jr._sha(__file__))), fh, indent=1)
    for r in nets:
        print(Path(r['file']).name, 'matched', r['n_matched'], 'frac_cross %.2f' % r['frac_cross'])
        for e in r['bins']:
            if np.isfinite(e['F_no_cross']) or np.isfinite(e['F_cross']):
                print('  lag %d-%d  no_cross F %s (n %d)  cross F %s (n %d)' % (
                    e['lo'], e['hi'], '%.3f' % e['F_no_cross'] if np.isfinite(e['F_no_cross']) else '-', e['n_no_cross'],
                    '%.3f' % e['F_cross'] if np.isfinite(e['F_cross']) else '-', e['n_cross']), flush=True)


if __name__ == '__main__':
    main()
