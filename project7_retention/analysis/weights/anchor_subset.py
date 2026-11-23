#!/usr/bin/env python3
"""Exploratory anchor-subset check (planted_registration.json): rho of the 6 stored Y3 networks (seeds 20-22, per-anchor proj
in latch/review/split/anchors_*.npz) on all anchors and on only the anchors the planted ideal keeps (finite proj in
planted/mask/anchors_*_s9000_cTinf.npz). Writes planted/anchor_subset.json. Peak memory: two npz files (under 0.2 GB)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

MIN = 200


def curve(proj, dqq, lag, keep, bins):
    out = []
    for lo, hi in bins:
        m = keep & (lag >= lo) & (lag <= hi)
        if lo >= 1 and m.sum() >= MIN and dqq[m].sum() > 0:
            out.append([float(lag[m].mean()), float(proj[m].sum() / dqq[m].sum()), int(m.sum())])
    return out


def main(argv=None):
    from project7_retention.analysis import causal_geometry as cg
    from project7_retention.analysis.weights import ideal_ratio as ir, jacobian_retention as jr, latch as lt
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--root', required=True)
    a = ap.parse_args(argv)
    R, rows = Path(a.root), []
    L = R.parent
    if (R / 'anchor_subset.json').exists():
        raise FileExistsError(R / 'anchor_subset.json')
    for w in ('y3_wall_n1_r1', 'y3_odour_n1_r1'):
        med = json.loads((L / 'table' / f'oracle_all_{w}.json').read_text())['required_lag']['median']
        z = np.load(R / 'mask' / f'anchors_{w}_s9000_cTinf.npz')
        idl = {k: z[k] for k in ('path', 't', 'lag', 'proj', 'dqq')}
        keep = np.isfinite(idl['proj'])
        ic = curve(idl['proj'], idl['dqq'], idl['lag'], keep, cg.bins())
        stored = json.loads((L / 'ideal/parts_all' / f'{w}_s9000_cTinf.json').read_text())['F_curve']
        repro = max(abs(x[1] - y[1]) for x, y in zip(ic, stored))
        for s in (20, 21, 22):
            n = np.load(L / 'review/split' / f'anchors_{w}_s{s}_c80000.npz')
            same = all(np.array_equal(n[k], idl[k]) for k in ('path', 't', 'lag'))
            full = np.isfinite(n['proj'])
            rc_all = ir.rho_curve(curve(n['proj'], n['dqq'], n['lag'], full, cg.bins()), stored)[0]
            rc_sub = ir.rho_curve(curve(n['proj'], n['dqq'], n['lag'], full & keep, cg.bins()), ic)[0]
            rows.append(dict(world=w, seed=s, lag=med, anchors_same=same, ideal_repro_max_abs=repro, kept_fraction=float(keep.mean()),
                             rho_all=float(lt.f_at(rc_all, med)), rho_ideal_anchors=float(lt.f_at(rc_sub, med)),
                             curve_all=rc_all, curve_sub=rc_sub))
    with open(R / 'anchor_subset.json', 'x') as fh:
        json.dump(jr._jsonable(dict(rows=rows, script_sha256=jr._sha(__file__))), fh, indent=1)
    for r in rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if not k.startswith('curve')})


if __name__ == '__main__':
    main()
