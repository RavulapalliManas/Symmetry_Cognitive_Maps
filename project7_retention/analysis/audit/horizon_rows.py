#!/usr/bin/env python3
"""Rows for audit/horizon_analysis.py from the ideal_ratio tables of T_horizon (amendment 2 procedure; amendment 3 adds the
fixed-lag secondary). Per network (step 80000) of each k folder:
  primary   rho at the arm's own required median lag (ideal_ratio's rho_at_median)
  fixed     rho at the k = 5 required median lag (wall 14, odour 23), latch.f_at on the network's rho curve (its own k's
            ideal); covered only when the lag's causal bin (causal_geometry.bin_of) is a bin of the rho curve, that is the
            network's F curve holds >= 200 anchors there (latch MIN_SPLIT) and F_ideal >= 0.1 there (ideal_ratio IDEAL_MIN);
            an uncovered lag gives NaN (no other lag is substituted); the bin's anchor count and F_ideal are reported
CLI: horizon_rows.py --score DIR --arms k1=1 k5=5 k20=20 --out FILE.json
"""
import argparse
import json
from pathlib import Path

from project7_retention.analysis import causal_geometry as cg
from project7_retention.analysis.weights import latch as lt

FIXED = {'y3_wall_n1_r1': 14, 'y3_odour_n1_r1': 23}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--score', type=Path, required=True)
    ap.add_argument('--arms', nargs='+', required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    primary, fixed, coverage = [], [], []
    for arm in a.arms:
        folder, k = arm.split('=')
        d = json.load(open(a.score / folder / 'ideal_table.json'))
        for r in d['per_network']:
            if r['step'] != '80000':
                continue
            w, rc = r['world'], r['rho_curve']
            primary.append(dict(world=w, k=int(k), seed=r['seed'], rho=r['rho_at_median'], arm=folder))
            lag = FIXED[w]
            b = int(cg.bin_of(lag))
            hit = [c for c in rc if int(cg.bin_of(c[0])) == b]
            cov = bool(hit)
            fixed.append(dict(world=w, k=int(k), seed=r['seed'], arm=folder,
                              rho=lt.f_at(rc, lag) if cov else float('nan')))
            coverage.append(dict(arm=folder, world=w, seed=r['seed'], lag=lag, bin=b, covered=cov,
                                 anchors=hit[0][2] if hit else None, F_ideal=hit[0][3] if hit else None,
                                 curve_lag_range=[rc[0][0], rc[-1][0]] if rc else None))
    with open(a.out, 'x') as f:
        json.dump(dict(primary=primary, fixed=fixed, coverage=coverage), f, indent=1, default=float)
    print(json.dumps(coverage, default=float)[:2000])


if __name__ == '__main__':
    main()
