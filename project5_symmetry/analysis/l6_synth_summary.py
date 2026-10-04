"""L6: synthetic validation summary -- per code kind, mean [min, max] over seeds, and each
expectation declared in SYNTH_EXPECTED_*.txt checked against the seed mean.

Reads --dir/synth_*.csv (l6_diagnostics.py --synthetic), writes --dir/synthetic_summary.csv
and --dir/synthetic_expectations.csv.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

METRICS = ('repetition', 'block_logit', 'path_logit', 'gen', 'seen', 'ccgp_room', 'ccgp_pos', 'sd',
           'rate_asymmetry', 'rate_asym_matched')

# (kind, metric, lo, hi) on the seed mean; None = unbounded. From SYNTH_EXPECTED_*.txt.
EXPECT = [('fold', 'repetition', 0.9, None), ('rate', 'repetition', 0.9, None),
          ('global', 'repetition', -0.2, 0.2),
          ('fold', 'block_logit', 0.45, 0.55), ('global', 'block_logit', None, 0.6),
          ('rate', 'block_logit', 0.9, None),
          ('fold', 'path_logit', 0.45, 0.55), ('rate', 'path_logit', 0.9, None),
          ('fold', 'ccgp_room', 0.45, 0.55), ('global', 'ccgp_room', None, 0.6),
          ('rate', 'ccgp_room', 0.9, None),
          ('fold', 'ccgp_pos', 0.8, None), ('global', 'ccgp_pos', 0.4, 0.6), ('rate', 'ccgp_pos', 0.8, None)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    a = ap.parse_args()
    rows = []
    for p in sorted(Path(a.dir).glob('synth_*.csv')):
        with open(p) as f:
            rows += list(csv.DictReader(f))
    kinds = sorted({r['kind'] for r in rows})
    mean = {}
    out = []
    for k in kinds:
        for m in METRICS:
            v = np.array([float(r[m]) for r in rows if r['kind'] == k])
            mean[(k, m)] = v.mean()
            out.append({'kind': k, 'metric': m, 'mean': round(float(v.mean()), 4),
                        'min': round(float(v.min()), 4), 'max': round(float(v.max()), 4), 'n': len(v)})
    with open(Path(a.dir) / 'synthetic_summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)

    ex = []
    for k, m, lo, hi in EXPECT:
        v = mean[(k, m)]
        ok = (lo is None or v >= lo) and (hi is None or v <= hi)
        ex.append({'kind': k, 'metric': m, 'expected': f'[{lo}, {hi}]', 'seed_mean': round(float(v), 4),
                   'pass': bool(ok)})
    sd_ok = (mean[('global', 'sd')] >= mean[('fold', 'sd')] + 0.1 and
             mean[('rate', 'sd')] >= mean[('fold', 'sd')] + 0.1)
    ex.append({'kind': 'global,rate vs fold', 'metric': 'sd', 'expected': '>= fold + 0.1',
               'seed_mean': f"fold {mean[('fold', 'sd')]:.4f} global {mean[('global', 'sd')]:.4f} "
                            f"rate {mean[('rate', 'sd')]:.4f}", 'pass': bool(sd_ok)})
    for m in ('rate_asymmetry', 'rate_asym_matched'):
        ok = mean[('rate', m)] > mean[('fold', m)]
        ex.append({'kind': 'rate vs fold', 'metric': m, 'expected': 'rate > fold',
                   'seed_mean': f"fold {mean[('fold', m)]:.4f} rate {mean[('rate', m)]:.4f}", 'pass': bool(ok)})
    with open(Path(a.dir) / 'synthetic_expectations.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(ex[0])); w.writeheader(); w.writerows(ex)
    for r in out:
        print(r)
    for r in ex:
        print(r)


if __name__ == '__main__':
    main()
