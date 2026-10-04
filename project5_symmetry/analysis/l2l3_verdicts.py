#!/usr/bin/env python3
"""Score the pre-registered L2/L3 predictions (PREDICTIONS_*.txt) network by network.

Reads the per-network l2_*.csv / l3_*.csv of l2l3_replay_theta.py, applies the STUCK guard and
P1-P7 exactly as written in the predictions file, and writes <dir>/verdicts.csv: one row per
prediction x arena x encoding with the number of networks that satisfy it (n_pass) out of n.
Usage: l2l3_verdicts.py --dir ~/symm/results/checks/L2L3/networks
"""
from __future__ import annotations

import argparse
import csv
import glob
from collections import defaultdict
from pathlib import Path

import numpy as np

LIFTED = {('s2', 'full'), ('s2', 'parity'), ('rooms', 'rotation')}
FOLDED = {('s2', 'axis'), ('s2', 'const'), ('rooms', 'translation')}


def load(d):
    l2 = defaultdict(dict)                      # (arena, enc, seed) -> {(variant, source): row}
    for f in sorted(glob.glob(str(d / 'l2_*.csv'))):
        for r in csv.DictReader(open(f)):
            l2[(r['arena'], r['enc'], int(r['seed']))][(r['variant'], r['source'])] = r
    l3 = defaultdict(dict)                      # (arena, enc, seed) -> {step: row}
    for f in sorted(glob.glob(str(d / 'l3_*.csv'))):
        for r in csv.DictReader(open(f)):
            l3[(r['arena'], r['enc'], int(r['seed']))][int(r['step'])] = r
    return l2, l3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    d = Path(ap.parse_args().dir)
    l2, l3 = load(d)
    g = lambda r, k: float(r[k])
    off = {n: l2[n][('hd', 'off')] for n in l2}
    wake = {n: l2[n][('hd', 'wake_dec')] for n in l2}
    shuf = {n: l2[n][('hd', 'shuf')] for n in l2}
    cov_ratio = {n: g(off[n], 'wc_cov') / g(wake[n], 'wc_cov') for n in l2}
    stuck = {n: cov_ratio[n] < 0.25 for n in l2}
    max_lift_switch = {a: max(g(off[n], 'switch') for n in l2 if (n[0], n[1]) in LIFTED and n[0] == a)
                       for a in ('s2', 'rooms')}

    tests = {}
    for n in l2:
        cls = 'lifted' if (n[0], n[1]) in LIFTED else 'folded'
        t = {}
        conf = g(off[n], 'copy_conf')
        t['P1'] = conf >= 0.30 if cls == 'lifted' else conf <= 0.10
        mid = 0.5 * (g(shuf[n], 'wc_cont') + g(wake[n], 'wc_cont'))
        t['P2'] = None if stuck[n] else g(off[n], 'wc_cont') > mid
        sw = g(off[n], 'switch')
        t['P3'] = sw <= 0.05 if cls == 'lifted' else sw > max_lift_switch[n[0]]
        steps = l3[n]
        accs = [g(steps[i], 'copy_acc') for i in sorted(steps)]
        t['P4'] = all(0.45 <= a <= 0.55 for a in accs) if cls == 'folded' else None
        t['P5'] = all(a >= 0.85 for a in accs) if cls == 'lifted' else None
        t['P6'] = all(g(steps[i], 'wc_err') < g(steps[i], 'static_err') and
                      g(steps[i], 'wc_err') < 0.5 * g(steps[i], 'chance_err')
                      for i in sorted(steps) if i >= 1)
        tests[n] = t

    rows = []
    for (arena, enc) in sorted({(n[0], n[1]) for n in l2}):
        nets = [n for n in l2 if (n[0], n[1]) == (arena, enc)]
        cr = [cov_ratio[n] for n in nets]
        rows.append({'prediction': 'STUCK_guard', 'arena': arena, 'enc': enc,
                     'n_pass': int(sum(stuck[n] for n in nets)), 'n': len(nets),
                     'detail': f'offline/wake_dec coverage ratio mean {np.mean(cr):.3f} '
                               f'[{min(cr):.3f}, {max(cr):.3f}]; n_pass = networks flagged STUCK'})
        for p in ('P1', 'P2', 'P3', 'P4', 'P5', 'P6'):
            vals = [tests[n][p] for n in nets if tests[n][p] is not None]
            if not vals:
                continue
            rows.append({'prediction': p, 'arena': arena, 'enc': enc, 'n_pass': int(sum(vals)),
                         'n': len(vals), 'detail': 'P2 excludes STUCK networks' if p == 'P2' else ''})
    # P7: mean wc_err of FOLDED within 0.5 cells of mean wc_err of LIFTED, same arena, every step
    for arena in ('s2', 'rooms'):
        for fe in sorted({n[1] for n in l3 if n[0] == arena and (n[0], n[1]) in FOLDED}):
            for le in sorted({n[1] for n in l3 if n[0] == arena and (n[0], n[1]) in LIFTED}):
                diffs = []
                for i in sorted(next(iter(l3.values()))):
                    mf = np.mean([g(l3[n][i], 'wc_err') for n in l3 if n[:2] == (arena, fe)])
                    ml = np.mean([g(l3[n][i], 'wc_err') for n in l3 if n[:2] == (arena, le)])
                    diffs.append(mf - ml)
                ok = all(abs(x) <= 0.5 for x in diffs)
                rows.append({'prediction': 'P7', 'arena': arena, 'enc': f'{fe}-vs-{le}',
                             'n_pass': int(ok), 'n': 1,
                             'detail': 'mean wc_err difference by step: ' +
                                       ' '.join(f'{x:+.2f}' for x in diffs)})
    with open(d / 'verdicts.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f'{r["prediction"]:11s} {r["arena"]:5s} {r["enc"]:22s} {r["n_pass"]:2d}/{r["n"]:2d}  {r["detail"]}')
    print(f'wrote {d / "verdicts.csv"}')


if __name__ == '__main__':
    main()
