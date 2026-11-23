#!/usr/bin/env python3
"""Per-condition table of the task-2 representation-change rows (repchange_*.jsonl): for each (experiment,
world, latent), the mean and 95% t-interval over seeds of the weight changes, global measures and distinction
measures, the number of networks whose step-0 distinction code is detectable (detect_0), and the counts of
networks by reading:
  readout_only   detect_0 and detect_T, cos_dist_ci lower bound >= 0.9 and |log gain| < log 1.25 (the map's
                 distinction code is unchanged in unit space; only weights after the hidden state could matter)
  same_dirs_grown  detect_0 and detect_T, cos_dist lower bound >= 0.9, gain outside that band
  rebuilt        detect_0 and detect_T, cos_dist upper bound < 0.5
  built          not detect_0 and detect_T (no step-0 code; training built it)
  partial        detect_0 and detect_T, otherwise
  absent         not detect_T
Thresholds were set from the calibration (calib_*_v2.json): readout swap cos 1.0; planted swap cos 0.03-0.06.
Peak memory: the JSON rows (under 0.2 GB).

CLI: summarize.py --rows DIR --out FILE.csv  (refuses to overwrite)
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
from pathlib import Path

import numpy as np

from project7_retention.analysis.audit.untrained import t_interval

GLOBAL = ('rel_W_in', 'rel_W', 'rel_W_out', 'abs_bias', 'cka_global', 'cos_global', 'var_ratio')
DIST = ('cos_dist', 'gain_dist', 'vfrac_0', 'vfrac_T', 'acc_TT', 'acc_T0', 'acc_00', 'chance')


def reading(m: dict) -> str:
    if not m.get('detect_T'):
        return 'absent'
    if not m.get('detect_0'):
        return 'built'
    lo, hi = m['cos_dist_ci']
    if lo >= 0.9:
        return 'readout_only' if abs(math.log(max(m['gain_dist'], 1e-12))) < math.log(1.25) else 'same_dirs_grown'
    if hi < 0.5:
        return 'rebuilt'
    return 'partial'


def summarize(rows: list) -> list:
    from project7_retention.analysis.audit.repchange import EXP_LATENTS
    groups = {}
    for r in rows:
        groups.setdefault((r['figure'], r['experiment'], r['world']), []).append(r)
    out = []
    for (fig, exp, world), rs in sorted(groups.items()):
        for lat in EXP_LATENTS[exp]:
            ms = [r[lat] for r in rs if isinstance(r.get(lat), dict) and 'cos_dist' in r[lat]]
            row = dict(figure=fig, experiment=exp, world=world, latent=lat, n=len(rs), n_with_latent=len(ms))
            for k in GLOBAL:
                ti = t_interval([r.get(k, float('nan')) for r in rs])
                row.update({k: ti['mean'], f'{k}_lo': ti['lo'], f'{k}_hi': ti['hi']})
            for k in DIST:
                ti = t_interval([m.get(k, float('nan')) for m in ms])
                row.update({k: ti['mean'], f'{k}_lo': ti['lo'], f'{k}_hi': ti['hi']})
            row['n_detect_0'] = sum(bool(m.get('detect_0')) for m in ms)
            row['n_detect_T'] = sum(bool(m.get('detect_T')) for m in ms)
            reads = [reading(m) for m in ms]
            for c in ('readout_only', 'same_dirs_grown', 'rebuilt', 'built', 'partial', 'absent'):
                row[f'n_{c}'] = reads.count(c)
            out.append(row)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise FileExistsError(a.out)
    by_run = {}                       # first-pass files, then *_supp, then *_fix: a later pass replaces a run's row
    files = glob.glob(str(a.rows / 'repchange_fig*.jsonl'))
    rank = lambda f: (2 if f.endswith('_fix.jsonl') else 1 if f.endswith('_supp.jsonl') else 0, f)  # noqa: E731
    for f in sorted(files, key=rank):
        for l in open(f):
            r = json.loads(l)
            by_run[r['run']] = r
    rows = list(by_run.values())
    tab = summarize(rows)
    with open(a.out, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(tab[0]))
        w.writeheader()
        w.writerows(tab)
    print(f'{len(rows)} networks, {len(tab)} rows -> {a.out}')


if __name__ == '__main__':
    main()
