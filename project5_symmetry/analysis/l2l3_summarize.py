#!/usr/bin/env python3
"""Summarize l2l3_replay_theta.py per-network CSVs: mean [min, max], n per arena x encoding.

n is the number of per-network rows found, counted from the files, never assumed.
Writes <dir>/L2_summary.csv and <dir>/L3_summary.csv (one writer each) and prints the tables.
Usage: l2l3_summarize.py --dir ~/symm/results/checks/L2L3/networks
"""
from __future__ import annotations

import argparse
import csv
import glob
from collections import defaultdict
from pathlib import Path

import numpy as np

L2_METRICS = ('wc_cont', 'wc_step', 'wc_stuck', 'wc_cov', 'copy_conf', 'switch', 'in_room')
L3_METRICS = ('wc_err', 'static_err', 'chance_err', 'copy_acc', 'copy_acc_static', 'copy_conf')
ORDER = {'full': 0, 'parity': 1, 'axis': 2, 'const': 3, 'rotation': 4, 'translation': 5}


def read(pattern):
    rows = []
    for f in sorted(glob.glob(pattern)):
        with open(f) as fh:
            rows += list(csv.DictReader(fh))
    return rows


def summarize(rows, keys, metrics):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    out = []
    for g in sorted(groups, key=lambda t: tuple(ORDER.get(x, x) if not str(x).isdigit() else int(x)
                                                 for x in t)):
        sub = groups[g]
        row = dict(zip(keys, g))
        row['n'] = len({r['seed'] for r in sub})
        assert row['n'] == len(sub), f'duplicate seeds in {g}'
        for m in metrics:
            v = np.array([float(r[m]) for r in sub])
            row[f'{m}_mean'], row[f'{m}_min'], row[f'{m}_max'] = (
                float(np.nanmean(v)), float(np.nanmin(v)), float(np.nanmax(v)))
        out.append(row)
    return out


def write(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fmt(r, m, p=3):
    return f'{r[m + "_mean"]:.{p}f} [{r[m + "_min"]:.{p}f}, {r[m + "_max"]:.{p}f}]'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    a = ap.parse_args()
    d = Path(a.dir)
    l2 = summarize(read(str(d / 'l2_*.csv')), ('arena', 'enc', 'variant', 'source'), L2_METRICS)
    l3 = summarize(read(str(d / 'l3_*.csv')), ('arena', 'enc', 'step'), L3_METRICS)
    write(d / 'L2_summary.csv', l2)
    write(d / 'L3_summary.csv', l3)
    print('L2')
    for r in l2:
        print(f'{r["arena"]:5s} {r["enc"]:11s} {r["variant"]:3s} {r["source"]:9s} n={r["n"]:2d} '
              f'cont {fmt(r, "wc_cont")} stuck {fmt(r, "wc_stuck")} cov {fmt(r, "wc_cov")} '
              f'conf {fmt(r, "copy_conf")} switch {fmt(r, "switch")} in_room {fmt(r, "in_room")}')
    print('L3')
    for r in l3:
        print(f'{r["arena"]:5s} {r["enc"]:11s} step {r["step"]} n={r["n"]:2d} '
              f'err {fmt(r, "wc_err", 2)} static {fmt(r, "static_err", 2)} chance {fmt(r, "chance_err", 2)} '
              f'acc {fmt(r, "copy_acc")} acc_static {fmt(r, "copy_acc_static")} conf {fmt(r, "copy_conf")}')
    print(f'wrote {d / "L2_summary.csv"} and {d / "L3_summary.csv"}')


if __name__ == '__main__':
    main()
