#!/usr/bin/env python3
"""When each model's measures change over learning, next to the networks' (task of 21 Nov 2026). Reads result files
only.

Per (world, model, seed, metric): the value at the first and the last scored step, and the half-change step: the
first scored step at which the value has moved at least half-way from the first value to the last (NaN when the
change is below 0.02 in absolute value, called "no change"). The axis is updates (training batches of 8 paths) for
the networks, sr_td, sf_single and sf_multi, and paths seen / 8 for the CSCG (a separate EM fit per amount of data).

RNN: twins_design_20261121/carpenter/<tag>.jsonl (median_r_active, repetition_floored per checkpoint).
Models: <out>/sr/learn_*.jsonl (median_r_active, repetition_floored, acc, fold_index) and <out>/cscg/cscg_*.jsonl
(split_acc, median_r_active, acc where scored).
CSCG per aliased symbol: the first step at which the filtered clone decodes the symbol's label above its chance by at
least half of (1 - chance) on the held-out paths (Viterbi stage); written to cscg_symbol_order.csv.

    python -m project7_retention.analysis.competitors.order --out ~/symm/results/project7/competitors_20261121
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np

from project7_retention.analysis.competitors.table import CARP, DEC, RES

MIN_CHANGE = 0.02


def half_step(steps, vals):
    v = np.asarray(vals, float)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.nan, np.nan, np.nan
    s, v = np.asarray(steps)[ok], v[ok]
    a, b = v[0], v[-1]
    if abs(b - a) < MIN_CHANGE:
        return a, b, np.nan
    mid = a + 0.5 * (b - a)
    hit = (v >= mid) if b > a else (v <= mid)
    return a, b, float(s[np.argmax(hit)])


def series(rows, key, metric_of):
    by = {}
    for r in rows:
        st = r['step']
        if st == 'final':
            continue
        by.setdefault(key(r), []).append((int(st), metric_of(r)))
    return {k: sorted(v) for k, v in by.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser()
    rows_out = []
    for world, tag in CARP.items():
        f = RES / 'twins_design_20261121' / 'carpenter' / f'{tag}.jsonl'
        if not f.exists():
            continue
        rs = list(map(json.loads, open(f)))
        for m in ('median_r_active', 'repetition_floored'):
            for seed, sv in series(rs, lambda r: r['seed'], lambda r, m=m: r[m]).items():
                s, v = zip(*sv)
                first, last, half = half_step(s, v)
                rows_out.append(dict(world=world, model='rnn', seed=seed, metric=m, first_step=s[0], last_step=s[-1],
                                     first=first, last=last, half_change_step=half, source=str(f)))
    for f in sorted(glob.glob(str(out / 'sr' / 'learn_*.jsonl'))) + sorted(glob.glob(str(out / 'cscg' / 'cscg_*.jsonl'))):
        rs = [r for r in map(json.loads, open(f)) if r.get('stage') != 'skipped']
        if not rs:
            continue
        world = rs[0]['world']
        dec = DEC.get(world, 'side')
        for r in rs:
            r['acc'] = r.get(f'{dec}_acc_TT')
            if r['model'] == 'cscg':
                r['split_acc'] = r['split_filtered']['acc']
                r['model'] = f"cscg_{r['stage']}_c{r['n_clones']}"
        for m in ('median_r_active', 'repetition_floored', 'acc', 'fold_index', 'split_acc'):
            if not any(m in r for r in rs):
                continue
            for (model, seed), sv in series(rs, lambda r: (r['model'], r['seed']), lambda r, m=m: r.get(m)).items():
                s, v = zip(*sv)
                first, last, half = half_step(s, [np.nan if x is None else x for x in v])
                rows_out.append(dict(world=world, model=model, seed=seed, metric=m, first_step=s[0], last_step=s[-1],
                                     first=first, last=last, half_change_step=half, source=f))
    with open(out / 'order.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    sym_rows = []
    for f in sorted(glob.glob(str(out / 'cscg' / 'cscg_*.jsonl'))):
        rs = [r for r in map(json.loads, open(f)) if r['stage'] == 'viterbi']
        rs.sort(key=lambda r: r['step'])
        syms = sorted({k for r in rs for k in r['split_filtered']['per_symbol']}, key=int)
        for q in syms:
            split = np.nan
            for r in rs:
                v = r['split_filtered']['per_symbol'].get(q)
                if v and v[0] >= v[1] + 0.5 * (1 - v[1]) and v[1] < 1:
                    split = r['step']
                    break
            last = rs[-1]['split_filtered']['per_symbol'].get(q, [np.nan, np.nan, 0])
            sym_rows.append(dict(world=rs[0]['world'], seed=rs[0]['seed'], symbol=q, split_step=split,
                                 acc_last=last[0], chance_last=last[1], n_last=last[2], last_step=rs[-1]['step'],
                                 source=f))
    if sym_rows:
        with open(out / 'cscg_symbol_order.csv', 'w', newline='') as fh:
            w = csv.DictWriter(fh, list(sym_rows[0]))
            w.writeheader()
            w.writerows(sym_rows)
    print(f'{len(rows_out)} rows -> order.csv; {len(sym_rows)} rows -> cscg_symbol_order.csv')


if __name__ == '__main__':
    main()
