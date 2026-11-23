#!/usr/bin/env python3
"""One table per world: every model's measures next to the networks' values for the same measure, each RNN number
with the result file it was read from. Reads result files only; computes nothing new about any network.

RNN sources (existing files; the networks are the runs named in run.WORLDS unless stated):
  between-room r, repetition   twins_design_20261121/carpenter/<tag>.jsonl (carpenter_twin.measure: median_r_active,
                               repetition_floored; per checkpoint and 'final')
  side / compartment decoding  audit_20261121/repchange/repchange_fig2_fig4_fig5_fig6_fix.jsonl, else
                               repchange_fig2.jsonl (acc_00: step 0, acc_TT: final). rooms_translation: the M5
                               networks (j3_comp, seeds 20-27), not the L4 networks; flagged in the row
  fold index                   project7_retention/reports/data/fold_init/p2_rooms.csv (P2, j3_comp networks trained
                               on the project5 store, seeds 20-27), not the L4 networks; flagged in the row
Model sources: <out>/sr/static_*.jsonl, <out>/sr/learn_*.jsonl, <out>/cscg/cscg_*.jsonl (network measures on the
first 200 held-out paths); the networks' input-drive analysis: <out>/input_drive/input_drive_<world>.jsonl.

Output: <out>/table_long.csv (world, model, step, metric, median, min, max, n, n_nan, source, note); the median,
min and max are over seeds.

    python -m project7_retention.analysis.competitors.table --out ~/symm/results/project7/competitors_20261121
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np

RES = Path('~/symm/results/project7').expanduser()
REPO = Path(__file__).resolve().parents[3]
CARP = {'rooms_translation': 'rooms_translation_L4', 'M6_junction': 'matched_junction', 'M6_none': 'matched_none'}
REP_WORLD = {'rooms_translation': 'rooms_translation', 'M6_junction': 'matched_junction', 'M6_none': 'matched_none',
             'A2_compartments_full': 'compartments_full'}
DEC = {'A2_compartments_full': 'compartment'}
METRICS = ('median_r_active', 'repetition_floored', 'acc', 'chance', 'fold_index')


def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return np.nan
    return v


def summarise(rows, world, model, step, metric, values, source, note=''):
    v = np.array([_num(x) for x in values], float)
    f = v[np.isfinite(v)]
    rows.append(dict(world=world, model=model, step=step, metric=metric,
                     median=float(np.median(f)) if f.size else np.nan, min=float(f.min()) if f.size else np.nan,
                     max=float(f.max()) if f.size else np.nan, n=int(f.size), n_nan=int(v.size - f.size),
                     source=source, note=note))


def rnn_rows(rows, world):
    dec = DEC.get(world, 'side')
    if world in CARP:
        f = RES / 'twins_design_20261121' / 'carpenter' / f'{CARP[world]}.jsonl'
        if f.exists():
            by = {}
            for r in map(json.loads, open(f)):
                by.setdefault(str(r['step']), []).append(r)
            for step, rs in by.items():
                for m in ('median_r_active', 'repetition_floored'):
                    summarise(rows, world, 'rnn', step, m, [r[m] for r in rs], str(f),
                              'seeds ' + ','.join(str(r['seed']) for r in rs))
    else:
        rows.append(dict(world=world, model='rnn', step='', metric='median_r_active', median=np.nan, min=np.nan,
                         max=np.nan, n=0, n_nan=0, source='none',
                         note='no RNN result file for this world: the networks exist but were not scored'))
    for fn in ('repchange_fig2_fig4_fig5_fig6_fix.jsonl', 'repchange_fig2.jsonl'):
        f = RES / 'audit_20261121' / 'repchange' / fn
        rs = [r for r in map(json.loads, open(f)) if r['world'] == REP_WORLD[world] and dec in r]
        if rs:
            note = 'M5 networks (j3_comp, project5 store), not the L4 networks' if world == 'rooms_translation' else ''
            for step, key in (('0', 'acc_00'), ('final', 'acc_TT')):
                summarise(rows, world, 'rnn', step, 'acc', [r[dec][key] for r in rs], str(f), note)
                summarise(rows, world, 'rnn', step, 'chance', [r[dec]['chance'] for r in rs], str(f), note)
            break
    if world == 'rooms_translation':
        f = REPO / 'project7_retention' / 'reports' / 'data' / 'fold_init' / 'p2_rooms.csv'
        rs = [r for r in csv.DictReader(open(f)) if r['step'].isdigit()]
        last = max(int(r['step']) for r in rs)
        for step in sorted({int(r['step']) for r in rs}):
            summarise(rows, world, 'rnn', 'final' if step == last else str(step), 'fold_index',
                      [r['fold_index'] for r in rs if int(r['step']) == step], str(f),
                      'P2 j3_comp networks (project5 store), not the L4 networks')


def model_rows(rows, out, world):
    for f in sorted(glob.glob(str(out / 'sr' / f'static_{world}.jsonl'))):
        for r in map(json.loads, open(f)):
            dec = DEC.get(world, 'side')
            vals = dict(r, acc=r.get(f'{dec}_acc_TT'), chance=r.get(f'{dec}_chance'))
            for m in METRICS:
                if m in vals:
                    summarise(rows, world, r['model'], 'none', m, [vals[m]], f)
            if r['model'] == 'oracle':
                for k in ('bound_mean', 'bound_lookalike'):
                    summarise(rows, world, 'oracle', 'none', k, [r['oracle'][k]], f)
    by = {}
    files = sorted(glob.glob(str(out / 'sr' / f'learn_{world}_s*.jsonl'))) + \
        sorted(glob.glob(str(out / 'cscg' / f'cscg_{world}_s*.jsonl')))
    for f in files:
        for r in map(json.loads, open(f)):
            if r.get('stage') == 'skipped':
                continue
            dec = DEC.get(world, 'side')
            name = r['model'] + (f"_{r['stage']}_c{r['n_clones']}" if r['model'] == 'cscg' else '')
            vals = dict(r, acc=r.get(f'{dec}_acc_TT'), chance=r.get(f'{dec}_chance'))
            if r['model'] == 'cscg':
                vals.update(split_acc=r['split_filtered']['acc'], split_chance=r['split_filtered']['chance'],
                            split_smoothed_acc=r['split_smoothed']['acc'], heldout_bps=r['heldout_bps'])
            for m in METRICS + ('split_acc', 'split_chance', 'split_smoothed_acc', 'heldout_bps'):
                if m in vals:
                    by.setdefault((name, str(r['step']), m), []).append((vals[m], f, r['seed']))
    for (name, step, m), v in sorted(by.items()):
        srcs = sorted({x[1] for x in v})
        note = 'seeds ' + ','.join(str(x[2]) for x in v)
        if name.startswith('cscg') and m in ('median_r_active', 'repetition_floored', 'acc', 'chance', 'fold_index'):
            note += '; first 200 held-out paths (cscg_run.measures_lowmem)'
        summarise(rows, world, name, step, m, [x[0] for x in v], ';'.join(srcs), note)
    f = out / 'input_drive' / f'input_drive_{world}.jsonl'
    if f.exists():
        by = {}
        for r in map(json.loads, open(f)):
            for m in ('r_H', 'r_in', 'r_res', 'cka_H_phi', 'cka_H_in', 'r2_in'):
                by.setdefault((str(r['step']), m), []).append((r[m], r['seed']))
        for (step, m), v in sorted(by.items()):
            summarise(rows, world, 'rnn_input_drive', step, m, [x[0] for x in v], str(f),
                      'seeds ' + ','.join(str(x[1]) for x in v) + '; first 200 held-out paths')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser()
    rows = []
    from project7_retention.analysis.competitors.run import WORLDS
    for w in WORLDS:
        rnn_rows(rows, w)
        model_rows(rows, out, w)
    keys = list(rows[0])
    with open(out / 'table_long.csv', 'w', newline='') as fh:
        wr = csv.DictWriter(fh, keys)
        wr.writeheader()
        wr.writerows(rows)
    print(f'{len(rows)} rows -> {out / "table_long.csv"}')


if __name__ == '__main__':
    main()
