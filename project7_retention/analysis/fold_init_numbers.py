#!/usr/bin/env python3
"""Numbers for the note "the map starts as the quotient by what looks alike; learning splits what the inputs
can tell apart" (parent decision 4, 20 Nov 2026), from result files only.

Inputs (copies in reports/data/fold_init/; originals on cpu-angad):
  p2_rooms.csv, p2_x01.csv   P2_20261120/seeded/ (replay_partners.py, seeded; fold index = 1 - aliasing gap)
  part1_Y1_step0.jsonl       part1_20261120/networks/Y1_0.jsonl (Part 1 workstream; untrained Y1 networks,
                             symmetry_part1.fold_profile: off-quotient mass, unit = network)
Output: reports/data/fold_init_numbers.csv (quantity, median, min, max, n), read by paper/numbers/gen_macros.py.

    python project7_retention/analysis/fold_init_numbers.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / 'reports' / 'data'


def _series(f):
    d = pd.read_csv(f)
    d = d[d.step.astype(str).str.isdigit()].copy()
    d['step'] = d.step.astype(int)
    return d


def quantities():
    rooms = _series(DATA / 'fold_init' / 'p2_rooms.csv')
    x = _series(DATA / 'fold_init' / 'p2_x01.csv')
    q = {}
    q['rooms_fold_step0'] = rooms[rooms.step == 0].fold_index
    q['rooms_fold_final'] = rooms[rooms.step == rooms.step.max()].fold_index
    for hd in ('full', 'parity', 'const'):
        g = x[(x.k == 1) & (x.condition == 's2') & (x.hd_mode == hd)]
        q[f'x01_k1_s2_{hd}_fold_first'] = g[g.step == g.step.min()].fold_index
        q[f'x01_k1_s2_{hd}_fold_final'] = g[g.step == g.step.max()].fold_index
    q['x01_first_step'] = pd.Series([x.step.min()])
    rows = [json.loads(line) for line in open(DATA / 'fold_init' / 'part1_Y1_step0.jsonl')]
    y = pd.DataFrame([dict(tag=r['tag'], off=r['off_quotient'], larger=len(r['groups']['arena']) > len(r['groups']['quotient']))
                      for r in rows])
    cond = y[y.larger].groupby('tag').off.median()
    q['y1_step0_conditions_arena_above_quotient'] = pd.Series([len(cond)])
    q['y1_step0_conditions_offquotient_above_0p1'] = pd.Series([int((cond > 0.1).sum())])
    q['y1_step0_offquotient_condition_medians'] = cond
    return q


def main():
    rows = []
    for k, v in quantities().items():
        v = np.asarray(v, float)
        if not np.isfinite(v).all() or not len(v):
            raise ValueError(k)
        rows.append(dict(quantity=k, median=np.median(v), min=v.min(), max=v.max(), n=len(v)))
    t = pd.DataFrame(rows)
    t.to_csv(DATA / 'fold_init_numbers.csv', index=False, float_format='%.6g')
    print(t.to_string(index=False))


if __name__ == '__main__':
    main()
