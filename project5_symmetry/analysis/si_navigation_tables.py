#!/usr/bin/env python3
"""Numbers and LaTeX table rows for the SI section on closed-loop navigation.

Reads Report/data/blind_navigation.csv, blind_navigation_pair.csv and the two *_groundtruth.csv
files (copies of checks/u1b/u1b_{networks,groundtruth}_{single,pair}.csv). Prints the rows of the
two SI tables and every number quoted in the SI text. Memory: four CSVs, under 40 kB in total.

Run from project5_symmetry/:  python3 analysis/si_navigation_tables.py
"""
import csv
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

DATA = Path('Report/data')
SIGNALS = ['full', 'parity', 'axis', 'const']
ARENA = {'s2': '$C_2$', 's4': '$C_4$'}


def r3(x):
    return str(Decimal(repr(x)).quantize(Decimal('0.001'), rounding=ROUND_HALF_UP))


def mean(v):
    return sum(v) / len(v)


def load(name):
    return list(csv.DictReader(open(DATA / name)))


single = defaultdict(list)
for r in load('blind_navigation.csv'):
    single[(r['arena'], r['kind'], r['hd_mode'])].append(r)
pair = defaultdict(list)
for r in load('blind_navigation_pair.csv'):
    pair[(r['arena'], r['kind'], r['hd_mode'], r['design'])].append(r)

print('% --- single-goal table rows: arena & signal & n & goal & half-turn & quarter-turn (each) & none')
stats = {}
for arena in ('s2', 's4'):
    for kind, sig in [('trained', s) for s in SIGNALS] + [('untrained', 'full')]:
        rs = single[(arena, kind, sig)]
        m = {c: mean([float(r[c]) for r in rs]) for c in ('f_true', 'f_180', 'f_90', 'f_270', 'f_none')}
        ft = [float(r['f_true']) for r in rs]
        stats[(arena, kind, sig)] = dict(m, lo=min(ft), hi=max(ft), n=len(rs))
        label = f'\\textit{{{sig}}}' + (', untrained' if kind == 'untrained' else '')
        print(f"{ARENA[arena]} & {label} & {len(rs)} & {r3(m['f_true'])} & {r3(m['f_180'])} & "
              f"{r3(m['f_90'])}, {r3(m['f_270'])} & {r3(m['f_none'])} \\\\")

print('\n% --- declared predictions, single goal')
for arena in ('s2', 's4'):
    t, u = stats[(arena, 'trained', 'full')], stats[(arena, 'untrained', 'full')]
    print(f"P1 {arena}: trained {r3(t['f_true'])} - untrained {r3(u['f_true'])} = "
          f"{r3(t['f_true'] - u['f_true'])}; min trained {r3(t['lo'])} vs max untrained {r3(u['hi'])}")
    for sig in ('axis', 'const'):
        s = stats[(arena, 'trained', sig)]
        reached = 1 - s['f_none']
        print(f"P2 {arena} {sig}: true/(true+180) = {r3(s['f_true'] / (s['f_true'] + s['f_180']))}; "
              f"f_90+f_270 = {r3(s['f_90'] + s['f_270'])}; reached = {r3(reached)}; "
              f"quarter share of reached = {r3((s['f_90'] + s['f_270']) / reached)}; "
              f"each image share of reached: " + ', '.join(
                  r3(s[c] / reached) for c in ('f_true', 'f_90', 'f_180', 'f_270')))

print('\n% --- ground truth, single goal')
for r in load('blind_navigation_groundtruth.csv'):
    print(r['arena'], r['kind'], 'f_true', r['f_true'], 'f_90', r['f_90'], 'f_180', r['f_180'],
          'f_270', r['f_270'], 'n_ep', r['n_ep'])

print('\n% --- paired-goal table rows: arena & signal & design & n & both reached & (goal,goal) & '
      '(goal, half-turn image of goal 2) & matched & offset')
for arena in ('s2', 's4'):
    for sig in SIGNALS:
        for design in ('far', 'near'):
            rs = pair[(arena, 'trained', sig, design)]
            both = [float(r['f_both']) for r in rs]
            j00 = [float(r['J00']) / float(r['n_ep']) for r in rs]
            j02 = [float(r['J02']) / float(r['n_ep']) for r in rs]
            mat = [float(r['matched']) for r in rs]
            off = [float(r['offset2']) for r in rs]
            print(f"{ARENA[arena]} & \\textit{{{sig}}} & {design} & {len(rs)} & {r3(mean(both))} & "
                  f"{r3(mean(j00))} & {r3(mean(j02))} & {r3(mean(mat))} & {r3(mean(off))} \\\\"
                  f"   % (goal,goal) range [{r3(min(j00))}, {r3(max(j00))}], offset range "
                  f"[{r3(min(off))}, {r3(max(off))}], matched range [{r3(min(mat))}, {r3(max(mat))}]")

print('\n% --- ground truth, paired goal')
for r in load('blind_navigation_pair_groundtruth.csv'):
    print(r['arena'], r['kind'], r['design'], 'f_both', r['f_both'], 'matched', r['matched'],
          'offset2', r['offset2'], 'J00/n', r3(float(r['J00']) / float(r['n_ep'])))
