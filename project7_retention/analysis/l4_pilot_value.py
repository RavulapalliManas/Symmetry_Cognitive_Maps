#!/usr/bin/env python3
"""drho4 and split times of the value pilot (predictions/L4pilot_value_amendment1.json), which retention_l4.py analyze
cannot compute because value_zero_of does not map the pilot tags. Written on 21 November 2026 before any pilot network
existed. For each pilot world, seed and oracle lag: drho4 = rho4(pilot world) - rho4(l4x_value_zero_L6) at the same seed
and checkpoint step, from retention_l4.py score files (pilot folder and the L4x section-10 folder, both 20,000 paths);
split time by retention_l4.split_time (drho4 >= SEI = 0.1 from a checkpoint on). Amendment 7: a seed whose lag-4 bin
has fewer than 200 states in the world or the control at a checkpoint gives NaN there. The 1x level
(l4x_cue_lag_refractory_L6) is read from the L4x folder the same way. Criterion (exploratory, descriptive): 2 of 2
networks split at v128, on each oracle lag. Reads JSON only; peak memory well under 100 MB.

    python project7_retention/analysis/l4_pilot_value.py --pilot <pilot drive folder> --l4x <L4x folder> --out <json>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

CONTROL = 'l4x_value_zero_L6'
LEVELS = ('l4x_cue_lag_refractory_L6', 'l4p_cue_lag_refractory_L6_v64', 'l4p_cue_lag_refractory_L6_v128')
TOP = 'l4p_cue_lag_refractory_L6_v128'
SEEDS = (20, 21)


def load(*folders):
    rows = {}
    for d in folders:
        for f in sorted(Path(d).glob('score_*.json')):
            s = json.loads(f.read_text())
            for k, v in s['sets'].items():
                rows[(s['world'], int(s['seed']), int(s['step']), k)] = v
    return rows


def evaluate(rows):
    from project7_retention.analysis import retention_l4 as L
    out = {}
    for clk in L.NAMED_CLOCKS:
        k = f'last_room:{clk}'
        per = {}
        for w in LEVELS:
            for s in SEEDS:
                steps = sorted(st for (w_, s_, st, k_) in rows if (w_, s_, k_) == (w, s, k))
                d4 = []
                for st in steps:
                    v, c = rows[(w, s, st, k)], rows.get((CONTROL, s, st, k), {})
                    ok = (v.get('n4') or 0) >= L.MIN_SPLIT and (c.get('n4') or 0) >= L.MIN_SPLIT
                    ok = ok and v.get('rho4') is not None and c.get('rho4') is not None
                    d4.append(v['rho4'] - c['rho4'] if ok else np.nan)
                t = L.split_time(steps, d4) if steps else np.nan
                per[f'{w}|{s}'] = dict(steps=steps, drho4=d4, split_time=t, split=bool(np.isfinite(t)), missing=not steps)
        n_top = sum(per[f'{TOP}|{s}']['split'] for s in SEEDS)
        top_missing = any(per[f'{TOP}|{s}']['missing'] for s in SEEDS)
        out[clk] = dict(per_network=per, n_split={w: sum(per[f'{w}|{s}']['split'] for s in SEEDS) for w in LEVELS},
                        n_missing={w: sum(per[f'{w}|{s}']['missing'] for s in SEEDS) for w in LEVELS},
                        criterion='2 of 2 networks split at v128 (exploratory, descriptive)',
                        criterion_met=None if top_missing else bool(n_top == len(SEEDS)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--pilot', required=True)
    ap.add_argument('--l4x', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    f = Path(a.out)
    if f.exists():
        raise FileExistsError(f)
    rep = evaluate(load(a.l4x, a.pilot))
    f.write_text(json.dumps(dict(registration='predictions/L4pilot_value_amendment1.json', control=CONTROL, **rep),
                            indent=1, default=float))
    print(json.dumps({c: (v['n_split'], v['criterion_met']) for c, v in rep.items()}))


if __name__ == '__main__':
    main()
