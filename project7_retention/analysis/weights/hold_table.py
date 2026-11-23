#!/usr/bin/env python3
"""The hold table (registered: latch/table/hold_table_registration.json, 2026-11-22T11:51:48Z), written in parts as the
parent decided on 22 Nov 2026: first every world except S2 (hold_table.json/.csv), then the S2 odour L8 row
(hold_table_s2_odour_L8_row.json/.csv). S2 L16 was dropped as a deviation (runtime). Same computation as
latch.stage_table (latch.f_at, the oracle's required lag, the all-steps F of the 80,000 and step-0 networks); separate so
latch.py's hash stays the one the table's networks ran with.

usage: hold_table.py --out TABLE_DIR --exclude s2_ [--only TAG] [--name hold_table]
Peak memory: reads JSON files (under 0.1 GB).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from project7_retention.analysis.weights import jacobian_retention as jr  # noqa: E402
from project7_retention.analysis.weights import latch as lt  # noqa: E402


def f_at(curve, lag):
    """latch.f_at over the bins where F is defined: a bin whose anchors all have dq = 0 (sum dq.dq = 0, stored as null) has
    no F; A3 worlds, where the latent changes the oracle's predictions only near the payoff, have such bins."""
    cur = [c for c in curve if c[1] is not None and np.isfinite(c[1])]
    return lt.f_at(cur, lag)


def n_defined(curve):
    return sum(1 for c in curve if c[1] is not None and np.isfinite(c[1]))


def row_of(out, tag):
    o = json.loads((out / f'oracle_all_{tag}.json').read_text())
    rq = o['required_lag']
    parts = [json.loads(p.read_text()) for p in sorted((out / 'parts_all').glob(f'{tag}_s*_c*.json'))]
    tr = [p for p in parts if p['step'] == '80000']
    un = [p for p in parts if p['step'] == '0']
    med = lambda v: float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan  # noqa: E731
    Fm = np.array([f_at(p['F_curve'], rq['median']) for p in tr])
    row = dict(world=tag, n=len(tr), seeds=[p['seed'] for p in tr], n_untrained=len(un), required_n=rq['n'],
               required_median=rq['median'], required_p90=rq['p90'],
               F_at_median=med(Fm), F_at_median_min=float(np.nanmin(Fm)) if np.isfinite(Fm).any() else np.nan,
               F_at_median_max=float(np.nanmax(Fm)) if np.isfinite(Fm).any() else np.nan,
               F_at_p90=med(np.array([f_at(p['F_curve'], rq['p90']) for p in tr])),
               F_lag1=med(np.array([f_at(p['F_curve'], 1.0) for p in tr])),
               F_T_abs=med(np.array([lt._fl(p['F_T_abs']) for p in tr])), R=med(np.array([lt._fl(p['R']) for p in tr])),
               n_R_computable=int(sum(p['computable'] for p in tr)),
               F_bins_defined=[n_defined(p['F_curve']) for p in tr], F_bins_total=[len(p['F_curve']) for p in tr],
               untrained_F_at_median=med(np.array([f_at(p['F_curve'], rq['median']) for p in un])),
               untrained_F_lag1=med(np.array([f_at(p['F_curve'], 1.0) for p in un])),
               untrained_F_T_abs=med(np.array([lt._fl(p['F_T_abs']) for p in un])),
               oracle_file=str(out / f'oracle_all_{tag}.json'), parts=[str(out / 'parts_all' / f'{tag}_s{p["seed"]}_c{p["step"]}.json')
                                                                     for p in parts])
    per = [dict(world=tag, seed=p['seed'], step=p['step'], F_at_median=f_at(p['F_curve'], rq['median']),
                F_at_p90=f_at(p['F_curve'], rq['p90']), F_lag1=f_at(p['F_curve'], 1.0), F_T_abs=lt._fl(p['F_T_abs']),
                R=lt._fl(p['R']), computable=p['computable']) for p in parts]
    return row, per


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--exclude', nargs='*', default=[])
    ap.add_argument('--only', nargs='*', default=[])
    ap.add_argument('--name', default='hold_table')
    a = ap.parse_args(argv)
    out = Path(a.out)
    fs, fc = out / f'{a.name}.json', out / f'{a.name}.csv'
    for f in (fs, fc):
        if f.exists():
            raise FileExistsError(f)
    tags = [p.name[len('oracle_all_'):-len('.json')] for p in sorted(out.glob('oracle_all_*.json'))]
    tags = [t for t in tags if not any(t.startswith(e) for e in a.exclude) and (not a.only or t in a.only)]
    rows, per = [], []
    for t in tags:
        r, p = row_of(out, t)
        rows.append(r); per += p
    pred = {}
    for r in rows:
        if r['world'] in lt.MERGE_WORLDS:
            pred[r['world']] = dict(rule='F < 0.2', F=r['F_at_median'],
                                    holds=bool(r['F_at_median'] < 0.2) if np.isfinite(r['F_at_median']) else None)
        elif r['world'] == 'rooms_translation':
            pred[r['world']] = dict(rule='F > 0.5', F=r['F_at_median'],
                                    holds=bool(r['F_at_median'] > 0.5) if np.isfinite(r['F_at_median']) else None)
    doc = dict(registration=str(out / 'hold_table_registration.json'), worlds=tags, excluded=a.exclude, only=a.only,
               deviation='S2 odour L16 dropped (runtime of its oracle at chunk 4; parent decision, 22 Nov 2026)',
               table=rows, prediction=pred, per_network=per, script_sha256=jr._sha(__file__),
               latch_sha256=jr._sha(lt.__file__))
    jr._write(fc, [{k: v for k, v in r.items() if k not in ('parts', 'seeds')} for r in rows])
    with open(fs, 'x') as f:
        json.dump(jr._jsonable(doc), f, indent=1)
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k not in ('parts', 'oracle_file')}, flush=True)
    print(json.dumps(jr._jsonable(pred)), flush=True)


if __name__ == '__main__':
    main()
