#!/usr/bin/env python3
"""The ideal-referenced hold table (registered: latch/ideal/ideal_registration.json, 2026-11-22T15:45:07Z).

Per world: F_ideal per causal lag bin from the planted perfect filter (latch/ideal/parts_all/<tag>_s9000_cTinf.json), and
per network (latch/table/parts_all/<tag>_s<seed>_c{80000,0}.json) rho(bin) = F_network / F_ideal on bins with
F_ideal >= 0.1; rho at the required median and p90 lag (latch/table/oracle_all_<tag>.json) by interpolation; L_half = the
first lag where rho falls below 0.5. Class by the registered bars. Writes latch/ideal/ideal_table.json and .csv.
Peak memory: JSON files only (under 0.1 GB).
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

IDEAL_MIN = 0.1


def rho_curve(net_curve, ideal_curve):
    """Pairs bins by causal bin index (cg.bin_of of the bin's mean lag). The first version paired them by the float mean
    lag, which differs between the network and the ideal in every bin wider than one lag, so bins past lag 10 were
    silently dropped (superseded_binkey_20261122/)."""
    from project7_retention.analysis import causal_geometry as cg
    ideal = {int(cg.bin_of(c[0])): (c[1], c[2]) for c in ideal_curve if c[1] is not None}
    out, dropped = [], 0
    for c in net_curve:
        if c[1] is None:
            continue
        key = int(cg.bin_of(c[0]))
        if key not in ideal:
            continue
        fi, n = ideal[key]
        if fi is None or not np.isfinite(fi) or fi < IDEAL_MIN:
            dropped += 1
            continue
        out.append([c[0], c[1] / fi, c[2], fi])
    return out, dropped


def l_half(rc):
    for i, c in enumerate(rc):
        if c[1] < 0.5:
            if i == 0:
                return c[0]
            x0, y0, x1, y1 = rc[i - 1][0], rc[i - 1][1], c[0], c[1]
            return float(x0 + (y0 - 0.5) / (y0 - y1) * (x1 - x0))
    return np.inf


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--ideal', default=str(Path.home() / 'symm/results/project7/weights_20261121/latch/ideal'))
    ap.add_argument('--table', default=str(Path.home() / 'symm/results/project7/weights_20261121/latch/table'))
    ap.add_argument('--registration', default='ideal_registration.json', help='file name inside --ideal')
    ap.add_argument('--not-built', default='{"s2_odour_L8": "memory (registered)"}', help='JSON: world -> reason')
    a = ap.parse_args(argv)
    I, T = Path(a.ideal), Path(a.table)
    fs, fc = I / 'ideal_table.json', I / 'ideal_table.csv'
    for f in (fs, fc):
        if f.exists():
            raise FileExistsError(f)
    rows, detail = [], []
    for fi in sorted((I / 'parts_all').glob('*_s9000_cTinf.json')):
        ideal = json.loads(fi.read_text())
        tag = ideal['tag']
        rq = json.loads((T / f'oracle_all_{tag}.json').read_text())['required_lag']
        per = {}
        for step in ('80000', '0'):
            for p in sorted((T / 'parts_all').glob(f'{tag}_s*_c{step}.json')):
                net = json.loads(p.read_text())
                rc, dropped = rho_curve(net['F_curve'], ideal['F_curve'])
                r = dict(seed=net['seed'], step=step, rho_at_median=lt.f_at(rc, rq['median']) if rc else np.nan,
                         rho_at_p90=lt.f_at(rc, rq['p90']) if rc else np.nan, L_half=l_half(rc) if rc else np.nan,
                         censor_lag=rc[-1][0] if rc else np.nan, bins_used=len(rc), bins_dropped_ideal_small=dropped,
                         rho_curve=rc)
                per.setdefault(step, []).append(r)
                detail.append(dict(world=tag, **r))
        tr = per.get('80000', [])
        med = lambda v: float(np.nanmedian(v)) if np.isfinite(np.asarray(v, float)).any() else np.nan  # noqa: E731
        m = med([r['rho_at_median'] for r in tr])
        Lh = [r['L_half'] for r in tr]
        Lmed = float(np.median(Lh)) if Lh else np.nan
        if not np.isfinite(m):
            cls = 'not covered'
        elif m >= 0.8 and (np.isinf(Lmed) or Lmed > rq['p90']):
            cls = 'holds like the ideal'
        elif m >= 0.3:
            cls = 'partial'
        else:
            cls = 'does not hold'
        rows.append(dict(world=tag, n=len(tr), required_median=rq['median'], required_p90=rq['p90'],
                         F_ideal_at_median=lt.f_at([c for c in ideal['F_curve'] if c[1] is not None], rq['median']),
                         rho_at_median=m, rho_at_median_min=float(np.nanmin([r['rho_at_median'] for r in tr])) if tr else np.nan,
                         rho_at_median_max=float(np.nanmax([r['rho_at_median'] for r in tr])) if tr else np.nan,
                         rho_at_p90=med([r['rho_at_p90'] for r in tr]), L_half=Lmed,
                         untrained_rho_at_median=med([r['rho_at_median'] for r in per.get('0', [])]),
                         ideal_T_abs=lt._fl(ideal['F_T_abs']), ideal_T_rel=lt._fl(ideal['F_T_rel']), cls=cls,
                         ideal_file=str(fi)))
    doc = dict(registration=str(I / a.registration), not_built=json.loads(a.not_built),
               table=rows, per_network=detail, script_sha256=jr._sha(__file__))
    jr._write(fc, rows)
    with open(fs, 'x') as f:
        json.dump(jr._jsonable(doc), f, indent=1)
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != 'ideal_file'}, flush=True)


if __name__ == '__main__':
    main()
