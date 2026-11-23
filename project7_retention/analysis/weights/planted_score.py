#!/usr/bin/env python3
"""Planted finite holds in five worlds (latch/planted/planted_registration.json, part B, 23 Nov 2026). rho(T) = F(T) / F(inf)
per causal lag bin (ideal_ratio.rho_curve, the same anchors at every T). Q1 rho monotone in T at the world's required median
lag; Q2a the same T gives the same rho across worlds within 0.1 at each world's own required lag; Q2b the same at matched lag
bins; class bars: the T at which rho reads 0.8 and 0.3. Peak memory: JSON only."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

WORLDS = ('rooms_translation', 'compartments_full', 'y3_wall_n1_r1', 'y3_odour_n1_r1', 'cue_delay_20')
TS = (0.0, 3.0, 10.0, 30.0, 100.0)
TOL, RISE, SAME = 0.01, 0.1, 0.1


def monotone(rhos):
    """Q1 bar: rho(T_i+1) >= rho(T_i) - TOL over T = 0, 3, 10, 30, 100 and rho(100) - rho(3) >= RISE; None if any is missing."""
    r = np.asarray([rhos.get(t, np.nan) for t in TS], float)
    if not np.isfinite(r).all():
        return None
    return bool((np.diff(r) >= -TOL).all() and r[4] - r[1] >= RISE)


def spread(vals):
    v = np.asarray(vals, float)
    return float(v.max() - v.min()) if np.isfinite(v).all() and len(v) > 1 else np.nan


def T_at(rhos, bar):
    """T where rho crosses `bar`, interpolated in log T between T = 3, 10, 30, 100; bounds as strings outside."""
    ts = [t for t in TS[1:] if np.isfinite(rhos.get(t, np.nan))]
    r = [rhos[t] for t in ts]
    if not ts:
        return None
    if r[0] >= bar:
        return f'<= {ts[0]:g}'
    for i in range(1, len(ts)):
        if r[i] >= bar:
            f = (bar - r[i - 1]) / (r[i] - r[i - 1])
            return float(np.exp(np.log(ts[i - 1]) + f * (np.log(ts[i]) - np.log(ts[i - 1]))))
    return f'> {ts[-1]:g}'


def main(argv=None):
    from project7_retention.analysis import causal_geometry as cg
    from project7_retention.analysis.weights import ideal_ratio as ir, jacobian_retention as jr, latch as lt
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--root', required=True)
    a = ap.parse_args(argv)
    R = Path(a.root)
    L = R.parent
    if (R / 'planted_score.json').exists():
        raise FileExistsError(R / 'planted_score.json')
    if not jr._sha(ir.__file__).startswith('fb98aac1'):
        raise SystemExit('ideal_ratio.py is not the registered version')
    rows, at_med, bybin = [], {}, {}
    for w in WORLDS:
        ideal = json.loads((L / 'ideal/parts_all' / f'{w}_s9000_cTinf.json').read_text())
        med = json.loads((L / 'table' / f'oracle_all_{w}.json').read_text())['required_lag']['median']
        at_med[w] = dict(lag=med, rho={})
        for T in TS:
            f = R / 'parts_all' / f'{w}_s9000_cT{T:g}.json'
            if not f.exists() and w == 'y3_wall_n1_r1':
                f = L / 'review/calib/parts_all' / f'{w}_s9000_cT{T:g}.json'
            if not f.exists():
                rows.append(dict(world=w, T=T, missing=True))
                continue
            rc, dropped = ir.rho_curve(json.loads(f.read_text())['F_curve'], ideal['F_curve'])
            at_med[w]['rho'][T] = float(lt.f_at(rc, med)) if rc else np.nan
            for lag, rho, n, fi in rc:
                bybin.setdefault((int(cg.bin_of(lag)), T), {})[w] = rho
                rows.append(dict(world=w, T=T, lag=lag, rho=rho, n=n, F_ideal=fi, exp_2=2 ** (-lag / T) if T > 0 else 0.0))
    q1 = {w: monotone(at_med[w]['rho']) for w in WORLDS}
    q2a = {T: spread([at_med[w]['rho'].get(T, np.nan) for w in WORLDS]) for T in TS[1:]}
    q2b = [dict(bin=b, T=T, worlds=sorted(v), spread=spread(list(v.values()))) for (b, T), v in sorted(bybin.items()) if T > 0 and len(v) >= 3]
    doc = dict(at_required_median=at_med, Q1_monotone=q1, Q1_all=all(v is True for v in q1.values()), Q2a_spread=q2a,
               Q2a_within_0_1=bool(all(np.isfinite(s) and s <= SAME for s in q2a.values())), Q2b=q2b,
               Q2b_fraction_within_0_1=float(np.mean([x['spread'] <= SAME for x in q2b])) if q2b else None,
               class_bars={w: {str(b): T_at(at_med[w]['rho'], b) for b in (0.8, 0.3)} for w in WORLDS}, rows=rows,
               script_sha256=jr._sha(__file__))
    with open(R / 'planted_score.json', 'x') as fh:
        json.dump(jr._jsonable({k: ({str(a_): b_ for a_, b_ in v.items()} if k == 'Q2a_spread' else v) for k, v in doc.items()}), fh, indent=1, default=str)
    for w in WORLDS:
        print(w, 'lag', at_med[w]['lag'], {k: round(v, 3) for k, v in at_med[w]['rho'].items()}, 'monotone', q1[w], 'bars', doc['class_bars'][w])
    print('Q2a', {k: round(v, 3) for k, v in q2a.items()}, doc['Q2a_within_0_1'], 'Q2b fraction within 0.1', doc['Q2b_fraction_within_0_1'], 'of', len(q2b))


if __name__ == '__main__':
    main()
