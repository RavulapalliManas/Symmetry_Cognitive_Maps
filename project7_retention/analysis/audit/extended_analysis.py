#!/usr/bin/env python3
"""Analysis of T_extended_training (predictions/T_extended_training.json). Parts: latch.py network --anchors all on each
continued network's ckpt_80000, ckpt_160000 and ckpt_320000 (OUT/parts_all/<tag>_s<seed>_c<step>.json), with the world's
latch/table oracle_all file and latch/ideal planted part. rho at the required median lag with ideal_ratio.rho_curve and
latch.f_at (the registered instrument's own functions).
Known answer: each continued run's c80000 part equals the parent network's latch/table c80000 part (F_curve within 1e-12).
Primary: delta = rho(320k) - rho(80k) per network; mean over the 6 networks with a 95% t-interval (df 5); per world means.
Readings (registration): plateau if a world mean rho(320k) > 0.3, or the delta interval above 0 with rho(80k) <= rho(160k)
<= rho(320k) in the world means; floor if the delta interval contains 0 and no world mean exceeds 0.3 at 320k; falling if
the delta interval is below 0.
CLI: extended_analysis.py --out-dir DIR --parent-table DIR --ideal DIR --out FILE.json
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import t as tdist

from project7_retention.analysis.weights import ideal_ratio as ir
from project7_retention.analysis.weights import latch as lt

TAGS = ('y3_wall_n1_r1', 'y3_odour_n1_r1')
SEEDS = (20, 21, 22)
STEPS = ('80000', '160000', '320000')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--parent-table', type=Path, required=True)
    ap.add_argument('--ideal', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    rows, checks = [], {}
    for tag in TAGS:
        ideal = json.load(open(a.ideal / 'parts_all' / f'{tag}_s9000_cTinf.json'))
        rq = json.load(open(a.parent_table / f'oracle_all_{tag}.json'))['required_lag']
        for s in SEEDS:
            for step in STEPS:
                net = json.load(open(a.out_dir / 'parts_all' / f'{tag}_s{s}_c{step}.json'))
                rc, dropped = ir.rho_curve(net['F_curve'], ideal['F_curve'])
                rows.append(dict(world=tag, seed=s, step=int(step), rho=lt.f_at(rc, rq['median']) if rc else float('nan'),
                                 required_median=rq['median'], bins_used=len(rc), F_first=net.get('F_first')))
            par = json.load(open(a.parent_table / 'parts_all' / f'{tag}_s{s}_c80000.json'))
            new = json.load(open(a.out_dir / 'parts_all' / f'{tag}_s{s}_c80000.json'))
            diff = max((abs(x[1] - y[1]) for x, y in zip(par['F_curve'], new['F_curve'])
                        if x[1] is not None and y[1] is not None), default=float('nan'))
            checks[f'{tag}|{s}'] = dict(same_bins=len(par['F_curve']) == len(new['F_curve']), max_abs_F_diff=diff,
                                        identical=bool(len(par['F_curve']) == len(new['F_curve']) and diff <= 1e-12))
    get = lambda w, s, st: next(r['rho'] for r in rows if r['world'] == w and r['seed'] == s and r['step'] == st)  # noqa: E731
    deltas = np.array([get(w, s, 320000) - get(w, s, 80000) for w in TAGS for s in SEEDS])
    m, sd = float(deltas.mean()), float(deltas.std(ddof=1))
    h = tdist.ppf(0.975, len(deltas) - 1) * sd / math.sqrt(len(deltas))
    ci = [m - h, m + h]
    wm = {w: {str(st): float(np.mean([get(w, s, st) for s in SEEDS])) for st in (80000, 160000, 320000)} for w in TAGS}
    mono = {w: wm[w]['80000'] <= wm[w]['160000'] <= wm[w]['320000'] for w in TAGS}
    plateau = any(wm[w]['320000'] > 0.3 for w in TAGS) or (ci[0] > 0 and any(mono.values()))
    reading = ('finite-training plateau: rho rises (value sets the speed)' if plateau else
               'falling: continued training lowers rho' if ci[1] < 0 else
               'equilibrium floor: rho flat' if ci[0] <= 0 <= ci[1] else 'other (reported as observed)')
    res = dict(rows=rows, known_answer_c80000=checks, all_c80000_identical=all(c['identical'] for c in checks.values()),
               delta=dict(values=deltas.tolist(), mean=m, ci95=ci, n=len(deltas)), world_means=wm, monotone=mono,
               reading=reading)
    with open(a.out, 'x') as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k != 'rows'}, indent=1, default=float))


if __name__ == '__main__':
    main()
