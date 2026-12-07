#!/usr/bin/env python3
"""Workstream Q, post hoc (after score_q1.json): Y3 curves restricted to scored states where the exact observer's bound is >= 0.99. The frozen scoring
used every eligible state, where the observer itself is often uncertain (bound >= 0.99 at 33% of wall and 9 to 31% of odour states), so the frozen
d' mixes the network's code with the observer's ceiling. Same decoders, same states, only a mask. Fit, d' of three lag ranges, and the
time-rescaling test on them."""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project7_retention.analysis.objective_or_search import stats as q  # noqa: E402

Q = Path('~/symm/results/project7/coverage_20261124/Q').expanduser()


def main():
    rows = []
    for p in sorted((Q / 'y3').glob('*_c*.json')):
        m = re.fullmatch(r'(orig|L|E)_(y3_\w+)_s(\d+)_c(\d+)', p.stem)
        te = np.load(Q / 'y3' / f'bank_{m[2]}.npz')['test']
        mg = np.load(p.with_suffix('.npz'))['margins']
        ok = te[:, 5] >= 9900
        t, g = te[ok], mg[ok]
        pair = (g > 0).mean(1) + 0.5 * (g == 0).mean(1)
        r = dict(arm=m[1], tag=m[2], seed=int(m[3]), step=int(m[4]), n=int(len(t)))
        acc, n, lg = [], [], []
        for l in range(1, 41):
            ix = np.flatnonzero(t[:, 2] == l)
            if len(ix) >= 60 and len(np.unique(t[ix, 0])) >= 20:
                lg.append(l); n.append(len(ix)); acc.append(pair[ix].mean())
        lg, n, acc = np.array(lg, float), np.array(n, float), np.array(acc)
        f = q.fit('probit_exp', lg, n, acc * n)
        r |= dict(A=f['A'], T=f['T'], n_cells=len(lg), acc_first=float(acc[0]), lag_first=float(lg[0]))
        for nm, lo, hi in (('d1_5', 1, 5), ('d6_15', 6, 15), ('d16_30', 16, 30)):
            ix = (t[:, 2] >= lo) & (t[:, 2] <= hi)
            r[nm] = float(q.z2d(pair[ix].mean(), ix.sum())) if ix.any() else np.nan
            r['n_' + nm] = int(ix.sum())
        rows.append(r)
    res = dict(rows=rows, tables={}, paired={}, rescale={})
    for tag, arm, step in sorted({(r['tag'], r['arm'], r['step']) for r in rows}):
        rr = [r for r in rows if (r['tag'], r['arm'], r['step']) == (tag, arm, step)]
        res['tables'][f'{tag}|{arm}|{step}'] = dict(n=len(rr), logT=q.t_int([np.log(r['T']) for r in rr]), logA=q.t_int([np.log(r['A']) for r in rr]), **{k: q.t_int([r[k] for r in rr]) for k in ('d1_5', 'd6_15', 'd16_30', 'acc_first')},
                                                    n_d16_30=[r['n_d16_30'] for r in rr][:2])
    for tag in ('y3_wall_n1_r1', 'y3_odour_n1_r1'):
        ix = {(r['arm'], r['seed'], r['step']): r for r in rows if r['tag'] == tag}
        for arm in ('L', 'E'):
            if not any(k[0] == arm for k in ix):
                continue
            o = {}
            for nm, f in (('logT', lambda r: np.log(r['T'])), ('logA', lambda r: np.log(r['A'])), ('d1_5', lambda r: r['d1_5']), ('d16_30', lambda r: r['d16_30'])):
                o[nm] = q.t_int([f(ix[(arm, s, 80000)]) - f(ix[('orig', s, 80000)]) for s in range(23, 32)])
            res['paired'][f'{tag}|{arm}'] = o
        st_ = sorted({k[2] for k in ix if k[0] == 'L' and k[2] > 0})
        for nm, met in (('d1_5', ['d1_5']), ('d6_15', ['d6_15']), ('d16_30', ['d16_30']), ('all', ['d1_5', 'd6_15', 'd16_30'])):
            X, Y = (np.array([[[ix[(a, s, t)][m] for m in met] for t in st_] for s in range(23, 32)], float) for a in ('orig', 'L'))
            res['rescale'][f'{tag}|{nm}'] = q.rescale_test(st_, X, Y, 200) | dict(orig=X.mean(0).round(3).tolist(), L=Y.mean(0).round(3).tolist())
        res['rescale'][f'{tag}|steps'] = st_
    (Q / 'score_y3_certain.json').write_text(json.dumps(res, indent=1, default=float))
    for k, v in res['tables'].items():
        if k.split('|')[2] in ('0', '80000'):
            print(k, 'T', round(float(np.exp(v['logT']['mean'])), 2), 'A', round(float(np.exp(v['logA']['mean'])), 2), {m: round(v[m]['mean'], 2) for m in ('d1_5', 'd6_15', 'd16_30', 'acc_first')}, v['n_d16_30'])
    for k, v in res['paired'].items():
        print(k, {a: (round(b['mean'], 2), round(b['lo'], 2), round(b['hi'], 2)) for a, b in v.items()})
    for k, v in res['rescale'].items():
        if 'steps' not in k:
            print(k, 'c', round(v['c'], 2), 'stat', round(v['stat'], 2), 'npt', v['n_points'], 'null95', round(v['null_q95'], 2), 'p', round(v['p'], 4), 'orig', v['orig'], 'L', v['L'])


if __name__ == '__main__':
    main()
