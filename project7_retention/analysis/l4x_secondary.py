#!/usr/bin/env python3
"""The two secondary measures of predictions/L4x.json, which retention_l4.py analyze does not compute: per seed,
Kendall tau-b of the half-life against L (L4x direction: half-life rises with L) and of drho4 against L (direction:
drho4 falls with L), at the final checkpoint (320,000 updates), on each oracle lag. L4x.json gives no pass rule for
them, so they are reported without a verdict: the per-seed taus, their mean and the count of seeds in the predicted
direction. Written on 21 November 2026 before any L4x result existed; it reads retention_l4.py score files only.

Scorability (L4_amendment7, per outcome, every seed): a world enters the half-life measure only if every seed has at
least 4 bins in lags 1..32 with 200 or more states; it enters the drho4 measure only if every seed has 200 or more
states in the lag-4 bin, in the world and in its value-zero control.

    python project7_retention/analysis/l4x_secondary.py --out <the section-10 drive output folder>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

FINAL = 320_000
CLOCKS = ('lag_moved', 'lag_discriminating')


def load(out):
    rows = {}
    for f in sorted(Path(out).glob('score_*.json')):
        d = json.loads(f.read_text())
        if int(d['step']) != FINAL:
            continue
        for k, v in d['sets'].items():
            rows[(d['world'], int(d['seed']), k)] = v
    return rows


def measure(rows, clk):
    from project7_retention.analysis import retention_l4 as L
    k = f'last_room:{clk}'
    worlds = sorted({w for (w, _, kk) in rows if kk == k and 'cue_lag_refractory' in w}, key=L.cue_lag_of)
    seeds = sorted({s for (_, s, kk) in rows if kk == k})
    out = {}
    for name in ('half_life', 'drho4'):
        keep, dropped = [], []
        for w in worlds:
            ok = True
            for s in seeds:
                v = rows.get((w, s, k), {})
                if name == 'half_life':
                    ok &= (v.get('n_qualifying', 0) or 0) >= L.SCORE_BINS_MIN
                else:
                    c = rows.get((L.value_zero_of(w), s, k), {})
                    ok &= (v.get('n4', 0) or 0) >= L.MIN_SPLIT and (c.get('n4', 0) or 0) >= L.MIN_SPLIT
            (keep if ok else dropped).append(w)
        per = {}
        for s in seeds:
            x, y = [], []
            for w in keep:
                v = rows.get((w, s, k), {})
                if name == 'half_life':
                    val = v.get('half_life')
                else:
                    c = rows.get((L.value_zero_of(w), s, k), {})
                    val = None if v.get('rho4') is None or c.get('rho4') is None else v['rho4'] - c['rho4']
                if val is not None and np.isfinite(val):
                    x.append(L.cue_lag_of(w)); y.append(val)
            per[s] = dict(n_worlds=len(x), tau=float(L.tau_b(np.array(x, float), np.array(y, float))[0]) if len(x) >= 2 else np.nan)
        taus = [v['tau'] for v in per.values() if np.isfinite(v['tau'])]
        want = 1 if name == 'half_life' else -1
        out[name] = dict(predicted_sign=want, worlds=keep, dropped_by_amendment7=dropped, per_seed=per,
                         mean_tau=float(np.mean(taus)) if taus else np.nan,
                         n_seeds_in_predicted_direction=int(sum(np.sign(t) == want for t in taus)), n_seeds=len(taus),
                         verdict='none registered (L4x.json secondary measure)')
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    rows = load(a.out)
    rep = {clk: measure(rows, clk) for clk in CLOCKS}
    f = Path(a.out) / 'l4x_secondary.json'
    if f.exists():
        raise FileExistsError(f)
    f.write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, default=float)[:3000])


if __name__ == '__main__':
    main()
