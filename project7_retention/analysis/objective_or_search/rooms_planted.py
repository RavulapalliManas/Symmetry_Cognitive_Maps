#!/usr/bin/env python3
"""Workstream Q, planted checks for Q1 (run before any network is scored): codes with a known write strength and time constant through the
same bank states, decoder and statistics as the networks. H = place code (shared by the rooms) + unit noise + 0.5 d'(lag) s w.

  exp30_4.5, exp22_5.4, exp12_8    d' = A exp(-lag / T)           -> A and T recovered, probit_exp best on held-out lags
  hold6, hold2                     constant d'                    -> T not identified (upper bound infinite) or lower bound > 60
  pow40_1.2                        d' = 40 lag^-1.2               -> probit_pow best on held-out lags
  mix9                             path forgets all at once (hazard 1/9 per step), d' 8 before, 0 after -> acc_exp best, or the Gaussian check fails
  none                             no room code                   -> accuracy 0.5, no identified curve (every cell within 0.45..0.55)
  leaky5, leaky12                  the real inputs through a leaky integrator of time constant 5 or 12 with per-step noise (no planted room unit)
                                   -> T within 1.35 x of the integrator's, or rejected (held-out best is another model)
  memoryless, path                 stage2_retention's floor codes -> accuracy near 0.5
Bars are in BARS. Peak memory: H 33,000 x 500 x 4 B (66 MB) + fold copies; leaky: one chunk of 150 paths. Bound 1.2 GB.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project7_retention.analysis.objective_or_search import rooms_net as rn  # noqa: E402
from project7_retention.analysis.objective_or_search import stats as q  # noqa: E402

BARS = dict(T_ratio=1.25, A_log=0.5, leaky_T_ratio=1.35, hold_lo=60, floor=(0.45, 0.55))


def main():
    Q = rn.Q
    fo = Q / 'planted' / 'rooms_planted.json'
    fo.parent.mkdir(exist_ok=True)
    if fo.exists():
        raise FileExistsError(fo)
    b = dict(np.load(Q / 'rooms_bank.npz'))
    sub = rn.decode_subset(b)
    lag, room, path, cell = b['lag'][sub].astype(float), b['room'][sub], b['path'][sub], rn.local_cell(b, sub)
    hd = b['states'][b['state'][sub], 2].astype(int)
    rng = np.random.default_rng(3)
    s = room * 2.0 - 1
    key = np.unique(cell * 4 + hd, return_inverse=True)[1]
    place = rng.normal(0, 1, (key.max() + 1, 500)).astype(np.float32)[key]
    w = rng.normal(size=500); w /= np.linalg.norm(w)
    pmax = int(path.max()) + 1

    def planted(d):
        return (place + rng.normal(0, 1, place.shape) + (0.5 * d * s)[:, None] * w).astype(np.float32)

    def leaky(T, noise=0.05):
        al = np.exp(-1 / T)
        tab = b['obs_table'].astype(np.float32) / 255
        B = np.random.default_rng(5).normal(0, 1 / np.sqrt(152), (152, 500)).astype(np.float32)
        ids, row, t_ = b['path_ids'], np.searchsorted(b['path_ids'], path), b['t'][sub]
        H = np.zeros((len(sub), 500), np.float32)
        for c in range(0, len(ids), rn.CH):
            S = b['S'][c:c + rn.CH].astype(int)
            h = np.zeros((len(S), 500), np.float32)
            ix = np.flatnonzero((row >= c) & (row < c + rn.CH))
            for t in range(195):
                x = np.concatenate([tab[S[:, t]], b['speed'][c:c + rn.CH, t, None].astype(np.float32), np.eye(4, dtype=np.float32)[b['states'][S[:, t], 2].astype(int)]], 1)
                h = al * h + x @ B + noise * rng.normal(size=h.shape).astype(np.float32)
                k = ix[t_[ix] == t]
                H[k] = h[row[k] - c]
        return H

    tab = b['obs_table'].astype(np.float32) / 255
    st_ = b['state'][sub]
    x = np.concatenate([tab[st_], np.eye(4, dtype=np.float32)[hd]], 1)
    mem = x + rng.normal(0, 0.05, x.shape).astype(np.float32)
    tau = rng.exponential(9, pmax)[path]
    codes = {'exp30_4.5': lambda: planted(30 * np.exp(-lag / 4.5)), 'exp22_5.4': lambda: planted(22 * np.exp(-lag / 5.4)), 'exp12_8': lambda: planted(12 * np.exp(-lag / 8)),
             'hold6': lambda: planted(np.full(len(lag), 6.0)), 'hold2': lambda: planted(np.full(len(lag), 2.0)),
             'pow40_1.2': lambda: planted(np.minimum(40 * np.maximum(lag, 1) ** -1.2, 40)), 'mix9': lambda: planted(np.where(lag < tau, 8.0, 0.0)),
             'none': lambda: planted(np.zeros(len(lag))), 'leaky5': lambda: leaky(5.0), 'leaky12': lambda: leaky(12.0), 'memoryless': lambda: mem,
             'path': lambda: np.concatenate([mem, np.random.default_rng(8).normal(0, 1, (pmax, 16)).astype(np.float32)[path]], 1)}
    L0 = [int(l) for l in np.unique(lag) if (lag == l).sum() >= 200]
    res, ok = {}, {}
    for nm, f in codes.items():
        t0 = time.time()
        dv = rn.decode(f(), room, cell, path, 1)
        cor = ((dv > 0) == (room == 1)).astype(float)
        L, n, k = q.cells(lag, cor, path, cls=room)
        r = q.curve_summary(L, n, k)
        r['gauss'] = q.gauss_check(lag, dv * s, cor)
        r['acc'] = dict(zip(L.astype(int).tolist(), (k / n).round(4).tolist())); r['n_per_cell'] = n.astype(int).tolist(); r['sec'] = round(time.time() - t0)
        res[nm] = r
        if nm.startswith('exp'):
            A, T = map(float, nm[3:].split('_'))
            ok[nm] = bool(1 / BARS['T_ratio'] < r['T'] / T < BARS['T_ratio'] and abs(np.log(r['A'] / A)) < BARS['A_log'] and r['ho_best'] == 'probit_exp')
        elif nm.startswith('hold'):
            ok[nm] = bool((not r['T_identified']) or r['T_lo'] > BARS['hold_lo'])
        elif nm.startswith('pow'):
            ok[nm] = r['ho_best'] == 'probit_pow'
        elif nm == 'mix9':
            ok[nm] = bool(r['ho_best'] == 'acc_exp' or any(g['exkurt'] < -0.7 for g in r['gauss']))
        elif nm in ('none', 'memoryless', 'path'):
            ok[nm] = bool(BARS['floor'][0] < np.average(k / n, weights=n) < BARS['floor'][1])
        else:
            T = float(nm[5:])
            ok[nm] = bool(1 / BARS['leaky_T_ratio'] < r['T'] / T < BARS['leaky_T_ratio'] or r['ho_best'] != 'probit_exp')
        print(nm, ok[nm], {x_: (round(v, 3) if isinstance(v, float) else v) for x_, v in r.items() if x_ not in ('acc', 'gauss', 'n_per_cell')}, flush=True)
    fo.write_text(json.dumps(dict(bars=BARS, n_states=len(sub), lags=L0, passed=ok, all_passed=all(ok.values()), results=res), indent=1, default=float))
    print('PASSED', sum(ok.values()), 'of', len(ok))


if __name__ == '__main__':
    main()
