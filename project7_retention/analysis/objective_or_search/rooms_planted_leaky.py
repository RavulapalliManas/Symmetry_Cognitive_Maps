#!/usr/bin/env python3
"""Workstream Q, amendment 1 to the planted checks (written after rooms_planted.json: 11 of 12 passed, leaky5 failed with T 2.60 against 5; no
trained network read). Why: does the decoder misread a leaky trace, or is d' of a leaky trace not exp(-lag / T_leak) because clutter (the
trace of the recent views) is not stationary and the pooled decoder has few labelled states at useful lags?
Codes: leaky (views, as before) and leakyID (a random 500-vector per distinct input instead of raw pixels), T_leak 5 and 12, noise 0.05 and 0.005.
Readings: pooled decoder (as scored); decoder trained on lags <= 20 only; a separate decoder per lag window (5-7, 8-10, 11-14, 15-20) on up to 3,000
states per window (the readable information at that lag). Also the deterministic amplitude of the planted leak: exp(-lag / T_leak) by construction.
Outcome rule: if the pooled d' of a code agrees with its per-window d' within 0.35 at every window with d' > 0.5, the decoder reads the available
information and the fitted T is a property of readable d', not of the leak: then T of a network is reported as 'decoder time constant' and cannot be
called a leak time constant. If it disagrees the pooled decoder is replaced by the windowed decoder for every network."""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project7_retention.analysis.objective_or_search import rooms_net as rn  # noqa: E402
from project7_retention.analysis.objective_or_search import stats as q  # noqa: E402

WIN = ((5, 7), (8, 10), (11, 14), (15, 20))


def main():
    Q = rn.Q
    fo = Q / 'planted' / 'rooms_planted_amend1.json'
    if fo.exists():
        raise FileExistsError(fo)
    b = dict(np.load(Q / 'rooms_bank.npz'))
    sub = rn.decode_subset(b)
    kn = np.flatnonzero(b['known'])
    rng = np.random.default_rng(21)
    win_ix = {}
    for lo, hi in WIN:
        ix = kn[(b['lag'][kn] >= lo) & (b['lag'][kn] <= hi)]
        win_ix[(lo, hi)] = np.sort(ix if len(ix) <= 3000 else rng.choice(ix, 3000, replace=False))
    uni = np.unique(np.concatenate([sub, *win_ix.values()]))
    lag, room, path, cell = b['lag'][uni].astype(float), b['room'][uni], b['path'][uni], rn.local_cell(b, uni)
    tab = b['obs_table'].astype(np.float32) / 255
    key = np.unique(np.concatenate([b['obs_table'].astype(np.int16), np.eye(4, dtype=np.int16)[b['states'][:, 2].astype(int)] * 10], 1), axis=0, return_inverse=True)[1].ravel()
    Bp = np.random.default_rng(5).normal(0, 1 / np.sqrt(152), (152, 500)).astype(np.float32)
    Bk = np.random.default_rng(6).normal(0, 1 / np.sqrt(8), (key.max() + 1, 500)).astype(np.float32)

    def leaky(T, noise, ident):
        al = np.exp(-1 / T)
        ids, row, t_ = b['path_ids'], np.searchsorted(b['path_ids'], path), b['t'][uni]
        H = np.zeros((len(uni), 500), np.float32)
        for c in range(0, len(ids), rn.CH):
            S = b['S'][c:c + rn.CH].astype(int)
            h = np.zeros((len(S), 500), np.float32)
            ix = np.flatnonzero((row >= c) & (row < c + rn.CH))
            for t in range(195):
                if ident:
                    inp = Bk[key[S[:, t]]]
                else:
                    inp = np.concatenate([tab[S[:, t]], b['speed'][c:c + rn.CH, t, None].astype(np.float32), np.eye(4, dtype=np.float32)[b['states'][S[:, t], 2].astype(int)]], 1) @ Bp
                h = al * h + inp + noise * rng.normal(size=h.shape).astype(np.float32)
                k = ix[t_[ix] == t]
                H[k] = h[row[k] - c]
        return H
    s = room * 2.0 - 1
    res = {}
    for nm, (T, noise, ident) in {'leaky5': (5, .05, 0), 'leaky12': (12, .05, 0), 'leaky5_lownoise': (5, .005, 0), 'leakyID5': (5, .05, 1), 'leakyID12': (12, .05, 1),
                                  'leakyID5_lownoise': (5, .005, 1)}.items():
        H = leaky(T, noise, ident)
        in_sub = np.flatnonzero(np.isin(uni, sub))
        dv = rn.decode(H[in_sub], room[in_sub], cell[in_sub], path[in_sub], 1)
        cor = ((dv > 0) == (room[in_sub] == 1)).astype(float)
        L, n, k = q.cells(lag[in_sub], cor, path[in_sub], cls=room[in_sub])
        r = dict(T_leak=T, pooled=q.curve_summary(L, n, k))
        short = in_sub[lag[in_sub] <= 20]
        dv2 = rn.decode(H[short], room[short], cell[short], path[short], 1)
        cor2 = ((dv2 > 0) == (room[short] == 1)).astype(float)
        L2, n2, k2 = q.cells(lag[short], cor2, path[short], cls=room[short])
        r['trained_le20'] = q.curve_summary(L2, n2, k2)
        r['windows'] = []
        for w, ix in win_ix.items():
            m = np.searchsorted(uni, ix)
            dw = rn.decode(H[m], room[m], cell[m], path[m], 1)
            acc = np.mean([(dw[room[m] == c] > 0).mean() if c else (dw[room[m] == c] <= 0).mean() for c in (0, 1)])
            j = (L >= w[0]) & (L <= w[1])
            d_pool = float(q.z2d((k / n)[j].mean(), n[j].sum())) if j.any() else np.nan
            j2 = (L2 >= w[0]) & (L2 <= w[1])
            d2 = float(q.z2d((k2 / n2)[j2].mean(), n2[j2].sum())) if j2.any() else np.nan
            r['windows'].append(dict(window=w, n=len(m), d_window=float(q.z2d(acc, len(m))), d_pooled=d_pool, d_le20=d2))
        res[nm] = r
        print(nm, {x_: (round(v, 3) if isinstance(v, float) else v) for x_, v in r['pooled'].items()}, [tuple(round(v, 2) if isinstance(v, float) else v for v in x_.values()) for x_ in r['windows']],
              'le20 T', round(r['trained_le20']['T'], 2), r['trained_le20']['ho_best'], flush=True)
    fo.write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
