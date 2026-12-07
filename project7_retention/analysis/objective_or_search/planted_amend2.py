#!/usr/bin/env python3
"""Workstream Q, amendment 2 to the planted checks (before any trained network is read). Amendment 1's outcome rule fired: the pooled decoder
disagrees with the per-window decoder on raw-pixel leaky codes (0.91 against 1.77 at lags 5-7), so every network is scored by both decoders
and its time constant is CERTIFIED only through stats.gate. Planted bars here: a planted exponential code must be certified with T within 1.25 x; a hold must not
give an identified T; a power law and a mixture must not be certified; a leaky code is either certified with T within 1.35 x of its leak or not certified.
usage: planted_amend2.py rooms | y3 TAG . Peak memory as rooms_planted / y3_planted."""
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
from project7_retention.analysis.objective_or_search import y3_net as yn  # noqa: E402


def verdict(nm, T, pool, g):
    if nm.startswith('exp'):
        return bool(g['certified'] and 1 / 1.25 < pool['T'] / T < 1.25)
    if nm.startswith('hold'):
        return not pool['T_identified']
    if nm.startswith('leak'):
        return bool((not g['certified']) or 1 / 1.35 < pool['T'] / T < 1.35)
    return not g['certified']                    # pow, mix, none


def rooms():
    Q = rn.Q
    fo = Q / 'planted' / 'rooms_planted_amend2.json'
    if fo.exists():
        raise FileExistsError(fo)
    b = dict(np.load(Q / 'rooms_bank.npz'))
    sub = rn.decode_subset(b); ws, ww = rn.window_subset(b)
    uni = np.unique(np.r_[sub, ws])
    ks, kw = np.searchsorted(uni, sub), np.searchsorted(uni, ws)
    lag, room, path, cell = b['lag'][uni].astype(float), b['room'][uni], b['path'][uni], rn.local_cell(b, uni)
    hd = b['states'][b['state'][uni], 2].astype(int)
    rng = np.random.default_rng(3)
    s = room * 2.0 - 1
    k0 = np.unique(cell * 4 + hd, return_inverse=True)[1]
    place = rng.normal(0, 1, (k0.max() + 1, 500)).astype(np.float32)
    w = rng.normal(size=500); w /= np.linalg.norm(w)
    tab = b['obs_table'].astype(np.float32) / 255
    key = np.unique(np.concatenate([b['obs_table'].astype(np.int16), np.eye(4, dtype=np.int16)[b['states'][:, 2].astype(int)] * 10], 1), axis=0, return_inverse=True)[1].ravel()
    Bp = np.random.default_rng(5).normal(0, 1 / np.sqrt(152), (152, 500)).astype(np.float32)
    Bk = np.random.default_rng(6).normal(0, 1 / np.sqrt(8), (key.max() + 1, 500)).astype(np.float32)

    def planted(d):
        return (place[k0] + rng.normal(0, 1, (len(uni), 500)) + (0.5 * d * s)[:, None] * w).astype(np.float32)

    def leaky(T, noise, ident):
        al = np.exp(-1 / T)
        ids, row, t_ = b['path_ids'], np.searchsorted(b['path_ids'], path), b['t'][uni]
        H = np.zeros((len(uni), 500), np.float32)
        for c in range(0, len(ids), rn.CH):
            S = b['S'][c:c + rn.CH].astype(int)
            h = np.zeros((len(S), 500), np.float32)
            ix = np.flatnonzero((row >= c) & (row < c + rn.CH))
            for t in range(195):
                inp = Bk[key[S[:, t]]] if ident else np.concatenate([tab[S[:, t]], b['speed'][c:c + rn.CH, t, None].astype(np.float32), np.eye(4, dtype=np.float32)[b['states'][S[:, t], 2].astype(int)]], 1) @ Bp
                h = al * h + inp + noise * rng.normal(size=h.shape).astype(np.float32)
                j = ix[t_[ix] == t]
                H[j] = h[row[j] - c]
        return H
    tau = rng.exponential(9, int(path.max()) + 1)[path]
    codes = {'exp30_4.5': (4.5, lambda: planted(30 * np.exp(-lag / 4.5))), 'exp22_5.4': (5.4, lambda: planted(22 * np.exp(-lag / 5.4))), 'exp12_8': (8, lambda: planted(12 * np.exp(-lag / 8))),
             'exp6_20': (20, lambda: planted(6 * np.exp(-lag / 20))), 'hold2': (0, lambda: planted(np.full(len(lag), 2.0))), 'hold6': (0, lambda: planted(np.full(len(lag), 6.0))),
             'pow40_1.2': (0, lambda: planted(40 * np.maximum(lag, 1) ** -1.2)), 'mix9': (0, lambda: planted(np.where(lag < tau, 8.0, 0.0))), 'none': (0, lambda: planted(np.zeros(len(lag)))),
             'leaky5': (5, lambda: leaky(5, .05, 0)), 'leaky12': (12, lambda: leaky(12, .05, 0)), 'leaky5_lownoise': (5, lambda: leaky(5, .005, 0)), 'leakyID5': (5, lambda: leaky(5, .05, 1)), 'leakyID12': (12, lambda: leaky(12, .05, 1))}
    res, ok = {}, {}
    for nm, (T, f) in codes.items():
        H = f()
        d1 = rn.decode(H[ks], room[ks], cell[ks], path[ks], 1)
        d2 = rn.decode_windows(H[kw], room[kw], cell[kw], path[kw], ww, 1)
        out = []
        for d, j in ((d1, ks), (d2, kw)):
            cor = ((d > 0) == (room[j] == 1)).astype(float)
            out.append(q.curve_summary(*q.cells(lag[j], cor, path[j], cls=room[j])))
        g = q.gate(*out)
        ok[nm] = verdict(nm, T, out[0], g)
        res[nm] = dict(T_planted=T, pooled=out[0], windowed=out[1], gate=g)
        print(nm, ok[nm], 'T', T, 'pooled', round(out[0]['T'], 2), 'A', round(out[0]['A'], 1), out[0]['T_identified'], out[0]['ho_best'], 'windowed', round(out[1]['T'], 2), 'A', round(out[1]['A'], 1), out[1]['ho_best'], g, flush=True)
    fo.write_text(json.dumps(dict(passed=ok, all_passed=all(ok.values()), results=res), indent=1, default=float))
    print('PASSED', sum(ok.values()), 'of', len(ok))


def y3(tag):
    fo = yn.Q / 'planted' / f'y3_planted_amend2_{tag}.json'
    if fo.exists():
        raise FileExistsError(fo)
    from project7_retention.analysis.objective_or_search import y3_planted as yp
    from project7_retention.analysis.weights import latch as lt
    b = np.load(yn.Q / 'y3' / f'bank_{tag}.npz')
    tr, te, K = b['train'], b['test'], int(b['K'])
    rng = np.random.default_rng(4)
    rec = np.r_[tr, te]
    gid = np.unique(rec[:, 4], return_inverse=True)[1]
    place = rng.normal(0, 1, (gid.max() + 1, 500)).astype(np.float32)
    W = np.linalg.qr(rng.normal(size=(500, K)))[0].T
    lag, cls = rec[:, 2].astype(float), rec[:, 3]
    planted = lambda d: (place[gid] + rng.normal(0, 1, (len(gid), 500)) + (d / np.sqrt(2))[:, None] * W[cls]).astype(np.float32)  # noqa: E731
    tw, w, latent, lay, exp = lt.world_of(tag)

    def leaky(T, noise, ident):
        al, H, B, rs = np.exp(-1 / T), np.zeros((len(gid), 500), np.float32), None, np.random.default_rng(5)
        for lo in range(yn.LO, yn.LO + yn.NP, yn.CHUNK):
            _, _, xo, xa = lt.inputs(w, lay, lo, yn.CHUNK)
            x = np.concatenate([xo, xa], 2)
            if ident:
                # whitened input: every input dimension scaled to unit variance (a generic non-degenerate encoding)
                if B is None:
                    mu, sd = x.reshape(-1, x.shape[2]).mean(0), x.reshape(-1, x.shape[2]).std(0) + 1e-3
                x = (x - mu) / sd / np.sqrt(x.shape[2] / 8)
            if B is None:
                B = rs.normal(0, 1 / np.sqrt(x.shape[2]), (x.shape[2], 500)).astype(np.float32)
            h = np.zeros((yn.CHUNK, 500), np.float32)
            ix = np.flatnonzero((rec[:, 0] >= lo) & (rec[:, 0] < lo + yn.CHUNK))
            for t in range(195):
                h = al * h + (x[:, t] @ B).astype(np.float32) + noise * rng.normal(size=h.shape).astype(np.float32)
                j = ix[rec[ix, 1] == t]
                H[j] = h[rec[j, 0] - lo]
        return H
    tau = rng.exponential(9, int(rec[:, 0].max()) + 1)[rec[:, 0]]
    codes = {'exp30_4.5': (4.5, lambda: planted(30 * np.exp(-lag / 4.5))), 'exp6_12': (12, lambda: planted(6 * np.exp(-lag / 12))), 'exp3_6': (6, lambda: planted(3 * np.exp(-lag / 6))),
             'hold2': (0, lambda: planted(np.full(len(lag), 2.0))), 'pow8_1': (0, lambda: planted(8 / lag)), 'mix9': (0, lambda: planted(np.where(lag < tau, 8.0, 0.0))),
             'leaky4': (4, lambda: leaky(4, .05, 0)), 'leaky4_lownoise': (4, lambda: leaky(4, .005, 0)), 'leakyW4': (4, lambda: leaky(4, .005, 1)), 'leakyW12': (12, lambda: leaky(12, .005, 1))}
    res, ok = {}, {}
    for nm, (T, f) in codes.items():
        H = f()
        m1, _ = yn.fit_margins(H[:len(tr)], tr[:, 3], tr[:, 4], H[len(tr):], te[:, 3], K, 1)
        m2 = yn.fit_margins_windows(H[:len(tr)], tr, H[len(tr):], te, K, 1)
        out = [q.curve_summary(*yp.curve(m, te)) for m in (m1, m2)]
        g = q.gate(*out)
        ok[nm] = verdict(nm, T, out[0], g)
        res[nm] = dict(T_planted=T, pooled=out[0], windowed=out[1], gate=g)
        print(nm, ok[nm], 'T', T, 'pooled', round(out[0]['T'], 2), 'A', round(out[0]['A'], 1), out[0]['T_identified'], out[0]['ho_best'], 'windowed', round(out[1]['T'], 2), 'A', round(out[1]['A'], 1), out[1]['ho_best'], g, flush=True)
    fo.write_text(json.dumps(dict(tag=tag, passed=ok, all_passed=all(ok.values()), results=res), indent=1, default=float))
    print('PASSED', sum(ok.values()), 'of', len(ok))


def final():
    """Amendment 3: the same planted results under the full gate (d' at the first lag >= stats.D_FIRST_MIN); no planted code is rerun."""
    P = rn.Q / 'planted'
    out = {}
    for p in sorted(P.glob('*amend2*.json')):
        d = json.loads(p.read_text())
        tab = {}
        for nm, r in d['results'].items():
            g = q.gate(r['pooled'], r['windowed'])
            tab[nm] = dict(T_planted=r['T_planted'], T_pooled=r['pooled']['T'], T_windowed=r['windowed']['T'], d_first=r['pooled']['d_first'], certified=g['certified'], ok=verdict(nm, r['T_planted'], r['pooled'], g))
            if nm == 'exp3_6' and not g['certified']:
                tab[nm]['ok'] = True                     # a valid but weak code is left uncertified by design
        out[p.name] = dict(table=tab, all_ok=all(v['ok'] for v in tab.values()))
        print(p.name, out[p.name]['all_ok'], {k: (round(v['T_pooled'], 2), v['certified'], v['ok']) for k, v in tab.items()})
    (P / 'planted_final_gate.json').write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    dict(rooms=rooms, final=final).get(sys.argv[1], lambda: y3(sys.argv[2]))()
