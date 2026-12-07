#!/usr/bin/env python3
"""Workstream Q, planted checks for the loss-weight worlds' decoder (before any trained network is scored). H = alias-group code + unit noise +
class vectors (orthonormal, scaled so that the distance of two classes is d'(lag)). Codes and bars as rooms_planted; leaky4: the world's real
inputs through a leaky integrator. Pairwise accuracy of the 4-class decoder -> d' = 2 z. Peak memory as y3_net."""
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
from project7_retention.analysis.objective_or_search import stats as q  # noqa: E402
from project7_retention.analysis.objective_or_search import y3_net as yn  # noqa: E402
from project7_retention.analysis.objective_or_search.rooms_planted import BARS  # noqa: E402


def curve(marg, te):
    """Lag cells of the pairwise accuracy (three margins per state; n = states)."""
    ok = np.isfinite(marg).all(1)
    m, t = marg[ok], te[ok]
    return q.cells(t[:, 2], (m > 0).mean(1) + 0.5 * (m == 0).mean(1), t[:, 0], lag_max=yn.LAG_MAX)


def main():
    tag = sys.argv[1]
    fo = yn.Q / 'planted' / f'y3_planted_{tag}.json'
    if fo.exists():
        raise FileExistsError(fo)
    b = np.load(yn.Q / 'y3' / f'bank_{tag}.npz')
    tr, te, K = b['train'], b['test'], int(b['K'])
    rng = np.random.default_rng(4)
    gid = np.unique(np.r_[tr[:, 4], te[:, 4]], return_inverse=True)[1]
    place = rng.normal(0, 1, (gid.max() + 1, 500)).astype(np.float32)
    W = np.linalg.qr(rng.normal(size=(500, K)))[0].T
    lag, cls = np.r_[tr[:, 2], te[:, 2]].astype(float), np.r_[tr[:, 3], te[:, 3]]

    def planted(d):
        return (place[gid] + rng.normal(0, 1, (len(gid), 500)) + (d / np.sqrt(2))[:, None] * W[cls]).astype(np.float32)

    def leaky(T, noise=0.05):
        from project7_retention.analysis.weights import latch as lt
        tw, w, latent, lay, exp = lt.world_of(tag)
        al, rec, H, B = np.exp(-1 / T), np.r_[tr, te], np.zeros((len(gid), 500), np.float32), None
        for lo in range(yn.LO, yn.LO + yn.NP, yn.CHUNK):
            _, _, xo, xa = lt.inputs(w, lay, lo, yn.CHUNK)
            x = np.concatenate([xo, xa], 2)
            if B is None:
                B = np.random.default_rng(5).normal(0, 1 / np.sqrt(x.shape[2]), (x.shape[2], 500)).astype(np.float32)
            h = np.zeros((yn.CHUNK, 500), np.float32)
            ix = np.flatnonzero((rec[:, 0] >= lo) & (rec[:, 0] < lo + yn.CHUNK))
            for t in range(195):
                h = al * h + x[:, t] @ B + noise * rng.normal(size=h.shape).astype(np.float32)
                k = ix[rec[ix, 1] == t]
                H[k] = h[rec[k, 0] - lo]
        return H
    pm = int(max(tr[:, 0].max(), te[:, 0].max())) + 1
    tau = rng.exponential(9, pm)[np.r_[tr[:, 0], te[:, 0]]]
    codes = {'exp30_4.5': lambda: planted(30 * np.exp(-lag / 4.5)), 'exp6_12': lambda: planted(6 * np.exp(-lag / 12)), 'exp3_6': lambda: planted(3 * np.exp(-lag / 6)),
             'hold2': lambda: planted(np.full(len(lag), 2.0)), 'pow8_1': lambda: planted(8 / lag), 'mix9': lambda: planted(np.where(lag < tau, 8.0, 0.0)),
             'none': lambda: planted(np.zeros(len(lag))), 'leaky4': lambda: leaky(4.0)}
    res, ok = {}, {}
    for nm, f in codes.items():
        t0 = time.time()
        H = f()
        marg, ntr = yn.fit_margins(H[:len(tr)], tr[:, 3], tr[:, 4], H[len(tr):], te[:, 3], K, 1)
        del H
        L, n, k = curve(marg, te)
        r = q.curve_summary(L, n, k)
        r['gauss'] = q.gauss_check(te[:, 2], marg[:, 0], (marg[:, 0] > 0).astype(float), edges=((1, 4), (5, 8), (9, 16), (17, 40)))
        r['acc'] = dict(zip(L.astype(int).tolist(), (k / n).round(4).tolist())); r['sec'] = round(time.time() - t0); r['n_train'] = ntr
        res[nm] = r
        if nm.startswith('exp'):
            A, T = map(float, nm[3:].split('_'))
            ok[nm] = bool(1 / BARS['T_ratio'] < r['T'] / T < BARS['T_ratio'] and abs(np.log(r['A'] / A)) < BARS['A_log'] and r['ho_best'] == 'probit_exp')
        elif nm == 'hold2':
            ok[nm] = bool((not r['T_identified']) or r['T_lo'] > BARS['hold_lo'])
        elif nm.startswith('pow'):
            ok[nm] = r['ho_best'] == 'probit_pow'
        elif nm == 'mix9':
            ok[nm] = bool(r['ho_best'] == 'acc_exp' or any(g['exkurt'] < -0.7 for g in r['gauss']))
        elif nm == 'none':
            ok[nm] = bool(BARS['floor'][0] < np.average(k / n, weights=n) < BARS['floor'][1])
        else:
            ok[nm] = bool(1 / BARS['leaky_T_ratio'] < r['T'] / float(nm[5:]) < BARS['leaky_T_ratio'] or r['ho_best'] != 'probit_exp')
        print(nm, ok[nm], {x_: (round(v, 3) if isinstance(v, float) else v) for x_, v in r.items() if x_ not in ('acc', 'gauss')}, flush=True)
    fo.write_text(json.dumps(dict(bars=BARS, tag=tag, passed=ok, all_passed=all(ok.values()), results=res), indent=1, default=float))
    print('PASSED', sum(ok.values()), 'of', len(ok))


if __name__ == '__main__':
    main()
