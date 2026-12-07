#!/usr/bin/env python3
"""P1, addition: does the two-clock dissociation separate the trained networks from codes that are only a decaying trace of the
input? Every code runs through side_retention's eligibility, estimator and two-clock split (frozen.json, P1_clocks).

usage: p1_clocks.py calibrate | run --code CODE --seeds 20 21 ...   One file per (code, seed), never overwritten.
Peak memory: the two sets at most 2 x 17 x 3,000 x 652 x 4 B = 266 MB, forward of 100 paths 40 MB, null codes 200 MB, fold
copies 330 MB, torch 350 MB; bound 1.5 GB.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project7_retention.analysis.symmetry_followup import common as C  # noqa: E402

import argparse  # noqa: E402
import os  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

OUT = C.P / 'p1_clocks'
CODES = ('trained', 'step0', 'leaky', 'window5', 'window10', 'window15', 'window20', 'esn0.9', 'esn0.99')
TARGET = 16.6830            # median half_side_discriminating_all of the trained networks (NUMBER_MAP.md, r2 record)
GRID = (0.5, 0.6, 0.7, 0.75, 0.8, 0.84, 0.87, 0.9, 0.92, 0.94, 0.96, 0.98, 0.99)
D_IN, H = 152, 500


class Ref:
    """A code with the two members collect needs: k and _forward_main_trajectory(O, A)."""
    k = 5

    def __init__(self, code, seed, lam=None):
        import torch
        self.code, self.lam = code, lam
        g = torch.Generator().manual_seed(90000 + seed)
        self.W = torch.randn(H, D_IN, generator=g) / D_IN ** 0.5
        if code.startswith('window'):
            self.m = int(code[6:])
            self.Ws = [torch.randn(H, D_IN, generator=g) / D_IN ** 0.5 for _ in range(self.m)]
        if code.startswith('esn'):
            W = torch.randn(H, H, generator=g)
            self.Wr = W * (float(code[3:]) / float(np.abs(np.linalg.eigvals(W.numpy())).max()))

    def _forward_main_trajectory(self, O, A):
        import torch
        T = A.shape[1]
        X = torch.cat([O[:, :T], A], 2)
        B = X.shape[0]
        out = torch.zeros(B, T, H)
        if self.code.startswith('window'):
            for i, W in enumerate(self.Ws):
                out[:, i:] += X[:, :T - i] @ W.T
            return out
        h = torch.zeros(B, H)
        U = X @ self.W.T
        for t in range(T):
            h = self.lam * h + U[:, t] if self.code == 'leaky' else torch.tanh(h @ self.Wr.T + 0.1 * U[:, t])
            out[:, t] = h
        return out


def get_model(code, seed, lam=None):
    import torch
    from project5_symmetry.analysis import stage2_retention as s2
    if code in ('trained', 'step0'):
        ck = torch.load(C.tr_ckpt(seed, 80000 if code == 'trained' else 0), map_location='cpu', weights_only=False)
        assert int(ck['meta']['seed']) == seed
        return s2.model_from_checkpoint(ck, torch.device('cpu'))
    return Ref(code, seed, lam)


def collect(model, ds, seed, lo, hi, quota, tab, pose, rec, clocks):
    """side_retention.collect_side for the two ':all' sets only (same path order, same batches of 100 paths)."""
    import torch
    from project7_retention.analysis import side_retention as sr
    from project5_symmetry.analysis import stage2_retention as s2
    torch.manual_seed(seed)
    order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))[lo:hi]
    Ta = ds[0][1].shape[0]; T = Ta - model.k
    sets = {c: {k: [] for k in sr.FIELDS + tuple(clocks)} for c in clocks}
    filled = {c: np.zeros(len(s2.BINS), int) for c in clocks}
    with torch.no_grad():
        for b in range(0, len(order), 100):
            ids = [int(j) for j in order[b:b + 100]]
            items = [ds[j] for j in ids]
            O = torch.stack([it[0][:Ta] for it in items]); A = torch.stack([it[1] for it in items])
            Hb = model._forward_main_trajectory(O, A)[:, :T].numpy()
            for (obs, act, pos, hd), h, j in zip(items, Hb, ids):
                S = rec['state'][j].astype(int)
                p, hdn = pos.numpy().astype(int), hd.numpy().astype(int)
                if not np.array_equal(tab['sid'][p[:T, 0], p[:T, 1], hdn[:T]], S):
                    raise SystemExit('states differ from the oracle record')
                x = np.concatenate([obs.numpy()[:T], act.numpy()[:T]], 1)
                bound, Bc = rec['bound'][j], sr.ceiling(rec['post_ab'][j])
                lags = {c: rec[c][j].astype(int) for c in clocks}
                for c in clocks:
                    keep = sr.take(sr.eligible(tab, S, bound, lags[c], 'all'), lags[c], filled[c], quota)
                    f = sr.path_fields(tab, S, pose, bound, Bc, lags[c], keep, j, lags) | dict(H=h[keep], x=x[keep])
                    for k in sets[c]:
                        sets[c][k].append(f[k])
    return {n: {k: np.concatenate(v, 0) for k, v in d.items()} for n, d in sets.items()}


def setup():
    import torch
    import sklearn
    from project7_retention.analysis import side_retention as sr
    from project5_symmetry.analysis import stage2_retention as s2
    torch.set_num_threads(4); sklearn.set_config(working_memory=256)
    rec = dict(np.load(C.R2 / 'oracle_store_paths.npz'))
    world = sr.make_world()
    return sr.side_tables(world), world.pose, rec, s2.LazyTrajectoryDataset(str(C.STORE_TR))


def half(e, tab, seed, cache):
    from project7_retention.analysis import side_retention as sr
    from project5_symmetry.analysis import stage2_retention as s2
    rows, summ = sr.side_retention(e, tab, seed, {'net_logit': (e['H'], s2.logit)}, cache)
    return rows, summ


def stage_calibrate(a):
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / 'calibration.json'
    if f.exists():
        raise FileExistsError(f)
    tab, pose, rec, ds = setup()
    (OUT / 'cache').mkdir(exist_ok=True)
    res = {}
    for lam in GRID:
        hs = []
        for seed in (20, 21):
            e = collect(Ref('leaky', seed, lam), ds, seed, 5000, 10000, 1500, tab, pose, rec, ['lag_discriminating', 'lag_moved'])['lag_discriminating']
            _, summ = half(e, tab, seed, str(OUT / 'cache' / f'cal{seed}'))
            hs.append(summ['half_lag_net_logit'])
        res[lam] = hs
        print(lam, hs, flush=True)
    d = {l: abs(np.mean(h) - TARGET) if np.all(np.isfinite(h)) else np.inf for l, h in res.items()}
    best = min(d, key=d.get)
    f.write_text(json.dumps(dict(target=TARGET, grid={str(k): v for k, v in res.items()}, chosen=best), indent=1))
    print('chosen', best)


def stage_run(a):
    from project7_retention.analysis import side_retention as sr
    OUT.mkdir(parents=True, exist_ok=True)
    cdir = OUT / os.environ.get('P_CACHE', 'cache')          # one cache folder per process: one writer per file
    cdir.mkdir(exist_ok=True)
    lam = json.loads((OUT / 'calibration.json').read_text())['chosen'] if a.code == 'leaky' else None
    tab, pose, rec, ds = setup()
    for seed in a.seeds:
        f = OUT / f'{a.code}_s{seed}.json'
        if f.exists():
            continue
        t0 = time.time()
        sets = collect(get_model(a.code, seed, lam), ds, seed, 0, 5000, 3000, tab, pose, rec, ['lag_discriminating', 'lag_moved'])
        out = dict(code=a.code, seed=seed, lam=lam)
        e = sets.pop('lag_discriminating')
        cache = str(cdir / f's{seed}_d')
        rows, summ = half(e, tab, seed, cache)
        out['half_discriminating'] = summ['half_lag_net_logit']
        out['curve_discriminating'] = rows
        split, _ = sr.celltype_split(e, tab, seed, e['H'], cache)
        out['half_room_room'] = sr.split_half([r for r in split if r['decoder'] == 'room' and r['ctype'] == 'room'])[0]
        del e
        e = sets.pop('lag_moved')
        cache = str(cdir / f's{seed}_m')
        rows, summ = half(e, tab, seed, cache)
        out['half_moved'] = summ['half_lag_net_logit']
        out['curve_moved'] = rows
        split, _ = sr.twoclock_split(e, tab, seed, e['H'], cache)
        out['twoclock'] = split
        for kind in ('no_later_view', 'later_view'):
            out[f'half_{kind}'], out[f'last_{kind}'] = sr.split_half([r for r in split if r['kind'] == kind])
        out['seconds'] = time.time() - t0
        f.write_text(json.dumps(out, default=float))
        print(a.code, seed, {k: v for k, v in out.items() if not isinstance(v, list)}, flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='stage', required=True)
    sp.add_parser('calibrate')
    p = sp.add_parser('run'); p.add_argument('--code', choices=CODES, required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=list(range(20, 28)))
    a = ap.parse_args()
    dict(calibrate=stage_calibrate, run=stage_run)[a.stage](a)


if __name__ == '__main__':
    main()
