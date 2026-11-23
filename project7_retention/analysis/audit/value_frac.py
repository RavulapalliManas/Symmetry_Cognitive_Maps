#!/usr/bin/env python3
"""Per-world value frequency (parent, ledger "Test 3 scored", 22 Nov 2026): how often the registered latent changes the
oracle's 5-step predicted observations.

V_k(t) = pomdp/oracle.py value[k]: the squared difference between the predictive means of the next k observations under
the belief and under the belief reset on the latent (w = p_t L_t), averaged over k and the predicted channels (the
excess squared-error loss of a predictor that forgets the latent). The registered "value" predictor of the timing tests
is the mean of V_1 over steps (oracle V1); the oracle V5 is the mean of V_5.
Per world, over the steps t < T - 5 of held-out paths (bridge.paths, HELDOUT_STREAM, random walk WALK as the oracle's
policy model, the training world of the world's networks, latent repchange.EXP_LATENTS[exp] without its grouping):
  frac5      fraction of steps with V_5(t) > 1e-12 (VALUE_EPS)             <- the new predictor
  mag5       mean of V_5 over the steps with V_5 > 1e-12 (conditional magnitude); mean5 = frac5 x mag5
  frac5_multi the same fraction over steps in an alias group with two or more classes
  mean1, mean5, frac1 beside them; mean1 is checked against the stored oracle V1 (other paths: sampling difference)
Paths: Y3, Y3b2, A1, A2, A3: 500 x 200; S2: 200 x 1,000 (the stored oracle settings). Batches of 25 paths.
CLI: value_frac.py --manifest M --experiments Y3 Y3b2 --out FILE.jsonl     (one row per world; resumes)
Peak memory: one batch of observations (25 x 1,001 x 147 x 8 bytes = 29 MB) and the oracle's chunked beliefs
(pomdp.lagged.chunk_for; 12 arrays of chunk x N x 8 bytes, chunk x N <= 3.1 M): under 0.8 GB.
"""
from __future__ import annotations

import argparse
import csv
import json
import resource
import time
from pathlib import Path

import numpy as np

from project7_retention.analysis.audit import repchange as rc
from project7_retention.analysis.audit import timing as tm

EPS = 1e-12
SIZE = dict(Y3=(500, 200), Y3b2=(500, 200), S2=(200, 1000), A1=(500, 200), A2=(500, 200), A3=(500, 200))
BATCH = 25


def world_row(exp, wname, run):
    from project7_retention.pomdp import oracle
    from project7_retention.pomdp.calibrate import WALK
    from project7_retention.pomdp.lagged import chunk_for
    from project7_retention.training import bridge
    _, _, cfg = rc.load_core(Path(run), 0)
    world = rc.cached_world(exp, cfg, Path('.'))
    lat = rc.EXP_LATENTS[exp][0].split(':')[0]
    L = world.latents[lat]
    size = np.bincount(np.asarray(L.base))
    n, T = SIZE[exp]
    TR = T - 5
    v1, v5, multi = [], [], []
    for b, lo in enumerate(range(0, n, BATCH)):
        m = min(BATCH, n - lo)
        st, ac = bridge.paths(world, m, T, (bridge.HELDOUT_STREAM,), start=lo)
        obs = world.observe(st, ac, bridge.HELDOUT_STREAM, batch=b)
        r = oracle.run(world, WALK, st, obs, latents=[lat], ks=(1, 5), chunk=chunk_for(world.N))[lat]
        v1.append(np.asarray(r['value'][1], float)[:, :TR].ravel())
        v5.append(np.asarray(r['value'][5], float)[:, :TR].ravel())
        multi.append((size[np.asarray(L.base)[st[:, :TR]]] >= 2).ravel())
        del r, obs
    v1, v5, multi = np.concatenate(v1), np.concatenate(v5), np.concatenate(multi)
    pos = v5 > EPS
    stored = tm.predictors().get(wname, {}).get('value')
    return dict(experiment=exp, world=wname, latent=lat, n_paths=n, T=T, steps=int(len(v5)),
                frac5=float(pos.mean()), mag5=float(v5[pos].mean()) if pos.any() else 0.0, mean5=float(v5.mean()),
                frac5_multi=float(pos[multi].mean()) if multi.any() else float('nan'), multi_fraction=float(multi.mean()),
                frac1=float((v1 > EPS).mean()), mean1=float(v1.mean()), stored_V1=stored,
                mean1_over_stored=(float(v1.mean()) / stored) if stored else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--experiments', nargs='+', required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    P = tm.predictors()
    rows = [r for r in csv.DictReader(open(a.manifest)) if r['experiment'] in a.experiments and r['complete'] == 'True'
            and r['registered_seed'] == 'True' and P.get(r['world'], {}).get('delay') is not None
            and r['figure'] in ('fig4', 'fig6')]
    first = {}
    for r in sorted(rows, key=lambda r: int(r['seed'])):
        first.setdefault((r['experiment'], r['world']), r['run'])
    done = {json.loads(l)['world'] for l in open(a.out)} if a.out.exists() else set()
    for (exp, w), run in sorted(first.items()):
        if w in done:
            continue
        t0 = time.time()
        res = world_row(exp, w, run)
        res['seconds'] = round(time.time() - t0, 1)
        res['peak_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
        with open(a.out, 'a') as f:
            f.write(json.dumps(res, default=float) + '\n')


if __name__ == '__main__':
    main()
