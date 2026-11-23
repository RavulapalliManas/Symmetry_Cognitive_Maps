#!/usr/bin/env python3
"""Oracle value of the latent by prediction horizon (parent, prediction-horizon intervention, 22 Nov 2026), computed
before the registration as an input to its prediction. Per world (latch.world_of) and horizon k, on held-out paths
1,400-1,799 (latch.inputs; random-walk oracle), with latch.oracle_predictions_O(horizon = k, n_anchor = 200 - k) and
latch's twin map (class_shift) and predicted observation O, over multi-class steps with lag_discriminating >= 1:
  V      latch's value_V: the mean over the k horizons and the predicted columns of (q - q_reset)^2 (the training loss
         is a mean over the k rollout steps, so V is the per-step stake of the latent in the loss)
  dqq    the sum over the k horizons and columns of (q_twin - q)^2 (latch's dqq), and its p90
  frac   the fraction of those steps with V > 1e-12; required lag median and p90 (lag at steps with V > 1e-12)
CLI: horizon_value.py --tags T ... --ks 1 5 20 --out FILE.json
Peak memory: 20-path chunks: beliefs 2 x 20 x 200 x N x 8 bytes (N <= 1,570: 100 MB), rollouts 3 x 20 x 199 x 20 x D x 8
bytes (D <= 160: 300 MB): under 1.0 GB.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

START, N_PATHS, CHUNK, T1 = 1400, 400, 20, 200


def world_k(tag, k):
    from project7_retention.analysis.weights import latch as L
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import oracle
    tw, w, latent, lay, exp = L.world_of(tag)
    probs = RandomWalk().p[:w.A]
    Lt = w.latents[latent]
    label, base = Lt.label.astype(np.int64), Lt.base.astype(np.int64)
    multi, perm, O = L.multi_class(label, base), L.class_shift(label, base), L.predicted_O(w, lay)
    A = T1 - k
    Vs, Ds, lags = [], [], []
    for lo in range(START, START + N_PATHS, CHUNK):
        st, obs, _, _ = L.inputs(w, lay, lo, CHUNK)
        S = st[:, :T1].astype(np.int64)
        res = oracle.run(w, probs, S, obs, latents=[latent], ks=(1,))[latent]
        lag = res['lag_discriminating'][:, :A].astype(int)
        q, q_reset, q_twin = L.oracle_predictions_O(w, probs, S, obs, perm, O, latent, horizon=k, n_anchor=A)
        V = ((q - q_reset) ** 2).mean((2, 3))
        D = ((q_twin - q) ** 2).sum((2, 3))
        sel = multi[S[:, :A]] & (lag >= 1)
        Vs.append(V[sel]); Ds.append(D[sel]); lags.append(lag[sel])
        del q, q_reset, q_twin, res
    V, D, lag = map(np.concatenate, (Vs, Ds, lags))
    pos = V > 1e-12
    return dict(tag=tag, k=k, latent=latent, steps=int(len(V)), V_mean=float(V.mean()), V_p90=float(np.percentile(V, 90)),
                frac_V_pos=float(pos.mean()), dqq_mean=float(D.mean()), dqq_p90=float(np.percentile(D, 90)),
                required_median=float(np.median(lag[pos])) if pos.any() else None,
                required_p90=float(np.percentile(lag[pos], 90)) if pos.any() else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', nargs='+', required=True)
    ap.add_argument('--ks', type=int, nargs='+', required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    rows = []
    for t in a.tags:
        for k in a.ks:
            t0 = time.time()
            r = world_k(t, k)
            r['seconds'] = round(time.time() - t0, 1)
            rows.append(r)
            print(json.dumps(r), flush=True)
    with open(a.out, 'x') as f:
        json.dump(dict(label='oracle value by prediction horizon (input to the T_horizon registration)', rows=rows), f, indent=1)


if __name__ == '__main__':
    main()
