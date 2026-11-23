#!/usr/bin/env python3
"""Real-world check of the estimator at k = 1 against an exact per-anchor computation (exploratory, 22 Nov 2026).

For a world whose only target channel is a noise-free vision table (rooms_translation, compartments_full, cue_delay_10,
cue_delay_20), the next observation is a deterministic function g(s') of the next state. The exact I(L_t; g(S_{t+1}) |
H_t, X) then follows from the joint J(c, g) = sum_{s' with g(s') = g} alpha_c(s'), where alpha_c is the class-c part of the
filter belief b_t propagated one step with the efference likelihood and multiplied by the heading likelihood at t + 1.
It uses oracle._likelihood and the filter loop of predinfo, not the two-pass bookkeeping or the target likelihood of
predinfo.pmi, so it checks them on the real world, stochastic transitions included (A3).
Output: the mean exact I, the mean pointwise value of predinfo.pmi on the same anchors, and the paired difference with its
standard error over anchors (paths are independent; the SE uses per-path means).
Peak memory: m x K x N x 8 bytes per step, 20 x 5 x 400 x 8 = 3 MB, plus the world.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import json  # noqa: E402
import socket  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from project7_retention.analysis.info import predinfo as pi  # noqa: E402

LO, CHUNK = 1400, 20


def exact_k1(world, probs, S, obs, latent, target, cond):
    """(m, T - 1) exact I(L_t; g(S_{t+1}) | H_t, X) in bits for a noise-free table target channel."""
    from project7_retention.pomdp import oracle
    ch = world.channels[target]
    if getattr(ch, 'sigma', None) != 0:
        raise ValueError('the exact check needs a noise-free table channel')
    m, T = S.shape
    N, A = world.N, world.A
    probs = np.ascontiguousarray(np.broadcast_to(np.asarray(probs, float), (N, A)))
    PT = world.policy_matrix(probs).T.tocsr()
    TT = [Ta.T.tocsr() for Ta in world.transition]
    tab = oracle._tables(world.latents[latent])
    label, K = tab['label'], world.latents[latent].K
    hist = [world.channels[c] for c in sorted(world.channels) if c in obs]
    cd = [world.channels[c] for c in cond]
    achans = [world.action_channels[c] for c in sorted(world.action_channels) if c in obs]
    G = ch._row_id.max() + 1
    onehot = np.zeros((N, G))
    onehot[np.arange(N), ch._row_id] = 1.0
    cls = (label[None, :] == np.arange(K)[:, None]).astype(float)         # (K, N)
    out = np.zeros((m, T - 1))
    sl = slice(0, m)
    pred = np.broadcast_to(world.start, (m, N))
    for t in range(T - 1):
        b = pred * oracle._likelihood(hist, obs, sl, t, (m, N))
        b /= b.sum(1, keepdims=True)
        la = oracle._likelihood(achans, obs, sl, t, (m, A)) if achans else None
        X = (b[:, None, :] * cls[None]).reshape(m * K, N)
        la_rows = None if la is None else np.repeat(la, K, axis=0)
        keep = X.sum(1) > 0                                               # a class with no mass has no row to propagate
        Y = np.zeros((m * K, N))
        Y[keep] = pi._unnormalised_predict(TT, PT, probs, X[keep], None if la_rows is None else la_rows[keep])
        Y = Y.reshape(m, K, N)
        if cd:
            Y = Y * oracle._likelihood(cd, obs, sl, t + 1, (m, N))[:, None, :]
        J = Y @ onehot                                                    # (m, K, G)
        J /= J.sum((1, 2), keepdims=True)
        pc, pg = J.sum(2, keepdims=True), J.sum(1, keepdims=True)
        with np.errstate(divide='ignore', invalid='ignore'):
            term = np.where(J > 0, J * np.log2(J / (pc * pg)), 0.0)
        out[:, t] = term.sum((1, 2))
        pred = oracle._predict(TT, PT, probs, b, la)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--tag', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-paths', type=int, default=200)
    a = ap.parse_args(argv)
    from project7_retention.analysis.weights import m6_ideal
    m6_ideal.patch()
    from project7_retention.analysis.weights import latch as lt
    from project7_retention.policies import RandomWalk
    fo = Path(a.out) / f'predinfo_exact_check_{a.tag}.json'
    if fo.exists():
        raise FileExistsError(fo)
    tw, w, latent, lay, exp = lt.world_of(a.tag)
    probs = RandomWalk().p[:w.A]
    targets = [c.name for c in lay.obs if c.predicted]
    cond = ['hd'] if 'hd' in w.channels else []
    ex, pm = [], []
    for lo in range(LO, LO + a.n_paths, CHUNK):
        st, obs, _, _ = lt.inputs(w, lay, lo, CHUNK)
        S = st[:, :lt.T1].astype(np.int64)
        e = exact_k1(w, probs, S, obs, latent, targets[0], cond)
        p = pi.pmi(w, probs, S, obs, latent, targets, cond, ks=(1,), chunk=CHUNK)['pmi'][1][:, :-1]
        ex.append(e)
        pm.append(p)
    ex, pm = np.concatenate(ex), np.concatenate(pm)
    ok = ~np.isnan(pm)
    d = np.where(ok, pm - ex, 0).sum(1) / ok.sum(1)            # per-path mean difference
    doc = dict(tag=a.tag, targets=targets, conditions=cond, n_paths=len(ex), n_anchors=int(ok.sum()),
               mean_exact_bits=float(ex[ok].mean()), mean_estimator_bits=float(pm[ok].mean()),
               paired_diff_bits=float(d.mean()), paired_diff_se_bits=float(d.std(ddof=1) / np.sqrt(len(d))),
               max_abs_exact_minus_estimator_mean_per_path=float(np.abs(d).max()), host=socket.gethostname(),
               frac_anchors_exact_gt_0=float((ex[ok] > 1e-12).mean()))
    with open(fo, 'x') as f:
        json.dump(doc, f, indent=1)
    print(json.dumps(doc), flush=True)


if __name__ == '__main__':
    main()
