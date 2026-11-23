#!/usr/bin/env python3
"""Cue-payoff pairs that the L4 training loss can link, per cue-lag and payoff world (question (b)).

Training (code of record, workspace_extra_20261121/l4/code and code_v2): each update draws B = 8 fresh paths of
T = 200 actions from the online stream (bridge.online_batch -> bridge.paths(world, B, T, (ONLINE_STREAM, seed, b)));
every path starts from a fresh hidden state (draw_noise per update); BPTT runs over the whole path (trunc = T = 200;
Architectures._forward_main_trajectory detaches only at t % trunc == 0, t > 0, never inside 200 steps). Anchors: 32
of the T - k = 195 positions per path; from anchor t the rollout predicts views t + 1 .. t + k (k = 5) with zeroed
observations, so the payoff view at t0 + L (cue at t0) is a target only of anchors t0 + L - 5 .. t0 + L - 1 with
t <= 194, and a cue can reach it only from anchors t >= t0.

This script draws the training paths of network seed 20 (batches 0 .. n_batches - 1, the real keys), finds every cue
step (timer j = 0) and counts, per world: cue events per path; the share whose payoff view lies in the path's
targets (t0 + L <= 199); the expected number of those linked by the 32 sampled anchors (1 - C(195 - m, 32) /
C(195, 32), m = admissible anchors); and the gradient path length from cue input to payoff prediction (L steps).

Peak memory, stated before the run: the largest world (L = 32, 22,340 states; lifted tables N x 147 x 8 B = 26 MB,
two copies while lifting) plus 2,000 paths x 201 x 8 B (3 MB); python and imports 300 MB. Bound: 0.6 GB.
CLI: window_exposure.py --predictions project7_retention/predictions/L4.json --n-batches 250 --out FILE.json
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
from math import comb  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

T, K, ANCHORS, B = 200, 5, 32, 8
TAGS = ['l4_cue_lag_refractory_L%d' % L for L in (2, 4, 8, 16, 32)] + ['l4_payoff_views_v%d' % v for v in (2, 4, 8, 16)]


def admissible_anchors(t0, L, T=T, k=K):
    """Anchors whose rollout predicts the payoff view at t0 + L and that have seen the cue at t0."""
    lo, hi = max(t0, t0 + L - k), min(t0 + L - 1, T - k - 1)
    return max(0, hi - lo + 1)


def p_linked(m, T=T, k=K, a=ANCHORS):
    n = T - k
    return 0.0 if m <= 0 else 1.0 - comb(n - m, a) / comb(n, a)


def cue_steps(timer_j):
    """(path, step) of every cue: timer j = 0 at a step (states of steps 0 .. T)."""
    return np.argwhere(timer_j == 0)


def exposure(world, n_batches, seed=20):
    from project7_retention.training import bridge
    L = int(world.params['lagged']['L'])
    j = world.latents['timer'].label - 1
    n_paths, cues, in_path, linked = 0, 0, 0, 0.0
    for b in range(n_batches):
        st, _ = bridge.paths(world, B, T, (bridge.ONLINE_STREAM, seed, b))
        n_paths += len(st)
        for p, t0 in cue_steps(j[st]):
            cues += 1
            m = admissible_anchors(int(t0), L)
            if t0 + L <= T - 1:
                in_path += 1
            linked += p_linked(m)
    return dict(L=L, n_paths=n_paths, cues=cues, cues_per_path=cues / n_paths, payoff_in_targets=in_path,
                share_in_targets=in_path / cues if cues else np.nan, linked_expected=linked,
                linked_per_update=linked / n_paths * B, gradient_steps_cue_to_payoff=L, bptt_window=T,
                exceeds_window=L > T)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--predictions', default='project7_retention/predictions/L4.json')
    ap.add_argument('--n-batches', type=int, default=250)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    from project7_retention.training import bridge
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    res = {}
    for t in TAGS:
        w = bridge.worlds_from_predictions(a.predictions, [t])[t]
        res[t] = exposure(w, a.n_batches)
        print(t, res[t], flush=True)
        del w
    res['_meta'] = dict(T=T, k=K, anchors=ANCHORS, batch=B, seed=20, n_batches=a.n_batches,
                        peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    with open(out, 'x') as f:
        json.dump(res, f, indent=1)


if __name__ == '__main__':
    main()
