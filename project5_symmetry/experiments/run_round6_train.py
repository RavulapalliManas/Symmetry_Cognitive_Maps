#!/usr/bin/env python3
"""Round 6 training (program/round6_review/DESIGN_round6_20261006.md): payoff titration and the k = 1 door test.

Round 5's trainer (experiments/run_round5_train.py) with a different arm table; nothing else changes.
Ensemble 1 (k = 5; translation, j3_comp settings and initial weights, seeds 20-25):
  base_tr                     w = 0, p = 0       (prediction only)
  sp_peq, sp_10, sp_68, sp_338   w = 1, p = r                                 sparse: rare full-size reports
  dn_peq, dn_10, dn_68, dn_338   w = r, p = 1                                 dense: small reports on every room step
  r = 2.37e-5, 2.37e-4, 1.6e-3, 8e-3 (1, 10, 67.5 and 337.5 times P_EQ; 8e-3 is round 5's room_p008 exactly)
  Sparse and dense arms of one level have the same expected room loss, E[room_loss] = w * p * mean ce.
  P_EQ = 2.37e-5 = report rate whose loss payoff per knowable step equals prediction's (analysis/payoff_ratio.py).
Ensemble 2 (k = 1, separate process; one k per vmap graph): k1_base, w = 0, p = 0. run_round3_train.K is set to 1
before any network is built, so the core, the rollout noise, the anchors and the metadata all use k = 1. The initial
weights are drawn with the same seed as j3_comp (tested: equal to the k = 5 initial weights).
Peak memory: as round 5 (S = 54 on the GPU is estimated at < 18 GB of 48 GB; CPU smoke < 1 GB at S <= 9, B = 2).
"""
from __future__ import annotations

import argparse

from project5_symmetry.experiments import run_round3_train as r3
from project5_symmetry.experiments import run_round5_train as r5

P_EQ = 2.37e-5
LEVELS = {'peq': 2.37e-5, '10': 2.37e-4, '68': 1.6e-3, '338': 8e-3}
ROOM = r5.ROOM
ARMS = {'base_tr': dict(ROOM, room_weight=0.0, room_p=0.0, k=5)}
for name, r in LEVELS.items():
    ARMS[f'sp_{name}'] = dict(ROOM, room_weight=1.0, room_p=r, k=5)
    ARMS[f'dn_{name}'] = dict(ROOM, room_weight=r, room_p=1.0, k=5)
ARMS['k1_base'] = dict(ROOM, room_weight=0.0, room_p=0.0, k=1)

_r5_meta_for = r5.meta_for


def meta_for(arm, seed, B, Tlen, n_steps, runner):
    return _r5_meta_for(arm, seed, B, Tlen, n_steps, 'round6_gpu_vmap') | {'round': 6, 'k': r3.K}


def configure(arms):
    """Point round 5's trainer at the round 6 arm table and set the rollout horizon of this process."""
    ks = {ARMS[a]['k'] for a in arms}
    if len(ks) != 1:
        raise ValueError(f'one k per ensemble, got {ks}')
    r3.K = ks.pop()
    r5.ARMS = ARMS
    r5.meta_for = meta_for


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ensemble', nargs='+', required=True, help='arm:lo-hi ...')
    ap.add_argument('--out', required=True)
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--n-steps', type=int, default=80_000)
    ap.add_argument('--n-paths', type=int, default=None)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--log-every', type=int, default=40)
    ap.add_argument('--compile', default='none', choices=['default', 'none'])
    a = ap.parse_args()
    configure([it.partition(':')[0] for it in a.ensemble])
    r5.train_ensemble(a)


if __name__ == '__main__':
    main()
