#!/usr/bin/env python3
"""Effective value of the Y3 cue distinction under each arm's loss (arms_registration_amendment1.json, 2026-11-22T17:32:05Z).

Per anchor of the oracle file: sum over horizons and output columns of w_c * dq_c^2, dq = value_dq = q_twin - q.
  original  w = 1, dq from the original oracle (latch/arms/orig/oracle_all_<tag>.npz)
  L         w = V3y train.py loss_norm_weights(world, layout, 'column_variance_sense', path_len) (loaded from the V3y file
            itself, so the weights are the training code's), dq from the original oracle (arm L does not change the world)
  E         w = 1, dq from arm E's own oracle (latch/arms/E/oracle_all_<tag>.npz; the gained target is in its dq)
Writes latch/arms/effective_value.csv (arm, world, weights summary, n_anchors, p90, mean).

usage: effective_value.py --arms DIR
Peak memory: loss_norm_weights encodes 2,000 paths x path_len x obs_dim float32 (200 x 150: 240 MB), then one oracle npz.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

V3Y_TRAIN = Path('~/symm/scratch/trees/V3y/project7_retention/training/train.py').expanduser()
L_DIRS = {'y3_wall_n1_r1': 'gpu_mirror_61781421/runs/Y3_loss_arms_L/Y3/9f90e9a1e091ccb0',
          'y3_odour_n1_r1': 'gpu_mirror_61781421/runs/Y3_loss_arms_L/Y3/bf6c7abc387718c2'}


def v3y_weights(world, lay, path_len):
    spec = importlib.util.spec_from_file_location('v3y_train', V3Y_TRAIN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return np.asarray(mod.loss_norm_weights(world, lay, 'column_variance_sense', path_len), np.float64)


def summary(npz, w=None):
    dq = np.load(npz)['value_dq'].astype(np.float64)
    v = (dq ** 2 * (1.0 if w is None else w[None, None, :])).sum((1, 2))
    return dict(n_anchors=int(len(v)), p90=float(np.quantile(v, 0.9)), mean=float(v.mean()))


def main(argv=None):
    from project7_retention.analysis.weights import latch as lt
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--arms', required=True)
    a = ap.parse_args(argv)
    A = Path(a.arms)
    out = A / 'effective_value.csv'
    if out.exists():
        raise FileExistsError(out)
    R = Path('~/symm/results/project7').expanduser()
    rows = []
    for tag in ('y3_wall_n1_r1', 'y3_odour_n1_r1', 'y3_vision_patch', 'y3_floor_n1_r1'):
        f = A / 'orig' / f'oracle_all_{tag}.npz'
        if f.exists():
            rows.append(dict(arm='original', world=tag, weights='1') | summary(f))
    for tag, d in L_DIRS.items():
        cfg = json.loads((R / d / 'seed_20' / 'config.json').read_text())
        tw, w, latent, lay, exp = lt.world_of(tag)
        if lay.describe() != cfg['layout']:
            raise SystemExit(f'{tag}: rebuilt layout differs from the arm L config')
        wt = v3y_weights(tw, lay, int(cfg['path_len']))
        sense = wt[np.concatenate([np.full(c.width, c.kind != 'u8') for c in lay.obs])]
        rows.append(dict(arm='L', world=tag, weights=f'sense columns {sense.min():.4g}..{sense.max():.4g}, vision 1')
                    | summary(A / 'orig' / f'oracle_all_{tag}.npz', wt))
    f = A / 'E' / 'oracle_all_y3_wall_n1_r1.npz'
    if f.exists():
        rows.append(dict(arm='E', world='y3_wall_n1_r1', weights='1 (gain in dq)') | summary(f))
    with open(out, 'x', newline='') as fh:
        wr = csv.DictWriter(fh, list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    for r in rows:
        print({k: (f'{v:.4g}' if isinstance(v, float) else v) for k, v in r.items()}, flush=True)


if __name__ == '__main__':
    main()
