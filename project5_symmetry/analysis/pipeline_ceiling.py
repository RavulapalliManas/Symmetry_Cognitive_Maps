#!/usr/bin/env python3
"""Ceiling of the path-held-out decoding pipeline itself, measured on ideal codes
(PREDICTIONS_pipeline_ceiling_20261004.md). No networks are trained or loaded.

Same trajectories, steps, labels, balancing, folds and decoders as gap_nonlinear.py:
load_trajs (randperm seed 0, first n_states steps, k = 5), step_table (exact filter, B, tags),
decode_all (trajectory halves x orbit halves; linear, MLP, kNN). Only the feature matrix changes.
The trajectories and splits do not depend on the network seed, so each ideal code gives one
value per arena x signal (the 10 networks of gap_nonlinear share these exact test steps).

Codes, per collected step t (state s_t = true (cell, heading)):
  posterior   exact filter belief b_t(s) = P(s_t = s | x_0..x_t), 1296-dim (ceiling_exact equations;
              checked against run_filter: max label mass equals its B to 1e-9)
  onehot      one-hot of s_t, 1296-dim
  onehot_lab  one-hot of s_t plus the twin label as one extra column (sanity check)
  place       Gaussian bumps over cells, exp(-d^2 / (2 * 1.5^2)), d in cells, placed in the block
              of the current heading (324 x 4 = 1296), plus the current input: view pixels (147,
              as stored, /255) and the encoded heading block apply_hd(act, mode)[1:] (4)

Peak memory (stated before launch): one feature matrix 20,000 x 1,448 x 8 B = 232 MB float64,
StandardScaler copies of the training/test folds about 2 x that, beliefs 100 x 1296 x 8 B per step.
Expected peak < 1.5 GB per process. One (arena, signal) per process.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis import ceiling_exact as ce  # noqa: E402
from project5_symmetry.analysis.gap_nonlinear import SIGNAL, decode_all, load_trajs, step_table  # noqa: E402
from project5_symmetry.environments.hd_encodings import apply_hd  # noqa: E402

SIGMA = 1.5
CODES = ('posterior', 'onehot', 'onehot_lab', 'place')


def beliefs(world, trajs, signal):
    """Exact filter beliefs on the collected steps (same update as ce.run_filter)."""
    N = world['N']
    key = world['obs_id'] * 4 + ce.hd_class(signal, world['states'][:, 2])
    out = []
    for _, obs, act, pos, hd, take in trajs:
        S = np.array([world['index'][(int(p[0]), int(p[1]), int(h))]
                      for p, h in zip(pos[:take], hd[:take])])
        speed = act[:, 0].astype(np.int8)
        b = np.full(N, 1.0 / N)
        Bs = np.empty((take, N), np.float32)
        for t in range(take):
            b = b * (key == key[S[t]])
            b /= b.sum()
            assert b[S[t]] > 0
            Bs[t] = b
            b = (world['M1'].T @ b) if speed[t] == 1 else (world['M0'].T @ b)
        out.append(Bs)
    return np.concatenate(out)


def features(code, world, trajs, st, hd_mode, signal, flat):
    N = world['N']
    n = len(flat)
    if code == 'posterior':
        return beliefs(world, trajs, signal)
    oh = np.zeros((n, N), np.float32)
    oh[np.arange(n), flat] = 1
    if code == 'onehot':
        return oh
    if code == 'onehot_lab':
        return np.concatenate([oh, st['y_state'][:, None].astype(np.float32)], 1)
    cells = world['states'][::4, :2]                          # states are (c, r, h), h fastest
    assert np.array_equal(world['states'][:, :2], np.repeat(cells, 4, 0))
    cell_id = flat // 4
    head = world['states'][flat, 2]
    d2 = ((cells[cell_id][:, None, :] - cells[None, :, :]) ** 2).sum(-1)
    bump = np.exp(-d2 / (2 * SIGMA ** 2)).astype(np.float32)  # (n, n_cells)
    place = np.zeros((n, len(cells), 4), np.float32)
    place[np.arange(n), :, head] = bump
    place = place.reshape(n, -1)
    view = np.concatenate([obs[:take] for _, obs, _, _, _, take in trajs])
    enc = np.concatenate([apply_hd(torch.from_numpy(act[:take]), hd_mode).numpy()[:, 1:]
                          for _, _, act, _, _, take in trajs])
    return np.concatenate([place, view.astype(np.float32), enc.astype(np.float32)], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--cond', required=True, choices=('s1', 's2'))
    ap.add_argument('--hd', required=True, choices=('full', 'parity'))
    ap.add_argument('--n-states', type=int, default=20_000)
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sig = SIGNAL[a.hd]
    world = ce.build_world(ce.make_world_env(a.cond))
    trajs = load_trajs(Path(a.data_root) / a.cond, a.n_states, a.k)
    st = step_table(world, trajs, a.n_states, sig)
    flat = np.concatenate([[world['index'][(int(p[0]), int(p[1]), int(h))]
                            for p, h in zip(pos[:take], hd[:take])] for _, _, _, pos, hd, take in trajs])
    lab = ce.half_four_labels(world, 18)['half'][0]
    net_rows, tag_rows = [], []
    for code in CODES:
        t0 = time.time()
        X = features(code, world, trajs, st, a.hd, sig, flat)
        if code == 'posterior':                               # check against run_filter's B
            mass = np.stack([X[:, lab == c].sum(1) for c in (0, 1)], 1).max(1)
            assert np.abs(mass - st['B']).max() < 1e-5, np.abs(mass - st['B']).max()
        folds, R = decode_all(X.astype(np.float64), st)
        acc = {d: float(np.mean([f[f'acc_{d}'] for f in folds])) for d in ('linear', 'mlp', 'knn')}
        row = dict(condition=a.cond, hd_mode=a.hd, signal=sig, code=code, n_features=X.shape[1],
                   n_folds=len(folds), **{f'acc_{d}': v for d, v in acc.items()},
                   B_test=float(np.mean([f['B_test'] for f in folds])),
                   frac_cil_amb_test=float(R['cil_amb'].mean()), n_test_steps=int(len(R['B'])),
                   fold_linear=';'.join(f"{f['acc_linear']:.4f}" for f in folds),
                   mlp_alpha=';'.join(str(f['mlp_alpha']) for f in folds),
                   mlp_epochs=';'.join(str(f['mlp_epochs']) for f in folds),
                   knn_k=';'.join(str(f['knn_k']) for f in folds))
        net_rows.append(row)
        for tag, m in (('all', np.ones_like(R['cil_amb'])), ('cil_amb', R['cil_amb']),
                       ('cil_unamb', ~R['cil_amb'])):
            tr_ = dict(condition=a.cond, hd_mode=a.hd, signal=sig, code=code, tag=tag,
                       n_steps=int(m.sum()), B_mean=float(R['B'][m].mean()))
            for d in ('linear', 'mlp', 'knn'):
                tr_[f'acc_{d}'] = float(R[d][m].mean())
                tr_[f'err_share_{d}'] = float((~R[d] & m).sum() / max((~R[d]).sum(), 1))
            tag_rows.append(tr_)
        print(f'{a.cond}/{sig}/{code}: lin {acc["linear"]:.4f} mlp {acc["mlp"]:.4f} knn {acc["knn"]:.4f} '
              f'B {row["B_test"]:.5f} cil_amb {row["frac_cil_amb_test"]:.4f} n_test {row["n_test_steps"]} '
              f'{time.time() - t0:.0f}s', flush=True)
        del X
        for name, rows in (('networks', net_rows), ('tags', tag_rows)):
            with open(out / f'pipeline_ceiling_{name}_{a.cond}_{sig}.csv', 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    main()
