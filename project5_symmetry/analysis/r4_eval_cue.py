#!/usr/bin/env python3
"""Round-4 evaluation: the room-B cue, applied to evaluation inputs exactly as in training. Analysis only.

Design: program/DESIGN_round4_cue_20261006.md (with the amendment: tint 7/255, pixel noise sigma 0.05).
Training rule (experiments/run_round4_train.apply_cue / CueStore):
    obs = u8 / 255 + TINT * inB + SIGMA * N(0, 1),   inB = label_rooms(pos, 'rotation') == 1, all T+1 views.
Here the same tint is added in float to the stored (untinted, 8-bit exact) rotation views. Noise:
  - stage2_retention adds its own iid N(0, SIGMA) per pixel (it reads meta['sigma'] from the checkpoint);
  - the dynamics paths get iid N(0, SIGMA) from numpy, one generator per path file (NOISE_STREAM + file index),
    so both arms of a seed see the same paths and the same noise.
Held inputs of the fixed-point finder are noise-free (view + tint, the mean input); see r4_eval_dynamics.py.

Also: python r4_eval_cue.py --check   (render/label agreement and ckpt load check; prints JSON-like lines)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.room_decoding_block4 import LazyTrajectoryDataset  # noqa: E402
from project5_symmetry.analysis.run_compartments import label_rooms  # noqa: E402

TINT = 7.0 / 255.0
SIGMA = 0.05
NOISE_STREAM = 90_000
STORE = 'compartment/rotation'


def in_b(pos):
    """pos (N, 2) MiniGrid (col, row) -> bool (N,), the training rule."""
    return label_rooms(np.asarray(pos).astype(np.int64), 'rotation')[0] == 1


class CuedDataset(LazyTrajectoryDataset):
    """LazyTrajectoryDataset with the room-B tint added in float (no noise: stage2_retention adds it)."""

    def __getitem__(self, idx):
        obs, act, pos, hd = super().__getitem__(idx)
        m = torch.from_numpy(in_b(pos.numpy())[:obs.shape[0]]).to(obs.dtype)
        return obs + TINT * m[:, None], act, pos, hd


def check_meta(meta):
    bad = {k: meta.get(k) for k, v in (('tint', TINT), ('sigma', SIGMA)) if abs(float(meta.get(k, -1)) - v) > 1e-12}
    if meta.get('store') != STORE or meta.get('mode') != 'rotation' or bad:
        raise SystemExit(f'checkpoint meta does not match the round-4 cue: {bad} store={meta.get("store")}')


def check(runs, out_csv):
    """(1) env room_b == label_rooms room B; (2) stage2 render_table tint == TINT once on room B;
    (3) every ckpt_final loads, finite weights, meta matches."""
    import csv
    from project5_symmetry.analysis.stage2_retention import render_table
    from project5_symmetry.environments.compartment_arenas import make_compartment_env
    e = make_compartment_env('rotation').unwrapped
    rb = np.array(sorted(e.room_b))                       # (row, col)
    lab = in_b(rb[:, [1, 0]])
    allp = np.array([(c, r) for c, r in e.passable_positions])
    labp = in_b(allp)
    n_lab_b = int(labp.sum())
    print(f'room_b cells {len(rb)}; label_rooms room B on them {int(lab.sum())}; label_rooms room B over all '
          f'passable {n_lab_b}', flush=True)
    assert lab.all() and n_lab_b == len(rb)
    v0, _ = render_table('rotation', 0.0)
    v1, _ = render_table('rotation', TINT)
    d = np.array([(v1[s] - v0[s]).max() for s in v0]); dmin = np.array([(v1[s] - v0[s]).min() for s in v0])
    isb = np.array([(s[0], s[1]) in e.room_b for s in v0])
    print(f'render tint on room-B states: min {dmin[isb].min():.8f} max {d[isb].max():.8f} (TINT {TINT:.8f}); '
          f'off room B max |diff| {np.abs(d[~isb]).max():.2e}', flush=True)
    assert np.allclose(d[isb], TINT, atol=1e-6) and np.allclose(dmin[isb], TINT, atol=1e-6) and np.abs(d[~isb]).max() == 0
    rows = []
    for ck in sorted(Path(runs).glob('*/seed_*/ckpt_final.pt')):
        arm, sd = ck.parent.parent.name, ck.parent.name
        r = dict(arm=arm, seed=sd, ok=False, error='')
        try:
            c = torch.load(ck, map_location='cpu', weights_only=False)
            fin = all(torch.isfinite(v).all() for v in c['model'].values() if torch.is_tensor(v) and v.is_floating_point())
            m = c['meta']
            check_meta(m)
            r.update(step=c.get('step'), meta_arm=m.get('arm'), meta_seed=m.get('seed'), hdwalk=m.get('hdwalk'),
                     tint=m.get('tint'), sigma=m.get('sigma'), n_steps=m.get('n_steps'), finite=bool(fin),
                     ok=bool(fin) and m.get('arm') == arm and f"seed_{m.get('seed')}" == sd
                     and bool(m.get('hdwalk')) == (arm == 'cue_hdwalk'))
        except Exception as ex:  # report, do not hide
            r['error'] = repr(ex)
        rows.append(r)
        print(r, flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f'{sum(r["ok"] for r in rows)}/{len(rows)} checkpoints ok', flush=True)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--runs', default=str(Path.home() / 'symm/runs_round4/gpu/runs'))
    ap.add_argument('--out', default=str(Path.home() / 'symm/results/round4_eval/r4eval_loadcheck.csv'))
    a = ap.parse_args()
    torch.set_num_threads(4)
    if a.check:
        check(a.runs, a.out)
