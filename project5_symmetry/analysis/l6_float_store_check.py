"""Validate training/float_tint_store.FloatTintStore (L6 redesign) on CPU.

On the first --n-traj trajectories of the untinted base store (weakbreak/d0p00):
  base_quant_err      max |npz obs - uint8 / 255|: must be ~0 (the base is an exact uint8 render)
  per tint (0, 1/255, 2/255, and the nominal d0p86 / d1p71 tints):
    eff_mean/min/max  store output minus the base, on room-B pixels (no pixel noise)
    max_err_vs_nominal  max |effective - nominal| over room-B pixels; PASS if < 1e-4
    max_outside_B     max |store output - base| outside room B; PASS if == 0
  mask check: store(tint of d0p86 / d1p71) vs those stores' float npz obs, max |diff|; PASS if < 1e-6
  j6-input check: store(1/255) vs PackedTrajectoryStore's uint8 round trip of d0p86, max |diff|
  (the j6 baseline's actual training input); PASS if < 1e-6.
"""
from __future__ import annotations

import argparse
import csv
import glob
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.experiments.run_multi import WEAKBREAK_TINT_BY_NAME  # noqa: E402
from project5_symmetry.training.float_tint_store import FloatTintStore  # noqa: E402


def npz_obs(d, n):
    files = sorted(glob.glob(str(Path(d) / 'traj_*.npz')))[:n]
    return np.stack([np.load(f)['obs'].astype(np.float32) for f in files])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--n-traj', type=int, default=300)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    root = Path(a.data_root) / 'weakbreak'
    st = FloatTintStore(str(root / 'd0p00'), 'cpu', max_traj=a.n_traj)
    idx = torch.arange(a.n_traj).view(1, -1)
    base, _ = st.get(idx, torch.zeros(1))
    base = base[0].numpy()
    mB = st.mask_b.numpy()
    rows = [{'check': 'base_quant_err', 'tint': 0.0, 'value': st.base_quant_err, 'pass': st.base_quant_err < 1e-6,
             'detail': f'n_traj={a.n_traj}, room-B steps={int(mB.sum())}'}]
    for name, tint in [('t1', 1 / 255), ('t2', 2 / 255), ('d0p86', WEAKBREAK_TINT_BY_NAME['d0p86']),
                       ('d1p71', WEAKBREAK_TINT_BY_NAME['d1p71'])]:
        ob, _ = st.get(idx, torch.tensor([tint]))
        dif = ob[0].numpy() - base
        eff = dif[mB]
        err = float(np.abs(eff - tint).max())
        out = float(np.abs(dif[~mB]).max())
        rows.append({'check': f'effective_tint_{name}', 'tint': tint, 'value': err, 'pass': err < 1e-4,
                     'detail': f'eff mean {eff.mean():.7f} min {eff.min():.7f} max {eff.max():.7f}'})
        rows.append({'check': f'outside_B_{name}', 'tint': tint, 'value': out, 'pass': out == 0.0, 'detail': ''})
        if name in ('d0p86', 'd1p71'):
            ref = npz_obs(root / name, a.n_traj)
            m = float(np.abs(ob[0].numpy() - ref).max())
            rows.append({'check': f'mask_vs_npz_{name}', 'tint': tint, 'value': m, 'pass': m < 1e-6,
                         'detail': 'store(float tint) vs the float-tinted npz of that store'})
    ref = npz_obs(root / 'd0p86', a.n_traj)
    j6 = np.round(np.clip(ref, 0, 1) * 255).astype(np.uint8).astype(np.float32) * np.float32(1.0 / 255.0)
    ob, _ = st.get(idx, torch.tensor([1 / 255]))
    m = float(np.abs(ob[0].numpy() - j6).max())
    rows.append({'check': 'j6_training_input_vs_store_t1', 'tint': 1 / 255, 'value': m, 'pass': m < 1e-6,
                 'detail': 'store(1/255) vs uint8 round trip of d0p86 (what j6 trained on)'})
    for r in rows:
        print(r, flush=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"all pass: {all(r['pass'] for r in rows)}  wrote {a.out}")


if __name__ == '__main__':
    main()
