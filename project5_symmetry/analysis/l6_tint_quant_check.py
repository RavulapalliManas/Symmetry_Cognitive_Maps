"""L6 data check: what room-B tint does the TRAINER actually see?

generate_trajectories.collect_trajectory adds the tint in float (obs = k/255 + eps in room B).
The trainer then reads the data through training/dataset.PackedTrajectoryStore, which does
clamp(0, 1) and round(obs * 255) to uint8. This script measures, per weak-break store, the
tint before and after that quantisation, on room-B states only:

  eps_float      mean(obs - k/255) over room-B pixels (k recovered as round(255 * (obs - eps)))
  eps_trained    mean(q(obs) - k/255), q = PackedTrajectoryStore's uint8 round trip
  frac_saturated fraction of room-B pixels with k = 255 (clamp removes the tint there)
  dprime_float   mean over room-B states of ||obs - k/255||_2 / sigma
  dprime_trained mean over room-B states of ||q(obs) - k/255||_2 / sigma

eps (the nominal tint) comes from run_multi.WEAKBREAK_TINT_BY_NAME. Reads the first
--n-traj trajectory files of each store directly (no TrajectoryDataset, so the peak is
n_traj x 201 x 147 x 4 bytes = 35 MB at the default 300).
"""
from __future__ import annotations

import argparse
import csv
import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.run_compartments import label_rooms  # noqa: E402
from project5_symmetry.experiments.run_multi import (WEAKBREAK_SIGMA,  # noqa: E402
                                                     WEAKBREAK_TINT_BY_NAME)


def quantise(obs):
    """PackedTrajectoryStore: clamp to [0, 1], round(x * 255) to uint8, decode / 255."""
    return np.round(np.clip(obs, 0.0, 1.0) * 255.0).astype(np.uint8).astype(np.float32) / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--stores', nargs='+', default=['d0p00', 'd0p43', 'd0p86', 'd1p29', 'd1p71'])
    ap.add_argument('--n-traj', type=int, default=300)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    rows = []
    for name in a.stores:
        eps = WEAKBREAK_TINT_BY_NAME[name]
        files = sorted(glob.glob(str(Path(a.data_root) / 'weakbreak' / name / '*.npz')))[:a.n_traj]
        e_f, e_q, sat, d_f, d_q, nb = [], [], [], [], [], 0
        for fp in files:
            d = np.load(fp)
            obs, pos = d['obs'].astype(np.float32), d['pos'].astype(int)
            room, _ = label_rooms(pos, 'translation')
            b = room == 1
            if not b.any():
                continue
            ob = obs[b]
            k = np.round((ob - eps) * 255.0)
            base = k / 255.0
            df, dq = ob - base, quantise(ob) - base
            e_f.append(df.ravel()); e_q.append(dq.ravel()); sat.append((k == 255).ravel())
            d_f.append(np.linalg.norm(df, axis=1) / WEAKBREAK_SIGMA)
            d_q.append(np.linalg.norm(dq, axis=1) / WEAKBREAK_SIGMA)
            nb += int(b.sum())
        e_f, e_q, sat = np.concatenate(e_f), np.concatenate(e_q), np.concatenate(sat)
        d_f, d_q = np.concatenate(d_f), np.concatenate(d_q)
        row = {'store': name, 'eps_nominal': eps, 'n_files': len(files), 'n_roomB_states': nb,
               'eps_float': float(e_f.mean()), 'eps_trained': float(e_q.mean()),
               'eps_trained_min': float(e_q.min()), 'eps_trained_max': float(e_q.max()),
               'frac_saturated': float(sat.mean()),
               'dprime_float': float(d_f.mean()), 'dprime_trained': float(d_q.mean())}
        rows.append(row)
        print(row, flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
