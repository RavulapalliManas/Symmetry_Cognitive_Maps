#!/usr/bin/env python3
"""Loss payoff of remembering the room: room report at rate p vs prediction alone (round 5 arms). Arithmetic on
stored quantities plus one pass over the trajectory store; no model is loaded.

Training loss (experiments/run_round5_train.py, losses): total = mse(pred, target) + w * sum_kept(ce) / #room_steps,
mse averaged over all steps x k x 147 pixels; w = 1. Per knowable room step (room ceiling B >= 0.99), the most
that remembering the room can lower the loss, in units of 1/#steps:
  prediction:  V   = worth_summary.csv, translation/full/rollout/k=5/post_junction_B>=0.99, V_mean (mean over j<=5
               and pixels, the same averaging as mse; an upper bound: Bayes-optimal predictor, rollout reading)
  report(p):   p * ln 2 / r, r = #room steps / #steps in the training paths (CE from ln 2 at chance to 0)
ratio(p) = report(p) / V; p_eq = V * r / ln 2 is the report rate whose payoff equals prediction's.
r is counted from label_rooms on positions[:-1] of every path in the store (as run_round3_train builds `room`).
Peak memory: one trajectory file at a time (< 1 MB).
usage: payoff_ratio.py --worth CSV --data DIR --out FILE [--max-files N]
"""
import argparse
import csv
from pathlib import Path

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from project5_symmetry.analysis.run_compartments import label_rooms

ap = argparse.ArgumentParser()
ap.add_argument('--worth', required=True); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--max-files', type=int, default=10 ** 9)
a = ap.parse_args()
rows = [r for r in csv.DictReader(open(a.worth)) if (r['arrangement'], r['signal'], r['conditioning'], r['k'], r['subset'])
        == ('translation', 'full', 'rollout', '5', 'post_junction_B>=0.99')]
assert len(rows) == 1, rows
V, frac_nz, Lref = float(rows[0]['V_mean']), float(rows[0]['frac_steps_nonzero']), float(rows[0]['L_ref'])
n_room = n_all = 0
files = sorted(Path(a.data).glob('traj_*.npz'))[:a.max_files]
for f in files:
    room = label_rooms(np.load(f)['pos'][:-1].astype(np.int64), 'translation')[0]
    n_room += int((room != -1).sum()); n_all += room.size
r = n_room / n_all
p_eq = V * r / np.log(2)
lines = [f'paths read {len(files)}, steps {n_all}, room steps {n_room}, r = {r:.4f}',
         f'V (prediction payoff per knowable room step) = {V:.4e}  (= {V / Lref:.4f} of L_ref {Lref:.3e}); '
         f'nonzero on {frac_nz:.4f} of knowable steps',
         f'p_eq (report rate with the same payoff) = {p_eq:.3e}']
for p in (0.008, 0.04, 0.2, 1.0):
    lines.append(f'p = {p}: report payoff {p * np.log(2) / r:.4e}, ratio to prediction {p * np.log(2) / r / V:.1f}')
Path(a.out).write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
