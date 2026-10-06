#!/usr/bin/env python3
"""Panel c table: long-lag retention against the room's payoff per knowable step, one row per network.

x = the most that remembering the room can lower the training loss per knowable room step:
  prediction only (Round 5 base_tr): V = worth_summary.csv V_mean (translation/full/rollout/k=5/
      post_junction_B>=0.99), a Bayes-optimal upper bound
  room report at rate p (Round 5 room_p008, room_p040, room_p200, roomaux): p * ln 2 / r, with r the share of
      training steps inside a room (program/round6_review/data/payoff_ratio.txt, analysis/payoff_ratio.py)
y = rho_tail_logit (fraction of the ceiling above the memoryless floor kept at lags >= 20), final checkpoint,
    cosyne2027/data/round5_eval/r5eval_networks.csv.
Landmark pilot rows: data/pilot_v1 (main-text clock), x = W * L_ref.
Output: cosyne2027/data/panel_c.csv (family, arm, p, seed, x, y, half_lag). Memory < 50 MB.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
w = pd.read_csv(ROOT / 'Report/data/worth_summary.csv')
w = w[(w.arrangement == 'translation') & (w.signal == 'full') & (w.conditioning == 'rollout') & (w.k == 5)
      & (w.subset == 'post_junction_B>=0.99')]
assert len(w) == 1, w
V = float(w.V_mean.iloc[0])
r = float(re.search(r'r = ([0-9.]+)', (ROOT / 'program/round6_review/data/payoff_ratio.txt').read_text()).group(1))
n = pd.read_csv(HERE / 'data/round5_eval/r5eval_networks.csv')
n['family'] = np.where(n.p == 0, 'prediction only', 'room report')
n['x'] = np.where(n.p == 0, V, n.p * np.log(2) / r)
n['y'] = n.rho_tail_logit
out = n[['family', 'arm', 'p', 'seed', 'x', 'y', 'half_lag_logit']].rename(columns={'half_lag_logit': 'half_lag'})
# landmark pilot (data/pilot_v1, main-text clock): prediction only, room-B landmark; x = W * L_ref (W from
# pilot_conditions.csv, the same estimator and L_ref as V; baseline W reproduces 0.0606), y = R20.
L_ref = float(w.L_ref.iloc[0])
pc = pd.read_csv(HERE / 'data/pilot_v1/pilot_conditions.csv'); pc = pc[pc.analysis == 'main_clock']
pn = pd.read_csv(HERE / 'data/pilot_v1/pilot_networks.csv'); pn = pn[pn.analysis == 'main_clock']
pn = pn.merge(pc[['condition', 'W']], on='condition')
lm = pd.DataFrame({'family': 'prediction, landmark', 'arm': pn.condition, 'p': 0.0, 'seed': pn.seed,
                   'x': pn.W * L_ref, 'y': pn.R20, 'half_lag': np.nan})
out = pd.concat([out, lm], ignore_index=True)
out.to_csv(HERE / 'data/panel_c.csv', index=False)
print(f'V = {V:.4e}, r = {r:.4f}, ratio at p = 0.008: {0.008 * np.log(2) / r / V:.1f}; rows {len(out)}')
print(out.groupby('arm')[['x', 'y']].median()); print(out.groupby('family').size())
