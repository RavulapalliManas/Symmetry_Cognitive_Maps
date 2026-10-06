#!/usr/bin/env python3
"""Round-6 evaluation summary and scoring of R1, R2, R3, R5 (program/round6_review/DESIGN_round6_20261006.md).
R4 (k = 1 door test) is scored by k2_door_moves.py / k2_door_lag.py on the door decode, not here.

Inputs: OUT/parts/<arm>_s<seed>_final_summary.csv from r3_eval_worker.py retention jobs (stage2_retention.py --knn).
Quantity: rho_tail_net_logit (fraction of the ceiling above the floor at lags >= 20), as rounds 3 and 5. Q = map quality.
Outputs in OUT: r6eval_networks.csv, r6eval_arms.csv, r6eval_verdicts.txt. Memory < 100 MB.
usage: r6_eval_summarize.py --out DIR
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

LEVEL = {'peq': 2.37e-5, '10': 2.37e-4, '68': 1.6e-3, '338': 8e-3}

ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
out = Path(a.out)
rows = []
for f in sorted((out / 'parts').glob('*_summary.csv')):
    arm, s, step = f.name[:-len('_summary.csv')].rsplit('_', 2)
    d = pd.read_csv(f).iloc[0]
    fam, _, lev = arm.partition('_')
    rows.append(dict(arm=arm, family=fam if fam in ('sp', 'dn') else arm, level=lev if fam in ('sp', 'dn') else '',
                     payoff=LEVEL.get(lev, 0.0) if fam in ('sp', 'dn') else 0.0, seed=int(s[1:]),
                     rho=d['rho_tail_net_logit'], rho_knn=d['rho_tail_net_knn'], half_lag=d['half_lag_net_logit'],
                     Q=d['Q']))
df = pd.DataFrame(rows).sort_values(['family', 'payoff', 'seed'])
df.to_csv(out / 'r6eval_networks.csv', index=False)
arms = df.groupby('arm').agg(n=('rho', 'size'), median_rho=('rho', 'median'), min_rho=('rho', 'min'),
                             max_rho=('rho', 'max'), median_rho_knn=('rho_knn', 'median'),
                             median_half_lag=('half_lag', 'median'), median_Q=('Q', 'median')).reset_index()
arms.to_csv(out / 'r6eval_arms.csv', index=False)
med = dict(zip(arms.arm, arms.median_rho))
L = [f'networks: {len(df)}; arms: ' + ', '.join(f'{r.arm} n={r.n}' for r in arms.itertuples()), '']
for r in arms.itertuples():
    L.append(f'{r.arm:8s} median rho {r.median_rho:.3f} (range {r.min_rho:.3f} to {r.max_rho:.3f}), knn {r.median_rho_knn:.3f}, '
             f'half-lag {r.median_half_lag:.1f}, Q {r.median_Q:.3f}')
L.append('')
# R1
r1 = [med.get('sp_peq', np.nan), med.get('dn_peq', np.nan)]
v = 'HELD' if all(x <= 0.10 for x in r1) else ('FAILED' if any(x >= 0.30 for x in r1) else 'BETWEEN')
L.append(f'R1 (payoff-matched arms <= 0.10): sp_peq {r1[0]:.3f}, dn_peq {r1[1]:.3f} -> {v}')
# R2
diffs = {lv: med.get(f'dn_{lv}', np.nan) - med.get(f'sp_{lv}', np.nan) for lv in LEVEL}
v = 'HELD' if all(abs(x) <= 0.15 for x in diffs.values()) else (
    'FAILED' if any(abs(x) > 0.30 for x in diffs.values()) else 'BETWEEN')
L.append('R2 (dense - sparse within 0.15 at every level): ' + ', '.join(f'{k} {x:+.3f}' for k, x in diffs.items())
         + f' -> {v}')
for lv in LEVEL:   # paired by seed, reported (not declared)
    p = df[df.arm == f'sp_{lv}'].set_index('seed').rho.align(df[df.arm == f'dn_{lv}'].set_index('seed').rho, join='inner')
    dd = (p[1] - p[0]).values
    if len(dd) >= 5 and np.any(dd != 0):
        L.append(f'   level {lv}: dense-sparse per seed {np.round(dd, 3).tolist()}, Wilcoxon p {wilcoxon(dd).pvalue:.3g}')
# R3
for fam in ('sp', 'dn'):
    s = df[df.family == fam]
    rho, p2 = spearmanr(s.payoff, s.rho)
    p1 = p2 / 2 if rho > 0 else 1 - p2 / 2
    L.append(f'R3 {fam}: Spearman(payoff, rho) = {rho:.3f} over {len(s)} networks, one-sided p = {p1:.3g} -> '
             f'{"HELD" if p1 < 0.05 else "FAILED"}')
# R5
bad = arms[arms.median_Q < 0.95]
L.append(f'R5 (median Q >= 0.95 in every arm): {"HELD" if bad.empty else "FAILED " + ", ".join(bad.arm)}')
L.append(f'Anchors against round 5 (median 0.009 base_tr, 0.668 room_p008): base_tr {med.get("base_tr", np.nan):.3f}, '
         f'sp_338 {med.get("sp_338", np.nan):.3f}')
(out / 'r6eval_verdicts.txt').write_text('\n'.join(L) + '\n')
print('\n'.join(L))
