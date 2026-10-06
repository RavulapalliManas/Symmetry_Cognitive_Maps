#!/usr/bin/env python3
"""Round-5 evaluation summary and scoring of P0-P4 (program/DESIGN_round5_graded_20261006.md).

Inputs (written by r3_eval_worker.py retention jobs, tags <arm>_s<seed>_final): OUT/parts/*_summary.csv. Outputs in OUT:
  r5eval_networks.csv   one row per network (retention, map quality, room decoding), plus p
  r5eval_arms.csv       per arm: median and mean with bootstrap 95% intervals over networks (r3_eval_summarize.boot)
  r5eval_paired.csv     each arm against base_tr of the same seed (exact Wilcoxon)
  r5eval_verdicts.csv   P0-P4 as declared
Quantities and definitions are those of r3_eval_summarize.py (rho_tail = lags >= 20). Memory < 100 MB.

usage: r5_eval_summarize.py [--out ~/symm/results/round5_eval]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from project5_symmetry.analysis.r3_eval_summarize import boot, wil

P = {'base_tr': 0.0, 'room_p008': 0.008, 'room_p040': 0.04, 'room_p200': 0.2, 'roomaux': 1.0}
QTY = ('half_lag_logit', 'rho_tail_logit', 'rho_tail_knn', 'Q', 'A_room_logit')


def load(out):
    rows = []
    for f in sorted((out / 'parts').glob('*_summary.csv')):
        arm, s, step = f.name[:-len('_summary.csv')].rsplit('_', 2)
        d = pd.read_csv(f).iloc[0].to_dict()
        rows.append(dict(arm=arm, p=P[arm], seed=int(s[1:]), ckpt=step, n_elig=d.get('n_elig'),
                         n_tail=d.get('n_tail'), half_lag_logit=d.get('half_lag_net_logit', np.nan),
                         rho_tail_logit=d.get('rho_tail_net_logit', np.nan),
                         rho_tail_knn=d.get('rho_tail_net_knn', np.nan), Q=d['Q'], A_room_logit=d['A_net_logit']))
    return pd.DataFrame(rows).sort_values(['p', 'seed'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=Path.home() / 'symm/results/round5_eval')
    a = ap.parse_args()
    net = load(a.out)
    net = net[net.ckpt == 'final']
    net.to_csv(a.out / 'r5eval_networks.csv', index=False)
    arms = []
    for arm, x in net.groupby('arm'):
        for q in QTY:
            v = x[q].astype(float).values
            lo, hi = boot(v)
            mlo, mhi = boot(v, np.median)
            arms.append(dict(arm=arm, p=P[arm], quantity=q, n_networks=len(v), n_inf=int(np.isinf(v).sum()),
                             median=np.median(v), median_boot_lo=mlo, median_boot_hi=mhi,
                             mean=v.mean() if np.isfinite(v).all() else np.nan, boot_lo=lo, boot_hi=hi,
                             min=np.min(v), max=np.max(v)))
    arms = pd.DataFrame(arms).sort_values(['quantity', 'p'])
    arms.to_csv(a.out / 'r5eval_arms.csv', index=False)
    paired = []
    base = net[net.arm == 'base_tr'].set_index('seed')
    for arm in P:
        if arm == 'base_tr':
            continue
        x = net[net.arm == arm].set_index('seed')
        seeds = sorted(set(x.index) & set(base.index))
        for q in QTY:
            u, v = x.loc[seeds, q].astype(float).values, base.loc[seeds, q].astype(float).values
            st, pv = wil(u, v)
            paired.append(dict(arm=arm, quantity=q, n_pairs=len(seeds), median_diff=np.median(u - v),
                               n_arm_greater=int((u > v).sum()), wilcoxon_W=st, wilcoxon_p_exact=pv))
    pd.DataFrame(paired).to_csv(a.out / 'r5eval_paired.csv', index=False)

    med = net.groupby('arm').rho_tail_logit.median()
    q_med = net.groupby('arm').Q.median()
    order = [med[k] for k in P]
    rho, pval = spearmanr(net.p.rank(method='dense'), net.rho_tail_logit)
    p_one = pval / 2 if rho > 0 else 1 - pval / 2
    mids = [med['room_p040'], med['room_p200']]
    v = [dict(prediction='P0', statement='base_tr median R20 <= 0.10 and roomaux median R20 >= 0.90',
              value=f"{med['base_tr']:.3f} / {med['roomaux']:.3f}",
              holds=bool(med['base_tr'] <= 0.10 and med['roomaux'] >= 0.90)),
         dict(prediction='P1', statement='Spearman(p rank, R20) > 0 one-sided p < 0.05 AND medians ordered by p',
              value=f'rho={rho:.3f} p_one={p_one:.2e} medians={[round(x, 3) for x in order]}',
              holds=bool(rho > 0 and p_one < 0.05 and all(np.diff(order) >= 0))),
         dict(prediction='P2', statement='room_p008 median R20 < 0.5', value=f"{med['room_p008']:.3f}",
              holds=bool(med['room_p008'] < 0.5)),
         dict(prediction='P3', statement='room_p040 or room_p200 median R20 strictly in (0.10, 0.90)',
              value=f'{mids[0]:.3f} / {mids[1]:.3f}', holds=bool(any(0.10 < m < 0.90 for m in mids))),
         dict(prediction='P4', statement='median Q >= 0.95 in every arm',
              value=str({k: round(q_med[k], 3) for k in P}), holds=bool((q_med >= 0.95).all()))]
    pd.DataFrame(v).to_csv(a.out / 'r5eval_verdicts.csv', index=False)
    print(pd.DataFrame(v).to_string(index=False))
    print(f'n networks = {len(net)}; per arm {net.groupby("arm").size().to_dict()}')


if __name__ == '__main__':
    main()
