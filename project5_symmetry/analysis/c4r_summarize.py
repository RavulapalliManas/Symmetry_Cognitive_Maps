#!/usr/bin/env python3
"""C4R summary: per-network table, mean [min, max], Wilcoxon against 0.25, verdict by the declared rule.

Reads <dir>/block_seed_NN.csv (room_decoding_block4.py) and <dir>/dwell_seed_NN.csv
(room_dwell_control4.py); writes <dir>/c4r_networks.csv (one row per network) and <dir>/c4r_summary.csv
(one row per metric). Decision rule from <dir>/PREDICTIONS.txt (RESULTS_AND_IDEAS.md section 9, C4R):
  supports path identity  mean path_logit within 0.25 +- 0.01 AND two-sided Wilcoxon vs 0.25 p > 0.05
  counts against          mean path_logit >= 0.26 AND 8/8 networks above 0.25
  otherwise               inconclusive
Control (a): mean gen and mean seen each inside the paper's per-network range (compartments4.csv).
With --null-dir, a POST HOC table (<dir>/c4r_posthoc_vs_null.csv) compares each network with the
memoryless and path_id codes scored on the same states and folds (selftest_seed_*.csv made with
room_decoding_block4.py --selftest --steps-per-path 195; the script checks that the memoryless
path_logit there equals the one room_dwell_control4 computed on the network's own states).
Peak memory: a few kB.
usage: c4r_summarize.py --dir ~/symm/results/checks/c4r --paper Report/data/compartments4.csv \
           [--null-dir ~/symm/results/checks/c4r/null_calib]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

DECODERS = ('gen', 'seen', 'path_logit', 'path_knn', 'block_logit',
            'path_logit_dwell_0_2', 'path_logit_dwell_3_9', 'path_logit_dwell_10_99',
            'net_dwell_0_2_strat', 'net_dwell_3_9_strat', 'net_dwell_10_99_strat',
            'ml_path_logit', 'ml_dwell_0_2_raw', 'ml_dwell_0_2_strat', 'ml_dwell_3_9_raw',
            'ml_dwell_3_9_strat', 'ml_dwell_10_99_raw', 'ml_dwell_10_99_strat')
OTHER = ('repetition', 'within_r2')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--paper', required=True)
    ap.add_argument('--null-dir', default=None, help='null_calib dir (selftest_seed_*.csv) for the post hoc table')
    a = ap.parse_args()
    d = Path(a.dir)
    blk = pd.concat([pd.read_csv(p) for p in sorted(d.glob('block_seed_*.csv'))], ignore_index=True)
    dw = pd.concat([pd.read_csv(p) for p in sorted(d.glob('dwell_seed_*.csv'))], ignore_index=True)
    net = dw[dw.code == 'network'].set_index('seed')
    ml = dw[dw.code == 'memoryless'].set_index('seed')
    t = blk.set_index('seed')
    assert sorted(t.index) == sorted(net.index) == sorted(ml.index), 'seed sets differ between files'
    # same states, same pipeline: the two scripts must agree on path_logit exactly
    mism = (t['path_logit'] - net.loc[t.index, 'path_logit']).abs().max()
    print(f'path_logit agreement block4 vs dwell4: max |diff| = {mism}')
    for c in net.columns:
        if c.startswith(('dwell_', 'n_', 'cellmix_')):
            t[f'net_{c}'] = net[c]
    for c in ml.columns:
        if c.startswith(('path_logit', 'dwell_', 'cellmix_')):
            t[f'ml_{c}'] = ml[c]
    t = t.reset_index().sort_values('seed')
    t.to_csv(d / 'c4r_networks.csv', index=False)

    rows = []
    for k in DECODERS + OTHER:
        x = t[k].to_numpy(float)
        r = {'metric': k, 'n': len(x), 'mean': round(x.mean(), 4), 'min': round(x.min(), 4),
             'max': round(x.max(), 4)}
        if k in DECODERS:
            r['n_above_0.25'] = int((x > 0.25).sum())
            r['wilcoxon_p_vs_0.25'] = float(wilcoxon(x - 0.25).pvalue) if np.any(x != 0.25) else float('nan')
        rows.append(r)
    s = pd.DataFrame(rows)
    s.to_csv(d / 'c4r_summary.csv', index=False)
    print(t.to_string(index=False))
    print(s.to_string(index=False))

    p = s.set_index('metric').loc['path_logit']
    if abs(p['mean'] - 0.25) <= 0.01 and p['wilcoxon_p_vs_0.25'] > 0.05:
        v = 'SUPPORTS path identity'
    elif p['mean'] >= 0.26 and p['n_above_0.25'] == p['n']:
        v = 'COUNTS AGAINST path identity'
    else:
        v = 'INCONCLUSIVE'
    print(f"\nPRIMARY path_logit mean {p['mean']} [{p['min']}, {p['max']}], n = {p['n']}, "
          f"{p['n_above_0.25']}/{p['n']} above 0.25, Wilcoxon p = {p['wilcoxon_p_vs_0.25']:.4g}: {v}")
    paper = pd.read_csv(a.paper)
    for k, pk in (('gen', 'room_gen'), ('seen', 'room_seen')):
        lo, hi, m = paper[pk].min(), paper[pk].max(), s.set_index('metric').loc[k, 'mean']
        print(f'CONTROL (a) {k}: new mean {m} vs paper range [{lo:.4f}, {hi:.4f}] (paper mean '
              f'{paper[pk].mean():.4f}, n = {len(paper)}): {"REPRODUCED" if lo <= m <= hi else "NOT REPRODUCED"}')

    if a.null_dir:
        # POST HOC (not part of the declared rule): each network against the synthetic codes scored on
        # the SAME states and folds (room_decoding_block4 --selftest --seed <network seed>).
        nl = pd.concat([pd.read_csv(p) for p in sorted(Path(a.null_dir).glob('selftest_seed_*.csv'))],
                       ignore_index=True)
        tt = t.set_index('seed')
        ml_ = nl[nl.code == 'memoryless'].set_index('seed').loc[tt.index]
        pid = nl[nl.code == 'path_id'].set_index('seed').loc[tt.index]
        chk = (ml_['path_logit'] - tt['ml_path_logit']).abs().max()
        print(f'\nmemoryless path_logit agreement dwell4 vs null_calib (same seeds): max |diff| = {chk}')
        ph = []
        for k in ('gen', 'seen', 'path_logit', 'path_knn', 'block_logit', 'path_logit_dwell_0_2',
                  'path_logit_dwell_3_9', 'path_logit_dwell_10_99'):
            x, y0, z = tt[k].to_numpy(float), ml_[k].to_numpy(float), pid[k].to_numpy(float)
            dd = x - y0
            ph.append({'metric': k, 'network_mean': round(x.mean(), 4), 'memoryless_mean': round(y0.mean(), 4),
                       'path_id_mean': round(z.mean(), 4), 'diff_net_minus_ml_mean': round(dd.mean(), 4),
                       'diff_min': round(dd.min(), 4), 'diff_max': round(dd.max(), 4),
                       'n_net_above_ml': int((dd > 0).sum()), 'n': len(dd),
                       'wilcoxon_p_net_vs_ml': float(wilcoxon(dd).pvalue) if np.any(dd != 0) else float('nan')})
        for tag in ('0_2', '3_9', '10_99'):          # cell-balanced bins: room_dwell_control4, same states
            x, y0 = tt[f'net_dwell_{tag}_strat'].to_numpy(float), tt[f'ml_dwell_{tag}_strat'].to_numpy(float)
            dd = x - y0
            ph.append({'metric': f'dwell_{tag}_strat', 'network_mean': round(x.mean(), 4),
                       'memoryless_mean': round(y0.mean(), 4), 'path_id_mean': float('nan'),
                       'diff_net_minus_ml_mean': round(dd.mean(), 4), 'diff_min': round(dd.min(), 4),
                       'diff_max': round(dd.max(), 4), 'n_net_above_ml': int((dd > 0).sum()), 'n': len(dd),
                       'wilcoxon_p_net_vs_ml': float(wilcoxon(dd).pvalue) if np.any(dd != 0) else float('nan')})
        ph = pd.DataFrame(ph)
        ph.to_csv(d / 'c4r_posthoc_vs_null.csv', index=False)
        print('POST HOC, paired by seed (same states and folds):')
        print(ph.to_string(index=False))


if __name__ == '__main__':
    main()
