#!/usr/bin/env python3
"""Round-4 summary and scoring of P0, H8a, H8b (program/DESIGN_round4_cue_20261006.md). Analysis only.

Inputs (r4_eval_worker.py): OUT/parts/<arm>_s<seed>_final_summary.csv and OUT/dyn_<arm>/fixed_points_rotation.csv.
Counting rules are r3_eval_summarize.py's: finder 'iterate', a position counts if n_fp_tol0.01 >= 2; room-pure if
exactly 2 points, none shared by the rooms' inits, each room's inits reach exactly one point.
Variants: (i) 'identical' = both rooms under room A's input (round-3 protocol, scored), (ii) 'identical_B' = both
under room B's tinted input, (iii) 'actual' = each room under its own input.
Outputs: r4eval_networks.csv, r4eval_fixed_points.csv, r4eval_paired.csv, r4eval_verdicts.csv.
Paired tests: Wilcoxon signed-rank, exact, two-sided, same seed across arms (n = 6 pairs).
usage: r4_eval_summarize.py [--out ~/symm/results/round4_eval]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ARMS = ('cue', 'cue_hdwalk')
VARIANTS = (('identical', 'i'), ('identical_B', 'ii'), ('actual', 'iii'))


def wil(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    if not np.isfinite(d).all() or np.all(d == 0):
        return np.nan, np.nan
    r = wilcoxon(a, b, method='exact', alternative='two-sided')
    return float(r.statistic), float(r.pvalue)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=Path.home() / 'symm/results/round4_eval')
    a = ap.parse_args()
    rows = []
    for f in sorted((a.out / 'parts').glob('*_summary.csv')):
        arm, s, step = f.name[:-len('_summary.csv')].rsplit('_', 2)
        d = pd.read_csv(f).iloc[0].to_dict()
        rows.append(dict(arm=arm, seed=int(s[1:]), ckpt=step, n_room=d['n_room'], n_all=d['n_all'],
                         n_paths=d['n_paths'], tint=d['tint'], eval_pixel_noise=d['eval_pixel_noise'],
                         A_room_logit=d['A_net_logit'], A_room_knn=d.get('A_net_knn', np.nan),
                         A_mem_logit=d.get('A_mem_logit', np.nan), A_path_logit=d.get('A_path_logit', np.nan),
                         Q=d['Q'], peak_rss_mb=d['peak_rss_mb']))
    net = pd.DataFrame(rows).sort_values(['arm', 'seed'])
    net.to_csv(a.out / 'r4eval_networks.csv', index=False)

    fps = []
    for arm in ARMS:
        f = a.out / f'dyn_{arm}' / 'fixed_points_rotation.csv'
        if not f.exists():
            continue
        d = pd.read_csv(f)
        for cond, var in VARIANTS:
            x = d[(d.condition == cond) & (d.finder == 'iterate')]
            pure = (x['n_fp_tol0.01'] == 2) & (x.n_fp_shared_by_rooms == 0) & (x.n_fp_reached_from_A == 1) \
                & (x.n_fp_reached_from_B == 1)
            for s, g in x.assign(ge2=x['n_fp_tol0.01'] >= 2, pure=pure).groupby('seed'):
                fps.append(dict(arm=arm, variant=var, condition=cond, seed=int(s), n_positions=len(g),
                                n_ge2=int(g.ge2.sum()), n_room_pure=int(g.pure.sum()),
                                n_one_shared=int(((g['n_fp_tol0.01'] == 1) & (g.n_fp_shared_by_rooms == 1)).sum()),
                                frac_inits_converged=g.n_converged.sum() / g.n_init.sum()))
    fps = pd.DataFrame(fps)
    fps.to_csv(a.out / 'r4eval_fixed_points.csv', index=False)

    paired = []
    def per_seed(df, arm, col, **flt):
        x = df[df.arm == arm]
        for k, v in flt.items():
            x = x[x[k] == v]
        return x.set_index('seed')[col]
    for q in ('A_room_logit', 'A_room_knn', 'Q'):
        u, v = per_seed(net, 'cue_hdwalk', q), per_seed(net, 'cue', q)
        sd = sorted(set(u.index) & set(v.index))
        st, p = wil(u[sd].values, v[sd].values)
        paired.append(dict(quantity=q, variant='', n_pairs=len(sd), sum_or_mean_cue=v[sd].mean(),
                           sum_or_mean_cue_hdwalk=u[sd].mean(), n_hdwalk_greater=int((u[sd] > v[sd]).sum()),
                           n_hdwalk_less=int((u[sd] < v[sd]).sum()), wilcoxon_W=st, wilcoxon_p_exact=p))
    if len(fps):
        for _, var in VARIANTS:
            for q in ('n_ge2', 'n_room_pure'):
                u, v = per_seed(fps, 'cue_hdwalk', q, variant=var), per_seed(fps, 'cue', q, variant=var)
                sd = sorted(set(u.index) & set(v.index))
                st, p = wil(u[sd].values, v[sd].values)
                paired.append(dict(quantity=q, variant=var, n_pairs=len(sd), sum_or_mean_cue=int(v[sd].sum()),
                                   sum_or_mean_cue_hdwalk=int(u[sd].sum()), n_hdwalk_greater=int((u[sd] > v[sd]).sum()),
                                   n_hdwalk_less=int((u[sd] < v[sd]).sum()), wilcoxon_W=st, wilcoxon_p_exact=p))
    paired = pd.DataFrame(paired)
    paired.to_csv(a.out / 'r4eval_paired.csv', index=False)

    V = []
    dec = {arm: net[net.arm == arm].A_room_logit.values for arm in ARMS}
    ok = all(len(dec[arm]) == 6 for arm in ARMS)
    V.append(dict(prediction='P0', variant='', value=f"cue mean {dec['cue'].mean():.4f} min {dec['cue'].min():.4f}; "
                  f"cue_hdwalk mean {dec['cue_hdwalk'].mean():.4f} min {dec['cue_hdwalk'].min():.4f}",
                  bar='room decoding >= 0.95 in both arms (arm mean; min also given)',
                  verdict=('HELD' if all(dec[arm].mean() >= .95 for arm in ARMS) else 'FAILED') if ok else 'INCOMPLETE',
                  n=f"{len(dec['cue'])}+{len(dec['cue_hdwalk'])} networks"))
    if len(fps):
        for cond, var in VARIANTS:
            t = fps[fps.variant == var].groupby('arm')[['n_positions', 'n_ge2', 'n_room_pure']].sum()
            if set(ARMS) - set(t.index):
                continue
            ca, cb = int(t.loc['cue', 'n_ge2']), int(t.loc['cue_hdwalk', 'n_ge2'])
            na, nb = int(t.loc['cue', 'n_positions']), int(t.loc['cue_hdwalk', 'n_positions'])
            p = paired[(paired.quantity == 'n_ge2') & (paired.variant == var)].wilcoxon_p_exact.iloc[0]
            h8a = cb <= 6 and ca >= 20
            h8b = abs(ca - cb) < 10
            tag = ' (scored: round-3 protocol)' if var == 'i' else ' (reported, not scored)'
            V.append(dict(prediction='H8a' + tag, variant=var, value=f'cue {ca}/{na}, cue_hdwalk {cb}/{nb}',
                          bar='cue_hdwalk <= 6/120 and cue >= 20/120', verdict='HELD' if h8a else 'FAILED',
                          wilcoxon_p_exact_n_ge2=p, n=f'{na}+{nb} positions'))
            V.append(dict(prediction='H8b' + tag, variant=var, value=f'|{ca} - {cb}| = {abs(ca - cb)}',
                          bar='arms differ by < 10/120', verdict='HELD' if h8b else 'FAILED',
                          wilcoxon_p_exact_n_ge2=p, n=f'{na}+{nb} positions'))
    pd.DataFrame(V).to_csv(a.out / 'r4eval_verdicts.csv', index=False)

    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(net.round(4).to_string())
    print(net.groupby('arm')[['A_room_logit', 'A_room_knn', 'A_mem_logit', 'Q']].agg(['mean', 'min', 'max']).round(4).to_string())
    print(fps.to_string())
    if len(fps):
        print(fps.groupby(['variant', 'arm'])[['n_positions', 'n_ge2', 'n_room_pure', 'n_one_shared']].sum().to_string())
    print(paired.round(4).to_string())
    print(pd.DataFrame(V).to_string())


if __name__ == '__main__':
    main()
