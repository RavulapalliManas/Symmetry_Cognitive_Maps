#!/usr/bin/env python3
"""Round-3 evaluation summary and scoring of T6a/T6b, K5, H7 (program/DESIGN_round3_20261005.md, section B).

Inputs (written by r3_eval_worker.py): OUT/parts/<arm>_s<seed>_<step>_summary.csv (stage2_retention.py) and
OUT/dyn_<arm>/fixed_points_rotation.csv (dynamics_jacobian.py). Outputs in OUT:
  r3eval_networks.csv     one row per network and checkpoint (retention, map quality, room decoding)
  r3eval_arms.csv         per arm and checkpoint: mean, median, bootstrap 95% interval over networks
  r3eval_paired.csv       same-seed paired comparisons against the baseline arm (Wilcoxon signed-rank, exact)
  r3eval_fixed_points.csv per arm: positions with >= 2 stable points under identical held input (iterate finder,
                          tol 1e-2 x median |h|, the protocol behind j3_comp's 44/160), per network and total
  r3eval_verdicts.csv     T6a, T6b, K5, H7 as declared

Definitions: half-lag = model-free first lag where rho(tau) < 0.5 (stage2_retention.half_lag; inf if rho never
falls below 0.5, nan if rho starts below 0.5). Omega_tail = 1 - rho_tail (rho on eligible steps with tau >= 20),
as in stage2_development.py. Bootstrap: 10,000 resamples of networks, percentile interval, seed 0.
H7 scaling: the declared bar 8/160 (5% of positions) becomes 6/120 for 6 networks x 20 positions.

usage: r3_eval_summarize.py [--out ~/symm/results/round3_eval]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ARMS_TR = ('base_tr', 'roomaux', 't600')
ARMS_ROT = ('base_rot', 'hdwalk')
B = 10_000


def boot(x, stat=np.mean, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2 or not np.isfinite(x).all():
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    v = np.array([stat(x[rng.integers(len(x), size=len(x))]) for _ in range(B)])
    return tuple(np.percentile(v, [2.5, 97.5]))


def boot_ratio(a, b, seed=0):
    """Paired bootstrap of mean(a) / mean(b) over networks."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(B):
        i = rng.integers(len(a), size=len(a))
        v.append(a[i].mean() / b[i].mean())
    return tuple(np.percentile(v, [2.5, 97.5]))


def wil(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    if not np.isfinite(d).all() or np.all(d == 0):
        return np.nan, np.nan
    r = wilcoxon(a, b, method='exact', alternative='two-sided')
    return float(r.statistic), float(r.pvalue)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=Path.home() / 'symm/results/round3_eval')
    a = ap.parse_args()
    rows = []
    for f in sorted((a.out / 'parts').glob('*_summary.csv')):
        arm, s, step = f.name[:-len('_summary.csv')].rsplit('_', 2)
        d = pd.read_csv(f).iloc[0].to_dict()
        r = dict(arm=arm, seed=int(s[1:]), ckpt=step, n_elig=d.get('n_elig'), n_tail=d.get('n_tail'),
                 n_paths_read=d.get('n_paths_read'), peak_rss_mb=d.get('peak_rss_mb'),
                 half_lag_logit=d.get('half_lag_net_logit', np.nan), half_lag_knn=d.get('half_lag_net_knn', np.nan),
                 rho_tail_logit=d.get('rho_tail_net_logit', np.nan), rho_tail_knn=d.get('rho_tail_net_knn', np.nan),
                 rho_tail_memF_logit=d.get('rho_tail_memF_net_logit', np.nan),
                 tail_acc_logit=d.get('tail_net_logit', np.nan), F_tail=d.get('F_tail', np.nan),
                 B_tail=d.get('B_tail', np.nan), tail_own_logit=d.get('tail_own_net_logit', np.nan),
                 Q=d['Q'], A_room_logit=d['A_net_logit'], A_room_knn=d.get('A_net_knn', np.nan),
                 A_mem_logit=d.get('A_mem_logit', np.nan), A_path_logit=d.get('A_path_logit', np.nan))
        r['Omega_tail_logit'] = 1 - r['rho_tail_logit']
        r['Omega_tail_knn'] = 1 - r['rho_tail_knn']
        rows.append(r)
    net = pd.DataFrame(rows).sort_values(['arm', 'ckpt', 'seed'])
    net.to_csv(a.out / 'r3eval_networks.csv', index=False)
    bins = []
    for f in sorted((a.out / 'parts').glob('*_bins.csv')):
        arm, s, step = f.name[:-len('_bins.csv')].rsplit('_', 2)
        if f.read_text().strip():
            bins.append(pd.read_csv(f).assign(arm=arm, seed=int(s[1:]), ckpt=step))
    if bins:
        pd.concat(bins, ignore_index=True).to_csv(a.out / 'r3eval_bins.csv', index=False)

    qty = ('half_lag_logit', 'half_lag_knn', 'rho_tail_logit', 'Omega_tail_logit', 'Omega_tail_knn',
           'rho_tail_memF_logit', 'tail_own_logit', 'Q', 'A_room_logit', 'A_room_knn')
    arms = []
    for (arm, ck), x in net.groupby(['arm', 'ckpt']):
        for q in qty:
            v = x[q].astype(float).values
            fin = np.isfinite(v)
            lo, hi = boot(v)
            mlo, mhi = boot(v, np.median)
            arms.append(dict(arm=arm, ckpt=ck, quantity=q, n_networks=len(v), n_finite=int(fin.sum()),
                             n_inf=int(np.isinf(v).sum()), mean=v.mean() if fin.all() else np.nan,
                             boot_lo=lo, boot_hi=hi, median=np.median(v) if not np.isnan(v).any() else np.nan,
                             median_boot_lo=mlo, median_boot_hi=mhi, min=np.nanmin(v), max=np.nanmax(v)))
    arms = pd.DataFrame(arms)
    arms.to_csv(a.out / 'r3eval_arms.csv', index=False)

    paired = []
    for arm, base in (('roomaux', 'base_tr'), ('t600', 'base_tr'), ('hdwalk', 'base_rot')):
        for ck in sorted(net.ckpt.unique()):
            x = net[(net.arm == arm) & (net.ckpt == ck)].set_index('seed')
            y = net[(net.arm == base) & (net.ckpt == ck)].set_index('seed')
            seeds = sorted(set(x.index) & set(y.index))
            if not seeds:
                continue
            for q in qty:
                u, v = x.loc[seeds, q].astype(float).values, y.loc[seeds, q].astype(float).values
                if np.isnan(u).all() or np.isnan(v).all():
                    continue
                st, p = wil(u, v)
                rlo, rhi = boot_ratio(u, v)
                paired.append(dict(arm=arm, baseline=base, ckpt=ck, quantity=q, n_pairs=len(seeds),
                                   mean_arm=u.mean(), mean_base=v.mean(), median_diff=np.median(u - v),
                                   n_arm_greater=int((u > v).sum()), ratio_of_means=u.mean() / v.mean(),
                                   ratio_boot_lo=rlo, ratio_boot_hi=rhi, wilcoxon_W=st, wilcoxon_p_exact=p))
    paired = pd.DataFrame(paired)
    paired.to_csv(a.out / 'r3eval_paired.csv', index=False)

    fps = []
    for arm in ARMS_ROT:
        f = a.out / f'dyn_{arm}' / 'fixed_points_rotation.csv'
        if not f.exists():
            continue
        d = pd.read_csv(f)
        x = d[(d.condition == 'identical') & (d.finder == 'iterate')]
        pure = (x['n_fp_tol0.01'] == 2) & (x.n_fp_shared_by_rooms == 0) & (x.n_fp_reached_from_A == 1) \
            & (x.n_fp_reached_from_B == 1)
        for s, g in x.assign(ge2=x['n_fp_tol0.01'] >= 2, pure=pure).groupby('seed'):
            fps.append(dict(arm=arm, seed=s, n_positions=len(g), n_ge2=int(g.ge2.sum()), n_room_pure=int(g.pure.sum()),
                            frac_inits_converged=g.n_converged.sum() / g.n_init.sum()))
    fps = pd.DataFrame(fps)
    if len(fps):
        tot = fps.groupby('arm')[['n_positions', 'n_ge2', 'n_room_pure']].sum().reset_index().assign(seed='total')
        if set(ARMS_ROT) <= set(fps.arm):
            u = fps[fps.arm == 'hdwalk'].set_index('seed'); v = fps[fps.arm == 'base_rot'].set_index('seed')
            sd = sorted(set(u.index) & set(v.index))
            st, p = wil(u.loc[sd, 'n_ge2'].values, v.loc[sd, 'n_ge2'].values)
            tot['paired_wilcoxon_p_exact_n_ge2'] = p
        fps = pd.concat([fps, tot], ignore_index=True)
    fps.to_csv(a.out / 'r3eval_fixed_points.csv', index=False)

    # ---------------------------------------------------------------- verdicts, as declared
    V = []
    def mean_of(arm, ck, q):
        return net[(net.arm == arm) & (net.ckpt == ck)][q].astype(float).values
    for ck in ('final', '32000'):
        b, t = mean_of('base_tr', ck, 'half_lag_logit'), mean_of('t600', ck, 'half_lag_logit')
        if len(b) and len(t) and np.isfinite(b).all() and np.isfinite(t).all():
            g = t.mean() / b.mean() - 1
            lo, hi = boot_ratio(t, b)
            V.append(dict(prediction='T6a', ckpt=ck, value=g, ci_lo=lo - 1, ci_hi=hi - 1,
                          bar='growth of half-lag < 0.50', verdict='HELD' if g < .5 else 'FAILED'))
            V.append(dict(prediction='T6b', ckpt=ck, value=g, ci_lo=lo - 1, ci_hi=hi - 1,
                          bar='growth of half-lag > 1.00', verdict='HELD' if g > 1 else 'FAILED'))
            if .5 <= g <= 1:
                V[-1]['verdict'] = V[-2]['verdict'] = 'BETWEEN'
        rho, qa, qb = (mean_of('roomaux', ck, 'rho_tail_logit'), mean_of('roomaux', ck, 'Q'), mean_of('base_tr', ck, 'Q'))
        if len(rho) and len(qb):
            r, qr = rho.mean(), qa.mean() / qb.mean()
            v = 'HELD' if (r >= .8 and qr >= .9) else ('FAILED (rho <= 0.2: capacity reading)' if r <= .2 else
                                                      'BETWEEN' if qr >= .9 else 'FAILED (map quality)')
            lo, hi = boot(rho)
            V.append(dict(prediction='K5', ckpt=ck, value=r, ci_lo=lo, ci_hi=hi, Q_ratio=qr,
                          bar='rho_tail >= 0.8 and Q >= 0.9 x baseline; rho <= 0.2 -> capacity limits', verdict=v))
    if len(fps) and 'hdwalk' in set(fps.arm):
        t = fps[(fps.arm == 'hdwalk') & (fps.seed == 'total')].iloc[0]
        bar = 8 / 160 * t.n_positions
        V.append(dict(prediction='H7', ckpt='final', value=int(t.n_ge2), n_positions=int(t.n_positions),
                      bar=f'<= {bar:g}/{int(t.n_positions)} (8/160 scaled)',
                      verdict='HELD' if t.n_ge2 <= bar else 'FAILED'))
    pd.DataFrame(V).to_csv(a.out / 'r3eval_verdicts.csv', index=False)

    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(arms[arms.quantity.isin(['half_lag_logit', 'half_lag_knn', 'Omega_tail_logit', 'rho_tail_logit', 'Q',
                                   'A_room_logit'])].round(4).to_string())
    print(paired[paired.quantity.isin(['half_lag_logit', 'Omega_tail_logit', 'Q', 'A_room_logit'])].round(4).to_string())
    print(fps.to_string())
    print(pd.DataFrame(V).to_string())


if __name__ == '__main__':
    main()
