#!/usr/bin/env python3
"""Aggregate cosyne_pilot_v1 outputs into tables. Reads CSVs only; no model, no filter. Memory < 50 MB.

Outputs (in this directory):
  pilot_networks.csv      one row per pilot network (n counted by len())
  pilot_conditions.csv    per landmark condition: median h, R20, R30, Q over networks, bootstrap 95% interval
                          (10,000 resamples of networks with replacement, percentile, seed 0), W and F
  validation_v1.csv       main-text store paths through the adapted pipeline vs saved stage2 values (same paths)
  validation_v2.csv       Maze-generated baseline paths through the adapted pipeline, main-text networks
  feasibility.csv         Part 2 table: landmark grid and cells (W, F, counts) and tint (W, F, counts)
  summary.json            the numbers quoted in README.md
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

R = Path(__file__).resolve().parent
COLS = dict(h='half_lag_net_logit', R20='rho_tail_net_logit', R30='rho_tail31_net_logit', Q='Q')


def read(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def fl(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def first_bin(tag):
    """First lag bin used by half_lag (n_scored >= 50): its mean lag and rho_net_logit."""
    for b in read(R / 'parts' / f'{tag}_bins.csv'):
        if fl(b['n_scored']) >= 50 and np.isfinite(fl(b['rho_net_logit'])):
            return fl(b['lag_mean']), fl(b['rho_net_logit'])
    return np.nan, np.nan


def h_status(tag, h):
    if np.isfinite(h):
        return 'crossed'
    if np.isinf(h):
        return 'not_crossed_censored_above'
    lag0, rho0 = first_bin(tag)
    return f'below_half_at_first_lag_{lag0:g}' if rho0 < 0.5 else 'undefined'


def boot_median(x, n=10_000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = np.median(x[rng.integers(len(x), size=(n, len(x)))], axis=1)
    return [float(v) for v in np.percentile(m, [2.5, 97.5])]


def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def main():
    out = {}
    parts = {p.name[:-len('_summary.csv')]: read(p)[0] for p in sorted((R / 'parts').glob('*_summary.csv'))}
    # Part 1 per network
    net = []
    for tag, r in parts.items():
        if not tag.startswith(('pilot_', 'sens_')):
            continue
        net.append(dict(analysis='main_clock' if tag.startswith('pilot_') else 'SENSITIVITY_baseline_clock',
                        condition=r['condition'], seed=int(r['seed']), step=r['step'], checkpoint=r['checkpoint'],
                        h=fl(r[COLS['h']]), h_status=h_status(tag, fl(r[COLS['h']])),
                        first_bin_lag=first_bin(tag)[0], first_bin_rho=first_bin(tag)[1], R20=fl(r[COLS['R20']]), R30=fl(r[COLS['R30']]), Q=fl(r['Q']),
                        n_elig=int(r['n_elig']), n_elig_lag_ge20=int(r['n_elig_lag_ge20']),
                        n_elig_lag_gt30=int(r['n_elig_lag_gt30']), n_tail20_scored=int(float(r['n_tail'])),
                        n_tail31_scored=int(float(r['n_tail31'])), h_knn=fl(r['half_lag_net_knn']),
                        R20_knn=fl(r['rho_tail_net_knn']), A_net_logit=fl(r['A_net_logit']),
                        frac_room_B_ge099=fl(r['frac_room_B_ge099']), n_paths_read=int(r['n_paths_read']),
                        fit_status=r['fit_status_net_logit'], peak_rss_mb=fl(r['peak_rss_mb'])))
    write(R / 'pilot_networks.csv', net)
    out['n_pilot_networks_main_clock'] = len([r for r in net if r['analysis'] == 'main_clock'])
    out['n_pilot_networks_sensitivity'] = len([r for r in net if r['analysis'] != 'main_clock'])
    worth = {r['condition']: r for r in read(R / 'worth_pilot.csv')}
    conds = []
    for an in ('main_clock', 'SENSITIVITY_baseline_clock'):
      for c in ('landmark_wall_c0.1', 'landmark_centre_c0.25', 'landmark_corner_c1'):
        g = [r for r in net if r['condition'] == c and r['analysis'] == an]
        if not g:
            continue
        row = dict(analysis=an, condition=c, n_networks=len(g), W=fl(worth[c]['W']), F=fl(worth[c]['F']),
                   n_h_crossed=sum(r['h_status'] == 'crossed' for r in g),
                   n_h_below_half_at_first_lag=sum(r['h_status'].startswith('below') for r in g),
                   max_first_bin_lag=max(r['first_bin_lag'] for r in g),
                   max_first_bin_rho=max(r['first_bin_rho'] for r in g))
        for k in ('h', 'R20', 'R30', 'Q'):
            x = [r[k] for r in g]
            if k == 'h' and not all(np.isfinite(x)):
                row['h_median'] = 'undefined (rho below 0.5 at the first lag in all networks)' if row['n_h_below_half_at_first_lag'] == len(g) else 'partly censored'
                continue
            row[f'{k}_median'] = float(np.median(x))
            row[f'{k}_ci_lo'], row[f'{k}_ci_hi'] = boot_median(x)
            row[f'{k}_min'], row[f'{k}_max'] = float(np.min(x)), float(np.max(x))
        row['n_elig_lag_gt30_min'] = min(r['n_elig_lag_gt30'] for r in g)
        conds.append(row)
    write(R / 'pilot_conditions.csv', conds)
    out['conditions'] = conds
    mn = [r for r in net if r['analysis'] == 'main_clock']
    if all(np.isfinite(r['h']) for r in mn):
        rho, p2 = spearmanr([fl(worth[r['condition']]['W']) for r in mn], [r['h'] for r in mn])
        out['exploratory_spearman_W_h'] = dict(rho=float(rho), p_two_sided=float(p2), n=len(mn))
    else:
        out['exploratory_spearman_W_h'] = 'not computable: h undefined in some networks'
    rho, p2 = spearmanr([fl(worth[r['condition']]['W']) for r in mn], [r['R20'] for r in mn])
    out['exploratory_spearman_W_R20'] = dict(rho=float(rho), p_two_sided=float(p2), n=len(mn),
                                             note='3 distinct W values, 4 networks each; exploratory only')
    # Validation V1: identical store paths, compare to saved stage2 rows
    ref = {r['seed']: r for r in read(R / 'input/stage2_retention_networks.csv')
           if r['mode'] == 'translation' and r['step'] == '80000'}
    v1 = []
    for tag, r in parts.items():
        if tag.startswith('v1store_'):
            s = ref[r['seed']]
            v1.append(dict(seed=int(r['seed']), h_new=fl(r[COLS['h']]), h_saved=fl(s[COLS['h']]),
                           R20_new=fl(r[COLS['R20']]), R20_saved=fl(s[COLS['R20']]), Q_new=fl(r['Q']), Q_saved=fl(s['Q']),
                           n_elig_new=int(r['n_elig']), n_elig_saved=int(s['n_elig']),
                           h_knn_new=fl(r['half_lag_net_knn']), h_knn_saved=fl(s['half_lag_net_knn']),
                           R30_new=fl(r[COLS['R30']]), n_elig_lag_gt30=int(r['n_elig_lag_gt30'])))
    write(R / 'validation_v1.csv', v1)
    if v1:
        out['v1'] = dict(n=len(v1), h_new_mean=float(np.mean([r['h_new'] for r in v1])),
                         h_saved_mean=float(np.mean([r['h_saved'] for r in v1])),
                         max_abs_dh=float(max(abs(r['h_new'] - r['h_saved']) for r in v1)),
                         max_abs_dR20=float(max(abs(r['R20_new'] - r['R20_saved']) for r in v1)),
                         n_elig_all_equal=all(r['n_elig_new'] == r['n_elig_saved'] for r in v1),
                         max_abs_dh_knn=float(max(abs(r['h_knn_new'] - r['h_knn_saved']) for r in v1)))
    v2 = [dict(seed=int(r['seed']), h=fl(r[COLS['h']]), R20=fl(r[COLS['R20']]), R30=fl(r[COLS['R30']]), Q=fl(r['Q']),
               n_elig=int(r['n_elig']), n_elig_lag_gt30=int(r['n_elig_lag_gt30']))
          for tag, r in parts.items() if tag.startswith('v2maze_')]
    write(R / 'validation_v2.csv', v2)
    if v2:
        hs = [r['h'] for r in v2]
        out['v2'] = dict(n=len(v2), h_mean=float(np.mean(hs)), h_median=float(np.median(hs)), h_min=float(min(hs)),
                         h_max=float(max(hs)), h_median_ci=boot_median(hs),
                         R20_median=float(np.median([r['R20'] for r in v2])),
                         R30_median=float(np.median([r['R30'] for r in v2])))
    # Part 2
    feas = []
    cnt = {r['condition']: r for r in read(R / 'counts_landmark.csv')}
    extra = read(R / 'worth_cells_c05.csv') if (R / 'worth_cells_c05.csv').exists() else []
    for r in read(R / 'worth_grid.csv') + extra + [x for x in read(R / 'worth_pilot.csv') if x['condition'] == 'baseline']:
        name = r['condition']
        cname = name if name in cnt else name.split('_c')[0] + '_c1' if name.startswith('cell') else None
        if name.startswith('landmark_'):
            cname = name
        c = cnt.get(cname, {})
        feas.append(dict(family='baseline' if name == 'baseline' else 'landmark', condition=name, W=fl(r['W']),
                         F=fl(r['F']), n_knowable_steps_T200=int(r['n_steps']),
                         n_silent_knowable_lag_gt30_per2000x600=int(c['n_silent_knowable_lag_gt30']) if c else -1,
                         count_source=cname))
    tp = R / 'worth_tint.csv'
    if tp.exists():
        tc = {r['condition']: r for f in ('counts_tint.csv', 'counts_tint_extra.csv') if (R / f).exists()
              for r in read(R / f)}
        byq = {}
        for r in tc.values():   # counts depend on q (gate clock); d changes only B. Lower bound over computed d.
            byq.setdefault(r['q'], []).append(int(r['n_silent_knowable_lag_gt30']))
        for r in read(tp):
            if r['condition'] == 'tint_d0_q0':
                continue
            c = tc.get(r['condition'])
            n30 = int(c['n_silent_knowable_lag_gt30']) if c else (min(byq[r['q']]) if r['q'] in byq else -1)
            src = r['condition'] if c else (f"min over computed d at q={r['q']}" if r['q'] in byq else '')
            feas.append(dict(family='tint', condition=r['condition'], W=fl(r['W']), F=fl(r['F']),
                             n_knowable_steps_T200=int(r['n_steps']),
                             n_silent_knowable_lag_gt30_per2000x600=n30, count_source=src))
    write(R / 'feasibility.csv', feas)
    def contrast(name):
        return float(name.rsplit('_c', 1)[1]) if '_c' in name else np.nan

    def best_set(rows):
        """Lowest-W and highest-W level, plus the level closest to their geometric mean."""
        if len(rows) < 3:
            return None
        lo, hi = min(rows, key=lambda r: r['W']), max(rows, key=lambda r: r['W'])
        mid = min((r for r in rows if r is not lo and r is not hi), key=lambda r: abs(np.log(r['W'] / np.sqrt(lo['W'] * hi['W']))))
        return dict(span=hi['W'] / lo['W'], n_levels_passing=len(rows), meets_factor_10=bool(hi['W'] / lo['W'] >= 10),
                    set=[dict(condition=r['condition'], W=r['W'], F=r['F'],
                              n_silent_knowable_lag_gt30=r['n_silent_knowable_lag_gt30_per2000x600']) for r in (lo, mid, hi)])
    ok = [r for r in feas if r['n_silent_knowable_lag_gt30_per2000x600'] >= 1000 and r['family'] != 'baseline']
    lm = [r for r in ok if r['family'] == 'landmark']
    out['best_sets'] = dict(
        landmark_any_contrast=best_set(lm),
        landmark_contrast_ge_0p5=best_set([r for r in lm if contrast(r['condition']) >= 0.5]),
        landmark_contrast_1_only=best_set([r for r in lm if contrast(r['condition']) == 1]),
        landmark_named_grid_only=best_set([r for r in lm if r['condition'].startswith('landmark_')]),
        tint=best_set([r for r in ok if r['family'] == 'tint']),
        tint_named_grid_only=best_set([r for r in ok if r['family'] == 'tint' and r['condition'] in
                                       {f'tint_d{d}_q{q}' for d in (1, 3, 10, 30) for q in ('0.25', '0.5')}]))
    out['n_failing_count'] = [r['condition'] for r in feas if 0 <= r['n_silent_knowable_lag_gt30_per2000x600'] < 1000]
    out['n_feasibility_rows'] = len(feas)
    (R / 'summary.json').write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
