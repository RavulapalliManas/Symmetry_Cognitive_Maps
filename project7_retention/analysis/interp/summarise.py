#!/usr/bin/env python3
"""Per-world summary of interp.py outputs (exploratory). Reads OUT/net/*.json, OUT/universality/*.json,
OUT/weights/*.json; writes OUT/summary.json and OUT/summary.csv (one row per world x step: the per-seed values and the
median). Holder labels come from the ideal-referenced hold table (latch/ideal/ideal_table.json, latch/m6/ideal_table.json):
rho at the required median lag >= 0.8 holds; M6 matched_junction has no row there and is labelled by the M6 finding
(merged maps, no causal side code in the matched series)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HOLD = {'rooms_translation': 'holds', 'cue_delay_10': 'holds', 'compartments_full': 'holds',
        'y3_wall_n1_r1': 'no', 'y3_odour_n1_r1': 'no', 'y3_vision_patch': 'no', 'matched_none': 'no',
        'matched_junction': 'no (no rho row)'}


def g(d, *ks):
    for k in ks:
        if d is None:
            return None
        d = d.get(k) if isinstance(d, dict) else None
    return d


def bin_row(d, b):
    for r in d.get('per_bin', []):
        if r['bin'] == b:
            return r
    return {}


def stat_cos(d, b1, b2):
    st = d.get('stationarity', {})
    bins = st.get('bins', [])
    if b1 in bins and b2 in bins:
        return st['raw_cos'][bins.index(b1)][bins.index(b2)]
    return None


def row_of(d):
    r = {}
    r['kQ'] = g(d, 'subspaces', 'kQ')
    r['latent_rows'] = g(d, 'subspaces', 'n_latent_rows')
    r['varQ'] = g(d, 'subspaces', 'var_frac_Q')
    r['Q_in_P'] = g(d, 'subspaces', 'overlap_Q_in_P')
    r['Q_in_P_rand'] = g(d, 'subspaces', 'overlap_random_expect')
    r['latE_in_P'] = g(d, 'subspaces', 'latent_energy_frac_in_P')
    r['axis_cos'] = g(d, 'latent_geometry', 'cross_group_cos_same_class')
    r['gain_cos'] = g(d, 'latent_geometry', 'abs_cos_with_group_mean_median')
    for k in ('pr_dim', 'frac_active', 'latent_n50', 'latent_n90', 'pose_n50', 'pose_n90', 'spearman_latent_vs_pose_energy'):
        r[k] = g(d, 'units', k)
    e0 = bin_row(d, 0).get('latent_energy_h')
    for b in (0, 1, 3, 9, 17, 33):
        br = bin_row(d, b)
        r[f'recQ_b{b}'] = g(br, 'latent_share_inQ', 'rec')
        r[f'obsQ_b{b}'] = g(br, 'latent_share_inQ', 'obs')
        r[f'actQ_b{b}'] = g(br, 'latent_share_inQ', 'act')
        r[f'E_b{b}/E_b0'] = (br.get('latent_energy_h') / e0) if (br.get('latent_energy_h') and e0) else None
        r[f'shalf_b{b}'] = br.get('split_half_cos')
        r[f'rows_b{b}'] = br.get('n_rows')
    r['poseP_rec_b9'] = g(bin_row(d, 9), 'pose_share_inP', 'rec')
    r['poseP_obs_b9'] = g(bin_row(d, 9), 'pose_share_inP', 'obs')
    r['stat_b1_b3'] = stat_cos(d, 1, 3)
    r['stat_b1_b9'] = stat_cos(d, 1, 9)
    r['stat_b3_b17'] = stat_cos(d, 3, 17)
    r['stat_b9_b33'] = stat_cos(d, 9, 33)
    r['seq_entropy'] = g(d, 'sequentiality', 'peak_entropy')
    r['seq_ridge'] = g(d, 'sequentiality', 'ridge_to_background')
    c = d.get('connectivity', {})
    for k in ('schur_offdiag_over_diag', 'henrici', 'spectral_radius', 'eff_rank_W', 'rel_change_W', 'rel_change_Win', 'eff_rank_dW',
              'dW_top5_left_overlap_Q', 'dW_top5_right_overlap_Q', 'dW_top5_left_overlap_P', 'schur_offdiag_over_diag_dW',
              'W_out_Q_enrichment'):
        r[k] = c.get(k)
    j = d.get('jacobian_traj_mean', {})
    r['J_schur'] = j.get('schur_offdiag_over_diag')
    r['J_henrici'] = j.get('henrici')
    r['J_eig1'] = (j.get('eig_abs_top5') or [None])[0]
    r['J_gain2_Q'] = j.get('gain2_along_Q_median')
    ab = d.get('ablation', {})
    r['abl_base'] = ab.get('base_mse_hold')
    r['abl_dQ'] = ab.get('dmse_Q')
    r['abl_dRand'] = (ab.get('dmse_random') or [None])[0]
    r['abl_fracRand>=Q'] = ab.get('frac_random_ge_Q')
    r['abl_varQ/varRand'] = (ab['var_frac_Q'] / ab['var_frac_random_median']) if ab.get('var_frac_random_median') else None
    r['abl_dyn_dQ'] = g(ab, 'dynamic', 'dmse_Q')
    r['abl_dyn_dRand'] = (g(ab, 'dynamic', 'dmse_random') or [None])[0]
    r['abl_offset'] = ab.get('target_offset')
    r['readout_spearman'] = g(d, 'readout', 'spearman_WoutQ_vs_dO')
    de = d.get('decoders', {})
    r['lat_acc'] = de.get('latent_acc_online_heldout')
    r['lat_chance'] = de.get('latent_chance')
    r['pose_acc'] = de.get('pose_acc_online')
    r['pose_adj_true'] = de.get('pose_adjacency_true_seq')
    r['pose_adj_dec'] = de.get('pose_adjacency_online_decoded')
    dk = d.get('dark', {})
    for t in ('5', '20', '100', '1000'):
        r[f'dark_sep_t{t}'] = g(dk, 'pair_sep_ratio_median', t)
    r['n_fp'] = dk.get('n_distinct_fixed_points')
    r['n_conv'] = dk.get('n_converged')
    r['n_starts'] = dk.get('n_starts')
    fps = dk.get('fixed_points') or []
    r['fp_eig1_max'] = max((f['eig_abs_top5'][0] for f in fps), default=None)
    r['fp_slow5_Q_max'] = max((f['slow5_overlap_Q'] for f in fps if f.get('slow5_overlap_Q') is not None), default=None)
    r['fp_latent_argmax'] = '/'.join(str(int(np.argmax(f['latent_proba']))) for f in fps if f.get('latent_proba'))
    off = d.get('offline', {})
    for cnd in ('silent', 'noise0.03', 'noise0.1', 'imagine'):
        o = off.get(cnd, {})
        r[f'{cnd}_pose_change'] = o.get('pose_change_rate')
        r[f'{cnd}_pose_adj'] = o.get('pose_adjacency')
        r[f'{cnd}_pose_adj_shuf'] = o.get('pose_adjacency_shuffle')
        r[f'{cnd}_pose_cos'] = o.get('pose_cos_median')
        r[f'{cnd}_lat_entropy'] = o.get('latent_entropy_median')
        r[f'{cnd}_lat_dominant'] = o.get('latent_dominant_frac_mean')
        r[f'{cnd}_lat_switch'] = o.get('latent_switch_rate')
        r[f'{cnd}_norm_ratio'] = (o['norm_median'] / o['online_norm_median']) if o.get('online_norm_median') else None
    r['lat_entropy_online'] = de.get('latent_entropy_online_median')
    r['pose_cos_online'] = de.get('pose_cos_online_median')
    r['peak_mb'] = d.get('peak_rss_mb')
    r['fwd_check'] = d.get('fwd_check_maxabs')
    return r


def med(vals):
    v = [x for x in vals if isinstance(x, (int, float)) and x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else None


def main(out):
    out = Path(out)
    nets, seen, dup = {}, {}, []
    for sub in ('net', 'net_mac'):                      # cpu-angad copy first; the Mac copy only when cpu-angad has none
        for f in sorted((out / sub).glob('*.json')):
            d = json.loads(f.read_text())
            if f.name in seen:
                dup.append((f.name, seen[f.name], row_of(d)))
                continue
            seen[f.name] = row_of(d)
            nets.setdefault((d['tag'], str(d['step'])), []).append((d['seed'], seen[f.name], f'{sub}/{f.name}'))
    # cross-host check: relative difference of every scalar between the two copies
    xh = []
    for name, ra, rb in dup:
        for k, va in ra.items():
            vb = rb.get(k)
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and np.isfinite(va) and np.isfinite(vb):
                xh.append((abs(va - vb) / max(abs(va), abs(vb), 1e-12), name, k, va, vb))
    xh.sort(reverse=True)
    rows = []
    for (tag, step), lst in sorted(nets.items()):
        keys = list(lst[0][1])
        row = dict(world=tag, step=step, hold=HOLD.get(tag), n=len(lst), seeds=[s for s, _, _ in lst],
                   files=[fn for _, _, fn in lst])
        for k in keys:
            vals = [r[k] for _, r, _ in lst]
            row[k] = med(vals) if all(isinstance(v, (int, float)) or v is None for v in vals) else '|'.join(map(str, vals))
            row[k + '__seeds'] = vals
        rows.append(row)
    uni = {}
    for f in sorted((out / 'universality').glob('*.json')):
        d = json.loads(f.read_text())
        uni[(d['tag'], str(d['step']))] = d['rows']
    for row in rows:
        u = uni.get((row['world'], row['step']))
        if u:
            row['uni_cca20'] = med([x.get('cca_pca20_top10') for x in u])
            row['uni_ccaQ'] = med([x.get('cca_latentQ_mean') for x in u])
            row['uni_ccaQ_top1'] = med([x.get('cca_latentQ_top1') for x in u])
    wts = {}
    for f in sorted((out / 'weights').glob('*.json')):
        d = json.loads(f.read_text())
        wts.setdefault(d['tag'], []).append(d['rows'])
    summary = dict(rows=rows, weights=wts, cross_host=dict(n_pairs=len(dup), n_scalars=len(xh),
                   median_rel_diff=float(np.median([x[0] for x in xh])) if xh else None,
                   frac_rel_diff_gt_0p01=float(np.mean([x[0] > 0.01 for x in xh])) if xh else None, worst20=xh[:20]))
    (out / 'summary.json').write_text(json.dumps(summary, indent=1, default=str))
    flat_keys = [k for k in rows[0] if not k.endswith('__seeds')] if rows else []
    with open(out / 'summary.csv', 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=flat_keys + ['uni_cca20', 'uni_ccaQ', 'uni_ccaQ_top1'], extrasaction='ignore')
        wr.writeheader()
        for r in rows:
            wr.writerow(r)
    print(len(rows), 'rows ->', out / 'summary.csv')
    print('cross-host', summary['cross_host']['n_pairs'], summary['cross_host']['median_rel_diff'], summary['cross_host']['frac_rel_diff_gt_0p01'])
    for x in xh[:12]:
        print('  ', x)


if __name__ == '__main__':
    main(sys.argv[1])
