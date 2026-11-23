#!/usr/bin/env python3
"""X0.1: the published value of every Part 2.2 result, written as prediction files before training.

    python -m project7_retention.reproduction.published --inputs DIR --stage STAGE \
        --predictions project7_retention/predictions

DIR holds the published tables, copied unchanged from project5_symmetry/Report/data/ (and the two
files named in SOURCES that live elsewhere). Nothing is recomputed from networks here: every value
is a group statistic of the stored per-network rows (mean, min, max, n), or a stored scalar.

For each result R the script writes STAGE/R/{published,acceptance,training}.json and freezes the
folder with the existing writer, project7_retention/analysis/pomdp_predictions.freeze, into
predictions/X0.1_<R>.json (timestamp and sha256 content hash; the file is opened with mode 'x',
so it is never overwritten).

Acceptance rule (one rule for every entry, fixed here before any X0.1 network is trained):
  rule A  the entry has per-network published values: PASS when the mean of the 3 reproduced seeds
          lies inside [published min, published max].
  rule B  the entry has one published scalar only: PASS when that scalar lies inside the
          [min, max] of the 3 reproduced seeds.
  rule C  the entry is a deterministic oracle or data quantity with no network: PASS when the
          reproduced value equals the published value to the printed precision (relative 1e-3).
Memory: the input tables, a few MB.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from project7_retention.analysis.pomdp_predictions import freeze

SOURCES = {
    'phase_block_fresh.csv': 'project5_symmetry/Report/data/phase_block_fresh.csv',
    'phase_s4_c4_block.csv': 'project5_symmetry/Report/data/phase_s4_c4_block.csv',
    'phase_horizon_k0.csv': 'project5_symmetry/Report/data/phase_horizon_k0.csv',
    'phase_horizon_k1.csv': 'project5_symmetry/Report/data/phase_horizon_k1.csv',
    'replay_k0.csv': 'project5_symmetry/Report/data/replay_k0.csv',
    'replay_k1.csv': 'project5_symmetry/Report/data/replay_k1.csv',
    'replay_k5.csv': 'project5_symmetry/Report/data/replay_k5.csv',
    'isotypic_symmetry.csv': 'project5_symmetry/Report/data/isotypic_symmetry.csv',
    'stats_results_srsa.csv': 'project5_symmetry/Report/archive/stats_results_srsa.csv',
    'weakbreak_snr.csv': 'project5_symmetry/Report/data/weakbreak_snr.csv',
    'stage2_retention_networks.csv': 'project5_symmetry/Report/data/stage2_retention_networks.csv',
    'r3eval_networks.csv': 'project5_symmetry/Report/data/r3eval_networks.csv',
    'worth_lref.csv': 'project5_symmetry/Report/data/worth_lref.csv',
    'payoff_ratio.txt': 'project5_symmetry/program/round6_review/data/payoff_ratio.txt',
    'r3causal_memory_networks.csv': 'project5_symmetry/Report/data/r3causal_memory_networks.csv',
    'dynamics_fixed_points_translation.csv': 'project5_symmetry/Report/data/dynamics_fixed_points_translation.csv',
    'dynamics_fixed_points_rotation.csv': 'project5_symmetry/Report/data/dynamics_fixed_points_rotation.csv',
    'dynamics_summary.csv': 'project5_symmetry/Report/data/dynamics_summary.csv',
    'pomdp_quantities.csv': 'project7_retention/reports/data/pomdp_quantities.csv',
}


def stat(values, source, filt, column, rule='A'):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return dict(rule=rule, n=int(len(v)), mean=float(v.mean()), min=float(v.min()), max=float(v.max()),
                values=[float(x) for x in v], source=source, filter=filt, column=column)


def scalar(value, source, where, rule):
    return dict(rule=rule, value=float(value), source=source, where=where)


def build(d: Path) -> dict:
    R = {}
    src = SOURCES

    # R1 quotient law: orbit-phase decoding, replicate sweep j1_main, leak-free block scheme
    pb = pd.read_csv(d / 'phase_block_fresh.csv')
    c4 = pd.read_csv(d / 'phase_s4_c4_block.csv')
    e = {}
    for (cond, hd), g in pb.groupby(['condition', 'hd_mode']):
        e[f'c2_phase_{cond}_{hd}'] = stat(g.phase_acc, src['phase_block_fresh.csv'],
                                          f'condition == {cond}, hd_mode == {hd}', 'phase_acc')
    for hd, g in c4.groupby('hd_mode'):
        e[f'c4_phase_s4_{hd}'] = stat(g.phase_acc, src['phase_s4_c4_block.csv'], f'hd_mode == {hd}', 'phase_acc')
    R['R1_quotient_law'] = dict(entries=e, training=['T_k5'],
                                analysis='project5_symmetry/analysis/phase_decoding_block.py (c2_block and c4_block)')

    # R2 RA against SCI: current code path (isotypic RA) and the archive values (deleted code)
    iso = pd.read_csv(d / 'isotypic_symmetry.csv')
    e = {}
    for cond, g in iso[iso.hd_mode == 'full'].groupby('condition'):
        e[f'ra_isotypic_{cond}_full'] = stat(g.RA, src['isotypic_symmetry.csv'], f'condition == {cond}, hd_mode == full',
                                             'RA')
    st = pd.read_csv(d / 'stats_results_srsa.csv')
    for metric in ('RA', 'SCI', 'C2_contrast', 'PAA_gain'):
        rows = st[st.metric == metric]
        seen = {}
        for _, r in rows.iterrows():
            seen[r.group_1] = (r.mean_1, r.n_1)
            seen[r.group_2] = (r.mean_2, r.n_2)
        for grp, (m, n) in sorted(seen.items()):
            e[f'archive_{metric}_{grp.lower()}'] = dict(scalar(m, src['stats_results_srsa.csv'], f'metric == {metric}, group {grp}',
                                                              'B'), n_published=int(n),
                                                       note='code that produced it was deleted (runpod_runner.py, git 411b7a58)')
    R['R2_ra_sci'] = dict(entries=e, training=['T_k5'],
                          analysis='project5_symmetry/analysis/run_spectrum.py (isotypic RA) and evaluation/metrics.py::sci '
                                   'on the full-encoding networks; archive RA used a deleted Pearson implementation')

    # R3 replay co-emerging with the fold at the same horizon k (C2 arena)
    e = {}
    for k in (0, 1, 5):
        rp = pd.read_csv(d / f'replay_k{k}.csv')
        rp = rp[rp.condition == 's2']
        for hd, g in rp.groupby('hd_mode'):
            e[f'replay_cov_ratio_k{k}_{hd}'] = stat(g.off_cov / g.wake_cov, src[f'replay_k{k}.csv'],
                                                    f'condition == s2, hd_mode == {hd}', 'off_cov / wake_cov')
    for k in (0, 1):
        ph = pd.read_csv(d / f'phase_horizon_k{k}.csv')
        for hd, g in ph.groupby('hd_mode'):
            e[f'phase_k{k}_{hd}'] = stat(g.phase_acc, src[f'phase_horizon_k{k}.csv'], f'hd_mode == {hd}', 'phase_acc')
    R['R3_replay_horizon'] = dict(entries=e, training=['T_k0', 'T_k1', 'T_k5'],
                                  analysis='project5_symmetry/analysis/run_replay.py and run_phase_decoding.py --group c2')

    # R4 compass ablation (current lineage: the const encoding removes the compass in training)
    e = {}
    for key in ('c2_phase_s2_full', 'c2_phase_s2_const'):
        e[key] = R['R1_quotient_law']['entries'][key]
    for key in ('replay_cov_ratio_k1_full', 'replay_cov_ratio_k1_const', 'replay_cov_ratio_k5_full',
                'replay_cov_ratio_k5_const'):
        e[key] = R['R3_replay_horizon']['entries'][key]
    R['R4_compass_ablation'] = dict(entries=e, training=['T_k5', 'T_k1'],
                                    analysis='as R1 and R3; the archive ablation (runpod_runner.py, 40,000 updates, '
                                             'zeroed or uniform heading) is not rerun: its runner was deleted')

    # R5 graded-cue sweep (original weakbreak lineage, translation)
    wb = pd.read_csv(d / 'weakbreak_snr.csv')
    e = {}
    for dp, g in wb.groupby('d_prime'):
        tag = f'{dp:.2f}'.replace('.', 'p')
        e[f'room_gen_d{tag}'] = stat(g.room_gen, src['weakbreak_snr.csv'], f'd_prime == {dp}', 'room_gen')
        e[f'room_seen_d{tag}'] = stat(g.room_seen, src['weakbreak_snr.csv'], f'd_prime == {dp}', 'room_seen')
    from scipy.stats import spearmanr
    e['spearman_room_gen_vs_dprime'] = scalar(spearmanr(wb.d_prime, wb.room_gen).statistic, src['weakbreak_snr.csv'],
                                              'Spearman over all 64 rows', 'B')
    R['R5_graded_cue'] = dict(entries=e, training=['T_wb'], analysis='project5_symmetry/analysis/run_weakbreak_snr.py')

    # R6 translated-room half-life, secondary clock (j3_comp, step 80000)
    s2r = pd.read_csv(d / 'stage2_retention_networks.csv')
    t = s2r[(s2r.store == 'compartment/translation') & (s2r.step.astype(str) == '80000')]
    e = dict(half_lag_net_logit=stat(t.half_lag_net_logit, src['stage2_retention_networks.csv'],
                                     'store == compartment/translation, step == 80000', 'half_lag_net_logit'),
             half_lag_net_knn=stat(t.half_lag_net_knn, src['stage2_retention_networks.csv'],
                                   'store == compartment/translation, step == 80000', 'half_lag_net_knn'))
    R['R6_half_life'] = dict(entries=e, training=['T_j3'], analysis='project5_symmetry/analysis/stage2_retention.py --knn')

    # R7 payoff ratio (oracle, no network) and the converged loss L_ref (networks)
    txt = (d / 'payoff_ratio.txt').read_text()
    num = lambda pat: float(re.search(pat, txt).group(1))  # noqa: E731
    lref = pd.read_csv(d / 'worth_lref.csv')
    e = dict(
        V_prediction_payoff=scalar(num(r'V \(prediction payoff per knowable room step\) = ([0-9.e-]+)'),
                                   src['payoff_ratio.txt'], 'line 2', 'C'),
        room_step_share_r=scalar(num(r'r = ([0-9.]+)'), src['payoff_ratio.txt'], 'line 1', 'C'),
        ratio_report_p0008_over_prediction=scalar(num(r'p = 0\.008: report payoff [0-9.e-]+, ratio to prediction ([0-9.]+)'),
                                                  src['payoff_ratio.txt'], 'line 4', 'C'),
        L_ref_val_loss_th0to5=stat(lref.val_loss_th0to5, src['worth_lref.csv'], 'all rows', 'val_loss_th0to5'),
    )
    pq = pd.read_csv(d / 'pomdp_quantities.csv')
    for c in (5, 80):
        row = pq[(pq.tag == f'contrast_corrected_c{c}') & (pq.latent == 'side')]
        assert len(row) == 1, (c, len(row))
        for k in (1, 5):
            e[f'contrast_corrected_c{c}_side_V{k}'] = scalar(row[f'value_k{k}_mean'].iloc[0], src['pomdp_quantities.csv'],
                                                             f'tag == contrast_corrected_c{c}, latent == side', 'C')
    R['R7_payoff_contrast'] = dict(entries=e, training=['T_j3'],
                                   analysis='worth_exact.py --part room and --part lref, payoff_ratio.py; '
                                            'project7_retention/analysis/pomdp_quantities.py for the contrast rows')

    # R8 room subspace W in the translation networks (dims at 95%, position R^2 with W ablated),
    # and the room-report arm's tail retention (round 3)
    mem = pd.read_csv(d / 'r3causal_memory_networks.csv')
    r3 = pd.read_csv(d / 'r3eval_networks.csv')
    e = dict(dimW_95=stat(mem.dimW_95, src['r3causal_memory_networks.csv'], 'all rows', 'dimW_95'),
             r2_ablW=stat(mem.r2_ablW, src['r3causal_memory_networks.csv'], 'all rows', 'r2_ablW'),
             r2_intact=stat(mem.r2_intact, src['r3causal_memory_networks.csv'], 'all rows', 'r2_intact'))
    for arm in ('roomaux', 'base_tr'):
        g = r3[(r3.arm == arm) & (r3.ckpt.astype(str) == 'final')]
        e[f'rho_tail_logit_{arm}'] = stat(g.rho_tail_logit, src['r3eval_networks.csv'], f'arm == {arm}, ckpt == final',
                                          'rho_tail_logit')
    R['R8_room_subspace'] = dict(entries=e, training=['T_j3'],
                                 analysis='project5_symmetry/analysis/r3_memory_ablation.py; stage2_retention.py on roomaux')

    # R9 dynamical-systems analyses: fixed points and the slowest Jacobian mode
    ft = pd.read_csv(d / 'dynamics_fixed_points_translation.csv')
    fr = pd.read_csv(d / 'dynamics_fixed_points_rotation.csv')
    ti = ft[(ft.finder == 'iterate') & (ft.condition == 'actual')]
    ri = fr[(fr.finder == 'iterate') & (fr.condition == 'identical')]
    one = ti.groupby('seed').apply(lambda g: float(((g['n_fp_tol0.01'] == 1) & (g.n_fp_shared_by_rooms >= 1)).mean()),
                                   include_groups=False)
    two = ri.groupby('seed').apply(lambda g: float((g['n_fp_tol0.01'] >= 2).mean()), include_groups=False)
    ds = pd.read_csv(d / 'dynamics_summary.csv')
    jac = ds[ds.table == 'jacobian'].set_index('group')
    e = dict(translation_frac_one_shared_fp=stat(one, src['dynamics_fixed_points_translation.csv'],
                                                 'finder == iterate, condition == actual; per seed, share of 20 positions '
                                                 'with n_fp_tol0.01 == 1 and n_fp_shared_by_rooms >= 1', 'per-seed fraction'),
             rotation_frac_two_or_more_fp=stat(two, src['dynamics_fixed_points_rotation.csv'],
                                               'finder == iterate, condition == identical; per seed, share of 20 positions '
                                               'with n_fp_tol0.01 >= 2', 'per-seed fraction'),
             jacobian_abs_lmax_translation=dict(rule='A', n=int(jac.loc['translation', 'n_networks']),
                                                mean=float(jac.loc['translation', 'abs_lmax_median']),
                                                min=float(jac.loc['translation', 'abs_lmax_min']),
                                                max=float(jac.loc['translation', 'abs_lmax_max']),
                                                source=src['dynamics_summary.csv'],
                                                note='published centre is the median over networks'),
             jacobian_abs_lmax_rotation=dict(rule='A', n=int(jac.loc['rotation', 'n_networks']),
                                             mean=float(jac.loc['rotation', 'abs_lmax_median']),
                                             min=float(jac.loc['rotation', 'abs_lmax_min']),
                                             max=float(jac.loc['rotation', 'abs_lmax_max']),
                                             source=src['dynamics_summary.csv'],
                                             note='published centre is the median over networks'))
    R['R9_dynamics'] = dict(entries=e, training=['T_j3'],
                            analysis='project5_symmetry/analysis/dynamics_jacobian.py --parts validate translation rotation aggregate')
    return R


ACCEPTANCE = dict(
    A='PASS when the mean of the 3 reproduced seeds lies inside [published min, published max]',
    B='PASS when the published scalar lies inside [min, max] of the 3 reproduced seeds',
    C='PASS when the reproduced value equals the published value within relative 1e-3 (no network involved)',
    seeds=[20, 21, 22],
    schedule='the original schedule of each result: 80,000 updates (training configs in configs/train/)')


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--inputs', required=True, type=Path)
    ap.add_argument('--stage', required=True, type=Path, help='new folder for the per-result source files')
    ap.add_argument('--predictions', required=True, type=Path)
    ap.add_argument('--only', nargs='*', default=None)
    a = ap.parse_args(argv)
    configs = Path(__file__).resolve().parent / 'configs' / 'train'
    for rid, r in build(a.inputs).items():
        if a.only and rid not in a.only:
            continue
        folder = a.stage / rid
        folder.mkdir(parents=True, exist_ok=False)
        json.dump(dict(result=rid, analysis=r['analysis'], entries=r['entries']), open(folder / 'published.json', 'x'),
                  indent=1, sort_keys=True)
        json.dump(ACCEPTANCE, open(folder / 'acceptance.json', 'x'), indent=1, sort_keys=True)
        json.dump({t: json.load(open(configs / f'{t}.json')) for t in r['training']}, open(folder / 'training.json', 'x'),
                  indent=1, sort_keys=True)
        path = freeze(f'X0.1_{rid}', [folder], a.predictions)
        print(path, json.load(open(path))['content_sha256'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
