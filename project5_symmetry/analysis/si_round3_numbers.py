"""Print every number used in the program sections of the Supplementary Information (rounds 1-3), recomputed
from Report/data/*.csv. Nothing is copied from notes or agent reports. Light: reads CSVs only.

    cd project5_symmetry && python3 analysis/si_round3_numbers.py > program/si_round3_numbers_output.txt
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / 'Report/data'
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 500)


def rd(f):
    return pd.read_csv(D / f)


def hdr(s):
    print('\n' + '=' * 8, s, '=' * 8)


# ---------------------------------------------------------------- 1. exact ceiling
hdr('1. Exact ceiling B')
v = rd('ceiling_validation_curves.csv')
print('validation, B at last step:', v[v.t == v.t.max()].groupby(['world', 'signal']).B_mean.mean().round(4).to_dict())
c = rd('ceiling_open_curves.csv')
print('trajectories per curve:', c.n_traj.unique(), '| steps per trajectory:', c.t.max())
four = c[(c.label == 'four') & (c.t > 100)].groupby('signal').B_mean.mean().round(4)
print('C4 four-way label, B (t > 100):', four.to_dict())
h = c[c.label == 'half']
tab = pd.concat([h.groupby(['world', 'signal']).B_mean.mean().rename('B_mean_all_t'),
                 h[h.t > 100].groupby(['world', 'signal']).B_mean.mean().rename('B_t>100'),
                 h[h.t > 100].groupby(['world', 'signal']).CIL_stationary.mean().rename('CIL'),
                 h[h.B_mean >= 0.999].groupby(['world', 'signal']).t.min().rename('t_first_B>=0.999')], axis=1)
ph = rd('phase_block_fresh.csv'); ph['signal'] = ph.hd_mode.replace({'parity': 'flip'})
ph = ph.rename(columns={'condition': 'world'}).groupby(['world', 'signal']).phase_acc.agg(['mean', 'min', 'max', 'count'])
ph.columns = ['net_mean', 'net_min', 'net_max', 'n_networks']
print(pd.concat([tab, ph], axis=1).round(3).to_string())
fold = ph.loc[[('s2', 'axis'), ('s2', 'const'), ('s4', 'axis'), ('s4', 'const')]]
print('folded cells, network mean range: %.3f-%.3f' % (fold.net_mean.min(), fold.net_mean.max()))
s = rd('ceiling_tworoom_summary.csv')
print(s[['world', 'signal', 'room_steps', 'frac_room_steps_ge_099', 'B_room_mean', 'frac_traj_ever_traversed',
         'n_room_entries', 'frac_entries_ge099_by_k5']].round(4).to_string(index=False))
f = rd('ceiling_tworoom_flag.csv'); f = f[f.signal == 'full']
print(f[['world', 'category', 'n_steps', 'B_mean', 'frac_ge_099']].round(4).to_string(index=False))
t = f[f.world == 'translation'].set_index('category').n_steps
forced = t['junction not seen (any)']; know = t['junction seen, no full traversal'] + t['after first full traversal (both doors visited)']
print(f'translation: forced {forced} + knowable {know} = {forced + know}; forced share {forced / (forced + know):.4f}, '
      f'knowable share {know / (forced + know):.4f}')

# ---------------------------------------------------------------- 2. pipeline ceiling
hdr('2. Decoder pipeline and its ceiling')
pc = pd.concat([rd(f'pipeline_ceiling_networks_{w}_{g}.csv') for w in ('s1', 's2') for g in ('full', 'flip')])
print(pc.pivot_table(index='code', columns=['condition', 'signal'], values='acc_linear').round(3).to_string())
print('per code, range over the 4 cells:', pc.groupby('code').acc_linear.agg(['min', 'max']).round(3).to_dict('index'))
print('n test steps per cell:', pc.n_test_steps.unique())
sp = rd('specpipe_place.csv'); sp = sp[sp.code.str.startswith('place_')].copy(); sp['width'] = sp.code.str[6:].astype(float)
print('place codes, logistic accuracy by width (mean, min, max over 4 cells):')
print(sp.groupby('width').acc_logistic.agg(['mean', 'min', 'max', 'count']).round(3).to_string())
g = rd('gap_networks.csv')
for (w, sg), x in g.groupby(['condition', 'signal']):
    print(f'{w} {sg}: n={len(x)} linear {x.acc_linear.mean():.3f} mlp {x.acc_mlp.mean():.3f} knn {x.acc_knn.mean():.3f} '
          f'B {x.B_test.mean():.3f} | B-linear {(x.B_test - x.acc_linear).mean():.3f} | mlp-linear mean {(x.acc_mlp - x.acc_linear).mean():+.3f} '
          f'max {(x.acc_mlp - x.acc_linear).max():+.3f}, n(>0.01) {((x.acc_mlp - x.acc_linear) > 0.01).sum()}')
gap = (g.B_test - g.acc_linear).groupby([g.condition, g.signal]).mean()
print('gap B - linear, range over cells: %.3f-%.3f' % (gap.min(), gap.max()))
tg = rd('gap_tags.csv'); e = tg[tg.tag == 'cil_unamb'].groupby(['condition', 'signal']).err_share_linear.mean()
print('share of linear errors on steps where the current input fixes the label: %.2f-%.2f' % (e.min(), e.max()))
sn = rd('specpipe_networks.csv'); ss = rd('specpipe_summary.csv').set_index('group')
print('networks n=%d, Spearman(logistic accuracy, kernel-target alignment) = %.2f' % (len(sn), spearmanr(sn.acc_logistic, sn.kta).correlation))
print('theory MAE: place %.3f (n=%d), networks %.3f (bias %.3f); shuffled-eigenvalue MAE place %.2f, networks %.2f'
      % (ss.loc['place', 'mae_krr'], ss.loc['place', 'n_units'], ss.loc['networks', 'mae_krr'], ss.loc['networks', 'bias_krr'],
         ss.loc['place', 'mae_krr_shuf_meanpred'], ss.loc['networks', 'mae_krr_shuf_meanpred']))
print('mean KTA: place %.3f, networks %.3f' % (ss.loc['place', 'mean_kta'], ss.loc['networks', 'mean_kta']))

# ---------------------------------------------------------------- 3. worth
hdr('3. Predictive worth')
lr = rd('worth_lref.csv').val_loss_th0to5
print('L_ref mean %.3e, n=%d, range %.3e-%.3e' % (lr.mean(), len(lr), lr.min(), lr.max()))
w = rd('worth_summary.csv'); w = w[w.signal == 'full']
print(w.pivot_table(index=['arrangement', 'subset', 'k'], columns='conditioning', values='v').round(3).to_string())
print(w[w.k == 5][['arrangement', 'conditioning', 'subset', 'n_steps', 'frac_steps_nonzero']].round(4).to_string(index=False))

# ---------------------------------------------------------------- 4. retention
hdr('4. Retention (Definition 5 lag), translation, final networks')
b = rd('stage2_retention_bins.csv')
b = b[(b['mode'] == 'translation') & (b.step.astype(str) == '80000') & (b.tint == 0)].dropna(subset=['net_logit'])
print(b.groupby(['lo', 'hi']).agg(n_networks=('seed', 'nunique'), n_scored=('n_scored', 'sum'), R=('net_logit', 'mean'),
                                   R_min=('net_logit', 'min'), F=('F', 'mean'), B=('B', 'mean'), rho=('rho_net_logit', 'mean')).round(3).to_string())
o = rd('stage2_retention_omega.csv'); o = o[o.arm == 'translation'].set_index('quantity')
for q in ['half_lag_net_logit', 'half_lag_net_knn', 'Omega_tail', 'fit_rmse_net_logit', 'frac_room_B_ge099']:
    print(f'{q}: {o.loc[q, "mean"]:.3f} [{o.loc[q, "ci_lo"]:.3f}, {o.loc[q, "ci_hi"]:.3f}], n={int(o.loc[q, "n_networks"])}')
print('retained fraction 1 - Omega_tail: %.3f [%.3f, %.3f]' % (1 - o.loc['Omega_tail', 'mean'], 1 - o.loc['Omega_tail', 'ci_hi'], 1 - o.loc['Omega_tail', 'ci_lo']))
rn = rd('stage2_retention_networks.csv'); print('rotation silent fraction:', rn[rn['mode'] == 'rotation'].silent_frac.unique())
r = rd('reconcile_summary.csv'); print(r[['config', 'factor', 'n_networks', 'half_lag_own_rho_mean']].round(2).to_string(index=False))
oth = r[r.config.str.match(r'^(O[13-8]|P[1345])_')]
dev = (oth.half_lag_own_rho_mean - np.where(oth.config.str.startswith('O'), r.set_index('config').loc['O0_replica', 'half_lag_own_rho_mean'],
                                            r.set_index('config').loc['P0_replica', 'half_lag_own_rho_mean'])).abs()
print('largest shift from a single non-lag factor: %.2f steps' % dev.max())
j = rd('reconcile_joint_summary.csv'); print(j.round(2).to_string(index=False))

# ---------------------------------------------------------------- 5. bisimulation
hdr('5. k-step predictive equivalence')
ex = rd('bisim_exact_worthtraj.csv').iloc[0]
print('post-junction steps %d: frac d1 %.4f, d5 %.4f, Va5 nonzero %.4f, agreement %.3f' % (ex.n_steps, ex.frac_d1, ex.frac_d5, ex.frac_Va5_nonzero, ex.agree_d5_Va5nz))
bs = rd('bisim_decode_bins.csv'); bs = bs[~bs.network.str.startswith('gt_')]
print('networks:', bs.network.nunique())
print(bs[bs.group.str.contains('since_junction_last')].groupby(['group', 'bin']).agg(net=('net_logit', 'mean'), floor=('mem_logit', 'mean'),
      n_total=('n_scored', 'sum'), n_per_network=('n_scored', 'mean')).round(3).to_string())
print(bs[bs.group == 'door_distance'].groupby('bin')[['net_logit', 'mem_logit']].mean().round(3).to_string())
sq = rd('bisim_decode_spearman.csv')
print('Spearman over door-distance bins (median over %d networks): acc vs frac d5 %.2f; acc-F vs frac d5 %.2f; '
      'lag>20 only: acc vs d5 %.2f, acc-F vs d5 %.2f; acc vs frac d1 defined in %d networks'
      % (len(sq), sq.spearman_acc_vs_frac_d5.median(), sq.spearman_accminusF_vs_frac_d5.median(),
         sq['lag>20_spearman_acc_vs_frac_d5'].median(), sq['lag>20_spearman_accminusF_vs_frac_d5'].median(), sq.spearman_acc_vs_frac_d1.notna().sum()))

# ---------------------------------------------------------------- 6. memory subspace
hdr('6. Memory subspace W (translation)')
m = rd('r3causal_memory_networks.csv'); m = m[m.tag == 'network']
for c_ in ['dimW_80', 'dimW_90', 'dimW_95', 'dimW_99', 'n_episodes_fit', 'n_states_q', 'intact_acc_q', 'ablW_acc_q', 'floor_q',
           'ablW_minus_floor_q', 'max_bin_ablW_minus_floor', 'rand_acc_q', 'drop_W', 'drop_rand', 'r2_intact', 'r2_ablW',
           'r2_rand_mean', 'rand_var_ratio_mean', 'fixed_intact_acc_q', 'fixed_ablW_acc_q', 'fixed_rand_acc_q']:
    print(f'{c_}: min {m[c_].min():.4f} median {m[c_].median():.4f} max {m[c_].max():.4f}')
print('n networks', len(m), '| M1 held in', int(m.M1.sum()), '| M2 held in', int(m.M2.sum()), '| M3 held in', int((m.M3.astype(str) == 'True').sum()))
print('M1 failures:', m.loc[~m.M1.astype(bool), ['seed', 'max_bin_ablW_minus_floor']].round(3).to_dict('records'))
print('qualifying lags:', m.qualifying_lags.unique().tolist())
mb = rd('r3causal_memory_bins.csv'); mb = mb[mb.tag == 'network'].dropna(subset=['intact'])
print(mb.groupby(['lo', 'hi']).agg(n_networks=('seed', 'nunique'), n_scored=('n_scored', 'sum'), intact=('intact', 'mean'),
                                    ablW=('ablW', 'mean'), random=('rand_mean', 'mean'), floor=('mem', 'mean')).round(3).to_string())
sw = rd('r3causal_memory_swap.csv'); sw = sw[sw.tag == 'network']
print(sw.groupby('lag').agg(n_networks=('seed', 'nunique'), n_episodes=('n', 'sum'), intact_correct=('intact_correct', 'mean'),
                            flip=('flip', 'mean'), flip_min=('flip', 'min'), flip_max=('flip', 'max'), control=('flip_control', 'mean'),
                            flip_plus3=('flip_plus3', 'mean')).round(3).to_string())
for L in (8, 10):
    print(f'lag {L}: networks with flip >= 0.8: {(sw[sw.lag == L].flip >= 0.8).sum()} of {sw[sw.lag == L].seed.nunique()}')
st = rd('r3causal_memory_selftest_networks.csv')
print(st[['tag', 'planted_u_in_W', 'dimW_95', 'n_qualifying_bins', 'M1', 'M2', 'M3']].to_string(index=False))

# ---------------------------------------------------------------- 7. dynamics
hdr('7. Dynamics')
dy = rd('dynamics_summary.csv'); dy = dy[dy.table == 'jacobian']
print(dy[['group', 'n_networks', 'abs_lmax_median', 'tau_lmax_median', 'ovU_top5_mean', 'ovU_null', 'ovU_n_networks_above_null',
          'ovpos_top5_mean', 'ovpos_null']].round(3).to_string(index=False))
dv = rd('dynamics_validation.csv'); print(dv[['test', 'abs_l1', 'tau_lmax', 'tau_lin_follow', 'expected_tau', 'n_fp_iterate', 'expected_iterate']].round(3).to_string(index=False))
ft = rd('dynamics_fixed_points_translation.csv'); ft = ft[ft.finder == 'iterate']
print(f'translation, iterate: positions {len(ft)}, networks {ft.seed.nunique()}, exactly one point {(ft["n_fp_tol0.01"] == 1).sum()}')
fr = rd('dynamics_fixed_points_rotation.csv'); fr = fr[fr.finder == 'iterate']
for cond, x in fr.groupby('condition'):
    y = x[x['n_fp_tol0.01'] >= 2]
    print(f'rotation {cond}: positions {len(x)}, 2+ points {len(y)}, per network {y.seed.value_counts().sort_index().to_dict()}, '
          f'2+ points with no point shared by the two rooms {(y.n_fp_shared_by_rooms == 0).sum()}')
ms = rd('r3man_summary.csv')
for grp in ['s1_full', 's1_axis', 's2_full', 's2_axis']:
    a = ms[(ms.prediction == 'S1') & (ms.group == grp)].iloc[0]; b2 = ms[(ms.prediction == 'S2') & (ms.group == grp)].iloc[0]
    print(f'{grp}: n={int(a.n_networks)} tangent dim {a.dim_k20_median:.0f}; overlap ratio {a.ov_ratio_k20_median:.2f} (min {a.ov_ratio_k20_min:.2f}); '
          f'|lambda| tangent {a.rhoT:.2f} normal {a.rhoN:.2f}; S1 {int(a.n_S1)}/{int(a.n_networks)} | FTLE |exp| tangent {b2.ftle_abs_T:.3f} '
          f'normal {b2.ftle_abs_N:.3f}; S2 {int(b2.n_S2)}/{int(b2.n_networks)}')
f1 = ms[ms.prediction == 'F1'].iloc[0]
print('F1: lead FTLE of W %.3f, tau %.2f (range %.2f-%.2f), random-direction tau %.2f, target %.2f, held %d/%d'
      % (f1.leadW, f1.tau_leadW, f1.tau_min, f1.tau_max, f1.tau_leadR, f1.tau_target, f1.n_F1, f1.n_networks))
f2 = rd('r3man_f2_trials.csv'); f2['lag'] = f2.dec_lat_first.fillna(30)   # never switched within 30 steps: censored at 30
f2 = f2.dropna(subset=['contraction_ftle'])
pn = {k: spearmanr(z.lag, z.contraction_ftle).correlation for k, z in f2.groupby('seed')}
f2n = f2.dropna(subset=['contraction_nonlinear'])
print('F2: trials %d (networks %d, censored at 30: %d); Spearman(lag, FTLE contraction) %.3f; per network %.3f to %.3f, negative in %d; '
      'Spearman(lag, nonlinear contraction) %.3f (n=%d)'
      % (len(f2), f2.seed.nunique(), f2.dec_lat_first.isna().sum(), spearmanr(f2.lag, f2.contraction_ftle).correlation,
         min(pn.values()), max(pn.values()), sum(v < 0 for v in pn.values()),
         spearmanr(f2n.lag, f2n.contraction_nonlinear).correlation, len(f2n)))
print('F2 summary row:', ms[ms.prediction == 'F2'].iloc[0][['spearman_lag_ftle', 'spearman_lag_nonlinear', 'basin_depth_reference']].to_dict())
g1 = ms[ms.prediction == 'G1'][['group', 'lo', 'hi', 'n_networks', 'n_pairs_median', 'ratio_corr', 'ratio_corr_min', 'ratio_corr_max', 'null_ratio']]
print(g1.round(3).to_string(index=False))
g2 = ms[ms.prediction == 'G2'][['group', 'n_networks', 'id_A', 'id_B', 'id_min', 'id_max', 'id_union', 'added', 'added_max']]
print(g2.round(3).to_string(index=False))
l1 = ms[ms.prediction == 'L1'].iloc[0]
print('L1: captured W-to-W %.3f (null %.3f), input-to-W %.3f (null %.3f), PR of W %.1f (random subspace %.1f), top-20 singular share %.3f, held %d/%d'
      % (l1.cap_WW, l1.cap_WW_null, l1.cap_in, l1.cap_in_null, l1.PR_V, l1.PR_V_random, l1.sv_share_top20, l1.n_L1, l1.n_networks))
tn = rd('r3man_trans_networks.csv')
print('L1 per network: cap_WW %.3f-%.3f, PR_V %.1f-%.1f' % (tn.cap_WW.min(), tn.cap_WW.max(), tn.PR_V.min(), tn.PR_V.max()))
mv = rd('r3man_validation.csv'); print(mv[['test', 'passed']].to_string(index=False))

# ---------------------------------------------------------------- 8. teleportation
hdr('8. Teleportation')
tc = rd('teleport_curves.csv'); tnw = rd('teleport_networks.csv')
print('round 2: networks per mode', tnw.groupby('mode').size().to_dict(), 'teleports per network', tnw.n_probe.unique())
print(tnw.groupby('mode')[['frac_switch_within1', 'mixed_frac_k0_4']].median().round(3).to_string())
x = tc[(tc['mode'] == 'rotation') & (tc.cond == 'teleport')].groupby('k').frac_mixed.mean()
print('round 2 rotation, mixed fraction peak %.3f at k=%d' % (x.max(), x.idxmax()))
rs = rd('r3tele_strata.csv')
print(rs[rs.cond == 'teleport'][['mode', 'stratum', 'level', 'n', 'n_networks', 'dec_median', 'dec_net_median_min', 'dec_net_median_max',
                                 'dec_stable_median', 'df_median', 'df_tie_frac', 'ideal_median', 'ideal_never', 'oracle_win', 'oracle_tie']].round(3).to_string(index=False))
rot = rs[(rs['mode'] == 'rotation') & (rs.cond == 'teleport') & (rs.stratum != 'all')]
print('rotation strata: decoder median lag %.0f-%.0f; network-prediction median lag %.0f-%.0f' % (rot.dec_median.min(), rot.dec_median.max(), rot.df_median.min(), rot.df_median.max()))
sh = rs[(rs['mode'] == 'rotation') & (rs.cond == 'sham') & (rs.stratum == 'all')].iloc[0]
print('rotation sham: decoder never switches on %.3f' % sh.dec_never)
tr = rd('r3tele_trials.csv'); tt = tr[(tr['mode'] == 'rotation') & (tr.cond == 'teleport')]
print('rotation teleports %d; decoder lag <= 1 on %.3f' % (len(tt), (tt.dec_lat_first <= 1).mean()))
rn3 = rd('r3tele_networks.csv'); print(rn3.groupby('mode')[['dec_acc_heldout', 'dec_acc_lag3_8', 'max_abs_p_tel_minus_sham', 'n_probe']].agg(['min', 'max']).round(3).to_string())
dl = rd('r3tele_decoder_lag.csv'); dl = dl[dl['mode'] == 'translation'].groupby('lag').acc.mean()
print('translation retention decoder, held-out accuracy by lag:', dl.loc[[8, 9, 10, 12, 15, 20, 25, 30]].round(3).to_dict())
r3c = rd('r3tele_curves.csv'); xx = r3c[(r3c['mode'] == 'translation') & (r3c.cond == 'teleport')].groupby('k').dec_frac_other.mean()
print('translation teleport, fraction reading the other room at k=0,3,6,9:', xx.loc[[0, 3, 6, 9]].round(3).to_dict())
an = rd('r3causal_attractor_networks.csv'); an = an[an.tag == 'network']
for c_ in ['lag_intact_median', 'frac_intact_within1', 'frac_kickB_within1', 'frac_kickRand_within1', 'lag_kickRand_median',
           'frac_old_basin_held', 'spearman_lag_depth_held', 'spearman_lag_depth_dyn']:
    print(f'attractor {c_}: min {an[c_].min():.3f} median {an[c_].median():.3f} max {an[c_].max():.3f}')
print('attractor: networks', len(an), 'teleports per network', an.n_probe.unique(), '| depth correlation positive in', (an.spearman_lag_depth_held > 0).sum())
at = rd('r3causal_attractor_trials.csv'); at = at[at.tag == 'network']
hd_ = at.dropna(subset=['depth_held'])
print('pooled Spearman(lag, depth held) %.3f (n=%d); pooled Spearman(lag, depth dyn) %.3f (n=%d); old basin under held input on %.3f of teleports'
      % (spearmanr(hd_.lag_intact, hd_.depth_held).correlation, len(hd_), spearmanr(at.lag_intact, at.depth_dyn).correlation, len(at), at.held_old_basin_at0.mean()))
ob = at[at.held_old_basin_at0.astype(bool)]; nb = at[~at.held_old_basin_at0.astype(bool)]
print('median lag with old basin %.1f (n=%d), without %.1f (n=%d)' % (ob.lag_intact.median(), len(ob), nb.lag_intact.median(), len(nb)))
ast_ = rd('r3causal_attractor_selftest_networks.csv')
print(ast_[['tag', 'lag_intact_median', 'frac_kickB_within1', 'frac_kickRand_within1', 'frac_old_basin_held', 'spearman_lag_depth_held']].round(3).to_string(index=False))

# ---------------------------------------------------------------- 9. group, remapping, CKA, machine
hdr('9. Group representation, remapping, CKA, causal-state machine')
gr = rd('grouprep_summary.csv'); gr = gr[gr.var_keep.astype(str) == '0.99']
print(gr[['arena', 'hd', 'group', 'n', 'ev_med', 'ev_null_med', 'inv_err_med', 'phi_med', 'share_nontriv_R_med', 'comm_rec_med',
          'comm_rec_rand_med_med', 'comm_in_med', 'comm_in_rand_med_med']].round(3).to_string(index=False))
gr2 = rd('grouprep_summary.csv'); gr2 = gr2[gr2.var_keep.astype(str) == 'rel']
print('reliability cut:', gr2[['arena', 'hd', 'group', 'comm_rec_med', 'comm_rec_rand_med_med']].round(3).to_string(index=False))
rm = rd('remap_summary.csv')
print(rm[['mode', 'n_networks', 'median_pv_room_raw', 'median_pv_room_centred', 'median_pv_arena_raw', 'median_pv_arena_centred',
          'median_pv_room_nonmatched_raw', 'median_pv_splithalf_A_raw', 'median_frac_kept', 'median_frac_moved', 'median_frac_one_room',
          'median_frac_kept_of_units']].round(3).to_string(index=False))
for hd in ('full', 'parity', 'axis'):
    k = rd(f'cka_pairs_{hd}.csv'); sh_ = rd(f'cka_splithalf_{hd}.csv')
    print(f'CKA {hd}: pairs {len(k)}; cross-half S {k.cka_S_xhalf.median():.3f}, A {k.cka_A_xhalf.median():.3f}; S > A in {(k.cka_S_xhalf > k.cka_A_xhalf).sum()}/{len(k)}; '
          f'same-trajectory A {k.cka_A.median():.3f}; split-half A {sh_.cka_A_splithalf.median():.3f}; permuted-control A {k.cka_A_perm.median():.3f}')
au = rd('automaton_summary.csv'); sel = au[(au.labels == 'true') & (au.level == 'k5')]
print(sel[['world', 'signal', 'kind', 'n_codes', 'ari_kmeans_all_mean', 'trans_consistency_mean']].round(3).to_string(index=False))
an2 = rd('automaton_networks.csv'); an2 = an2[(an2.kind == 'trained') & (an2.labels == 'true') & (an2.level == 'k5')]
print('trained ARI range %.3f-%.3f, transition agreement range %.3f-%.3f (codes %d)' % (an2.ari_kmeans_all.min(), an2.ari_kmeans_all.max(),
      an2.trans_consistency.min(), an2.trans_consistency.max(), len(an2)))
print(an2.groupby(['world', 'signal'])[['ari_kmeans_all', 'trans_consistency']].agg(['min', 'max']).round(3).to_string())
sz = rd('automaton_sizes.csv'); print(sz[sz.steps == 'all_t'][['world', 'signal', 'N_world_states', 'M_k1', 'M_k5', 'M_kinf']].to_string(index=False))
print('causal-state machine brute-force validation, agreement min %.3f over %d checks' % (rd('automaton_validation.csv').agreement.min(), len(rd('automaton_validation.csv'))))

# ---------------------------------------------------------------- extra checks for section 1
hdr('1b. Ceiling checks')
print('toy worlds, B over all steps (min, max):', v.groupby(['world', 'signal']).B_mean.agg(['min', 'max']).round(4).to_dict('index'))
print('B >= current-input limit at every step (B_mean - CIL_exact_t min): %.4f' % (c.B_mean - c.CIL_exact_t).min())

# ---------------------------------------------------------------- 10. retrained controls
hdr('10. Retrained controls (r3eval)')
ar = rd('r3eval_arms.csv'); pr = rd('r3eval_paired.csv'); nw = rd('r3eval_networks.csv'); fp_ = rd('r3eval_fixed_points.csv'); vd = rd('r3eval_verdicts.csv')
print('networks per arm and checkpoint:', nw.groupby(['arm', 'ckpt']).seed.apply(lambda s: sorted(s.tolist())).to_dict())
for arm in ('base_tr', 't600', 'roomaux'):
    for q in ('half_lag_logit', 'half_lag_knn', 'rho_tail_logit', 'Q', 'A_room_logit'):
        r_ = ar[(ar.arm == arm) & (ar.ckpt == 'final') & (ar.quantity == q)].iloc[0]
        print(f'{arm} final {q}: n={r_.n_networks} finite={r_.n_finite} inf={r_.n_inf} mean {r_["mean"]:.3f} [{r_.boot_lo:.3f}, {r_.boot_hi:.3f}] '
              f'median {r_["median"]:.3f} range {r_["min"]:.3f}-{r_["max"]:.3f}')
for arm in ('t600', 'roomaux'):
    for q in ('half_lag_logit', 'rho_tail_logit', 'Q'):
        r_ = pr[(pr.arm == arm) & (pr.ckpt == 'final') & (pr.quantity == q)].iloc[0]
        print(f'paired {arm} vs base, final, {q}: n={r_.n_pairs} arm {r_.mean_arm:.3f} base {r_.mean_base:.3f} ratio {r_.ratio_of_means:.3f} '
              f'[{r_.ratio_boot_lo:.3f}, {r_.ratio_boot_hi:.3f}] arm>base in {r_.n_arm_greater}, Wilcoxon exact p {r_.wilcoxon_p_exact:.4f}')
print(fp_.to_string(index=False))
print(vd.round(3).to_string(index=False))
