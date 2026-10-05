"""Recompute the headline numbers of the second round of program analyses from Report/data/ (no copying from
agent reports). Output is saved to program/program_summary_round2_output.txt and cited by ANALYSIS_20261005.md.
    python3 analysis/program_summary_round2_20261005.py
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon
D = 'Report/data/'
pd.set_option('display.width', 220)

print('=== A. Retention, Definition 5 lag (program pipeline), translation finals ===')
b = pd.read_csv(D + 'stage2_retention_bins.csv')
b = b[(b['mode'] == 'translation') & (b.step == 80000) & (b.tint == 0) & (b.n_scored > 0)]
b['lagbin'] = pd.cut(b.lag_mean, [3, 8, 10, 15, 20, 30, 50, 1e9], labels=['4-8', '9-10', '11-15', '16-20', '21-30', '31-50', '>50'])
g = b.groupby('lagbin', observed=True).agg(R=('net_logit', 'mean'), F=('F', 'mean'), B=('B', 'mean'), n_networks=('seed', 'nunique'), n_scored=('n_scored', 'sum'))
print(g.round(3).to_string())
o = pd.read_csv(D + 'stage2_retention_omega.csv'); print(o[o.arm == 'translation'].round(3).to_string(index=False))

print('\n=== B. Reconciliation: which factor moves the half-lag ===')
r = pd.read_csv(D + 'reconcile_summary.csv'); print(r[['config', 'factor', 'n_networks', 'half_lag_own_rho_mean']].round(2).to_string(index=False))

print('\n=== C. Development (program pipeline) ===')
f = pd.read_csv(D + 'stage2_development_fits.csv')
for m, x in f.groupby('mode'):
    print(m, 'n=%d' % len(x), 'max rho_tail median %.3f' % x.max_rho_tail.median() if x.max_rho_tail.notna().any() else '',
          '| A90 step median', x.A90_step.median(), '| Q90 step median', x.Q90_step.median(),
          '| A90<=Q90 in %d/%d' % ((x.A90_step <= x.Q90_step).sum(), len(x)) if x.A90_step.notna().any() else '',
          '| phi shrink-then-grow %d/%d' % (x.phi_shrink_then_grow.sum(), len(x)) if x.phi_shrink_then_grow.notna().any() else '')
w = pd.read_csv(D + 'stage2_weakcue_levels.csv'); print('weak cue:', w[['d_prime', 'n', 'A_net', 'A_mem']].round(3).to_string(index=False))

print('\n=== D. k-step bisimulation vs network (translation finals) ===')
bs = pd.read_csv(D + 'bisim_decode_bins.csv'); bs = bs[~bs.network.str.startswith('gt_')]
print(bs.groupby(['group', 'bin'])[['net_logit', 'mem_logit', 'n_scored']].mean().round(3).head(24).to_string())

print('\n=== E. Dynamics ===')
dy = pd.read_csv(D + 'dynamics_summary.csv')
print(dy[[c for c in ['table', 'group', 'n_networks', 'abs_lmax_median', 'tau_lmax_median', 'ovU_top5_mean', 'ovU_null', 'ovU_n_networks_above_null', 'ovpos_top5_mean', 'ovpos_null'] if c in dy]].round(3).to_string(index=False))
fp = pd.read_csv(D + 'dynamics_fixed_points_rotation.csv'); fp = fp[(fp.finder == 'iterate')]
for cond, x in fp.groupby('condition'):
    print(f'rotation fixed points, {cond}: positions={len(x)}, networks={x.seed.nunique()}, 2+ points at tol 0.01: {(x["n_fp_tol0.01"] >= 2).sum()}, shared by rooms: {(x.n_fp_shared_by_rooms >= 1).sum()}')
ft = pd.read_csv(D + 'dynamics_fixed_points_translation.csv'); ft = ft[ft.finder == 'iterate']
print(f'translation fixed points: positions={len(ft)}, exactly 1 point at tol 0.01: {(ft["n_fp_tol0.01"] == 1).sum()}')

print('\n=== F. Teleportation (rotation) ===')
c = pd.read_csv(D + 'teleport_curves.csv')
x = c[(c['mode'] == 'rotation') & (c.cond == 'teleport') & c.k.isin([0, 1, 2, 4, 6, 8, 10, 12])].groupby('k')[['p_mean', 'frac_switched', 'frac_mixed', 'ideal_p_mean']].mean()
print(x.round(3).T.to_string())
nt = pd.read_csv(D + 'teleport_networks.csv'); print(nt.groupby('mode')[['dec_acc_resolved', 'frac_switch_within1', 'mixed_frac_k0_4']].median().round(3).to_string())

print('\n=== G. Group representation ===')
gr = pd.read_csv(D + 'grouprep_summary.csv'); gr = gr[gr.var_keep.astype(str) == '0.99']
print(gr[[c for c in ['arena', 'hd', 'group', 'n', 'ev_med', 'ev_null_med', 'inv_err_med'] if c in gr] + [c for c in gr.columns if c.startswith('comm') and c.endswith('_med')][:4]].round(3).to_string(index=False))

print('\n=== H. Remapping and cross-half CKA ===')
rm = pd.read_csv(D + 'remap_summary.csv'); print(rm[['mode', 'n_networks', 'median_pv_room_raw', 'median_pv_room_centred', 'median_pv_arena_raw', 'median_pv_arena_centred']].round(3).to_string(index=False))
for hd in ('full', 'parity', 'axis'):
    k = pd.read_csv(D + f'cka_pairs_{hd}.csv')
    print(f'CKA {hd}: n pairs={len(k)}, sym xhalf median {k.cka_S_xhalf.median():.3f}, antisym xhalf median {k.cka_A_xhalf.median():.3f}, sym>antisym in {(k.cka_S_xhalf > k.cka_A_xhalf).sum()}/{len(k)}')

print('\n=== I. Causal-state machine ===')
au = pd.read_csv(D + 'automaton_summary.csv')
sel = au[(au.labels == 'true') & (au.level == 'k5')]
print(sel[['world', 'signal', 'kind', 'n_codes', 'ari_kmeans_all_mean', 'nc_acc_test_mean'] + [c for c in au.columns if 'trans' in c and c.endswith('_mean')][:1]].round(3).to_string(index=False))
sz = pd.read_csv(D + 'automaton_sizes.csv'); print(sz.round(0).to_string(index=False)[:1200])

print('\n=== J. Spectral theory of the pipeline ===')
sp = pd.read_csv(D + 'specpipe_place.csv'); sp = sp[sp.code.str.startswith('place_')].copy(); sp['width'] = sp.code.str.replace('place_', '').astype(float)
print(sp.groupby('width')[['acc_logistic', 'acc_krr']].mean().round(3).T.to_string())
sn = pd.read_csv(D + 'specpipe_networks.csv')
print('networks n=%d: logistic %.3f, krr %.3f, MAE %.3f, Spearman(acc, kta) %.2f' % (len(sn), sn.acc_logistic.mean(), sn.acc_krr.mean(), (sn.acc_krr - sn.acc_logistic).abs().mean(), spearmanr(sn.acc_logistic, sn.kta).correlation))
