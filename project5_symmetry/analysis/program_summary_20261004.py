"""Recompute every headline number of the program's first analyses from the committed CSVs (no copying from
reports). Prints one block per analysis; the written analysis (program/ANALYSIS_20261004.md) cites this output.
    python3 analysis/program_summary_20261004.py
"""
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
D = 'Report/data/'
pd.set_option('display.width', 200)

print('=== 1. Exact ceiling B, open arenas (half-turn label) ===')
c = pd.read_csv(D + 'ceiling_open_curves.csv'); c = c[c.label == 'half']
late = c[c.t > 100].groupby(['world', 'signal'])[['B_mean', 'CIL_stationary']].mean()
allt = c.groupby(['world', 'signal'])['B_mean'].mean().rename('B_all_t')
first = c[c.B_mean >= 0.999].groupby(['world', 'signal'])['t'].min().rename('t_first_B>=0.999')
print(pd.concat([late, allt, first], axis=1).round(4).to_string()); print('n_traj per curve:', c.n_traj.unique())
v = pd.read_csv(D + 'ceiling_validation_curves.csv')
print('validation, last-t B:', v[v.t == v.t.max()].groupby(['world', 'signal']).B_mean.mean().round(4).to_dict())

print('\n=== 2. Ceiling, two-room maze ===')
s = pd.read_csv(D + 'ceiling_tworoom_summary.csv')
print(s[['world', 'signal', 'room_steps', 'frac_room_steps_ge_099', 'B_room_mean', 'frac_traj_ever_traversed', 'n_room_entries', 'frac_entries_ge099_by_k5']].round(4).to_string(index=False))
f = pd.read_csv(D + 'ceiling_tworoom_flag.csv')
print(f[f.signal == 'full'][['world', 'category', 'n_steps', 'B_mean', 'frac_ge_099']].round(4).to_string(index=False))

print('\n=== 3. Predictive worth V (k-step, squared error) ===')
w = pd.read_csv(D + 'worth_summary.csv')
lr = pd.read_csv(D + 'worth_lref.csv'); print('L_ref mean %.3e, n=%d, range %.3e-%.3e' % (lr.val_loss_th0to5.mean(), len(lr), lr.val_loss_th0to5.min(), lr.val_loss_th0to5.max()))
print(w[w.signal == 'full'].pivot_table(index=['arrangement', 'subset', 'k'], columns='conditioning', values='v').round(4).to_string())
print(w[(w.signal == 'full') & (w.k == 5)][['arrangement', 'conditioning', 'subset', 'n_steps', 'frac_steps_nonzero', 'gap_median', 'gap_mean']].round(4).to_string(index=False))

print('\n=== 4. Gap to the ceiling: linear vs nonlinear decoders (j1_main) ===')
g = pd.read_csv(D + 'gap_networks.csv')
for (cnd, sig), x in g.groupby(['condition', 'signal']):
    d_mlp = x.acc_mlp - x.acc_linear; d_B = x.B_test - x.acc_linear
    print(f'{cnd} {sig}: n={len(x)} linear {x.acc_linear.mean():.4f} mlp {x.acc_mlp.mean():.4f} knn {x.acc_knn.mean():.4f} B {x.B_test.mean():.4f} | mlp-lin {d_mlp.mean():+.4f} [{d_mlp.min():+.4f},{d_mlp.max():+.4f}] (n>0.01: {(d_mlp>0.01).sum()}) | B-lin {d_B.mean():.4f}; reproduce max|lin-ref| {np.abs(x.acc_linear-x.ref_linear).max():.4f}')
t = pd.read_csv(D + 'gap_tags.csv')
print(t.groupby(['condition', 'signal', 'tag'])[['n_steps', 'B_mean', 'acc_linear', 'err_share_linear']].mean().round(4).to_string())

print('\n=== 5. Unfolding subspace, rotation (cell definition) ===')
r = pd.read_csv(D + 'stage2_subspace_rotation_networks.csv'); r = r[r.U_def == 'cell']
cols = [c for c in ['dimU_95', 'pr_code', 'pr_U', 'var_share_U', 'half_split_cos2', 'cos2_U_map', 'intact_room_acc', 'ablate_room_acc', 'intact_within_r2', 'ablate_within_r2'] if c in r]
print('n =', len(r)); print(r[cols].describe().loc[['50%', 'min', 'max']].round(4).to_string())
for c_ in r.columns:
    if any(k in c_ for k in ('retrain', 'swap', 'block')): print(f'  {c_}: median {r[c_].median():.4f} min {r[c_].min():.4f} max {r[c_].max():.4f}')
rr = pd.read_csv(D + 'stage2_subspace_rotation_random.csv'); rr = rr[rr.U_def == 'cell']
rm = rr.groupby('seed')[['room_acc', 'within_r2', 'swap_flip']].mean()
print('random subspace, per-network mean over draws: room_acc median %.4f, within_r2 median %.4f, swap_flip median %.4f' % tuple(rm.median()))

print('\n=== 6. Translation, evoked U and decay ===')
tr = pd.read_csv(D + 'stage2_subspace_translation_networks.csv')
print('n =', len(tr), '| dimU_evoked_95 median', tr.dimU_evoked_95.median(), '| norm at informative %.2f -> at entry %.2f (median h %.2f)' % (tr.delta_norm_at_informative.median(), tr.delta_norm_at_entry_mean.median(), tr.median_h_norm.median()))
for a, b in [('tau_u1_median', 'tau_randU_median'), ('tau_u1_median', 'tau_randFull_median')]:
    if b in tr:
        p = wilcoxon(tr[a], tr[b], method='exact').pvalue
        print(f'  {a} median {tr[a].median():.3f} vs {b} median {tr[b].median():.3f}; {a} > {b} in {(tr[a] > tr[b]).sum()}/{len(tr)}; Wilcoxon exact p = {p:.4f}')
