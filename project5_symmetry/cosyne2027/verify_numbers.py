#!/usr/bin/env python3
"""Recompute every number in cosyne2027_abstract.tex and summary.txt from committed files; write NUMBER_SOURCES.md.

Each row: the number as printed, the recomputed value, n counted with len(), the file and the filter. A row FAILS
when the printed value is not the recomputed value at the printed precision. Memory < 100 MB.
usage: python verify_numbers.py   (paths relative to this file)
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE.parent / 'Report/data'
rows = []


def add(printed, value, n, src, how, fmt):
    ok = fmt.format(value) == printed
    rows.append((printed, fmt.format(value), n, src, how, 'ok' if ok else 'FAIL'))


def boot_mean(x, B=10_000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.array([x[rng.integers(len(x), size=len(x))].mean() for _ in range(B)])
    return np.percentile(v, [2.5, 97.5])


# ceiling: share of room steps that are knowable
c = pd.read_csv(R / 'ceiling_tworoom_summary.csv')
c = c[(c.world == 'translation') & (c.signal == 'full')]
k = float(c.frac_room_steps_ge_099.iloc[0])
add('21', 100 * k, int(c.room_steps.iloc[0]), 'Report/data/ceiling_tworoom_summary.csv',
    'translation/full frac_room_steps_ge_099 (% of room steps; n = room steps)', '{:.0f}')
add('79', 100 * (1 - k), int(c.room_steps.iloc[0]), 'same', '1 - frac_room_steps_ge_099', '{:.0f}')

# half-life, main-text networks
s = pd.read_csv(R / 'stage2_retention_networks.csv')
s = s[(s['mode'] == 'translation') & (s.step.astype(str) == '80000') & (s.tint == 0)]
h = s.half_lag_net_logit.values
add('14.6', h.mean(), len(h), 'Report/data/stage2_retention_networks.csv',
    'translation, step 80000, tint 0: mean half_lag_net_logit', '{:.1f}')
add('13.9', h.min(), len(h), 'same', 'min half_lag_net_logit over networks', '{:.1f}')
add('15.7', h.max(), len(h), 'same', 'max half_lag_net_logit over networks', '{:.1f}')
b = pd.read_csv(R / 'stage2_retention_bins.csv')
b = b[(b['mode'] == 'translation') & (b.step.astype(str) == '80000') & (b.tint == 0)].dropna(subset=['net_logit'])
g = b.groupby(['lo', 'hi']).net_logit.mean()
add('0.96', g.loc[(10, 10)], b.seed.nunique(), 'Report/data/stage2_retention_bins.csv',
    'mean room decoding at lag 10 (all lags 4-10 are >= this)', '{:.2f}')
assert (g.loc[[(i, i) for i in range(4, 11)]] >= g.loc[(10, 10)] - 1e-12).all()

# training window (Round 3)
n3 = pd.read_csv(R / 'r3eval_networks.csv'); n3 = n3[n3.ckpt.astype(str) == 'final']
for arm, pr in (('t600', '15.0'), ('base_tr', '14.8')):
    v = n3[n3.arm == arm].half_lag_logit.values
    add(pr, v.mean(), len(v), 'Report/data/r3eval_networks.csv', f'{arm} final mean half_lag_logit', '{:.1f}')
p3 = pd.read_csv(R / 'r3eval_paired.csv')
p3 = p3[(p3.arm == 't600') & (p3.quantity == 'half_lag_logit') & (p3.ckpt.astype(str) == 'final')]
add('0.69', float(p3.wilcoxon_p_exact.iloc[0]), int(p3.n_pairs.iloc[0]), 'Report/data/r3eval_paired.csv',
    't600 vs base_tr final, exact Wilcoxon p', '{:.2f}')

# Round 5
n5 = pd.read_csv(HERE / 'data/round5_eval/r5eval_networks.csv')
med = n5.groupby('arm').rho_tail_logit.median(); cnt = n5.groupby('arm').size()
add('0.95', med['roomaux'], int(cnt['roomaux']), 'cosyne2027/data/round5_eval/r5eval_networks.csv',
    'roomaux median rho_tail_logit (lags >= 20)', '{:.2f}')
add('0.009', med['base_tr'], int(cnt['base_tr']), 'same', 'base_tr median rho_tail_logit', '{:.3f}')
add('0.67', med['room_p008'], int(cnt['room_p008']), 'same', 'room_p008 median rho_tail_logit', '{:.2f}')
v8 = n5[n5.arm == 'room_p008'].rho_tail_logit
add('0.27', v8.min(), len(v8), 'same', 'room_p008 min', '{:.2f}')
add('0.99', v8.max(), len(v8), 'same', 'room_p008 max', '{:.2f}')
m4 = min(med['room_p040'], med['room_p200'], med['roomaux'])
add('0.95', m4, int(cnt[['room_p040', 'room_p200', 'roomaux']].min()), 'same',
    'smallest median among p = 0.04, 0.2, 1 ("at least 0.95")', '{:.2f}')

# payoff
w = pd.read_csv(R / 'worth_summary.csv')
w = w[(w.arrangement == 'translation') & (w.signal == 'full') & (w.conditioning == 'rollout') & (w.k == 5)
      & (w.subset == 'post_junction_B>=0.99')].iloc[0]
add('0.8', 100 * w.frac_steps_nonzero, int(w.n_steps), 'Report/data/worth_summary.csv',
    'frac_steps_nonzero (% of knowable steps where the room changes the next five views)', '{:.1f}')
add('2.2', w.V_mean * 1e5, int(w.n_steps), 'same', 'V_mean x 1e5', '{:.1f}')
add('6.1', 100 * w.v, int(w.n_steps), 'same', 'v = V_mean / L_ref (%)', '{:.1f}')
pc = pd.read_csv(HERE / 'data/panel_c.csv')
q = pc[pc.arm == 'room_p008'].x.iloc[0]
add('7.4', q * 1e3, 1, 'cosyne2027/data/panel_c.csv (c_table.py; r from program/round6_review/data/payoff_ratio.txt)',
    '0.008 ln2 / r, x 1e3', '{:.1f}')
add('338', q / w.V_mean, 1, 'same', 'ratio report / prediction payoff', '{:.0f}')

# landmark pilot (main-text clock)
pcn = pd.read_csv(HERE / 'data/pilot_v1/pilot_conditions.csv'); pcn = pcn[pcn.analysis == 'main_clock']
add('2.6', pcn.W.max() / w.v, len(pcn), 'cosyne2027/data/pilot_v1/pilot_conditions.csv', 'max landmark W / baseline v',
    '{:.1f}')
pnn = pd.read_csv(HERE / 'data/pilot_v1/pilot_networks.csv'); pnn = pnn[pnn.analysis == 'main_clock']
mm = pnn.groupby('condition').R20.median(); cc = pnn.groupby('condition').size()
add('-0.03', mm.min(), int(cc.min()), 'cosyne2027/data/pilot_v1/pilot_networks.csv', 'lowest condition median R20', '{:.2f}')
add('0.00', mm.max(), int(cc.min()), 'same', 'highest condition median R20 (printed 0.00)', '{:.2f}')

# value readout and repetition (gaps)
t = pd.read_csv(HERE / 'data/gaps_v1/gap1_td_per_network.csv')
for arm, pr in (('base_tr', '0.51'), ('roomaux', '0.97')):
    v = t[t.arm == arm].auc_cross_strat_know_final
    add(pr, v.mean(), len(v), 'cosyne2027/data/gaps_v1/gap1_td_per_network.csv',
        f'{arm} mean auc_cross_strat_know_final', '{:.2f}')
v = t[t.arm == 'base_tr'].ratio_VB_VA_know
add('1.03', v.mean(), len(v), 'same', 'base_tr mean ratio_VB_VA_know', '{:.2f}')
r2 = pd.read_csv(HERE / 'data/gaps_v1/gap2_repetition_per_network.csv')
for arm, pr in (('roomaux', '0.893'), ('base_tr', '0.997')):
    v = r2[r2.arm == arm].repetition
    add(pr, v.mean(), len(v), 'cosyne2027/data/gaps_v1/gap2_repetition_per_network.csv', f'{arm} mean repetition',
        '{:.3f}')
x = r2.pivot(index='seed', columns='arm', values='repetition')
add('6', int((x.roomaux < x.base_tr).sum()), len(x), 'same', 'pairs with roomaux below base_tr', '{:d}')

# matched one-bit pair
ph = pd.read_csv(R / 'phase_block_fresh.csv')
for enc, pr in (('parity', '0.952'), ('axis', '0.501')):
    sel = ph[(ph.condition == 's2') & (ph.hd_mode == enc)]
    add(pr, sel.phase_acc.mean(), len(sel), 'Report/data/phase_block_fresh.csv', f's2 {enc} mean phase_acc', '{:.3f}')

out = ['# Number sources for the Cosyne 2027 abstract', '',
       'Written by verify_numbers.py. "ok" means the printed number equals the recomputed value at the printed',
       'precision. n is counted with len() (networks, steps or pairs, as stated).', '',
       '| printed | recomputed | n | file | quantity | check |', '|---|---|---|---|---|---|']
out += [f'| {a} | {b_} | {c_} | `{d}` | {e} | {f} |' for a, b_, c_, d, e, f in rows]
(HERE / 'NUMBER_SOURCES.md').write_text('\n'.join(out) + '\n')
print('\n'.join(out))
print('FAILS:', sum(r[-1] == 'FAIL' for r in rows))
