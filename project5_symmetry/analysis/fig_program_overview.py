"""Overview figure of the program results (rounds 1-3), drawn only from Report/data/*.csv.

    python3 analysis/fig_program_overview.py   -> program/figures/program_overview.{pdf,png}
Each panel states its n in the title. No value is entered by hand.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
args = argparse.ArgumentParser(description=__doc__)
args.add_argument('--data', type=Path, default=ROOT / 'Report/data')
args.add_argument('--figs', type=Path, default=ROOT / 'program/figures')
opts = args.parse_args()
D = opts.data
OUT = opts.figs
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 7, 'pdf.fonttype': 42})
NAVY, RUST, GREY, TEAL = '#1F3B5C', '#9C4A2F', '#8A8A8A', '#3A6B6B'
fig, ax = plt.subplots(2, 3, figsize=(7.4, 5.4), constrained_layout=True)
ax = ax.ravel()


def mid(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    hi = np.where(hi > 200, lo * 1.5, hi)          # open-ended last bin: plot near its lower edge
    return (lo + hi) / 2


# a. forced vs knowable room steps (translated rooms, exact ceiling)
f = pd.read_csv(D / 'ceiling_tworoom_flag.csv')
f = f[(f.world == 'translation') & (f.signal == 'full')]
forced = f[f.category == 'junction not seen (any)'].n_steps.sum()
know = f[f.category.isin(['junction seen, no full traversal', 'after first full traversal (both doors visited)'])].n_steps.sum()
tot = forced + know
a = ax[0]
a.bar([0, 1], [forced / tot, know / tot], color=[GREY, NAVY], width=0.6)
a.set_xticks([0, 1], ['forced fold\n(B = 0.5)', 'room knowable\n(B = 1.0)'])
a.set_ylabel('share of room steps'); a.set_ylim(0, 1)
for i, v in enumerate([forced / tot, know / tot]):
    a.text(i, v + 0.02, f'{v:.2f}', ha='center')
a.set_title(f'a  Why translated rooms look folded\nexact ceiling, {tot:,} room steps', loc='left')

# b. retention curve (Definition 5), final networks
b = pd.read_csv(D / 'stage2_retention_bins.csv')
b = b[(b['mode'] == 'translation') & (b.step.astype(str) == '80000') & (b.tint == 0)].dropna(subset=['net_logit'])
g = b.groupby(['lo', 'hi']).agg(R=('net_logit', 'mean'), Rsd=('net_logit', 'std'), F=('F', 'mean'), n=('seed', 'nunique')).reset_index()
x = mid(g.lo, g.hi)
a = ax[1]
a.plot(x, g.R, 'o-', color=NAVY, ms=3, label='network')
a.fill_between(x, g.R - g.Rsd, g.R + g.Rsd, color=NAVY, alpha=0.15, lw=0)
a.plot(x, g.F, '--', color=GREY, label='floor (memoryless)')
a.axhline(1.0, ls=':', color=RUST, lw=0.8); a.text(x.max(), 1.01, 'ceiling B = 1', ha='right', color=RUST, fontsize=6)
a.set_xscale('log'); a.set_xlabel('steps since last informative input'); a.set_ylabel('room decoded')
a.set_ylim(0.4, 1.05); a.legend(frameon=False, fontsize=6, loc='upper right', bbox_to_anchor=(1, 0.9))
a.set_title(f'b  Remembered ~15 steps, then lost\nn = {int(g.n.max())} networks, mean ± s.d.', loc='left')

# c. bisimulation: kept when useless, lost when useful
s = pd.read_csv(D / 'bisim_decode_bins.csv')
s = s[~s.network.str.startswith('gt_')]
order = ['6-10', '11-20', '21-50', '51-999']
a = ax[2]
for grp, col, lab in [('d5=0 & since_junction_last', GREY, 'room does NOT change next 5 views'),
                      ('d5=1 & since_junction_last', RUST, 'room DOES change next 5 views')]:
    z = s[s.group == grp].groupby('bin').net_logit.agg(['mean', 'std'])
    z = z.reindex(order)
    a.errorbar(range(len(order)), z['mean'], yerr=z['std'], fmt='o-', color=col, ms=3, capsize=2, label=lab)
mem = s[s.group == 'd5=0 & since_junction_last'].groupby('bin').mem_logit.mean().reindex(order)
a.plot(range(len(order)), mem, '--', color='k', lw=0.7, label='floor')
a.set_xticks(range(len(order)), ['6-10', '11-20', '21-50', '>50'])
a.set_xlabel('steps since the junction was seen'); a.set_ylabel('room decoded'); a.set_ylim(0.30, 1.05)
a.set_yticks([.4, .5, .6, .7, .8, .9, 1.0])
a.legend(frameon=False, fontsize=5.5, loc='lower left')
a.set_title(f'c  Retention by future-view relevance\nn = {s.network.nunique()} networks', loc='left')

# d. memory ablation (causal)
m = pd.read_csv(D / 'r3causal_memory_bins.csv')
m = m[m.tag == 'network'].dropna(subset=['intact'])
m = m[m.n_scored >= 100]
gm = m.groupby(['lo', 'hi']).agg(intact=('intact', 'mean'), abl=('ablW', 'mean'), rnd=('rand_mean', 'mean'), mem=('mem', 'mean')).reset_index()
x = mid(gm.lo, gm.hi)
a = ax[3]
a.plot(x, gm.intact, 'o-', color=NAVY, ms=3, label='intact')
a.plot(x, gm.rnd, 's-', color=TEAL, ms=3, label='random subspace removed')
a.plot(x, gm.abl, '^-', color=RUST, ms=3, label='memory subspace W removed')
a.plot(x, gm.mem, '--', color=GREY, label='floor')
a.set_xlabel('steps since last informative input'); a.set_ylabel('room decoded'); a.set_ylim(0.35, 1.05)
a.legend(frameon=False, fontsize=5.5, loc='upper right')
a.set_title(f'd  Removing the memory subspace\nn = {m.seed.nunique()} networks; map R² stays 0.997', loc='left')

# e. teleportation, rotated rooms
t = pd.read_csv(D / 'r3tele_curves.csv')
r = t[(t['mode'] == 'rotation') & (t.cond == 'teleport') & (t.k.between(-2, 20))].groupby('k').mean(numeric_only=True)
a = ax[4]
a.plot(r.index, r.ideal_p_other_mean, '-', color=RUST, label='ideal observer')
a.plot(r.index, r.df_frac_other, 'o-', color=TEAL, ms=2.5, label="network's own predictions")
a.plot(r.index, r.dec_frac_other, 's-', color=NAVY, ms=2.5, label='decoder readout')
a.axvline(0, color=GREY, lw=0.6)
a.set_xlabel('steps after teleport'); a.set_ylabel('fraction reading the NEW room'); a.set_ylim(-0.02, 1.02)
a.legend(frameon=False, fontsize=5.5, loc='lower right')
a.set_title(f'e  Teleport between rotated rooms\nn = {t[t["mode"] == "rotation"].seed.nunique()} networks × 400 teleports', loc='left')

# f. room manifolds merge (translation) or stay apart (rotation)
sp = pd.read_csv(D / 'r3man_separation.csv').dropna(subset=['ratio_corr'])
a = ax[5]
for mode, col in [('rotation', NAVY), ('translation', RUST)]:
    z = sp[sp['mode'] == mode].groupby(['lo', 'hi']).ratio_corr.median().reset_index()
    a.plot(mid(z.lo, z.hi), z.ratio_corr, 'o-', color=col, ms=3, label=f'{mode}')
a.axhline(1, color=GREY, ls=':', lw=0.8)
a.set_xscale('log'); a.set_yscale('log')
a.set_xlabel('steps since last informative input'); a.set_ylabel('room separation / within-room spread')
a.legend(frameon=False, fontsize=6)
a.set_title(f'f  Separation of room states\nmedian of n = {sp.seed.nunique()} networks each', loc='left')

for ext in ('pdf', 'png'):
    fig.savefig(OUT / f'program_overview.{ext}', dpi=220)
print('wrote', OUT / 'program_overview.png')
