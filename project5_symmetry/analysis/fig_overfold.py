"""Main-text figure 'Beyond the forced fold' (fig:overfold), drawn only from Report/data/*.csv.
    python3 analysis/fig_overfold.py  -> Report/elife/figures/fig_overfold.pdf
143 mm wide; all text >= 5 pt at print size."""
from pathlib import Path
import matplotlib
import matplotlib.ticker
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]; D = ROOT / 'Report/data'
plt.rcParams.update({'font.size': 6.5, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
                     'axes.titlesize': 6.5})
NAVY, RUST, GREY, TEAL = '#1F3B5C', '#9C4A2F', '#8A8A8A', '#3A6B6B'
W = 143 / 25.4
fig, ax = plt.subplots(2, 2, figsize=(W, W * 0.66), constrained_layout=True)
ax = ax.ravel()


def mid(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    hi = np.where(hi > 200, lo * 1.5, hi)
    return (lo + hi) / 2


f = pd.read_csv(D / 'ceiling_tworoom_flag.csv'); f = f[(f.world == 'translation') & (f.signal == 'full')]
forced = f[f.category == 'junction not seen (any)'].n_steps.sum()
know = f[f.category.isin(['junction seen, no full traversal', 'after first full traversal (both doors visited)'])].n_steps.sum()
a = ax[0]; tot = forced + know
a.bar([0, 1], [forced / tot, know / tot], color=[GREY, NAVY], width=0.6)
a.set_xticks([0, 1], ['cannot\nbe known', 'can be\nknown'])
a.set_ylabel('share of room steps'); a.set_ylim(0, 1)
for i, v in enumerate([forced / tot, know / tot]):
    a.text(i, v + 0.02, f'{v:.2f}', ha='center')

b = pd.read_csv(D / 'stage2_retention_bins.csv')
b = b[(b['mode'] == 'translation') & (b.step.astype(str) == '80000') & (b.tint == 0)].dropna(subset=['net_logit'])
g = b.groupby(['lo', 'hi']).agg(R=('net_logit', 'mean'), Rsd=('net_logit', 'std'), F=('F', 'mean')).reset_index()
x = mid(g.lo, g.hi); a = ax[1]
a.plot(x, g.R, 'o-', color=NAVY, ms=2.5, lw=1, label='network')
a.fill_between(x, g.R - g.Rsd, g.R + g.Rsd, color=NAVY, alpha=0.15, lw=0)
a.plot(x, g.F, '--', color=GREY, lw=1, label='memoryless code')
a.axhline(1.0, ls=':', color=RUST, lw=0.8, label='ceiling')
a.set_xscale('log'); a.set_xticks([5, 10, 20, 50, 100]); a.set_xticklabels(['5', '10', '20', '50', '100'])
a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
a.set_xlabel('steps since last informative input'); a.set_ylabel('room decoded')
a.set_ylim(0.4, 1.05); a.legend(frameon=False, loc='center right', fontsize=5.5)

m = pd.read_csv(D / 'r3causal_memory_bins.csv'); m = m[(m.tag == 'network') & (m.n_scored >= 100)].dropna(subset=['intact'])
gm = m.groupby(['lo', 'hi']).agg(intact=('intact', 'mean'), abl=('ablW', 'mean'), rnd=('rand_mean', 'mean'), mem=('mem', 'mean')).reset_index()
x = mid(gm.lo, gm.hi); a = ax[2]
a.plot(x, gm.intact, 'o-', color=NAVY, ms=2.5, lw=1, label='intact')
a.plot(x, gm.rnd, 's-', color=TEAL, ms=2.5, lw=1, label='random subspace removed')
a.plot(x, gm.abl, '^-', color=RUST, ms=2.5, lw=1, label='memory subspace removed')
a.plot(x, gm.mem, '--', color=GREY, lw=1)
a.set_xlabel('steps since last informative input'); a.set_ylabel('room decoded'); a.set_ylim(0.4, 1.05)
a.legend(frameon=False, loc='center right', fontsize=5.5)

n = pd.read_csv(D / 'r3eval_networks.csv'); n = n[n.ckpt.astype(str) == 'final']
a = ax[3]
arms = [('base_tr', 'unchanged', NAVY), ('roomaux', 'room-report loss', RUST), ('t600', '600-step training', TEAL)]
for i, (arm, lab, col) in enumerate(arms):
    v = n[n.arm == arm].sort_values('seed').rho_tail_logit.values
    a.bar(i, v.mean(), color=col, width=0.6, alpha=0.85)
    a.scatter(np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), v, s=6, color='k', zorder=3, lw=0)
a.set_xticks(range(3), [x[1] for x in arms]); a.axhline(0, color='k', lw=0.6)
a.set_ylabel('room kept at lag >= 20 steps\n(fraction of ceiling)'); a.set_ylim(-0.1, 1.1)
for i, t in enumerate('abcd'):
    ax[i].text(-0.14, 1.04, t, transform=ax[i].transAxes, fontsize=8, fontweight='bold')
out = ROOT / 'Report/elife/figures/fig_overfold.pdf'
fig.savefig(out); fig.savefig(ROOT / 'program/figures/fig_overfold.png', dpi=220)
print('wrote', out)
