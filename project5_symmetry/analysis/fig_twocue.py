"""Schematic of the two-cue x lesion experiment proposed in the Discussion (no data).

Rows: sham, head-direction lesion. Columns: one cue card, two identical cue cards on opposite walls.
The account predicts repeated fields (a field and its half-turn twin) only with two cues and a lesion.
Drawn at its printed width (0.62 of the 143 mm text width), so every glyph is >= 5 pt as printed.

    python3 analysis/fig_twocue.py --out Report/elife/figures/fig_twocue.pdf
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

BLUE, FIELD, NAVY, INK, MUTE, GREEN = '#1F4E79', '#F2B84B', '#1B2A49', '#1E1E1E', '#7A7F87', '#2E7D5B'
FS = 6.0
plt.rcParams.update({'font.family': 'sans-serif', 'font.size': FS, 'pdf.fonttype': 42})


def arena(ax, x0, y0, s, two_cues, fields):
    ax.add_patch(Rectangle((x0, y0), s, s, fc='#F4F4F4', ec='#6A6A6A', lw=0.8))
    w, t = 0.34 * s, 0.07 * s
    ax.add_patch(Rectangle((x0 + (s - w) / 2, y0 + s - t), w, t, fc=BLUE, ec='none'))     # north card
    if two_cues:
        ax.add_patch(Rectangle((x0 + (s - w) / 2, y0), w, t, fc=BLUE, ec='none'))         # south card
    for fx, fy in fields:
        for r, a in ((0.13, 0.25), (0.09, 0.5), (0.055, 1.0)):
            ax.add_patch(Circle((x0 + fx * s, y0 + fy * s), r * s, fc=FIELD, ec='none', alpha=a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    out = ap.parse_args().out
    W = 0.62 * 143 / 25.4
    fig = plt.figure(figsize=(W, W * 0.78))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 78); ax.axis('off')
    s = 24
    xs, ys = (30, 66), (42, 6)
    one, twin = [(0.30, 0.68)], [(0.30, 0.68), (0.70, 0.32)]
    cells = {(0, 0): (False, one, 'ordinary map'),
             (0, 1): (True, one, 'anchored map, no repetition\n(untested)'),
             (1, 0): (False, one, 'degraded map, no repetition\n(Calton et al. 2003)'),
             (1, 1): (True, twin, 'repeated fields\n(untested)')}
    for (r, c), (two, f, lab) in cells.items():
        arena(ax, xs[c], ys[r], s, two, f)
        col = GREEN if (r, c) == (1, 0) else (NAVY if (r, c) != (1, 1) else '#B5541C')
        ax.text(xs[c] + s / 2, ys[r] - 1.2, lab, ha='center', va='top', fontsize=FS, color=col,
                fontweight='bold' if (r, c) == (1, 1) else 'normal')
    for c, t in enumerate(('one cue card', 'two cue cards')):
        ax.text(xs[c] + s / 2, 74, t, ha='center', va='bottom', fontsize=FS + 0.5, color=INK)
    for r, t in enumerate(('sham', 'head-direction\nlesion')):
        ax.text(25, ys[r] + s / 2, t, ha='right', va='center', fontsize=FS + 0.5, color=INK)
    fig.savefig(out)
    print('wrote', out)


if __name__ == '__main__':
    main()
