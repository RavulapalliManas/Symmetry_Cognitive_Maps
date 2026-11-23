#!/usr/bin/env python3
"""One picture per Part 5 twin family (brief: layout, sample frames from each sense, a sample trajectory).

    python project7_retention/analysis/twin_pictures.py --out DIR       -> DIR/<family>.png

Grid families: the layout coloured by the twin latent (compartment or box), the egocentric views of the same
pose in two twin compartments (they are equal where the latent is aliased), the head-direction and odour
channels along a path, and a 300-step random-walk path. Track families: the predicted channels per bin and
trial type (or morph), and a path as bin against step. Memory: one world at a time, under 50 MB.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from project7_retention.policies import RandomWalk
from project7_retention.pomdp import layouts

GRID = {'compartments': ('compartments', dict(hd='full'), 'compartment'),
        'radial_compartments': ('radial_compartments', dict(hd='full'), 'compartment'),
        'compartments_odour': ('compartments_odour', dict(odour='identity'), 'compartment'),
        'four_rooms': ('four_rooms', dict(hd='full'), 'box')}
TRACK = {'morph_track': ('morph_track', dict(prior='frequent')),
         'cue_delay_track': ('cue_delay_track', dict(extend=5))}


def _view(row):
    return np.clip(np.asarray(row, float).reshape(7, 7, 3), 0, 1)


def grid_picture(key, out):
    family, kw, lat = GRID[key]
    w = layouts.make(family, **kw)
    L = w.latents[lat]
    col, row = w.pose[:, 0], w.pose[:, 1]
    H, Wd = row.max() + 2, col.max() + 2
    img = np.full((H, Wd), np.nan)
    img[row, col] = L.label
    st, ac = w.sample_paths(RandomWalk(), 1, 300, 7)
    obs = w.observe(st, ac, 7)
    fig = plt.figure(figsize=(13, 4.2))
    ax = fig.add_subplot(1, 4, 1)
    ax.imshow(np.ma.masked_invalid(img), cmap='tab10', vmin=0, vmax=9)
    ax.set_title(f'{w.name}\nlayout, colour = {lat} (last value = outside)', fontsize=8)
    ax.axis('off')
    ax = fig.add_subplot(1, 4, 2)
    ax.imshow(np.ma.masked_invalid(img), cmap='Greys', vmin=-1, vmax=8, alpha=0.4)
    ax.plot(col[st[0]], row[st[0]], lw=0.8, color='C3')
    ax.set_title('random-walk path, 300 steps', fontsize=8)
    ax.axis('off')
    twins = np.flatnonzero(np.bincount(L.base, minlength=L.base.max() + 1) >= 4)
    b = twins[len(twins) // 2]
    members = np.flatnonzero(L.base == b)[:4]
    for j, s in enumerate(members):
        ax = fig.add_axes([0.52 + 0.06 * j, 0.55, 0.055, 0.3])
        ax.imshow(_view(w.channels['vision'].mean()[s]))
        ax.set_title(f'{lat} {L.values[L.label[s]]}', fontsize=6)
        ax.axis('off')
    fig.text(0.52, 0.9, 'vision: the same pose in four twin compartments', fontsize=8)
    ax = fig.add_axes([0.52, 0.12, 0.42, 0.3])
    names = [n for n in sorted(w.channels) if n != 'vision']
    for i, n in enumerate(names):
        o = np.asarray(obs[n][0])
        o = o.argmax(-1) if o.ndim > 1 else o
        ax.plot(o[:120] + 6 * i, lw=0.8, label=n)
    ax.plot(ac[0][:120] == 2, lw=0.8, color='k', label='speed bit (forward)')
    ax.set_xlabel('step', fontsize=8)
    ax.set_yticks([])
    ax.legend(fontsize=6, loc='upper right')
    ax.set_title('other senses along the path (offset per channel)', fontsize=8)
    fig.savefig(out / f'{key}.png', dpi=150)
    plt.close(fig)


def track_picture(key, out):
    family, kw = TRACK[key]
    w = layouts.make(family, **kw)
    b = w.latents['position'].label
    lat = 'morph' if family == 'morph_track' else 'trial_type'
    L = w.latents[lat]
    st, ac = w.sample_paths(RandomWalk(), 1, 400, 7)
    obs = w.observe(st, ac, 7)
    chans = sorted(w.channels)
    fig, axes = plt.subplots(1, len(chans) + 1, figsize=(4.2 * (len(chans) + 1), 4))
    for ax, n in zip(axes, chans):
        mean = w.channels[n].mean()
        vals = [0, L.K // 2, L.K - 1] if L.K > 2 else [0, 1]
        rows = [mean[(L.label == v)][np.argsort(b[L.label == v])] for v in vals]
        ax.imshow(np.concatenate([r.T for r in rows], 1), aspect='auto', cmap='viridis')
        ax.set_title(f'{n} (mean) per bin; blocks: {lat} = ' + ', '.join(str(L.values[v]) for v in vals), fontsize=7)
        ax.set_xlabel('bin (blocks side by side)', fontsize=7)
        ax.set_ylabel('feature', fontsize=7)
    ax = axes[-1]
    ax.plot(b[st[0]], lw=0.8)
    o = np.asarray(obs[chans[-1]][0])
    ax.set_title(f'{w.name}: path (bin against step); trial value changes at each teleport', fontsize=7)
    ax.set_xlabel('step', fontsize=7)
    ax.set_ylabel('bin', fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f'{key}.png', dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for key in GRID:
        grid_picture(key, out)
        print(out / f'{key}.png')
    for key in TRACK:
        track_picture(key, out)
        print(out / f'{key}.png')


if __name__ == '__main__':
    main()
