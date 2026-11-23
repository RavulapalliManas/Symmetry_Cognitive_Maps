#!/usr/bin/env python3
"""A picture of a world family (full-paper brief): layouts, a sample trajectory, sample frames of each sense.

    world_pictures.py --spec FILE --out DIR

FILE: JSON list of {"family": name, "worlds": [{"label": str, "factory": "module:function", "params": {...}}]}.
One PNG per family, DIR/<family>.png. Row 1: the top-down layout of every listed world (floor grey, landmark
tiles in their colour, walls dark), with a 200-step random-walk path (seed 0) on the first world. Row 2: the
egocentric view at four steps of that path. Row 3: every other state channel along the path, and the
efference copy. Memory: one world at a time, below 0.5 GB for N <= 25,000 states.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

T, SEED, FRAMES = 200, 0, (0, 20, 60, 120)


def build(spec: dict):
    module, fn = spec.get('factory', 'project7_retention.pomdp.layouts:make').split(':')
    return getattr(importlib.import_module(module), fn)(**spec['params'])


def top_down(world, spec: dict) -> np.ndarray:
    """(rows + 2, cols + 2, 3) image indexed [row, col]: walls dark, floor grey, landmark tiles in their colour
    (layouts.landmark_map for a layouts family; floor and wall only otherwise)."""
    from project7_retention.pomdp import layouts
    pose = world.pose
    img = np.full((pose[:, 1].max() + 2, pose[:, 0].max() + 2, 3), 0.15)
    img[pose[:, 1], pose[:, 0]] = 0.6
    if spec.get('factory', 'project7_retention.pomdp.layouts:make').endswith('layouts:make'):
        params = dict(spec['params'])
        m = layouts.landmark_map(params.pop('family'), **params)
        for k, colour in enumerate(layouts.COLOURS, 1):
            rr, cc = np.nonzero(m == k)
            img[rr + 1, cc + 1] = np.clip(2 * np.asarray(colour, float), 0, 1)
    return img


def picture(family: str, worlds: list, out: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from project7_retention.policies import RandomWalk
    built = [(w['label'], build(w)) for w in worlds]
    first = built[0][1]
    pol = RandomWalk()
    states, actions = first.sample_paths(pol, 1, T, SEED)
    obs = first.observe(states, actions, SEED)
    others = [n for n in sorted(first.channels) if n != 'vision']
    ncol = max(len(built), len(FRAMES))
    fig, ax = plt.subplots(3, ncol, figsize=(3.0 * ncol, 9.0), squeeze=False)
    for a in ax.ravel():
        a.axis('off')
    for k, (label, w) in enumerate(built):
        a = ax[0, k]
        a.imshow(top_down(w, worlds[k]), interpolation='nearest')
        a.set_title(f'{label}\nN = {w.N} states', fontsize=9)
        if k == 0:
            p = first.pose[states[0]]
            a.plot(p[:, 0], p[:, 1], '-', color='tab:orange', lw=0.8)
            a.plot(p[0, 0], p[0, 1], 'o', color='tab:orange', ms=4)
    for k, t in enumerate(FRAMES):
        a = ax[1, k]
        a.imshow(np.clip(obs['vision'][0, t].reshape(7, 7, 3), 0, 1), interpolation='nearest')
        a.set_title(f'vision, step {t}', fontsize=9)
    a = ax[2, 0]
    a.axis('on')
    for n in others:
        x = np.asarray(obs[n][0], float).reshape(T + 1, -1)
        for d in range(min(x.shape[1], 4)):
            a.plot(x[:, d], lw=0.8, label=f'{n}[{d}]')
    for n in sorted(first.action_channels):
        a.plot(np.asarray(obs[n][0], float).reshape(T, -1)[:, 0] - 1.5, lw=0.6, label=f'{n} (efference)')
    a.set_xlabel('step')
    a.legend(fontsize=6, loc='upper right')
    a.set_title('other senses along the path', fontsize=9)
    fig.suptitle(f'{family}: layouts, a 200-step random-walk path (orange), its views and senses', fontsize=11)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    for fam in json.loads(Path(a.spec).read_text()):
        path = Path(a.out).expanduser() / f"{fam['family']}.png"
        picture(fam['family'], fam['worlds'], path)
        print(path, flush=True)


if __name__ == '__main__':
    main()
