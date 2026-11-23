#!/usr/bin/env python3
"""Task 7 of the cross-figure audit: raw pictures for a person to inspect. One PNG per condition (experiment,
world) of the manifest, for the two lowest complete seeds, at step 0 and at the final checkpoint.

Each PNG: one row per (seed, step). Columns 1-6: rate maps of six units (per-cell mean activity over held-out
paths, drawn at the cell coordinates of the `position` latent; one colour scale per unit and row). The units are
the six with the largest rate-map variance at the final checkpoint of that seed; the same units are drawn at
step 0 (unit identity is kept across training). Column 7: per-state mean codes projected on their own top two
principal components, coloured by the label of the figure's distinction latent (repchange.EXP_LATENTS, first
entry); states of a look-alike group with a single label are grey.

Held-out paths, encoding and forward pass: repchange.run_paths and repchange.hidden (200 paths x 200 steps).
Peak memory: two hidden arrays (78 MB each) and one world (under 0.6 GB); figures closed after saving.

CLI: images.py --manifest FILE --figure fig1 ... --out DIR   (existing PNGs are skipped, never overwritten)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from project7_retention.analysis.audit import repchange as rc

N_UNITS = 6
N_SEEDS = 2


def cell_coords(world) -> np.ndarray:
    from project7_retention.analysis.symmetry_part1 import cell_xy
    try:
        xy = np.asarray(cell_xy(world), float)
    except Exception:
        xy = np.asarray(world.latents['position'].values, float)
    if xy.ndim == 1 or xy.shape[1] == 1:
        xy = np.column_stack([xy.ravel(), np.zeros(len(xy))])
    return xy[:, :2]


def per_cell(world, st, H):
    cell = world.latents['position'].label[st].ravel()
    X = H.reshape(-1, H.shape[-1])
    M, c = rc.class_means(X, cell, world.latents['position'].K)
    return M, c


def per_state(world, st, H):
    M, c = rc.class_means(H.reshape(-1, H.shape[-1]), st.ravel(), world.N)
    return M, c


def draw_condition(rows, repo: Path, png: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    exp = rows[0]['experiment']
    lat = rc.EXP_LATENTS[exp][0].split(':')[0]
    fig, axes = plt.subplots(2 * len(rows), N_UNITS + 1, figsize=(2.1 * (N_UNITS + 1), 2.1 * 2 * len(rows)))
    for i, r in enumerate(rows):
        run = Path(r['run'])
        core0, _, cfg = rc.load_core(run, 0)
        coreT, _, cfg = rc.load_core(run, 'final' if (run / 'ckpt_final.pt').exists() else int(r['n_steps']))
        world = rc.cached_world(exp, cfg, repo)
        st, ac = rc.run_paths(world, cfg.get('policy', 'random_walk'), 200, 200)
        H0, HT = rc.hidden_many([core0, coreT], world, st, ac)
        Hs = {'step 0': H0, 'final': HT}
        Tl = Hs['final'].shape[1]
        S = st[:, :Tl]
        xy = cell_coords(world)
        MT, cT = per_cell(world, S, Hs['final'])
        ok = cT >= rc.MIN_N
        units = np.argsort(MT[ok].var(0))[::-1][:N_UNITS]
        L = world.latents[lat] if lat in world.latents else None
        for j, (step, H) in enumerate(Hs.items()):
            ax_row = axes[2 * i + j]
            M, c = per_cell(world, S, H)
            okc = c >= rc.MIN_N
            for u_i, u in enumerate(units):
                ax = ax_row[u_i]
                ax.scatter(xy[okc, 0], xy[okc, 1], c=M[okc, u], s=8, marker='s', cmap='viridis')
                ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect('equal', adjustable='datalim')
                ax.set_title(f'unit {u}', fontsize=7)
            ax_row[0].set_ylabel(f"seed {r['seed']}\n{step}", fontsize=8)
            Ms, cs = per_state(world, S, H)
            oks = cs >= rc.MIN_N
            Z = Ms[oks] - Ms[oks].mean(0)
            _, _, Vt = np.linalg.svd(Z, full_matrices=False)
            P = Z @ Vt[:2].T
            ax = ax_row[-1]
            if L is not None:
                lab = np.asarray(L.label)[oks]
                base = np.asarray(L.base)[oks]
                nlab = np.array([len(set(np.asarray(L.label)[np.asarray(L.base) == b])) for b in base])
                grey = nlab < 2
                ax.scatter(P[grey, 0], P[grey, 1], s=3, c='0.8')
                sc = ax.scatter(P[~grey, 0], P[~grey, 1], s=3, c=lab[~grey], cmap='tab10', vmin=0, vmax=9)
            else:
                ax.scatter(P[:, 0], P[:, 1], s=3)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f'PC1-2, colour: {lat}', fontsize=7)
        del Hs
    fig.suptitle(f"{exp} {rows[0]['world']} (rate maps: same units at step 0 and final)", fontsize=9)
    fig.tight_layout()
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--figure', nargs='+', required=True)
    ap.add_argument('--repo', type=Path, default=Path('.'))
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    rows = [r for r in csv.DictReader(open(a.manifest)) if r['figure'] in a.figure and r['complete'] == 'True']
    conds = {}
    for r in rows:
        conds.setdefault((r['figure'], r['experiment'], r['world']), []).append(r)
    done = 0
    for (fig, exp, world), rs in sorted(conds.items()):
        png = a.out / fig / f'{exp}__{world}.png'
        if png.exists():
            continue
        rs = sorted(rs, key=lambda r: int(r['seed']))[:N_SEEDS]
        try:
            draw_condition(rs, a.repo, png)
        except Exception as e:                   # recorded per condition; the run continues and the report lists it
            with open(a.out / 'failed.txt', 'a') as f:
                f.write(f'{fig} {exp} {world}: {type(e).__name__}: {e}\n')
        done += 1
    (a.out / f"DONE_images_{'_'.join(a.figure)}").write_text(f'{done} conditions\n')


if __name__ == '__main__':
    main()
