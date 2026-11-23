#!/usr/bin/env python3
"""X0.1, result R2: SCI, RA and PAA of the full-heading networks, from the existing metric code paths.

    python -m project7_retention.reproduction.ra_sci --runs DIR --data-root DATA/symmetry --out PREFIX

For every ckpt_final.pt under DIR whose heading encoding is `full`: roll the network over its own
arena's stored trajectories (project5_symmetry/analysis/run_spectrum.collect, n_states hidden
states) and average the hidden state per position (the archive computed these metrics on position
means). Then, per network (PREFIX_networks.csv):
  sci_cosine     evaluation/metrics.py::sci with the square's pairs
                 (SymmetryArena.precompute_symmetry_pairs: every (p, R^j p), j = 1..3). The C1 arena
                 has no symmetry; it is scored with the same square pairs. The deleted archive code is
                 reported to have used random pairs for S1 instead (not verified), so the S1
                 comparison is not like for like.
  ra_legacy      legacy/full_analysis_part1.py::compute_ra, symmetry_order 4 (a 90-degree turn) in
                 every arena, as the archive RA was a 90-degree statistic
  ra_corrected   legacy/full_analysis_part1.py::compute_ra_corrected, symmetry_order 4
and per pair of seeds within an arena (PREFIX_paa.csv):
  paa_original   experiments/run_hd_ablation.py::compute_PAA_gain on the 16 x 16 block x, y in 1..16
                 (the rows that function assumes), seed a against seed b
  paa_corrected  ::compute_PAA_gain_corrected on all 324 cells, turned about the arena centre
The legacy module and run_hd_ablation cannot be imported here (import-time analysis code and a
tensorboard import), so the four functions are read from their files' syntax trees and run alone.
Isotypic RA comes from run_spectrum.py itself, not from this script.

Memory: the store is read file by file (LazyTrajectoryDataset; the first run used the eager
TrajectoryDataset and peaked at 4.4 GB with three stores cached); n_states x 500 x 4 B = 40 MB of hidden
states per network; position means 324 x 500 x 8 B per network kept for the pair step (1.3 MB each).
One network is rolled at a time.
"""
from __future__ import annotations

import argparse
import ast
import csv
import itertools
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import rotate as ndimage_rotate
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr

from project5_symmetry.analysis.run_spectrum import collect, identify, model_from_checkpoint
from project5_symmetry.environments.arena import SymmetryArena
from project5_symmetry.evaluation.metrics import sci, srsa
from project5_symmetry.analysis.room_decoding_block4 import LazyTrajectoryDataset

REPO = Path(__file__).resolve().parents[2]


def functions(rel, names):
    tree = ast.parse((REPO / rel).read_text())
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in keep} == set(names), rel
    ns = dict(np=np, pdist=pdist, squareform=squareform, spearmanr=spearmanr, ndimage_rotate=ndimage_rotate,
              srsa=srsa)
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(REPO / rel), 'exec'), ns)
    return [ns[n] for n in names]


def position_means(hidden, pos):
    keys, inv = np.unique(pos, axis=0, return_inverse=True)
    inv = inv.ravel()
    means = np.zeros((len(keys), hidden.shape[1]))
    np.add.at(means, inv, hidden)
    return means / np.bincount(inv)[:, None], keys


def write(path, rows):
    with open(path, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True)
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--n-states', type=int, default=20_000)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', required=True, help='prefix: PREFIX_networks.csv and PREFIX_paa.csv')
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    ra_legacy, ra_corrected = functions('project5_symmetry/legacy/full_analysis_part1.py',
                                        ('compute_ra', 'compute_ra_corrected'))
    paa_original, paa_corrected = functions('project5_symmetry/experiments/run_hd_ablation.py',
                                            ('compute_PAA_gain', 'compute_PAA_gain_corrected'))
    pairs = SymmetryArena(shape='square', size=18, U=0, F=7, seed=0).precompute_symmetry_pairs()
    rows, data, kept = [], {}, {}
    for path in sorted(Path(a.runs).rglob('ckpt_final.pt')):
        ck = torch.load(path, map_location='cpu', weights_only=False)
        cond, hd, seed = identify(path, ck['meta'])
        if hd != 'full':
            continue
        if cond not in data:                     # one store at a time, read file by file
            data = {cond: LazyTrajectoryDataset(str(Path(a.data_root) / cond))}
        hidden, pos = collect(model_from_checkpoint(ck, torch.device('cpu')), data[cond], hd, a.n_states,
                              torch.device('cpu'))
        means, keys = position_means(hidden, pos)
        kept[(cond, seed)] = (means, keys)
        kf = keys.astype(float)
        rows.append(dict(condition=cond, hd_mode=hd, seed=seed, n_positions=len(keys), n_pairs=len(pairs),
                         sci_cosine=sci(means, keys, pairs), ra_legacy=ra_legacy(means, kf, 4, 18),
                         ra_corrected=ra_corrected(means, kf, 4), path=str(path)))
        print(rows[-1], flush=True)
        del hidden, pos, ck
    write(f'{a.out}_networks.csv', rows)
    prow = []
    for cond in sorted({c for c, _ in kept}):
        seeds = sorted(s for c, s in kept if c == cond)
        for sa, sb in itertools.combinations(seeds, 2):
            (ma, ka), (mb, kb) = kept[(cond, sa)], kept[(cond, sb)]
            assert np.array_equal(ka, kb) and len(ka) == 324, (cond, len(ka))
            index = {tuple(k): i for i, k in enumerate(ka)}
            block = [index[(x, y)] for x in range(1, 17) for y in range(1, 17)]   # compute_PAA_gain's row order
            prow.append(dict(condition=cond, seed_a=sa, seed_b=sb,
                             paa_original=paa_original(ma[block], mb[block], arena_size=18),
                             paa_corrected=paa_corrected(ma, mb, ka)))
            print(prow[-1], flush=True)
    write(f'{a.out}_paa.csv', prow)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
