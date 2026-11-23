#!/usr/bin/env python3
"""X0.1, R2 cross-test: did the metric change or did the networks change?

    python -m project7_retention.reproduction.r2_cross --old-sources DIR --data-root DATA/symmetry \
        --net LINEAGE:COND:SEED:CKPT[:EVALUATION_PKL] [...] --out CSV

Two metric versions, applied to the same hidden states of each network:
  old  the code that produced the published RA and SCI (Report/archive/stats_results_srsa.csv). Two
       recoverable candidates are read from DIR, copies of git blobs:
         analysis_pipeline_c2bf361c.py  (commit c2bf361c, 2026-05-09, the commit that added the CSV)
             RA: Pearson r of each unit's exact tuning map with its 90-degree turn, units with EVS > 0.05,
                 from raw hidden states; SCI: compute_sci_for_seed on position means
         runpod_runner_411b7a58.py      (commit 411b7a58, 2026-05-11, last version before deletion)
             RA: _compute_ra_from_position_hidden (position means, EVS > 0.10); SCI: _compute_sci
       Which candidate is the published code is decided by the old-on-old cells (stored evaluation.pkl).
  new  the current code path: isotypic RA (analysis/isotypic.py, as run_spectrum.py) on the hidden states,
       and evaluation/metrics.py::sci on position means with the square's pairs (as ra_sci.py).
Hidden states: run_spectrum.collect over the archived store of the network's arena, n_states per network.
EVS per unit: evaluation/metrics.py::_spatial_evs_exact on the exact tuning maps, as
place_field_spatial_coherence computes it for evaluation.pkl.
When EVALUATION_PKL is given (old lineage), the old metrics are also applied to its stored
position_hidden, position_array and evs: the exact inputs of the published numbers.

Memory (stated before launch): one network at a time; the store is read file by file
(room_decoding_block4.LazyTrajectoryDataset; the eager TrajectoryDataset caches 10,000 paths, about 1.2 GB,
and a first attempt that held two stores was killed at 2.1 GB); hidden 20,000 x 500 x 4 B = 40 MB; the EVS
expectation array 20,000 x 500 x 8 B = 80 MB; torch and imports about 0.5 GB. Peak below 1 GB.
"""
from __future__ import annotations

import argparse
import ast
import csv
import pickle
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr

from project5_symmetry.analysis.isotypic import isotypic_spectrum, ra_from_spectrum
from project5_symmetry.analysis.run_spectrum import collect, model_from_checkpoint
from project5_symmetry.environments.arena import SymmetryArena
from project5_symmetry.evaluation.metrics import _exact_tuning_maps, _spatial_evs_exact, sci
from project5_symmetry.analysis.room_decoding_block4 import LazyTrajectoryDataset

ARENA = 18


def load_functions(path, names, **ns):
    tree = ast.parse(Path(path).read_text())
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in keep} == set(names), (path, names)
    ns = dict(np=np, pearsonr=pearsonr, **ns)
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), 'exec'), ns)
    return ns


def old_metrics(src: Path):
    a = load_functions(src / 'analysis_pipeline_c2bf361c.py',
                       ['_safe_mean', 'linear_index_to_row_col', 'row_col_to_linear_index', 'exact_tuning_and_evs',
                        '_corr_with_rot90', 'compute_ra_for_seed', 'symmetry_pairs_for_condition',
                        'compute_sci_for_seed'],
                       _exact_tuning_maps=_exact_tuning_maps, _spatial_evs_exact=_spatial_evs_exact,
                       N_RANDOM_SCI_PAIRS=10_000, RAW_EVS_THRESHOLD=0.05, Any=object)
    b = load_functions(src / 'runpod_runner_411b7a58.py',
                       ['_as_position_grid', '_compute_ra_from_position_hidden', '_rotation_permutation',
                        '_compute_sci'], EVS_THRESHOLD=0.10)
    return a, b


def position_means(hidden, pos):
    keys, inv = np.unique(pos, axis=0, return_inverse=True)
    inv = inv.ravel()
    m = np.zeros((len(keys), hidden.shape[1]))
    np.add.at(m, inv, hidden)
    return m / np.bincount(inv)[:, None], keys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--old-sources', required=True, type=Path)
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--net', nargs='+', required=True)
    ap.add_argument('--n-states', type=int, default=20_000)
    ap.add_argument('--n-states-pipeline', type=int, default=5_000,
                    help='raw states for the c2bf361c RA (its SUBSAMPLE_N = 5000)')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    A, B = old_metrics(a.old_sources)
    pairs = SymmetryArena(shape='square', size=ARENA, U=0, F=7, seed=0).precompute_symmetry_pairs()
    data, rows = {}, []
    for spec in a.net:
        lineage, cond, seed, ckpt, *ev = spec.split(':')
        if cond not in data:                     # one store at a time, read file by file (same order, same
            data = {cond: LazyTrajectoryDataset(str(Path(a.data_root) / cond))}   # tensors as TrajectoryDataset)
        ck = torch.load(ckpt, map_location='cpu', weights_only=False)
        # The May 2026 checkpoints omit obs_size, k and hidden_size from meta. They come from P0_CFG of
        # run_symmetry_sweep.py at c2bf361c (F = 7, so 147 inputs; k = 5; hidden 500), and the weight shapes
        # are checked against them by load_prnn_state_dict (strict).
        for key, value in (('obs_size', 147), ('k', 5), ('hidden_size', 500)):
            ck['meta'].setdefault(key, value)
        model = model_from_checkpoint(ck, torch.device('cpu'))
        hidden, pos = collect(model, data[cond], 'full', a.n_states, torch.device('cpu'))
        maps, _ = _exact_tuning_maps(hidden, pos, ARENA)
        evs = _spatial_evs_exact(hidden, pos, maps)
        del maps
        H, keys = position_means(hidden, pos)
        kf = keys.astype(float)
        row = dict(lineage=lineage, condition=cond, seed=int(seed), source='recollected', n_states=len(hidden),
                   n_positions=len(keys),
                   ra_new_isotypic=ra_from_spectrum(isotypic_spectrum(hidden, pos)),
                   sci_new=sci(H, keys, pairs),
                   ra_old_c2bf361c=A['compute_ra_for_seed'](hidden[:a.n_states_pipeline], pos[:a.n_states_pipeline],
                                                            ARENA)['observed_ra'],
                   sci_old_c2bf361c=A['compute_sci_for_seed'](H, cond, ARENA),
                   ra_old_411b7a58=B['_compute_ra_from_position_hidden'](H, kf, evs)[0],
                   sci_old_411b7a58=B['_compute_sci'](H, kf, cond),
                   path=ckpt)
        rows.append(row)
        print({k: v for k, v in row.items() if k != 'path'}, flush=True)
        if ev:
            e = pickle.load(open(ev[0], 'rb'))
            Hs = np.asarray(e['position_hidden'], float)
            Ps = np.asarray(e['position_array'], float)
            evs_s = np.asarray(e['place_field_coherence']['evs'], float)
            row2 = dict(lineage=lineage, condition=cond, seed=int(seed), source='stored_evaluation_pkl',
                        n_states=np.nan, n_positions=len(Ps), ra_new_isotypic=np.nan,
                        sci_new=sci(Hs, Ps, pairs), ra_old_c2bf361c=np.nan,
                        sci_old_c2bf361c=A['compute_sci_for_seed'](Hs, cond, ARENA),
                        ra_old_411b7a58=B['_compute_ra_from_position_hidden'](Hs, Ps, evs_s)[0],
                        sci_old_411b7a58=B['_compute_sci'](Hs, Ps, cond), path=ev[0])
            rows.append(row2)
            print({k: v for k, v in row2.items() if k != 'path'}, flush=True)
        del hidden, pos, H, ck, model
    with open(a.out, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
