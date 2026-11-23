#!/usr/bin/env python3
"""X0.1, R2: why the published RA and the isotypic RA differ about twofold on trained networks.

    python -m project7_retention.reproduction.r2_ra_factors --old-sources DIR --data-root DATA/symmetry \
        --net LINEAGE:COND:SEED:CKPT [...] --out CSV

One set of hidden states per network (run_spectrum.collect, n_states, the same call as r2_cross.py).
EVS per unit: metrics._spatial_evs_exact on the exact tuning maps of those states. Cells:
  a_published            runpod_runner.py@411b7a58::_compute_ra_from_position_hidden on position means,
                         units with EVS > 0.10 (the published code, unchanged)
  b_published_all_units  the same function with every unit kept (evs passed as all ones; adapter only)
  c_isotypic_evs         isotypic RA (isotypic_spectrum, ra_from_spectrum) on the raw states, units with
                         EVS > 0.10 (unit_mask)
  d_isotypic             isotypic RA on the raw states, all units (what run_spectrum.py reports)
  e_isotypic_means_evs   isotypic RA on position means, units with EVS > 0.10
  f_isotypic_means       isotypic RA on position means, all units
Why e and f: isotypic.rate_maps writes maps[:, row, col] = hidden.T, so given raw states it keeps the
LAST state seen at each cell rather than the mean (numpy assignment with repeated indices); run_spectrum
passes raw states. e and f give it one row per cell, the input its docstring describes.
Memory: one network at a time, the store read file by file; hidden 20,000 x 500 x 4 B = 40 MB, EVS
expectation 80 MB, imports about 0.5 GB. Peak below 1 GB.
"""
from __future__ import annotations

import argparse
import ast
import csv
from pathlib import Path

import numpy as np
import torch

from project5_symmetry.analysis.isotypic import isotypic_spectrum, ra_from_spectrum
from project5_symmetry.analysis.room_decoding_block4 import LazyTrajectoryDataset
from project5_symmetry.analysis.run_spectrum import collect, model_from_checkpoint
from project5_symmetry.evaluation.metrics import _exact_tuning_maps, _spatial_evs_exact

ARENA, EVS_MIN = 18, 0.10


def published_ra(src: Path):
    path = src / 'runpod_runner_411b7a58.py'
    tree = ast.parse(path.read_text())
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef)
            and n.name in ('_as_position_grid', '_compute_ra_from_position_hidden')]
    ns = dict(np=np, EVS_THRESHOLD=EVS_MIN)
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), 'exec'), ns)
    return ns['_compute_ra_from_position_hidden']


def position_means(hidden, pos):
    keys, inv = np.unique(pos, axis=0, return_inverse=True)
    inv = inv.ravel()
    m = np.zeros((len(keys), hidden.shape[1]))
    np.add.at(m, inv, hidden)
    return m / np.bincount(inv)[:, None], keys


def factors(hidden, pos, evs, ra_pub):
    H, keys = position_means(hidden, pos)
    keep = np.isfinite(evs) & (evs > EVS_MIN)
    iso = lambda h, p, mask=None: ra_from_spectrum(isotypic_spectrum(h, p, unit_mask=mask))  # noqa: E731
    return dict(n_units=hidden.shape[1], n_units_evs=int(keep.sum()),
                a_published=ra_pub(H, keys.astype(float), evs)[0],
                b_published_all_units=ra_pub(H, keys.astype(float), np.ones(hidden.shape[1]))[0],
                c_isotypic_evs=iso(hidden, pos, keep), d_isotypic=iso(hidden, pos),
                e_isotypic_means_evs=iso(H, keys, keep), f_isotypic_means=iso(H, keys))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--old-sources', required=True, type=Path)
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--net', nargs='+', required=True)
    ap.add_argument('--n-states', type=int, default=20_000)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    ra_pub = published_ra(a.old_sources)
    data, rows = {}, []
    for spec in a.net:
        lineage, cond, seed, ckpt = spec.split(':')
        if cond not in data:
            data = {cond: LazyTrajectoryDataset(str(Path(a.data_root) / cond))}
        ck = torch.load(ckpt, map_location='cpu', weights_only=False)
        for key, value in (('obs_size', 147), ('k', 5), ('hidden_size', 500)):   # as r2_cross.py
            ck['meta'].setdefault(key, value)
        hidden, pos = collect(model_from_checkpoint(ck, torch.device('cpu')), data[cond], 'full', a.n_states,
                              torch.device('cpu'))
        maps, _ = _exact_tuning_maps(hidden, pos, ARENA)
        evs = _spatial_evs_exact(hidden, pos, maps)
        del maps
        rows.append(dict(lineage=lineage, condition=cond, seed=int(seed), n_states=len(hidden),
                         **factors(hidden, pos, evs, ra_pub), path=ckpt))
        print({k: v for k, v in rows[-1].items() if k != 'path'}, flush=True)
        del hidden, pos, ck
    with open(a.out, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
