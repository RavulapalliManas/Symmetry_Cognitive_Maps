#!/usr/bin/env python3
"""Check of the rate_maps fix (commit c9190071) before the recount.

    python -m project7_retention.reproduction.rate_maps_check --old-isotypic FILE --data-root DATA CKPT [CKPT]

For each checkpoint: the states run_spectrum.collect gives; the FIXED isotypic_spectrum on the raw states;
the OLD isotypic_spectrum (FILE = the pre-fix isotypic.py, git c9190071^, functions read from its syntax
tree) on the per-cell mean states. They must agree: with one state per cell the old rate_maps is exact.
Also prints the old code on raw states (the published, last-visit value) for scale.
Memory: one network at a time, the store read file by file; below 1 GB.
"""
import argparse
import ast
from pathlib import Path

import numpy as np
import torch

from project5_symmetry.analysis.isotypic import isotypic_spectrum, ra_from_spectrum, odd_power
from project5_symmetry.analysis.room_decoding_block4 import LazyTrajectoryDataset
from project5_symmetry.analysis.run_spectrum import collect, identify, model_from_checkpoint


def old_spectrum(path):
    tree = ast.parse(Path(path).read_text())
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef)
            and n.name in ('rate_maps', 'isotypic_power', 'isotypic_spectrum')]
    ns = dict(np=np, ARENA_DEFAULT=18)
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), 'exec'), ns)
    return ns['isotypic_spectrum']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--old-isotypic', required=True)
    ap.add_argument('--data-root', required=True)
    ap.add_argument('ckpts', nargs='+')
    a = ap.parse_args()
    torch.set_num_threads(4)
    old = old_spectrum(a.old_isotypic)
    worst = 0.0
    for p in a.ckpts:
        ck = torch.load(p, map_location='cpu', weights_only=False)
        cond, hd, seed = identify(Path(p), ck['meta'])
        h, pos = collect(model_from_checkpoint(ck, torch.device('cpu')),
                         LazyTrajectoryDataset(str(Path(a.data_root) / cond)), hd, 20_000, torch.device('cpu'))
        keys, inv = np.unique(pos, axis=0, return_inverse=True)
        means = np.zeros((len(keys), h.shape[1]))
        np.add.at(means, inv.ravel(), h)
        means /= np.bincount(inv.ravel())[:, None]
        new_raw, old_means, old_raw = isotypic_spectrum(h, pos), old(means, keys), old(h, pos)
        d = float(np.abs(new_raw - old_means).max())
        worst = max(worst, d)
        print(f'{cond}/{hd}/seed{seed}: fixed(raw) RA {ra_from_spectrum(new_raw):.6f} odd {odd_power(new_raw):.6f} | '
              f'old(means) RA {ra_from_spectrum(old_means):.6f} odd {odd_power(old_means):.6f} | max |dP| {d:.2e} | '
              f'old(raw) RA {ra_from_spectrum(old_raw):.6f} odd {odd_power(old_raw):.6f}', flush=True)
    print('PASS' if worst < 1e-10 else 'FAIL', f'max |dP| = {worst:.2e}')
    return 0 if worst < 1e-10 else 1


if __name__ == '__main__':
    raise SystemExit(main())
