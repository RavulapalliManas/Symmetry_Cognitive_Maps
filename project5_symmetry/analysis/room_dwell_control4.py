#!/usr/bin/env python3
"""Four-room version of room_dwell_control.py: is room decoding near entry memory, or the cell mix?

room_decoding_block4 scores path_logit accuracy inside dwell bins without balancing local cells. If the
rooms are entered through different local cells, a code with NO memory can read above 0.25 in the
entry bin. Same states and pipeline as room_decoding_block4 (balance, GroupKFold(5) by path, logistic):
  memoryless   one-hot local cell + N(0, 0.05) noise; room information only through the cell mix
  network      the checkpoint's hidden states (torch.manual_seed(seed) before collection)
For both, each dwell bin is reported raw and STRATIFIED: inside the bin, every local cell contributes
equal numbers of states from each of the four rooms (min count over rooms; cells missing a room are
dropped). Memory that generalizes across paths must survive stratification; a cell-mix artefact must not.
cellmix_* = mean over local cells of the total-variation distance between the cell's room mix and the
uniform mix (0 = every cell balanced; with two rooms this equals room_dwell_control's |f_A - 0.5|).

Ground truth (--selftest, no checkpoint): the memoryless code must read path_logit 0.25 +- 0.02.
Peak memory: trajectories read lazily (~200 files); 40,000 x 500 x 4 bytes (80 MB) hidden states plus
float64 scaler copies (< 0.5 GB); expected peak < 1 GB; one network per call.
usage: room_dwell_control4.py --checkpoint <ckpt> --data-root ~/symm/data/compartment4 --out <csv>
       room_dwell_control4.py --selftest --data-root ~/symm/data/compartment4 --out <csv>
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.room_decoding_block import BINS, collect_with_ids  # noqa: E402
from project5_symmetry.analysis.room_decoding_block4 import (STORE, LazyTrajectoryDataset, logit,  # noqa: E402
                                                             memoryless_code, path_predictions, prepare)
from project5_symmetry.analysis.room_dwell_control import positions_only  # noqa: E402
from project5_symmetry.analysis.run_spectrum import model_from_checkpoint  # noqa: E402
from project5_symmetry.environments.compartment4 import N_ROOMS  # noqa: E402


def stratified_acc(ok, y, cells, sel, rng):
    """Accuracy in `sel` with equal states from every room per local cell."""
    take = []
    for c in np.unique(cells[sel]):
        idx = [np.where(sel & (cells == c) & (y == r))[0] for r in range(N_ROOMS)]
        n = min(len(i) for i in idx)
        if n:
            for i in idx:
                take += list(rng.choice(i, n, replace=False))
    take = np.array(take, dtype=int)
    return (float(ok[take].mean()) if len(take) else float('nan')), len(take)


def score(H, P, tid, seed):
    Hm, y, cells, t, d, _, _, _ = prepare(H, P, tid, seed)
    ok = path_predictions(Hm, y, t, logit) == y
    row = {'path_logit': round(float(ok.mean()), 4)}
    for lo, hi in BINS:
        sel = (d >= lo) & (d <= hi)
        tag = f'{lo}_{min(hi, 99)}'
        row[f'dwell_{tag}_raw'] = round(float(ok[sel].mean()), 4)
        row[f'n_{tag}_raw'] = int(sel.sum())
        acc, n = stratified_acc(ok, y, cells, sel, np.random.default_rng(seed + 1))
        row[f'dwell_{tag}_strat'] = round(acc, 4)
        row[f'n_{tag}_strat'] = n
        tv = [0.5 * np.abs(np.bincount(y[sel & (cells == c)], minlength=N_ROOMS)
                           / (sel & (cells == c)).sum() - 1.0 / N_ROOMS).sum() for c in np.unique(cells[sel])]
        row[f'cellmix_{tag}'] = round(float(np.mean(tv)), 4)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--data-root', required=True, help='dir holding parallel/ (the compartment4 store)')
    ap.add_argument('--n-states', type=int, default=40_000)
    ap.add_argument('--out', required=True)
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    torch.set_num_threads(4)
    ds = LazyTrajectoryDataset(str(Path(a.data_root) / STORE))
    rows = []
    if a.selftest:
        seed = 0
        P, tid = positions_only(ds, a.n_states, seed)
    else:
        ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
        if ck['meta'].get('store') != 'compartment4/parallel':
            raise SystemExit(f"not a four-room checkpoint: store={ck['meta'].get('store')}")
        seed = ck['meta']['seed']
        torch.manual_seed(seed)
        H, P, tid = collect_with_ids(model_from_checkpoint(ck, torch.device('cpu')), ds, a.n_states, seed)
        rows.append({'code': 'network', 'seed': seed, **score(H, P, tid, seed)})
        del H
    rows.append({'code': 'memoryless', 'seed': seed, **score(memoryless_code(P, seed), P, tid, seed)})
    for r in rows:
        print(r, flush=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    if a.selftest:
        s = rows[-1]['path_logit']
        print(('PASS' if abs(s - 0.25) <= 0.02 else 'FAIL'), f'memoryless path_logit {s} (bar 0.25 +- 0.02); '
              f"stratified entry bin {rows[-1]['dwell_0_2_strat']} (n = {rows[-1]['n_0_2_strat']})")


if __name__ == '__main__':
    main()
