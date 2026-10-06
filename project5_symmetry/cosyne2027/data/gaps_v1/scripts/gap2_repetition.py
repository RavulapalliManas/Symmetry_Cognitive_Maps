#!/usr/bin/env python3
"""GAP 2: repetition score and room decoding, Round 3 roomaux vs base_tr (translated two-room maze), paired by seed.

Uses run_compartments.py UNCHANGED (imported): collect (first --n-states states of paths in a seed-fixed random
order, model(obs, act) per path), label_rooms, decode_room (room_gen: logistic, whole local cells held out;
room_seen: 15-NN random split; within_r2), repetition_index (median over the 100 highest-variance units of the
per-unit Pearson correlation of mean-activity maps in room A vs room B over matched local cells visited >= 5
times in both rooms). Same defaults as run_compartments.main: n_states 40,000, path order seed = network seed.

Only deviation from run_compartments.main: the dataset is LazyTrajectoryDataset (room_decoding_block4; same sorted
files, same index order, same tensors as TrajectoryDataset; reads only the paths it touches instead of caching
all 10,000) and the store is ~/symm/data/<meta store> = compartment/translation (the Round 3 training store).

Peak memory: 40,000 states x 500 units x 4 bytes = 80 MB hidden + float64 copies in StandardScaler/k-NN folds
(~32,000 x 500 x 8 = 128 MB, two alive) + ~200 paths read lazily + ~400 MB torch/sklearn baseline: < 1.5 GB.
One checkpoint at a time; model deleted between checkpoints.
"""
from __future__ import annotations

import csv
import resource
import sys
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(4)
from project5_symmetry.analysis.room_decoding_block4 import LazyTrajectoryDataset  # noqa: E402
from project5_symmetry.analysis.run_compartments import (collect, decode_room, label_rooms,  # noqa: E402
                                                         repetition_index)
from project5_symmetry.analysis.run_spectrum import model_from_checkpoint  # noqa: E402

HOME = Path.home()
RUNS = HOME / 'symm/runs_round3/gpu/runs'
DATA = HOME / 'symm/data'
OUT = HOME / 'symm/results/cosyne_gaps_v1'
ARMS, SEEDS, N_STATES = ('base_tr', 'roomaux'), range(20, 26), 40_000


def main():
    out = OUT / 'gap2_repetition_per_network.csv'
    if out.exists():
        raise SystemExit(f'{out} exists; refusing to overwrite')
    rows = []
    for arm in ARMS:
        for s in SEEDS:
            p = RUNS / arm / f'seed_{s}' / 'ckpt_final.pt'
            ck = torch.load(p, map_location='cpu', weights_only=False)
            mode, seed = ck['meta']['mode'], int(ck['meta']['seed'])
            assert mode == 'translation' and seed == s and ck['meta']['arm'] == arm, ck['meta']
            ds = LazyTrajectoryDataset(str(DATA / ck['meta']['store']))
            model = model_from_checkpoint(ck, torch.device('cpu'))
            H, P = collect(model, ds, N_STATES, seed)
            del model
            room, loc = label_rooms(P, mode)
            gen, seen, within = decode_room(H, room, loc, seed=seed)
            rep, ncells = repetition_index(H, room, loc)
            rows.append(dict(arm=arm, seed=seed, checkpoint=str(p), step=ck['step'], store=ck['meta']['store'],
                             repetition=rep, room_gen=gen, room_seen=seen, within_r2=within, n_cells=ncells,
                             n_states=len(H), n_states_in_rooms=int((room >= 0).sum()),
                             peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
            print(rows[-1], flush=True)
            del H, P
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('wrote', out)


if __name__ == '__main__':
    main()
