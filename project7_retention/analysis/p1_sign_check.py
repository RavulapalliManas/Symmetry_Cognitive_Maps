#!/usr/bin/env python3
"""P1's wrong sign (priority update, 20 November 2026): a bug, or fewer offline jumps between merged places?

For each C4-arena network given, score_network is run again exactly as the seeded P1 run (same seeds), and
returns its decoded offline and wake paths. The script then
  1. checks that the registered P1 readouts equal the seeded P1 CSV (same paths);
  2. counts jumps and partner jumps with an independent implementation (quarter turns about the arena centre
     written out here, not run_phase_decoding.images; Chebyshev tolerance written out here, not jump_stats);
  3. splits the offline-minus-wake partner rate into the jump rate and the partner fraction of jumps, and
     records where non-partner jumps land (Chebyshev distance to the nearest image of the source), the stay
     rate (decoded steps that do not move), and how often the true wake path is at a merged cell.
Writes one JSON row per network to --out.

    python project7_retention/analysis/p1_sign_check.py --ckpts <ckpt ...> --data-root <dir> \
        --seeded-csv P1_20261120/seeded/p1_c4.csv --out <file.jsonl>
Peak memory: one network at a time, as replay_partners (0.7 GB).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

SIDE = 18


def rot90(p):
    """Quarter turn about the arena centre (9.5, 9.5) of cells (col, row) in 1..18."""
    p = np.asarray(p, int)
    return np.stack([SIDE + 1 - p[:, 1], p[:, 0]], 1)


def orbit_images(p):
    """(n, 3, 2): the three non-identity quarter-turn images."""
    r1 = rot90(p); r2 = rot90(r1); r3 = rot90(r2)
    return np.stack([r1, r2, r3], 1)


def count(D, thresh=2.0):
    """Independent jump and partner-jump counts of a decoded path D (L, 2), and the landing distance of each
    jump to the nearest non-identity image of its source (Chebyshev)."""
    D = np.asarray(D, int)
    step = np.linalg.norm(np.diff(D, axis=0), axis=1)
    j = np.flatnonzero(step > thresh)
    dist = np.abs(orbit_images(D[j]) - D[j + 1][:, None, :]).max(2).min(1) if len(j) else np.zeros(0, int)
    return dict(steps=len(D) - 1, jumps=len(j), partner=int((dist <= 1).sum()), stays=int((step == 0).sum()),
                land_dist=dist.tolist())


def summarise(paths):
    c = [count(D) for D in paths]
    n = sum(x['steps'] for x in c)
    J = sum(x['jumps'] for x in c)
    dist = np.concatenate([x['land_dist'] for x in c]) if J else np.zeros(0)
    nonp = dist[dist > 1]
    return dict(steps=n, jump_rate=J / n, partner_rate=sum(x['partner'] for x in c) / n,
                partner_frac_of_jumps=sum(x['partner'] for x in c) / J if J else np.nan, stay_rate=sum(x['stays'] for x in c) / n,
                nonpartner_land_dist={k: int(((nonp >= lo) & (nonp <= hi)).sum()) for k, (lo, hi) in
                                      {'2': (2, 2), '3': (3, 3), '4-6': (4, 6), '7+': (7, 99)}.items()})


def main(argv=None):
    import pandas as pd
    import torch
    from project5_symmetry.analysis.room_decoding_block4 import LazyTrajectoryDataset
    from project5_symmetry.analysis.run_spectrum import identify, model_from_checkpoint
    from project7_retention.analysis import replay_partners as R
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpts', nargs='+', required=True)
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--seeded-csv', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    torch.set_num_threads(4)
    if Path(a.out).exists():
        raise FileExistsError(a.out)
    ref = pd.read_csv(a.seeded_csv).set_index('checkpoint')
    ds = {}
    for p in a.ckpts:
        ck = torch.load(p, map_location='cpu', weights_only=False)
        cond, hd, seed = identify(Path(p), ck['meta'])
        assert cond == 's4', 'the independent count is written for the C4 arena'
        ds.setdefault(cond, LazyTrajectoryDataset(str(Path(a.data_root) / cond)))
        out, paths = R.score_network(model_from_checkpoint(ck, torch.device('cpu')), ds[cond], 'c4', hd, seed,
                                     return_paths=True)
        same = {k: float(abs(out[k] - ref.loc[p, k])) for k in ('off_partner_rate', 'wake_partner_rate', 'aliasing_gap')}
        off, wake = summarise(paths['off']), summarise(paths['wake'])
        truth = summarise(paths['wake_true'])
        row = dict(checkpoint=p, hd_mode=hd, seed=seed, max_diff_to_seeded_csv=max(same.values()),
                   registered=dict(off_partner_rate=out['off_partner_rate'], wake_partner_rate=out['wake_partner_rate'],
                                   off_jump_rate=out['off_jump_rate'], wake_jump_rate=out['wake_jump_rate']),
                   independent=dict(off=off, wake=wake, wake_true_path=truth))
        print(json.dumps(row), flush=True)
        with open(a.out, 'a') as f:
            f.write(json.dumps(row) + '\n')


if __name__ == '__main__':
    main()
