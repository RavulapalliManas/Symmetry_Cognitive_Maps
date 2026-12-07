"""Between-compartment distance gradient in the four-compartment networks (project7 A2: compartments_full, radial_full,
step final and 0): rate-map correlation of every compartment pair, figure6.a2_network_rates and twins.repetition_index
(unchanged, no floor: the correlations of the rats and of Spiers et al. have no 0.2 floor removed here).

    python -I net_gradient.py --out DIR --rundirs FILE   (FILE: one run directory per line)"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--rundirs', required=True); a = ap.parse_args()
    import torch
    torch.set_num_threads(4)
    from project7_retention.analysis import figure6 as F, twins
    from project7_retention.analysis.features import common as C
    rows = []
    for rd in Path(a.rundirs).read_text().split():
        for step in ('final', '0'):
            core, cfg = C.load(rd, step)
            world = C.world_of(cfg); tag = cfg['world']
            lat = twins.A2_WORLDS[F.A2_KEY[tag]][2]
            st, ac = F.held_out_paths(world, cfg.get('policy', 'random_walk'), 60, 1000)
            rate, cnt, signed = F.a2_network_rates(world, F.hidden_batches(core, world, st, ac))
            bins = twins.aligned_bins(world, lat)
            maps = np.stack([rate[bins[k]].T for k in range(bins.shape[0])], 1)
            rep = twins.repetition_index(maps, None)
            p = np.asarray(rep['pairs'])
            rows.append(dict(dir=rd, tag=tag, seed=cfg['seed'], step=step, repetition=rep['ordered'], n_units=rep['n_units'], **{f'r{i+1}{j+1}': p[i, j] for i in range(4) for j in range(i + 1, 4)}))
            print({k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in rows[-1].items() if k != 'dir'}, flush=True)
    with open(Path(a.out) / 'net_gradient.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    main()
