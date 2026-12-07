#!/usr/bin/env python3
"""F1 (EXPERIMENT_LEDGER.md section 40): the unit census of unit_battery.classify on the multisensory and later worlds,
trained and step 0, paired by network. Nothing is reimplemented: the scores, the pooled shuffle thresholds and the pass
rules are unit_battery's. Differences from its main(): the states come from the held-out paths of common.Inputs (paths of
the network's own policy, trained world), N_STATES consecutive states (path after path, steps 0 .. read - 1), N_SHUF
circular shifts (the 20 of unit_sets, 100 in the battery), no population measures. Position = world.pose columns (col, row)
shifted to start at 1 (the battery's grid is 1-based). Grid score only on the 18 x 18 arena.

The place and border scores need a rectangle of cells (grid_shape): cells outside the world's free cells have no visits and
stay NaN. In rooms, tracks and compartments the rectangle is mostly walls; the shuffle null shares the same cells.
Peak memory (stated before launch): states 20,000 x 500 x 8 B = 80 MB, one shifted copy 80 MB, 4 x 20 x 500 x 8 B nulls;
hidden 100 x 195 x 500 x 4 B = 39 MB; torch 0.4 GB. Under 1.0 GB."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project7_retention.analysis.features import common as C  # noqa: E402
from project7_retention.analysis import unit_battery as B  # noqa: E402

N_STATES, N_SHUF = 20_000, 20
PATHS = {'default': (110, 200), 'S2': (21, 1000), 'M6': (21, 1000)}


def network(rd, exp, step):
    t0 = time.time()
    core, cfg = C.load(rd, step)
    if step == '0':
        C.check_step0(rd)
    n, T = PATHS.get(exp, PATHS['default'])
    I = C.Inputs(cfg, C.world_of(cfg), n, T)
    Hs = []
    for lo, b in I.batches():
        x, act = I.encode(lo, b)
        Hs.append(C.forward(core, x[:, :I.T], act, b)[:, :I.read].numpy())
    H = np.concatenate(Hs).reshape(-1, Hs[0].shape[-1])[:N_STATES]
    st = I.st[:, :I.read].ravel()[:N_STATES]
    pos = I.w.pose[:, :2] - I.w.pose[:, :2].min(0) + 1
    P, HD = pos[st], I.w.pose[st, 2]
    obs, thr, passed = B.classify(H, P, HD, n_shuf=N_SHUF, seed=int(cfg['seed']), grid=True)
    act = H.std(0) > 0
    row = dict(dir=str(rd), exp=exp, world=cfg['world'], seed=int(cfg['seed']), step=step, policy=cfg.get('policy', 'random_walk'), n_states=len(H), n_units=H.shape[1],
               n_active=int(act.sum()), shape=list(B.grid_shape(P)), state_hash=C.state_hash(core))
    for k in B.SCORES:
        row |= {f'{k}_count': int(passed[k].sum()) if np.isfinite(thr[k]) else None, f'{k}_thr': thr[k], f'{k}_median': float(np.nanmedian(obs[k])) if np.isfinite(thr[k]) else None}
    return row | dict(seconds=round(time.time() - t0, 1), peak_rss_mb=C.rss_mb())


def main(argv=None):
    import torch
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--rows', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--part', default='0/1')
    a = ap.parse_args(argv)
    torch.set_num_threads(4)
    i, n = map(int, a.part.split('/'))
    out = Path(a.out)
    for r in json.loads(Path(a.rows).read_text())[i::n]:
        for step in ('final', '0'):
            f = out / f'{C.name_of(r, step)}.json'
            if f.exists():
                continue
            row = network(r['dir'], r['exp'], step) | dict(arm=r['arm'])
            C.save_json(f, row)
            print(C.utc(), f.name, row['seconds'], 's', round(row['peak_rss_mb']), 'MB', {k: row[f'{k}_count'] for k in B.SCORES}, flush=True)


if __name__ == '__main__':
    main()
