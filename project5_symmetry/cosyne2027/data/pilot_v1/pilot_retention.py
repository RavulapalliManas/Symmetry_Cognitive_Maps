#!/usr/bin/env python3
"""Main-text retention pipeline (stage2_retention.py --knn, as r3_eval_worker.py calls it) on landmark-pilot
networks. A copy of stage2_retention.main with three minimal substitutions; every analysis function
(collect, batch_ceiling, retention, fold_measures, decoders, folds, floors, half_lag) is the unchanged module.

  1. Views and the informative rule: pilot_common.stage2_tables(Maze(condition)) -- the Maze float views of the
     condition (landmark included), with stage2's rule (paired cell not passable, views differ, heading differs).
     Seeing the landmark is therefore an informative input, and it resets the lag clock.
  2. Exact filter: the ceiling_exact world with the condition's float views (pilot_common.landmark_world);
     stage2.batch_ceiling / ceiling_exact.run_filter run unchanged on it.
  3. Paths: --source maze generates 200-step paths with the pilot's training generator (Maze.sample, seed
     --path-seed); --source store reads the main-text store (validation only).
--clock baseline (sensitivity, not the main-text clock): the lag resets only at inputs that are informative in the
baseline world; landmark sightings are then silent steps.
Added output (not in stage2): R30 = rho_tail with the tail at lags >= 31 (a second retention() call with
s2.TAIL = 31, net_logit only; the folds and balanced draws are identical), and raw eligible counts at lags >= 20
and > 30.

Peak memory: as stage2_retention translation --knn, measured 0.84-0.89 GB in round 3 (< 1 GB). The Maze adds
< 1 MB. One checkpoint per process.

usage: pilot_retention.py --checkpoint CK --condition NAME --source maze|store --out-prefix DIR/TAG --cache-dir D
"""
from __future__ import annotations

import argparse
import resource
from pathlib import Path

import numpy as np
import sklearn
import torch

import pilot_common as pc
from pilot_common import ce, s2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--condition', required=True, help="overfolding condition name, e.g. 'baseline'")
    ap.add_argument('--source', choices=('maze', 'store'), required=True)
    ap.add_argument('--path-seed', type=int, default=0)
    ap.add_argument('--out-prefix', required=True)
    ap.add_argument('--cache-dir', required=True)
    ap.add_argument('--n-states', type=int, default=30_000)
    ap.add_argument('--bin-quota', type=int, default=3000)
    ap.add_argument('--max-paths', type=int, default=5000)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--clock', choices=('main', 'baseline'), default='main',
                    help="SENSITIVITY ONLY: 'baseline' resets the lag only at inputs informative WITHOUT the landmark "
                         "(corridor and doors); landmark sightings then count as silent steps")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    sklearn.set_config(working_memory=256)
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    meta = ck['meta']
    mode, seed = meta['mode'], int(meta['seed'])
    assert mode == 'translation'
    cond = pc.condition(a.condition)
    if 'overfolding' in meta:
        assert meta['overfolding']['name'] == a.condition, (meta['overfolding'], a.condition)
        assert meta['overfolding']['sigma'] == 0 and meta['overfolding']['epsilon'] == 0
    maze = pc.maze_for(cond)
    views, informative = pc.stage2_tables(maze)
    if a.clock == 'baseline':
        informative = pc.stage2_tables(pc.maze_for(pc.condition('baseline')))[1]
    W2, _, _ = pc.landmark_world(maze)
    world = (W2, ce.room_label(W2))
    noise = 0.0
    if a.source == 'store':
        ds = s2.LazyTrajectoryDataset(str(s2.DATA / meta['store']))
        store = meta['store']
    else:
        ds = pc.MazeDataset(maze, n_paths=10000, T=200, seed=a.path_seed)
        store = f'maze/{a.condition}/pathseed{a.path_seed}' + ('' if a.clock == 'main' else '/clockbaseline')
    Path(a.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    model = s2.model_from_checkpoint(ck, torch.device('cpu'))
    d = s2.collect(model, ds, a.n_states, a.bin_quota, a.max_paths, seed, mode, views, informative, noise, world)
    del model
    e = d['elig']
    extra = {'net_logit': (e['H'], s2.logit),
             'net_knn': (e['H'], s2.knn), 'mem_knn': (s2.null_codes(e, seed)['mem_logit'][0], s2.knn)}
    Path(a.cache_dir).mkdir(parents=True, exist_ok=True)
    cache = f"{a.cache_dir}/{store.replace('/', '_')}_s{seed}_n{a.n_states}_q{a.bin_quota}"
    rows, summ = s2.retention(e, mode, seed, extra, cache)
    # R30: same eligible set, same decoders and folds, tail at lags >= 31.
    s2.TAIL = 31
    _, s30 = s2.retention(e, mode, seed, {'net_logit': extra['net_logit']}, cache + '_t31')
    s2.TAIL = 20
    r30 = dict(rho_tail31_net_logit=s30.get('rho_tail_net_logit', np.nan), n_tail31=s30.get('n_tail', 0),
               F_tail31=s30.get('F_tail', np.nan), B_tail31=s30.get('B_tail', np.nan),
               tail31_net_logit=s30.get('tail_net_logit', np.nan),
               n_elig_lag_ge20=int((e['lag'] >= 20).sum()), n_elig_lag_gt30=int((e['lag'] > 30).sum()))
    del d['elig'], e, extra
    summ |= r30
    summ |= s2.fold_measures(d['sample'], mode, seed, True, cache)
    ident = dict(checkpoint=a.checkpoint, condition=a.condition, source=a.source, clock=a.clock, store=store, mode=mode, seed=seed,
                 step=ck['step'], n_paths_read=d['n_paths_read'])
    summ = ident | summ | dict(peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    s2.write(f'{a.out_prefix}_bins.csv', [ident | r for r in rows])
    s2.write(f'{a.out_prefix}_summary.csv', [summ])
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summ.items()}, flush=True)


if __name__ == '__main__':
    main()
