#!/usr/bin/env python3
"""The paper's retention pipeline on a project7 path set, for one checkpoint. No training.

Every analysis function is stage2_retention's, unchanged: collect, batch_ceiling (exact filter),
retention (path-held-out logistic decoder, memoryless and path-identity floors, rho, half_lag),
fold_measures (A, Q, phi). The 14.6-step half-life is half_lag_net_logit from these functions.
Three inputs change:
  1. Paths: a PathSet (policy-stepped generator) instead of the training store.
  2. Clock: 'junction' is the paper's (lag from the last input that differs between the rooms; in
     this maze, the junction view). 'entry' resets the lag at every step outside a room, so the lag
     is the number of steps since entering the room (1 on the first room step).
  3. Side: for a room side other than 6, stage2's hard-coded geometry (label_rooms, SIZE, pair) is
     replaced, in this process only, by project7_retention.worlds; phi is not computed there (its
     goal kernel is defined in 6 x 6 room coordinates). --patch-geometry applies the replacement at
     side 6 as well, to check it changes nothing but phi.
The exact-filter ceiling is ceiling_exact.run_filter with the random-walk movement model, run on the
path set's own paths: what an observer of the inputs alone can know. It does not know a scripted
policy, so for scripted paths it is a ceiling for a policy-agnostic observer.

Added outputs: R30 (the tail at lags >= 31, as pilot_retention), the prediction loss of the k = 5
rollout on the first --loss-paths paths (worth_exact.lref's estimator), and occupancy and stay
statistics of the paths read.

Peak memory: as stage2_retention (measured 0.81-0.89 GB per process for 200-step paths), plus the
loss batch, 50 x 6 x 195 x 147 x 4 B = 34 MB. One checkpoint per process.

usage: retention.py --checkpoint CK --pathset P.npz --clock junction|entry --out-prefix DIR/TAG --cache-dir D
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
from pathlib import Path

import numpy as np
import sklearn
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis import ceiling_exact as ce  # noqa: E402
from project5_symmetry.analysis import stage2_retention as s2  # noqa: E402
from project7_retention import provenance, worlds  # noqa: E402
from project7_retention.generate import PathSet  # noqa: E402

MODE = 'translation'


def use_side(side):
    s2.label_rooms = worlds.label_rooms_for(side)
    s2.SIZE = side
    s2.pair = worlds.pair_for(side)
    s2.phi_room = lambda *a, **k: (np.nan, np.nan)


def entry_clock(views, side):
    label = worlds.label_rooms_for(side)
    keys = list(views)
    room, _ = label(np.array([(c, r) for r, c, _ in keys]))
    return {k: bool(x < 0) for k, x in zip(keys, room)}


def paper_retention(e, seed, extra, cache):
    """stage2_retention.retention, unchanged, except that its optional tail-only decoder (trained and
    tested on lags >= TAIL only; stage2_retention.py:396-403) runs here, with the same code and seeds.
    stage2 runs that decoder only under the key 'net_logit', so the key is renamed for the call and back
    afterwards; names do not enter the folds or draws. Policies whose visits end before lag TAIL leave
    that decoder no states: it then reports NaN and tail_own_ok = False instead of stopping the run."""
    alias = {('netlogit' if k == 'net_logit' else k): v for k, v in extra.items()}
    rows, summ = s2.retention(e, MODE, seed, alias, cache)
    back = lambda d: {k.replace('netlogit', 'net_logit'): v for k, v in d.items()}  # noqa: E731
    rows, summ = [back(r) for r in rows], back(summ)
    if 'net_logit' in extra and 'n_tail' in summ:
        room, loc = s2.label_rooms(e['pos'], MODE)
        cells = loc[:, 0] * s2.SIZE + loc[:, 1]
        tsel = e['lag'] >= s2.TAIL
        try:
            op = s2.predict(lambda: {'mem_logit': s2.null_codes(e, seed)['mem_logit']},
                            {'net_logit': extra['net_logit']}, room, cells, e['tid'], tsel & (room >= 0), seed,
                            f'{cache}_tail.npz' if cache else None)
            oacc, _, _ = s2.score(op, room, cells, tsel, np.random.default_rng(seed + 17))
            summ |= dict(tail_own_net_logit=oacc['net_logit'], tail_own_mem_logit=oacc['mem_logit'], tail_own_ok=True)
        except ValueError as err:
            summ |= dict(tail_own_net_logit=np.nan, tail_own_mem_logit=np.nan, tail_own_ok=False,
                         tail_own_error=str(err)[:160])
    return rows, summ


@torch.no_grad()
def prediction_loss(model, ds, n, seed, hidden_init_sigma, batch=50):
    """Mean squared error of the k-step rollout over lags 0..k, as worth_exact.lref (val_loss_th0to5)."""
    items = [ds[j] for j in range(n)]
    obs = torch.stack([x[0] for x in items]); act = torch.stack([x[1] for x in items])
    g = torch.Generator().manual_seed(1000 + seed)
    h0 = torch.rand(n, model.rnn.cell.hidden_size, generator=g) * hidden_init_sigma
    se, cnt = 0.0, 0
    for i in range(0, n, batch):
        pred, _, tgt = model(obs[i:i + batch], act[i:i + batch], state=h0[i:i + batch])
        e = (pred - tgt) ** 2
        se += float(e.sum()); cnt += e.numel()
    return se / cnt


def occupancy(ds, world, n_paths):
    """Shares of steps in room A, room B and elsewhere, and visit lengths (room states per visit).
    A visit is complete when the path shows both its entry and its exit."""
    room = ce.room_label(world)[ds.states[:n_paths]]
    out = dict(occ_A=float((room == 0).mean()), occ_B=float((room == 1).mean()), occ_corridor=float((room == 2).mean()))
    complete, censored = [], 0
    for path in room:
        edges = np.flatnonzero(np.diff(path) != 0) + 1
        bounds = np.concatenate([[0], edges, [len(path)]])
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            if path[lo] == 2:
                continue
            if lo == 0 or hi == len(path):
                censored += 1
            else:
                complete.append(hi - lo)
    c = np.asarray(complete)
    out.update(n_visits_complete=int(len(c)), n_visits_censored=censored,
               stay_mean_complete=float(c.mean()) if len(c) else np.nan,
               stay_median_complete=float(np.median(c)) if len(c) else np.nan)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--pathset', required=True)
    ap.add_argument('--clock', choices=('junction', 'entry'), default='junction')
    ap.add_argument('--out-prefix', required=True)
    ap.add_argument('--cache-dir', required=True)
    ap.add_argument('--n-states', type=int, default=30_000)
    ap.add_argument('--bin-quota', type=int, default=3000)
    ap.add_argument('--max-paths', type=int, default=5000)
    ap.add_argument('--loss-paths', type=int, default=200)
    ap.add_argument('--knn', action='store_true')
    ap.add_argument('--patch-geometry', action='store_true', help='validation: replace geometry at side 6 too')
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    sklearn.set_config(working_memory=256)
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    meta = ck['meta']
    assert meta['mode'] == MODE and float(meta.get('tint', 0.0)) == 0.0, meta
    seed = int(meta['seed'])

    side = int(json.loads(Path(a.pathset).with_suffix('.json').read_text())['side'])
    world = ce.build_world(worlds.make_env(side))
    ds = PathSet.load(world, a.pathset)
    if side != 6 or a.patch_geometry:
        use_side(side)
        views, informative = worlds.view_tables(world, side)
    else:
        views, informative = s2.render_table(MODE, 0.0)
    if a.clock == 'entry':
        informative = entry_clock(views, side)

    model = s2.model_from_checkpoint(ck, torch.device('cpu'))
    d = s2.collect(model, ds, a.n_states, a.bin_quota, a.max_paths, seed, MODE, views, informative, 0.0,
                   (world, ce.room_label(world)))
    loss = prediction_loss(model, ds, a.loss_paths, seed, meta['hidden_init_sigma'])
    del model
    e = d['elig']
    extra = {'net_logit': (e['H'], s2.logit)}
    if a.knn:
        extra.update(net_knn=(e['H'], s2.knn), mem_knn=(s2.null_codes(e, seed)['mem_logit'][0], s2.knn))
    Path(a.cache_dir).mkdir(parents=True, exist_ok=True)
    tag = Path(a.pathset).stem
    cache = f'{a.cache_dir}/{tag}_{a.clock}_side{side}{"_patched" if a.patch_geometry else ""}_s{seed}'
    rows, summ = paper_retention(e, seed, extra, cache)
    s2.TAIL = 31
    _, s30 = paper_retention(e, seed, {'net_logit': extra['net_logit']}, cache + '_t31')
    s2.TAIL = 20
    summ |= dict(rho_tail31_net_logit=s30.get('rho_tail_net_logit', np.nan), n_tail31=s30.get('n_tail', 0),
                 n_elig_lag_ge20=int((e['lag'] >= 20).sum()), n_elig_lag_gt30=int((e['lag'] > 30).sum()))
    del d['elig'], e, extra
    summ |= s2.fold_measures(d['sample'], MODE, seed, a.knn, cache)
    ident = dict(checkpoint=a.checkpoint, pathset=tag, policy=ds.meta['policy'], side=side, clock=a.clock,
                 patched=bool(side != 6 or a.patch_geometry), seed=seed, step=ck['step'],
                 n_paths_read=d['n_paths_read'], pathset_sha256=ds.meta['sha256'])
    summ = ident | summ | dict(loss_th0to5=loss) | occupancy(ds, world, d['n_paths_read']) | dict(
        peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    Path(a.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    s2.write(f'{a.out_prefix}_bins.csv', [ident | r for r in rows])
    s2.write(f'{a.out_prefix}_summary.csv', [summ])
    provenance.write(f'{a.out_prefix}_provenance.json', vars(a))
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summ.items()}, flush=True)


if __name__ == '__main__':
    main()
