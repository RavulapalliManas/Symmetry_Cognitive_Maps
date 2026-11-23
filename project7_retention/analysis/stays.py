#!/usr/bin/env python3
"""Phase 0, 4.2: how long a visit to a room lasts under the paper's random walk, set against the
retention half-life. No network is run.

Inputs
  * The training stream: the store the 8 main-text networks trained on (10,000 paths x 200 steps).
  * The half-life: mean half_lag_net_logit of the 8 translation networks at step 80,000, tint 0, read
    from Report/data/stage2_retention_networks.csv (the paper's 14.6 comes from these 8 rows).
Outputs
  1. Visit length (room states per visit) in the training stream. A visit cut by the path end is
     right-censored and enters the Kaplan-Meier estimate (statsmodels SurvfuncRight) as such; a visit
     already under way at step 0 has an unknown start and is left out of both estimates. A KM quantile q
     is the first time at which survival is strictly below 1 - q (statsmodels' convention, as SAS).
  2. Visit length without the 200-step cut: 500 random-walk paths of 20,000 steps (table generator).
  3. Lags of room steps in the training stream, on --ceiling-paths paths with the exact filter of
     ceiling_exact (as the paper's 79 % / 21 % split): the junction clock (stage2's rule) and the
     entry clock. Shares of room steps, and of knowable room steps (ceiling >= 0.99), with a lag above
     the half-life and above 30 steps.

Memory: store paths read lazily (2,000 x 201 x 147 x 4 B = 236 MB if all were held; they are read
in chunks of 500); long paths 500 x 20,001 x 4 B = 40 MB; filter beliefs 500 x 1,600 x 8 B = 6.4 MB.

usage: stays.py --retention-csv FILE --out-dir DIR
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from statsmodels.duration.survfunc import SurvfuncRight

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis import ceiling_exact as ce  # noqa: E402
from project5_symmetry.analysis import stage2_retention as s2  # noqa: E402
from project7_retention import provenance  # noqa: E402
from project7_retention.generate import PathSet  # noqa: E402
from project7_retention.policies import RandomWalk  # noqa: E402

STORE = Path.home() / 'symm/data/compartment/translation'
MODE = 'translation'


def visits(room_paths):
    """(lengths, observed) per visit; observed = False when the path end cuts the visit.
    Visits under way at step 0 are dropped (unknown start)."""
    L, obs = [], []
    for path in room_paths:
        edges = np.flatnonzero(np.diff(path) != 0) + 1
        bounds = np.concatenate([[0], edges, [len(path)]])
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            if path[lo] == 2 or lo == 0:
                continue
            L.append(hi - lo); obs.append(hi < len(path))
    return np.asarray(L), np.asarray(obs)


def km_quantiles(L, observed, qs=(0.25, 0.5, 0.75, 0.9)):
    sf = SurvfuncRight(L, observed.astype(int))
    out = {f'km_q{int(q * 100)}': float(sf.quantile(q)) for q in qs}
    # restricted mean up to the largest observed time (the KM mean is not identified past it)
    t, s = np.r_[0, sf.surv_times], np.r_[1, sf.surv_prob]
    out['km_restricted_mean'] = float(np.sum(np.diff(np.r_[t, t[-1]]) * s))
    out['km_restricted_to'] = float(t[-1])
    return out


def describe(L, prefix):
    if not len(L):
        return {f'{prefix}_n': 0}
    q = np.percentile(L, [10, 25, 50, 75, 90, 99])
    return {f'{prefix}_n': int(len(L)), f'{prefix}_mean': float(L.mean()),
            **{f'{prefix}_p{p}': float(v) for p, v in zip((10, 25, 50, 75, 90, 99), q)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--retention-csv', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--ceiling-paths', type=int, default=2000)
    ap.add_argument('--long-paths', type=int, default=500)
    ap.add_argument('--long-T', type=int, default=20_000)
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    rows = [r for r in csv.DictReader(open(a.retention_csv))
            if r['mode'] == MODE and r['step'] == '80000' and float(r['tint']) == 0]
    h = np.array([float(r['half_lag_net_logit']) for r in rows])
    half = float(h.mean())
    summary = dict(n_networks=len(h), half_life_mean=half, half_life_min=float(h.min()), half_life_max=float(h.max()))

    world = ce.build_world(ce.make_world_env(MODE))
    ylab = ce.room_label(world)
    ds = s2.LazyTrajectoryDataset(str(STORE))
    views, informative = s2.render_table(MODE, 0.0)
    n_store = len(ds)

    # 1. Training stream: all 10,000 paths, room label per step.
    room_paths = np.empty((n_store, ds[0][2].shape[0]), np.int8)
    for j in range(n_store):
        _, _, pos, hd = ds[j]
        p, hh = pos.numpy().astype(int), hd.numpy().astype(int)
        room_paths[j] = ylab[[world['index'][(int(c), int(r), int(x))] for (c, r), x in zip(p, hh)]]
    L, ob = visits(room_paths)
    summary |= dict(store_paths=n_store, store_T=int(room_paths.shape[1] - 1),
                    store_frac_room=float((room_paths < 2).mean()),
                    store_visits_complete=int(ob.sum()), store_visits_cut=int((~ob).sum()))
    summary |= describe(L[ob], 'store_complete') | {f'store_{k}': v for k, v in km_quantiles(L, ob).items()}
    np.savez_compressed(out / 'store_visits.npz', length=L, observed=ob)

    # 2. Without the 200-step cut.
    ps = PathSet.generate(world, RandomWalk(), a.long_paths, a.long_T, seed=20261012)
    Llong, oblong = visits(ylab[ps.states])
    summary |= describe(Llong[oblong], 'long_complete') | dict(long_paths=a.long_paths, long_T=a.long_T)
    np.savez_compressed(out / 'long_visits.npz', length=Llong, observed=oblong)

    # 3. Lags of room steps on the first --ceiling-paths store paths, with the exact ceiling.
    order = np.arange(a.ceiling_paths)
    T = ds[0][1].shape[0]
    B = {}
    for i in range(0, len(order), 500):
        B |= s2.batch_ceiling(world, ylab, ds, order[i:i + 500], T)
    lag_j, lag_e, Bs = [], [], []
    for j in order:
        _, _, pos, hd = ds[int(j)]
        st = [(int(r), int(c), int(x)) for (c, r), x in zip(pos.numpy().astype(int)[:T], hd.numpy().astype(int)[:T])]
        inroom = room_paths[j, :T] < 2
        lj = s2.lags(np.array([informative[s] for s in st]))
        le = s2.lags(~inroom)
        lag_j.append(lj[inroom]); lag_e.append(le[inroom]); Bs.append(B[int(j)][inroom])
    lag_j, lag_e, Bs = map(np.concatenate, (lag_j, lag_e, Bs))
    know = Bs >= 0.99
    summary |= dict(ceiling_paths=a.ceiling_paths, room_steps=int(len(Bs)), frac_room_knowable=float(know.mean()))
    for name, lag in (('junction', lag_j), ('entry', lag_e)):
        for cut, label in ((half, 'gt_half'), (30, 'gt30')):
            summary[f'{name}_frac_room_{label}'] = float(((lag > cut) & (lag >= 0)).mean())
            summary[f'{name}_frac_knowable_{label}'] = float((lag[know] > cut).mean())
        summary |= describe(lag[know & (lag >= 0)].astype(float), f'{name}_lag_knowable')
    np.savez_compressed(out / 'room_step_lags.npz', lag_junction=lag_j, lag_entry=lag_e, ceiling=Bs)

    s2.write(out / 'stays_summary.csv', [summary])
    provenance.write(out / 'stays_provenance.json', vars(a))
    for k, v in summary.items():
        print(f'{k:40s} {v:.4f}' if isinstance(v, float) else f'{k:40s} {v}', flush=True)


if __name__ == '__main__':
    main()
