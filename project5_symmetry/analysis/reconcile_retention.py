#!/usr/bin/env python3
"""Reconcile two retention measurements of the SAME saved networks (analysis only, no training).

Pipeline P = analysis/stage2_retention.py, pipeline O = analysis/overfolding.py. Both are imported from
UNMODIFIED copies in ~/symm/reconcile/ (stage2_retention_copy.py, overfolding_analysis_copy.py,
overfolding_env_copy.py; md5 equal to the originals). Their own functions do the work:
  P: render_table / lags (silence and lag), batch_ceiling (exact filter B), path_predictions / score /
     null_codes / merge_path (pooled path-held-out decoder, floor F = mean(memoryless, path-identity)).
  O: Maze.silent / silent_lags (silence and lag), Maze.filter (B), retention_rows (per-lag-bin decoder).

Per network, two path sources are built with BOTH hidden-state versions on identical inputs:
  stored  the training store compartment/translation, P's path order (randperm, seed = net seed),
          P's forward (chunks of 100, uniform(0, 0.1) init drawn from the global torch RNG after
          torch.manual_seed(seed), no hidden noise, first T = 200 - k = 195 states). H1 adds
          N(0, noise_std = 0.03) hidden noise per step (separate generator) with the SAME init.
  fresh   O's paths: Maze.sample(600, rng) with rng = default_rng(100000), torch.manual_seed(100000),
          O's draw order (noise_main, init, noise_roll, path vector). H1 = O's noisy forward,
          H0 = same init and inputs without hidden noise. The first 40,000 states (67 paths) are
          O's exact set ('o67'); more paths continue the same streams.
Every room-interior step gets lag_P, lag_O, B_P (exact filter, ceiling_exact.run_filter) and B_O
(Maze.filter). Joint (lag_P, lag_O) counts are taken over ALL streamed steps.

Storage (bounds memory): P's quota set (stored, as P builds it from 5,000 paths) and O's 67-path set
are kept whole. Beyond those, eligible room-interior steps (lag_O >= 0) from the first --n-stored
stored paths and --n-fresh fresh paths are kept if lag_O <= 40, and with probability 0.1 if lag_O > 40
(bins above 40 are thinned; flagged in the output).
Peak memory: kept K <= --max-kept (default 120,000) states x (2 x 500 + 152 + 16) x 4 bytes = 0.56 GB,
plus StandardScaler float64 copies of one fold (<= 0.8 x 60,000 x 500 x 8 = 0.19 GB, pooled decoder
sets are capped at 60,000 by path-level subsampling), plus one 100-path forward chunk with noise
(100 x 200 x 500 x 4 x 3 = 0.12 GB). Estimated bound < 1.5 GB.
Measured (/usr/bin/time -v): 2.05 GB (seed 20) and 1.96 GB (seed 21) at the defaults with --validate
(the estimate was wrong); 1.51-1.62 GB for seeds 22-27 run with --n-stored 250 --n-fresh 350, no --validate.

usage: reconcile_retention.py --seed-net 20 --out-dir ~/symm/results/reconcile [--validate]
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import resource
import sys
import time
from pathlib import Path

import numpy as np
import sklearn
import torch

HOME = Path.home()
sys.path.insert(0, str(HOME / 'symm/repo'))
RDIR = HOME / 'symm/reconcile'


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


envO = _load('project5_symmetry.environments.overfolding', RDIR / 'overfolding_env_copy.py')
P = _load('stage2_retention_copy', RDIR / 'stage2_retention_copy.py')
O = _load('overfolding_analysis_copy', RDIR / 'overfolding_analysis_copy.py')

from project5_symmetry.analysis.room_decoding_block4 import LazyTrajectoryDataset  # noqa: E402
from project5_symmetry.analysis.run_spectrum import model_from_checkpoint  # noqa: E402
from project5_symmetry.analysis.ceiling_exact import build_world, make_world_env, room_label, run_filter  # noqa: E402
from project5_symmetry.environments.compartment_arenas import SIZE  # noqa: E402

RUNS = HOME / 'symm/runs_l40s/j3_comp/compartment/translation'
O_SEED = 100000
O_BINS = O.BINS
P_BINS = P.BINS
LONG = 40
THIN = 0.1


def ceiling_P(world, yroom, S, sp):
    """P's batch_ceiling body on explicit state/speed arrays (n, T)."""
    res, _ = run_filter(world, S, sp, 'full', {'room': (yroom, 3, None)})
    post = res['room_post']
    ab = post[..., 0] + post[..., 1]
    return np.where(ab > 0, np.maximum(post[..., 0], post[..., 1]) / np.where(ab > 0, ab, 1), np.nan)


class Store:
    keys = ('H0', 'H1', 'x', 'pc', 'room', 'cells', 'tid', 't', 'lagP', 'lagO', 'BP', 'BO', 'src',
            'pq', 'o67', 'gen', 'thin')

    def __init__(self):
        self.d = {k: [] for k in self.keys}

    def add(self, **f):
        for k in self.keys:
            self.d[k].append(f[k])

    def done(self):
        return {k: np.concatenate(v, 0) for k, v in self.d.items()}


def joint_add(J, lp, lo):
    ok = (lp >= 0) & (lo >= 0)
    np.add.at(J, (np.minimum(lp[ok], 300), np.minimum(lo[ok], 300)), 1)


@torch.no_grad()
def build(a, seed, model, maze, infP_state, world, yroom):
    store = Store()
    W, k = model.rnn.cell.hidden_size, model.k
    ns = 0.03
    urng = np.random.default_rng(seed + 900)
    J = {s: np.zeros((301, 301), np.int64) for s in ('stored', 'fresh')}
    silentO = maze.silent

    # ---------------- stored: P's collect, exactly (order, chunks, init draws, quota fill) ----------
    ds = LazyTrajectoryDataset(str(HOME / 'symm/data/compartment/translation'))
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(ds), generator=g)[:a.max_paths_P]
    lows = np.array([lo for lo, _ in P_BINS])
    filled = np.zeros(len(P_BINS), int)
    gn = torch.Generator().manual_seed(seed + 500)
    for c0 in range(0, len(order), 100):
        ids = [int(j) for j in order[c0:c0 + 100]]
        items = [ds[j] for j in ids]
        Ta = items[0][1].shape[0]
        Ob = torch.stack([it[0][:Ta] for it in items]); Ab = torch.stack([it[1] for it in items])
        init = torch.empty(len(ids), W).uniform_(0.0, model.rnn.hidden_init_sigma)  # = P's internal draw
        H0 = model._forward_main_trajectory(Ob, Ab, state=init)[:, :Ta - k].numpy()
        noise = ns * torch.randn(len(ids), Ta, W, generator=gn)
        H1 = model._forward_main_trajectory(Ob, Ab, noise_main=noise, state=init)[:, :Ta - k].numpy()
        del noise
        T = Ta - k
        S = np.array([[maze.index[(int(rc[1]), int(rc[0]), int(h))] for rc, h in
                       zip(it[2].numpy().astype(int)[:T], it[3].numpy().astype(int)[:T])] for it in items])
        Sw = np.array([[world['index'][(int(rc[0]), int(rc[1]), int(h))] for rc, h in
                        zip(it[2].numpy().astype(int)[:T], it[3].numpy().astype(int)[:T])] for it in items])
        sp = np.array([it[1].numpy()[:T, 0].astype(np.int8) for it in items])
        BPc = ceiling_P(world, yroom, Sw, sp)
        for n_, (j, it) in enumerate(zip(ids, items)):
            st = S[n_]
            room = maze.room[st]
            lp = P.lags(infP_state[st])           # P: informative by rendering, all steps of the path
            lo = O.silent_lags(silentO[st])       # O: Maze.silent
            BO = maze.filter(it[0].numpy()[:T], it[1].numpy()[:T])
            BP = BPc[n_]
            inroom = room >= 0
            joint_add(J['stored'], lp[inroom & (BP >= 0.99)], lo[inroom & (BP >= 0.99)])
            # P's quota (eligible: room, silent, lag >= 0, B >= 0.99), in P's fill order
            pq = np.zeros(T, bool)
            for i in np.flatnonzero(inroom & ~infP_state[st] & (lp >= 0) & (BP >= 0.99)):
                b = np.searchsorted(lows, lp[i], side='right') - 1
                if filled[b] < a.quota:
                    filled[b] += 1; pq[i] = True
            gen = np.zeros(T, bool)
            thin = np.zeros(T, bool)
            if c0 + n_ < a.n_stored:
                u = urng.random(T)
                gen = inroom & (lo >= 0) & ((lo <= LONG) | (u < THIN))
                thin = gen & (lo > LONG)
            keep = pq | gen
            if keep.any():
                x = np.concatenate([it[0].numpy()[:T], it[1].numpy()[:T]], 1)
                store.add(H0=H0[n_][keep], H1=H1[n_][keep], x=x[keep], pc=np.zeros((keep.sum(), 16), np.float32),
                          room=room[keep], cells=(maze.local[st, 0] * SIZE + maze.local[st, 1])[keep],
                          tid=np.full(keep.sum(), j), t=np.arange(T)[keep], lagP=lp[keep], lagO=lo[keep],
                          BP=BP[keep], BO=BO[keep], src=np.zeros(keep.sum(), np.int8), pq=pq[keep],
                          o67=np.zeros(keep.sum(), bool), gen=gen[keep], thin=thin[keep])
        del H0, H1
        print(f'stored chunk {c0}: filled {filled.tolist()}', flush=True)

    # ---------------- fresh: O's collect, same RNG order --------------------------------------------
    torch.manual_seed(O_SEED)
    rng = np.random.default_rng(O_SEED)
    total = 0
    for pid in range(a.n_fresh):
        p = maze.sample(a.length, rng)
        obs = torch.from_numpy(p['obs']).unsqueeze(0); act = torch.from_numpy(p['act_enc']).unsqueeze(0)
        T = act.shape[1]
        noise = ns * torch.randn(1, T, W)
        state = torch.rand(1, W) * model.rnn.hidden_init_sigma
        _ = ns * torch.randn(1, k, T - k, W)      # noise_roll: drawn by O, consumed here to keep the stream
        del _
        H1 = model._forward_main_trajectory(obs, act, noise_main=noise, state=state)[0].numpy()
        H0 = model._forward_main_trajectory(obs, act, state=state)[0].numpy()
        st = p['state'][:T]
        BO = maze.filter(p['obs'][:T], p['act_enc'][:T])
        pv = rng.normal(size=16).astype(np.float32)
        Sw = np.array([[world['index'][(int(maze.states[s, 1]), int(maze.states[s, 0]), int(maze.states[s, 2]))]
                        for s in st]])
        BP = ceiling_P(world, yroom, Sw, p['act_enc'][None, :T, 0].astype(np.int8))[0]
        room = maze.room[st]
        lp = P.lags(infP_state[st]); lo = O.silent_lags(silentO[st])
        inroom = room >= 0
        joint_add(J['fresh'], lp[inroom & (BO >= 0.99)], lo[inroom & (BO >= 0.99)])
        o67 = np.zeros(T, bool)
        if total < a.n_states_O:
            cnt = min(T, a.n_states_O - total); o67[:cnt] = True; total += cnt
        u = urng.random(T)
        gen = inroom & (lo >= 0) & ((lo <= LONG) | (u < THIN))
        thin = gen & (lo > LONG) & ~o67
        keep = o67 | gen
        x = np.concatenate([p['obs'][:T], p['act_enc'][:T]], 1)
        store.add(H0=H0[keep], H1=H1[keep], x=x[keep], pc=np.broadcast_to(pv, (keep.sum(), 16)),
                  room=room[keep], cells=(maze.local[st, 0] * SIZE + maze.local[st, 1])[keep],
                  tid=np.full(keep.sum(), 20_000 + pid), t=np.arange(T)[keep], lagP=lp[keep], lagO=lo[keep],
                  BP=BP[keep], BO=BO[keep], src=np.ones(keep.sum(), np.int8), pq=np.zeros(keep.sum(), bool),
                  o67=o67[keep], gen=gen[keep], thin=thin[keep])
        if pid % 100 == 0:
            print(f'fresh path {pid}', flush=True)
    d = store.done()
    if len(d['room']) > a.max_kept:
        raise SystemExit(f'kept {len(d["room"])} states > --max-kept {a.max_kept}')
    return d, J


def pooled(d, sel_train, Hkey, lagkey, Bkey, bins, seed, nulls=False):
    """P's decoder: one logistic decoder pooled over all eligible lags, GroupKFold(5) by path, training
    balanced per cell (P.path_predictions), scored on a cell-balanced subset of each bin (P.score)."""
    ix = np.flatnonzero(sel_train)
    paths = np.unique(d['tid'][ix])
    if len(ix) > 60_000:   # path-level subsample keeps the bin mixture unbiased
        r = np.random.default_rng(seed + 3)
        keep = set(r.permutation(paths)[:int(len(paths) * 60_000 / len(ix))].tolist())
        ix = ix[np.isin(d['tid'][ix], list(keep))]
    room, cells, tid = d['room'][ix], d['cells'][ix], d['tid'][ix]
    codes = {'net': (d[Hkey][ix], P.logit)}
    e = dict(x=d['x'][ix], tid=tid)
    nc = P.null_codes(e, seed)
    codes['mem'] = nc['mem_logit']
    if nulls:
        codes.update({k: v for k, v in nc.items() if k.startswith('path')})
    pred = P.path_predictions(codes, room, cells, tid, np.ones(len(ix), bool), seed)
    srng = np.random.default_rng(seed + 11)
    lag = d[lagkey][ix]
    rows = []
    for lo, hi in bins:
        sel = (lag >= lo) & (lag <= hi)
        acc, n, six = P.score(pred, room, cells, sel, srng)
        if nulls:
            acc = P.merge_path(acc)
            F = 0.5 * (acc['mem'] + acc['path_logit']) if n else np.nan
        else:
            F = acc['mem']
        B = float(np.nanmean(d[Bkey][ix][six])) if n else np.nan
        rows.append(dict(lo=lo, hi=hi, n_scored=n, n_paths=len(np.unique(tid[six])) if n else 0,
                         lag_mean=float(lag[six].mean()) if n else np.nan, R=acc['net'], F_mem=acc['mem'],
                         F=F, B=B, rho=(acc['net'] - F) / (B - F) if n and B > F else np.nan,
                         path_null=acc.get('path_logit', np.nan),
                         thinned=bool(d['thin'][ix][six].any()) if n else False))
    return rows


def perbin(d, sel, Hkey, lagkey, Bkey, bins, seed):
    """O's decoder: O.retention_rows (a separate decoder per lag bin; train and test balanced per cell)."""
    ix = np.flatnonzero(sel)
    O.BINS = bins
    try:
        rows = O.retention_rows(d[Hkey][ix], d['x'][ix], d['pc'][ix], d['room'][ix], d['cells'][ix],
                                d['tid'][ix], d[lagkey][ix], d[Bkey][ix], np.ones(len(ix), bool), seed=seed)
    finally:
        O.BINS = O_BINS
    for r, (lo, hi) in zip(rows, bins):
        r['lag_mean'] = r.pop('lag'); r['F_mem'] = r['F']
        lag = d[lagkey][ix]
        r['thinned'] = bool(d['thin'][ix][(lag >= lo) & (lag <= hi)].any())
    return rows


def configs(d):
    room = d['room'] >= 0
    fresh, stored = (d['src'] == 1) & room, (d['src'] == 0) & room
    BPok, BOok = d['BP'] >= 0.99, d['BO'] >= 0.99
    o67 = fresh & d['o67'] & room           # O's eligible rows are silent room-interior steps
    pq = stored & d['pq']
    C = []
    add = lambda name, dec, sel, H, lag, Bk, bins, factor: C.append(  # noqa: E731
        dict(name=name, dec=dec, sel=sel, H=H, lag=lag, B=Bk, bins=bins, factor=factor))
    # O replica and one-factor switches toward P
    add('O0_replica', 'perbin', o67 & BOok, 'H1', 'lagO', 'BO', O_BINS, 'none (O as run)')
    add('O1_noise_off', 'perbin', o67 & BOok, 'H0', 'lagO', 'BO', O_BINS, 'hidden noise 0.03 -> 0')
    add('O2_lagP', 'perbin', o67 & BOok, 'H1', 'lagP', 'BO', O_BINS, 'lag O -> lag P')
    add('O3_pooled', 'pooled', o67 & BOok & (d['lagO'] >= 0), 'H1', 'lagO', 'BO', O_BINS, 'per-bin -> pooled decoder')
    add('O4_ceilP', 'perbin', o67 & BPok, 'H1', 'lagO', 'BP', O_BINS, 'Maze.filter B -> exact filter B')
    add('O5_morepaths', 'perbin', fresh & BOok, 'H1', 'lagO', 'BO', O_BINS, '67 -> all fresh paths')
    add('O6_t_lt200', 'perbin', fresh & BOok & (d['t'] < 200), 'H1', 'lagO', 'BO', O_BINS, 'fresh, steps t < 200 only')
    add('O7_t_ge200', 'perbin', fresh & BOok & (d['t'] >= 200), 'H1', 'lagO', 'BO', O_BINS, 'fresh, steps t >= 200 only')
    add('O8_stored', 'perbin', stored & d['gen'] & BOok, 'H1', 'lagO', 'BO', O_BINS, 'fresh600 -> stored200 paths')
    # P replica and one-factor switches toward O (common O bins)
    add('P0_replica', 'pooled', pq, 'H0', 'lagP', 'BP', P_BINS, 'none (P as run)')
    add('P0c_replica_Obins', 'pooled', pq, 'H0', 'lagP', 'BP', O_BINS, 'none, O bins')
    add('P1_noise_on', 'pooled', pq, 'H1', 'lagP', 'BP', O_BINS, 'hidden noise 0 -> 0.03')
    add('P2_lagO', 'pooled', pq, 'H0', 'lagO', 'BP', O_BINS, 'lag P -> lag O (same steps, same predictions)')
    add('P3_perbin', 'perbin', pq, 'H0', 'lagP', 'BP', O_BINS, 'pooled -> per-bin decoder')
    add('P4_fresh', 'pooled', fresh & BPok & (d['lagP'] >= 0), 'H0', 'lagP', 'BP', O_BINS, 'stored200 -> fresh600 paths')
    add('P5_storedall', 'pooled', stored & d['gen'] & BPok & (d['lagP'] >= 0), 'H0', 'lagP', 'BP', O_BINS, 'quota set -> all stored steps')
    # combinations
    add('C1_lagO_noise', 'pooled', pq, 'H1', 'lagO', 'BP', O_BINS, 'lag O + noise')
    add('C2_lagO_perbin', 'perbin', pq, 'H0', 'lagO', 'BP', O_BINS, 'lag O + per-bin')
    add('C3_lagO_noise_perbin', 'perbin', pq, 'H1', 'lagO', 'BP', O_BINS, 'lag O + noise + per-bin')
    add('C4_O_lagP_noiseoff', 'perbin', o67 & BOok, 'H0', 'lagP', 'BO', O_BINS, 'O with lag P + noise off')
    add('C5_O_lagP_pooled_noiseoff', 'pooled', o67 & BOok & (d['lagP'] >= 0), 'H0', 'lagP', 'BO', O_BINS, 'O with lag P + pooled + noise off')
    add('C6_fresh_all_lagP_pooled_H0', 'pooled', fresh & BOok & (d['lagP'] >= 0), 'H0', 'lagP', 'BO', O_BINS, 'all fresh, lag P, pooled, noise off')
    add('C7_fresh_all_lagO_pooled_H1', 'pooled', fresh & BOok & (d['lagO'] >= 0), 'H1', 'lagO', 'BO', O_BINS, 'all fresh, lag O, pooled, noise on')
    return C


def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def validate(a, seed, d, maze):
    """O's own collect() on the same checkpoint; compare H, lag, ceiling with the o67 fresh set."""
    ck = RUNS / f'seed_{seed}/ckpt_final.pt'
    od, _ = O.collect(str(ck), maze, n_states=a.n_states_O, length=a.length, seed=O_SEED)
    m = (d['src'] == 1) & d['o67'] & (d['room'] >= 0)
    sel = od['room'] >= 0
    out = dict(n_o_room=int(sel.sum()), n_mine=int(m.sum()))
    if sel.sum() == m.sum():
        out.update(maxdiff_H=float(np.abs(od['H'][sel] - d['H1'][m]).max()),
                   lag_equal=bool(np.array_equal(od['lag'][sel], d['lagO'][m])),
                   B_equal=bool(np.allclose(od['ceiling'][sel], d['BO'][m])),
                   pathcode_equal=bool(np.allclose(od['path_code'][sel], d['pc'][m])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed-net', type=int, required=True)
    ap.add_argument('--out-dir', default=str(HOME / 'symm/results/reconcile'))
    ap.add_argument('--max-paths-P', type=int, default=5000)
    ap.add_argument('--quota', type=int, default=3000)
    ap.add_argument('--n-stored', type=int, default=400, help='stored paths whose steps join the general set')
    ap.add_argument('--n-fresh', type=int, default=600)
    ap.add_argument('--n-states-O', type=int, default=40000)
    ap.add_argument('--length', type=int, default=600)
    ap.add_argument('--max-kept', type=int, default=120_000)
    ap.add_argument('--validate', action='store_true')
    ap.add_argument('--only', nargs='*')
    a = ap.parse_args()
    torch.set_num_threads(4)
    sklearn.set_config(working_memory=256)
    t0 = time.time()
    seed = a.seed_net
    ck = torch.load(RUNS / f'seed_{seed}/ckpt_final.pt', map_location='cpu', weights_only=False)
    model = model_from_checkpoint(ck, torch.device('cpu'))
    maze = envO.Maze(envO.Condition(name='compartment/translation', mode='translation'))
    views, inf = P.render_table('translation', 0.0)
    infP_state = np.array([inf[tuple(int(v) for v in s)] for s in maze.states])
    w = build_world(make_world_env('translation'))
    yroom = room_label(w)
    d, J = build(a, seed, model, maze, infP_state, w, yroom)
    del model
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    print(f'kept {len(d["room"])} states; build {time.time() - t0:.0f} s', flush=True)
    jrows = [dict(seed=seed, source=s, lagP=i, lagO=j, n=int(J[s][i, j]))
             for s in J for i, j in zip(*np.nonzero(J[s]))]
    write(out / f'joint_s{seed}.csv', jrows)
    if a.validate:
        v = validate(a, seed, d, maze)
        print('validate', v, flush=True)
        write(out / f'validate_s{seed}.csv', [dict(seed=seed, **v)])
    rows = []
    for c in configs(d):
        if a.only and c['name'] not in a.only:
            continue
        t1 = time.time()
        if c['dec'] == 'pooled':
            r = pooled(d, c['sel'], c['H'], c['lag'], c['B'], c['bins'], seed if c['name'].startswith(('P', 'C1', 'C2', 'C3')) else O_SEED,
                       nulls=c['name'] in ('P0_replica', 'P0c_replica_Obins', 'O3_pooled'))
        else:
            r = perbin(d, c['sel'], c['H'], c['lag'], c['B'], c['bins'], O_SEED)
        for x in r:
            rows.append(dict(seed=seed, config=c['name'], factor=c['factor'], decoder=c['dec'], H=c['H'],
                             lag_def=c['lag'], ceiling=c['B'], **x))
        print(c['name'], f'{time.time() - t1:.0f} s', [round(x['R'], 3) if np.isfinite(x['R']) else None for x in r],
              flush=True)
        write(out / f'configs_s{seed}.csv', rows)
    print('peak_rss_mb', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 'total s', time.time() - t0)


if __name__ == '__main__':
    main()
