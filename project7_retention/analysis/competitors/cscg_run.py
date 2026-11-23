#!/usr/bin/env python3
"""CSCG (George et al. 2021, the authors' code through models/cscg_adapter.py) fitted on a network's own training
paths, scored with the networks' measures, and its clone splitting over the amount of data (task of 21 Nov 2026).

Data: the first `step` training batches of network seed s, bridge.paths(world, 8, 200, (ONLINE_STREAM, s, b)) for
b = 1 .. step (paths = 8 x step; the network at checkpoint `step` has seen the same paths). Each step is a separate
fit: EM restarts from init seeds 0, 1, 2 (term_early, at most 1,000 iterations), the best by training bits per
step, then Viterbi refinement (pseudocount 0), then pseudocount 2e-3 restored for the held-out paths. EM is batch
learning, so "over learning" here is over data, not over updates.

Scored after EM and after Viterbi, on the held-out paths of run.py (400 x 200, key (HELDOUT_STREAM,)):
  run.measures (as measures_lowmem) on the filtered clone posterior over the clones with mass > 1e-3 somewhere,
  on the first 200 held-out paths, after Viterbi only (the final model of the protocol); the EM stage gets the
  split statistics only. The Viterbi counts are saved per step (*_C.npz) for rescoring without refitting
  split statistics (the acquired-distinction question): at held-out steps whose symbol is shared by states with
  different labels of the decode latent (`side`, or `compartment` in A2), the clone as a label decoder: majority
  label per clone on even paths, accuracy on odd paths; chance = majority label per symbol on even paths. For the
  filtered clone (argmax of the forward message) and the smoothed clone (authors' max-product decode). Also, per
  aliased symbol, the filtered accuracy and its chance, for the order in which symbols split.
  held-out bits per step.

Peak memory per job (stated before launch), n_clones = 10, M6 (256 symbols, S = 2,560 clones, 5 actions): T, C and
one temporary in update_T, 3 x 5 x 2,560^2 x 4 B = 393 MB; training sequence at step 1,000, 1.6 M steps: forward and
backward messages 2 x 1.6 M x 10 x 4 B = 129 MB, ints 26 MB; held-out dense posterior on 200 paths 40,200 x U x 4 B (U <= 2,560: 412 MB),
built after the model is released, plus measures_lowmem's copies (one kept-class subset of the posterior). Smoke run (M6_junction, seed 20, steps 1, 10, 100, before the dense posterior was
made conditional): 1.64 GB peak, 13 min 18 s. Under 1.9 GB. 4 threads, nice 19.

    python -m project7_retention.analysis.competitors.cscg_run --world M6_junction --seed 20 --out DIR
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from project7_retention.analysis import carpenter_twin as ct, replay_partners as rp, twins  # noqa: E402
from project7_retention.analysis.competitors import run  # noqa: E402
from project7_retention.models import cscg_adapter as cs  # noqa: E402
from project7_retention.training import bridge  # noqa: E402

STEPS = (1, 3, 10, 30, 100, 300, 1000)
CAP_MB = 1500
N_MEASURE = 200            # held-out paths for the network measures (the first 200 of the 400; decision 21 Nov 2026)
UNIT_CHUNK = 256
DECODE_ROWS = 5_000


def measures_lowmem(world, key, st, holder):
    """run.measures on the population holder['H'] (n, T + 1, U) at states st, composed from the same functions with
    bounded memory; holder['H'] is released before the decoder runs. Equal to run.measures (tests):
      population_value(place=False)  heading-balanced maps built per chunk of UNIT_CHUNK units (ct.room_maps), then
                                     the remaining lines of population_value on the (U, K, B) maps
      distinction_measures           its acc_TT and chance lines only: the decoder fits and scores the samples of
                                     the kept classes; rc.decode is called on chunks of DECODE_ROWS test rows
                                     (a prediction depends on the fit half and its own row only) and class sums in
                                     float64 chunks of the same size (rc.CHUNK_ROWS; the order of the float64
                                     additions changes, not the values beyond rounding); cos_dist and vfrac are not
                                     reported
      aliasing_gap                   unchanged (it sums H per cell without copying H)"""
    exp, rel, seeds, bins_lat, dec_lat, fold = run.WORLDS[key]
    H = holder.pop('H')
    n, T1, U = H.shape
    S = st[:, :T1].ravel()
    X = H.reshape(-1, U)
    del H
    bins = twins.aligned_bins(world, bins_lat)
    inroom = np.isin(world.latents['position'].label[S], bins.ravel())
    parts, occ = [], None
    for lo in range(0, U, UNIT_CHUNK):
        m, occ = ct.room_maps(X[:, lo:lo + UNIT_CHUNK][inroom], S[inroom], world, bins)
        parts.append(m)
    maps = np.concatenate(parts, 0)
    r, valid, n_bins = ct.between_r(maps)
    act = ct.active_units(maps, valid)
    perm = np.roll(np.arange(maps.shape[0]), 1)
    shuf, vshuf, _ = ct.between_r(np.stack([maps[:, 0], maps[perm, 1]], 1))
    out = dict(n_units=int(maps.shape[0]), n_valid=int(valid.sum()), n_active=int(act.sum()),
               median_r_active=float(np.median(r[act])) if act.any() else float('nan'),
               mean_r_active=float(r[act].mean()) if act.any() else float('nan'),
               median_r_shuffle_active=float(np.median(shuf[act & vshuf])) if (act & vshuf).any() else float('nan'),
               repetition_floored=twins.repetition_index(np.nan_to_num(maps), twins.THRESHOLD)['ordered'])
    if fold:
        gap = rp.aliasing_gap(X, world.pose[S, :2], fold)
        out.update(aliasing_gap=gap, fold_index=1 - gap if np.isfinite(gap) else float('nan'))
    cls, g, nc = run.rc.latent_arrays(world, dec_lat, S)
    path = np.repeat(np.arange(n), T1)
    half = path % 2 == 0
    keep = run.rc.kept_classes(cls, g, half, nc)
    sel = keep[cls]
    fit, te = sel & half, sel & ~half
    Xfit = X[fit]
    Xte = X[te]
    del X
    # the acc_TT and chance lines of rc.distinction_measures, with rc.decode called on chunks of test rows
    mu = Xfit.mean(0)
    sd = Xfit.std(0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    grp_te = g[cls[te]]
    chance = float(np.mean([1.0 / (keep & (g == q)).sum() for q in grp_te]))
    old = run.rc.CHUNK_ROWS
    run.rc.CHUNK_ROWS = DECODE_ROWS            # class sums in float64 chunks (rc.class_sums' memory bound)
    try:
        pred = np.concatenate([run.rc.decode(Xfit, cls[fit], Xte[lo:lo + DECODE_ROWS], grp_te[lo:lo + DECODE_ROWS],
                                             nc, g, keep, mu, sd) for lo in range(0, len(Xte), DECODE_ROWS)])
    finally:
        run.rc.CHUNK_ROWS = old
    dm = dict(acc_TT=float(np.mean(pred == cls[te])), chance=chance, n_classes=int(keep.sum()),
              n_groups=int(len(np.unique(g[keep]))))
    out.update({f'{dec_lat}_{k}': dm.get(k) for k in ('acc_TT', 'chance', 'n_classes', 'n_groups')})
    return out


def aliased(world, key, sym):
    """(N,) bool: the state's symbol is shared by states with two or more labels of the decode latent."""
    lab = np.asarray(world.latents[run.WORLDS[key][4]].label)
    nl = np.zeros(sym.max() + 1, int)
    for k in np.unique(sym):
        nl[k] = len(np.unique(lab[sym == k]))
    return nl[sym] >= 2, lab


def split_stats(clone, states, sym, al, lab):
    """clone, states (n, T + 1). Clone as a label decoder at aliased steps (module docstring)."""
    n = len(states)
    even = (np.arange(n) % 2 == 0)[:, None] & np.ones(states.shape[1], bool)[None, :]
    m = al[states]
    c, y, s = clone[m], lab[states][m], sym[states][m]
    ev = even[m]
    out = {}

    def majority(keys, keep):
        tab = {}
        for k, v in zip(keys[keep], y[keep]):
            tab.setdefault(int(k), []).append(int(v))
        return {k: np.bincount(v).argmax() for k, v in tab.items()}
    mc, ms = majority(c, ev), majority(s, ev)
    te = ~ev
    pc = np.array([mc.get(int(k), ms.get(int(q), -1)) for k, q in zip(c[te], s[te])])
    ps = np.array([ms.get(int(q), -1) for q in s[te]])
    out.update(acc=float((pc == y[te]).mean()), chance=float((ps == y[te]).mean()), n_steps=int(te.sum()))
    per = {}
    for q in np.unique(s[te]):
        k = s[te] == q
        if k.sum() >= 10:
            per[int(q)] = [float((pc[k] == y[te][k]).mean()), float((ps[k] == y[te][k]).mean()), int(k.sum())]
    out['per_symbol'] = per
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--world', choices=tuple(run.WORLDS), required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--n-clones', type=int, default=10)
    ap.add_argument('--steps', type=int, nargs='+', default=list(STEPS))
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    world, cfg = run.world_of(a.world, a.seed)
    if world.spec_hash() != cfg['spec_hash'] or cfg.get('source') != 'online' or cfg.get('policy') != 'random_walk':
        raise SystemExit('the run is not an online random-walk run of this world')
    B, Tp = int(cfg['batch_size']), int(cfg['path_len'])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f'cscg_{a.world}_s{a.seed}_c{a.n_clones}.jsonl'
    if f.exists():
        raise SystemExit(f'{f} exists; a result is never overwritten')
    sym = cs.symbols(world, bridge._u8_table(world))
    nsym = int(sym.max()) + 1
    reset = world.A
    al, lab = aliased(world, a.world, sym)
    st_h, ac_h = run.rc.run_paths(world, 'random_walk', run.N_PATHS, run.T)
    xh, ah = cs.sequence(sym, st_h, ac_h, reset)
    meta = dict(world=a.world, seed=a.seed, run=str(run.seed_dir(a.world, a.seed)), spec_hash=world.spec_hash(),
                config_hash=cfg.get('config_hash'), batch_size=B, path_len=Tp, train_key=['ONLINE_STREAM', a.seed, 'b'],
                n_clones=a.n_clones, n_symbols=nsym, n_aliased_symbols=int(len(np.unique(sym[al]))),
                pseudocount=cs.PSEUDOCOUNT, restarts=[0, 1, 2], heldout_key=[bridge.HELDOUT_STREAM],
                code='naturecomm_cscg@66c81ea061314d85dd305cfc7deced5b573296dd',
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    hb = out / f'cscg_{a.world}_s{a.seed}_c{a.n_clones}.heartbeat'
    import resource
    for step in sorted(a.steps):
        t0 = time.time()
        # memory guard: the fit's message and count arrays grow with the training length L (forward and backward
        # messages, L x n_clones x 4 B each, and the int64 sequences, 2 x L x 8 B); skip the step when the peak so far
        # plus that growth over the previous step would pass CAP_MB
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        L = step * B * (Tp + 1)
        grow = L * (2 * a.n_clones * 4 + 16) / 2 ** 20
        if peak + grow > CAP_MB:
            run._write(f, dict(meta, model='cscg', stage='skipped', step=step, paths_seen=step * B,
                               skipped=f'predicted peak {peak + grow:.0f} MB > {CAP_MB} MB'))
            break
        parts = [bridge.paths(world, B, Tp, (bridge.ONLINE_STREAM, a.seed, b)) for b in range(1, step + 1)]
        st = np.concatenate([p[0] for p in parts])
        ac = np.concatenate([p[1] for p in parts])
        x, ax = cs.sequence(sym, st, ac, reset)
        del parts
        hb.write_text(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} step {step} EM\n')
        chmm, bps, its = cs.fit_restarts(x, ax, nsym, a.n_clones)
        for stage in ('em', 'viterbi'):
            if stage == 'viterbi':
                vt = cs.viterbi(chmm, x, ax)
                cs.smoothed_T(chmm)
            cols, vals, bps_h = cs.posterior(chmm, xh, ah)
            filt = cols[np.arange(len(cols)), vals.argmax(1)].reshape(st_h.shape)
            smooth = cs.smoothed_clones(chmm, xh, ah).reshape(st_h.shape)
            n_used = int(len(np.unique(cols[vals > 1e-3])))
            row = dict(meta, model='cscg', stage=stage, step=step, paths_seen=step * B, train_steps=int(len(x)),
                       train_bps_restarts=bps, em_iterations=its, heldout_bps=bps_h, n_clones_used=n_used,
                       viterbi_bps=[float(v) for v in vt] if stage == 'viterbi' else None,
                       split_filtered=split_stats(filt, st_h, sym, al, lab),
                       split_smoothed={k: v for k, v in split_stats(smooth, st_h, sym, al, lab).items()
                                       if k != 'per_symbol'})
            if stage == 'viterbi':
                # the final model of the authors' protocol gets the network measures, on the first N_MEASURE
                # held-out paths, after its counts are saved and the model is released
                np.savez_compressed(out / f'cscg_{a.world}_s{a.seed}_c{a.n_clones}_step{step}_C.npz',
                                    C=chmm.C, n_clones=chmm.n_clones, pseudocount=cs.PSEUDOCOUNT)
                del chmm
                L = N_MEASURE * st_h.shape[1]
                Hd, used = cs.dense(cols[:L], vals[:L])
                holder = dict(H=Hd.reshape((N_MEASURE,) + st_h.shape[1:] + (len(used),)))
                del Hd
                row.update(measures_lowmem(world, a.world, st_h[:N_MEASURE], holder), n_paths_measures=N_MEASURE,
                           n_clones_measured=int(len(used)))
            row['seconds'] = round(time.time() - t0, 1)
            run._write(f, row)
        del x, ax, st, ac
    (out / f'DONE_cscg_{a.world}_s{a.seed}_c{a.n_clones}').write_text('done\n')


if __name__ == '__main__':
    main()
