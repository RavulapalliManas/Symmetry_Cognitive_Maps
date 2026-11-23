#!/usr/bin/env python3
"""EXPLORATORY environment statistics of the hold-table worlds (parent, ledger "Hold table without S2", 22 Nov 2026).

Same worlds, latents, held-out paths and oracle as weights/latch.py (world_of; bridge.paths with HELDOUT_STREAM,
T = 200; observations with batch = 0; random-walk oracle WALK). Paths 1,400-2,399 (the first 1,000 of the hold table's
8,000 recipient paths). Per world:
  dwell      runs of the latent label along each path (t = 0..200): completed runs only (both ends inside the path);
             median, mean, p90; the fraction of paths with no change; the change rate per step
  cues       over steps in a multi-class alias group: the rate of steps with oracle kl > 0.01 nats (the primary kl_eps;
             kl = the information the observation gave about which twin state is true, class masses excluded) and
             > 0.1 nats; mean kl per step and mean kl per event, in bits
  resensing  anchors as the hold table (multi-class, lag_discriminating >= 1) with oracle value[5] > 1e-12 (value[k], not
             latch's own V: a stated difference); an anchor is re-sensed when some observation inside its interval
             (t - lag_discriminating, t] moved the filter on the latent (lag_moved_eps[e] < lag_discriminating), for
             e = 0.01 and 0.1 nats. Pilot (22 Nov 2026): 0 in A3 and Y3 wall, as the anchors' lag counts from the last
             discriminating observation, so a re-sensing would have reset it; reported, with the gap structure beside it:
  gaps       discriminating steps (lag_discriminating = 0, multi-class): their fraction of steps, the intervals between
             consecutive ones within a path (median, p90), and their number per completed latent run (median, and the
             fraction of runs with none)
  readout    the input-only readout (timing_strength.strength) of the latent from the current state observations
             (table channels as values, categorical channels one-hot; no actions), on all steps, on discriminating steps
             (lag_discriminating = 0) and on the others (A3 question: does the k = 1 readout come only from steps where
             the current observation tells the twins apart?). Pilot: a kl split was replaced, as kl is 0 where the
             latent is already known even if the observation differs between twins.
CLI: hold_env.py --tags T ... --hold-table CSV --out FILE.jsonl     (one row per world; resumes)
Peak memory: 25-path oracle batches (chunked beliefs) and the observation features (1,000 x 201 x D x 4 bytes, D <= 160:
130 MB) with class sums in 20,000-row chunks: under 1.2 GB.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import resource
import time
from pathlib import Path

import numpy as np

from project7_retention.analysis.audit import repchange as rc
from project7_retention.analysis.audit import timing_cohort as tco
from project7_retention.analysis.audit import timing_strength as ts

START, N_PATHS, T, BATCH = 1400, 1000, 200, 25
EPS_V = 1e-12


def features(w, obs):
    parts = []
    for name, ch in w.channels.items():
        if name not in obs:
            continue
        o = np.asarray(obs[name])
        if o.ndim == 3:
            parts.append(o.astype(np.float32))
        else:
            k = int(o.max()) + 1
            parts.append(np.eye(k, dtype=np.float32)[o])
    return np.concatenate(parts, -1)


def runs(lab):
    out, nochange = [], 0
    for row in lab:
        ch = np.flatnonzero(row[1:] != row[:-1]) + 1
        if not len(ch):
            nochange += 1
            continue
        out += list(np.diff(ch))
    return np.asarray(out), nochange


def readout(X, cls, g, nc, path, keep):
    if keep.sum() < 100:
        return dict(note='fewer than 100 steps')
    m = rc.distinction_measures(X[keep], X[keep], cls[keep], g, path[keep], nc)
    s = ts.strength(m, tco.tot_var(X[keep]))
    return dict(s, log10_S_star=math.log10(s['S_star']) if s['S_star'] > 0 else None, steps=int(keep.sum()),
                n_classes=m.get('n_classes'))


def world_row(tag, req_median):
    from project7_retention.analysis.weights import latch as L
    from project7_retention.pomdp import oracle
    from project7_retention.pomdp.calibrate import WALK
    from project7_retention.pomdp.lagged import chunk_for
    from project7_retention.training import bridge
    tw, w, lat, lay, exp = L.world_of(tag)
    Lt = w.latents[lat]
    size = np.bincount(np.asarray(Lt.base))
    acc = {k: [] for k in ('st', 'kl', 'ld', 'lm01', 'lm10', 'v5', 'X')}
    for lo in range(START, START + N_PATHS, BATCH):
        st, ac = bridge.paths(w, BATCH, T, (bridge.HELDOUT_STREAM,), start=lo)
        obs = w.observe(st, ac, bridge.HELDOUT_STREAM, batch=0)
        r = oracle.run(w, WALK, st, obs, latents=[lat], ks=(1, 5), chunk=chunk_for(w.N))[lat]
        acc['st'].append(st)
        acc['kl'].append(np.asarray(r['kl'], float))
        acc['ld'].append(np.asarray(r['lag_discriminating']))
        acc['lm01'].append(np.asarray(r['lag_moved_eps'][0.01]))
        acc['lm10'].append(np.asarray(r['lag_moved_eps'][0.1]))
        acc['v5'].append(np.asarray(r['value'][5], float))
        acc['X'].append(features(w, obs))
        del r, obs
    st, kl, ld = np.concatenate(acc['st']), np.concatenate(acc['kl']), np.concatenate(acc['ld'])
    lm01, lm10, v5, X = np.concatenate(acc['lm01']), np.concatenate(acc['lm10']), np.concatenate(acc['v5']), np.concatenate(acc['X'])
    lab = np.asarray(Lt.label)[st]
    multi = size[np.asarray(Lt.base)[st]] >= 2
    rl, nochange = runs(lab)
    disc = (ld == 0) & multi
    gaps, per_run = [], []
    for i in range(len(st)):
        e = np.flatnonzero(disc[i])
        gaps += list(np.diff(e))
        ch = np.flatnonzero(lab[i, 1:] != lab[i, :-1]) + 1
        for a_, b_ in zip(ch[:-1], ch[1:]):
            per_run.append(int(((e >= a_) & (e < b_)).sum()))
    gaps, per_run = np.asarray(gaps), np.asarray(per_run)
    ln2 = math.log(2)
    ev = (kl > 0.01) & multi
    anchors = multi & (ld >= 1) & (v5 > EPS_V)
    res01 = (lm01 >= 0) & (lm01 < ld)
    res10 = (lm10 >= 0) & (lm10 < ld)
    long_ = anchors & (ld >= req_median)
    cls_state, g, nc = rc.latent_arrays(w, rc.EXP_LATENTS.get(exp, [lat])[0] if exp in rc.EXP_LATENTS else lat, st)
    cls = cls_state.ravel()
    path = np.repeat(np.arange(len(st)), st.shape[1])
    Xf = X.reshape(-1, X.shape[-1])
    ldf = ld.ravel()
    out = dict(world=tag, experiment=exp, latent=lat, N=int(w.N), paths=int(len(st)), T=T, feature_dim=int(X.shape[-1]),
               dwell=dict(n_runs=int(len(rl)), median=float(np.median(rl)) if len(rl) else None,
                          mean=float(rl.mean()) if len(rl) else None, p90=float(np.percentile(rl, 90)) if len(rl) else None,
                          paths_without_change=nochange / len(st),
                          change_rate=float((lab[:, 1:] != lab[:, :-1]).mean())),
               multi_fraction=float(multi.mean()),
               cues=dict(rate_kl_gt_0p01=float(ev.sum() / max(multi.sum(), 1)),
                         rate_kl_gt_0p1=float(((kl > 0.1) & multi).sum() / max(multi.sum(), 1)),
                         mean_bits_per_step=float(kl[multi].mean() / ln2) if multi.any() else None,
                         mean_bits_per_event=float(kl[ev].mean() / ln2) if ev.any() else None),
               resensing=dict(n_anchors=int(anchors.sum()), lag_median=float(np.median(ld[anchors])) if anchors.any() else None,
                              frac_eps0p01=float(res01[anchors].mean()) if anchors.any() else None,
                              frac_eps0p1=float(res10[anchors].mean()) if anchors.any() else None,
                              n_long=int(long_.sum()), hold_table_median_lag=req_median,
                              frac_eps0p01_long=float(res01[long_].mean()) if long_.any() else None,
                              frac_eps0p1_long=float(res10[long_].mean()) if long_.any() else None),
               gaps=dict(discriminating_fraction=float(disc.sum() / max(multi.sum(), 1)),
                         interval_median=float(np.median(gaps)) if len(gaps) else None,
                         interval_p90=float(np.percentile(gaps, 90)) if len(gaps) else None,
                         events_per_run_median=float(np.median(per_run)) if len(per_run) else None,
                         runs_without_event=float((per_run == 0).mean()) if len(per_run) else None,
                         n_completed_runs=int(len(per_run))),
               readout=dict(all=readout(Xf, cls, g, nc, path, np.ones(len(cls), bool)),
                            discriminating_steps=readout(Xf, cls, g, nc, path, ldf == 0),
                            other_steps=readout(Xf, cls, g, nc, path, ldf != 0)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', nargs='+', required=True)
    ap.add_argument('--hold-table', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    ht = {r['world']: r for r in csv.DictReader(open(a.hold_table))}
    done = {json.loads(l)['world'] for l in open(a.out)} if a.out.exists() else set()
    for tag in a.tags:
        if tag in done:
            continue
        t0 = time.time()
        row = world_row(tag, float(ht[tag]['required_median']))
        row['hold_table'] = {k: ht[tag][k] for k in ('required_median', 'required_p90', 'F_at_median', 'F_T_abs', 'F_lag1')}
        row['seconds'] = round(time.time() - t0, 1)
        row['peak_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
        with open(a.out, 'a') as f:
            f.write(json.dumps(row, default=float) + '\n')


if __name__ == '__main__':
    main()
