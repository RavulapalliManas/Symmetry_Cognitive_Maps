#!/usr/bin/env python3
"""The W-track twin (pomdp/wtrack.py): the oracle check of which distinctions are identifiable, and the bridge that
runs measures.py unchanged on units whose activity is given per path step (network hidden units, later).

    oracle_check(error, hd, n, T, seed)   exact filter (pomdp/oracle.py) on the twin under the alternation policy;
                                          per direction on the stem core: posterior of the true trajectory type
                                          (`bound`), of the true side, the steps since the last observation that
                                          told the trajectory types apart (`lag_discriminating`), and the predictive
                                          value V_k of keeping the trajectory type (k = 1, 5, 20 steps); on the
                                          outer arms the same for `arm_side`; the sensory precision of each channel
    twin_tables(world, states, H)         the measures.epoch_tables layout from paths: trials are the runs between
                                          well entries, named by the phase; occupancy = STEP_S per step; counts =
                                          activity x STEP_S; one bin per cell (bin_cm 10, no smoothing)

`lag_discriminating` stays -1 on the stem: the side is revealed through the pose (the connector and the outer arms
are different places), which the oracle's lags do not count as an event, so the memory a stem decision needs is
reported as `steps_since_side_pose`, the steps since the agent last stood on the connector or an outer arm.

Steps before the first entry into an outer well are excluded from the stem statistics (the first outbound side is
drawn at random and no history tells it).

Peak memory (stated before launch): N = 4 x 4 x 33 = 528 states; n = 200 paths of T = 600 steps: views 200 x 601 x
147 x 8 = 141 MB, oracle arrays for 2 latents about 200 x 601 x 20 x 8 = 19 MB each. Under 0.4 GB.

usage: python -m project7_retention.analysis.regions.twin --out DIR [--n 200 --T 600 --seed 0]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from project7_retention.analysis.regions import measures as M
from project7_retention.pomdp import oracle
from project7_retention.pomdp import wtrack as wt

STEP_S, CELL_CM = 0.5, 10.0          # rodent.STEP_S and rodent.CELL (0.1 m)


def _first_outer(phase):
    """Per path, the first step whose phase is inbound (the agent has entered an outer well), else T + 1."""
    inb = np.isin(phase, (1, 3))
    return np.where(inb.any(1), inb.argmax(1), phase.shape[1])


def oracle_check(error=0.0, hd='full', n=200, T=600, seed=0, p_pause=0.1) -> dict:
    world = wt.make_wtrack(error=error, hd=hd)
    pol = wt.WTrackAlternation(world, p_pause=p_pause)
    st, ac = wt.sample_paths(world, pol, n, T, seed)
    obs = world.observe(st, ac, seed)
    res = oracle.run(world, pol.probs(world), st, obs, latents=['trajectory', 'arm_side'], ks=(1, 5, 20))
    seg, dist = wt.segment_table(world)
    phase = world.tables['phase'][st]
    after = np.arange(T + 1)[None, :] >= _first_outer(phase)[:, None]
    core = (seg[st] == 0) & (dist[st] >= 1) & (dist[st] <= world.tables['inner'].arm - 1)
    r = res['trajectory']
    post = r['post']
    true_side_L = np.isin(phase, (0, 1))
    side_post = np.where(true_side_L, post[..., 0] + post[..., 1], post[..., 2] + post[..., 3])
    out = dict(world=world.name, spec_hash=world.spec_hash(), policy=pol.name, n=n, T=T, seed=seed,
               precision_trajectory=oracle.precision(world, 'trajectory'),
               precision_arm_side=oracle.precision(world, 'arm_side'), stem={})
    tt = np.broadcast_to(np.arange(T + 1), st.shape)
    side_pose = np.isin(seg[st], (1, 2, 3, 4))           # connector or outer arm: the pose itself names the side
    since_side = tt - np.maximum.accumulate(np.where(side_pose, tt, -1), axis=1)
    for d, phs in (('outbound', (0, 2)), ('inbound', (1, 3))):
        m = core & after & np.isin(phase, phs)
        lag = r['lag_discriminating'][m]
        span = since_side[m]
        out['stem'][d] = dict(
            n_steps=int(m.sum()), bound_mean=float(r['bound'][m].mean()),
            side_posterior_mean=float(side_post[m].mean()),
            frac_side_posterior_above_0p99=float((side_post[m] > 0.99).mean()),
            lag_discriminating_median=float(np.median(lag[lag >= 0])) if (lag >= 0).any() else None,
            lag_discriminating_never=int((lag < 0).sum()),
            steps_since_side_pose=dict(median=float(np.median(span)), p90=float(np.percentile(span, 90)),
                                       max=int(span.max())),
            value={k: float(v[m].mean()) for k, v in r['value'].items()})
    a = res['arm_side']
    on_arm = (a['true'] < 2) & after
    out['arms'] = dict(n_steps=int(on_arm.sum()), bound_mean=float(a['bound'][on_arm].mean()),
                       value={k: float(v[on_arm].mean()) for k, v in a['value'].items()})
    out['well_entries_per_path_mean'] = float((np.diff(phase, axis=1) != 0).sum(1).mean())
    return out


def twin_tables(world, states, H, peak_hz=None) -> dict:
    """measures.epoch_tables-like dict from paths (n, T+1) of states and activity H (n, T+1, U) >= 0."""
    seg, dist = wt.segment_table(world)
    phase = world.tables['phase'][states]
    arm = world.tables['inner'].arm
    lens = [arm * CELL_CM, 4 * CELL_CM, 4 * CELL_CM, arm * CELL_CM, arm * CELL_CM]
    nb = arm + 1
    trials, names = [], []
    for j in range(len(states)):
        cuts = np.flatnonzero(np.diff(phase[j]) != 0) + 1
        for lo, hi in zip(np.r_[0, cuts[:-1]], cuts):              # complete runs only (ended by a well entry)
            if lo == 0:
                continue                                          # the first run starts mid-way: dropped
            trials.append((j, lo, hi)); names.append(wt.PHASES[phase[j, lo]])
    n_tr, U = len(trials), H.shape[2]
    occ = np.zeros((n_tr, len(M.SEGS), nb))
    counts = np.zeros((U, n_tr, len(M.SEGS), nb))
    nsamp = np.zeros_like(occ)
    for i, (j, lo, hi) in enumerate(trials):
        s = states[j, lo:hi]
        ok = seg[s] >= 0
        sg, b = seg[s][ok], dist[s][ok].astype(int)
        np.add.at(occ[i], (sg, b), STEP_S)
        np.add.at(nsamp[i], (sg, b), 1)
        for u in range(U):
            np.add.at(counts[u, i], (sg, b), H[j, lo:hi, u][ok] * STEP_S)
    tab = dict(occ=occ, nsamp=nsamp, off=np.zeros_like(occ), speed=np.zeros_like(occ), counts=counts,
               names=np.array(names), seg_len=lens, nb=nb, bin_cm=CELL_CM, sigma_bins=0)
    if peak_hz is not None:
        tab['peak_hz'] = peak_hz
    return tab


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--T', type=int, default=600)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(os.path.expanduser(a.out))
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {}
    for error in (0.0, 0.2):
        for hd in ('full', 'const'):
            key = f'error{error:g}_hd{hd}'
            res[key] = oracle_check(error, hd, a.n, a.T, a.seed)
            print(key, json.dumps(res[key]['stem']), json.dumps(res[key]['arms']), flush=True)
            (out / 'twin_oracle.json').write_text(json.dumps(res, indent=1, default=float))
    (out / 'twin_oracle.done').write_text(f'{time.time() - t0:.1f} s\n')


if __name__ == '__main__':
    main()
