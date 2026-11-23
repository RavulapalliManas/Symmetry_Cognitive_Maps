#!/usr/bin/env python3
"""Mechanism (b) of the weights brief: can the side information each translated-room network retains at lag l be
re-inferred from the last m observations and actions? Registered: weights_20261121/window_registration.json
(2026-11-21T18:13:32Z), written before this code ran. Analysis only; outputs only under --out.

Instrument: the windowed Bayes filter. The ideal observer of the world model (random-walk policy, oracle._predict,
the channels' likelihoods, as oracle.run) given only the observations o_{t-m+1..t} (vision, hd) and the m - 1 speed
symbols between them; prior = the no-observation state marginal p_{t-m+1} from the path start (start
distribution at step 0 when t - m + 1 <= 0, then the window is the whole history and the filter is oracle.run's).
A_m = max side posterior.

Stages:
  window   held-out paths of causal_rooms_20261120/oracle_anchors.npz; validation on the first chunk (windows
           longer than the history reproduce oracle.run's side posterior); A_m per value and zero anchor for every
           m; DIR/window_anchors.npz, window_anchors.json.
  compare  the registered comparison with each network's decoding curve: DIR/window_by_bin.csv, window_summary.json.

Peak memory (window): per chunk of 40 paths, likelihoods 40 x 200 x N x 8 B (N = 2,068: 132 MB), speed
likelihoods 40 x 199 x A x 8 B, the marginal 200 x N x 8 B; window beliefs at most (anchors of a chunk, about 160)
x N x 8 B; the validation filter (oracle.run) on 40 paths about 0.3 GB. Bound 1.0 GB.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

WINDOWS = (1, 2, 4, 8, 16, 32)
TOL = 0.05
MIN_NETS = 6
MIN_SPLIT = 200


def windowed_post(start, p, L, la, TT, PT, probs, YT, path, t, m):
    """Side posterior (rows, K) of the window-m filter at anchors (path, t). start (N,); p (T, N) no-observation
    marginals; L (n, T, N) observation likelihoods; la (n, T - 1, A) action-channel likelihoods or None; YT (K, N)
    sparse label indicator."""
    from project7_retention.pomdp import oracle
    path, t = np.asarray(path), np.asarray(t)
    s0 = t - m + 1
    full = s0 <= 0
    s0 = np.maximum(s0, 0)
    b = np.where(full[:, None], start[None], p[s0]) * L[path, s0]
    b /= b.sum(1, keepdims=True)
    steps = t - s0
    for k in range(1, int(steps.max(initial=0)) + 1):
        act = np.flatnonzero(steps >= k)
        s = s0[act] + k
        lak = None if la is None else la[path[act], s - 1]
        bb = oracle._predict(TT, PT, probs, b[act], lak) * L[path[act], s]
        b[act] = bb / bb.sum(1, keepdims=True)
    return (YT @ b.T).T


def stage_window(a):
    from project7_retention import provenance
    from project7_retention.analysis import causal_geometry as cg
    from project7_retention.analysis import retention_l4 as r4
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import oracle
    from project7_retention.training import bridge
    out = Path(a.out)
    fz, fj = out / 'window_anchors.npz', out / 'window_anchors.json'
    for f in (fz, fj):
        if f.exists():
            raise FileExistsError(f'{f} exists; a result is never overwritten')
    hb = r4.Heartbeat(out / 'heartbeat_window.txt')
    t0 = time.time()
    world, _ = r4.heldout_world('rooms_translation')
    lay = bridge.layout(world)
    probs = np.ascontiguousarray(np.broadcast_to(RandomWalk().p[:world.A], (world.N, world.A)))
    orc = dict(np.load(Path(a.oracle_dir) / 'oracle_anchors.npz'))
    ometa = json.loads((Path(a.oracle_dir) / 'oracle_anchors.json').read_text())
    if ometa['spec_hash'] != world.spec_hash():
        raise SystemExit('the oracle anchors are not of this world')
    path = np.concatenate([orc['value_path'], orc['zero_path']])
    tt = np.concatenate([orc['value_t'], orc['zero_t']])
    lag = np.concatenate([orc['value_lag'], orc['zero_lag']])
    st_anchor = np.concatenate([orc['value_state'], orc['zero_state']])
    is_value = np.r_[np.ones(len(orc['value_path']), bool), np.zeros(len(orc['zero_path']), bool)]
    P = world.policy_matrix(probs)
    PT, TT = P.T.tocsr(), [Ta.T.tocsr() for Ta in world.transition]
    T1 = cg.T1
    p = np.empty((T1, world.N)); p[0] = world.start
    for t in range(T1 - 1):
        p[t + 1] = PT @ p[t]
    lat = world.latents['side']
    YT = oracle._tables(lat)['YT']
    m4 = derived_m4_multi(world)
    A = {m: np.full(len(path), np.nan) for m in WINDOWS}
    A_full = np.full(len(path), np.nan)
    val = {}
    for lo in range(0, int(ometa['paths']), a.chunk):
        m_ = min(a.chunk, int(ometa['paths']) - lo)
        idx = np.flatnonzero((path >= lo) & (path < lo + m_))
        if not len(idx):
            continue
        st, obs, _, _ = cg.heldout_inputs(world, lay, lo, m_)
        S = st[:, :T1].astype(np.int64)
        chans = [world.channels[c] for c in sorted(world.channels) if c in obs]           # as oracle.run
        achans = [world.action_channels[c] for c in sorted(world.action_channels) if c in obs]
        L = np.stack([oracle._likelihood(chans, obs, slice(None), t, (m_, world.N)) for t in range(T1)], 1)
        la = np.stack([oracle._likelihood(achans, obs, slice(None), t, (m_, world.A)) for t in range(T1 - 1)], 1) if achans else None
        if not val:          # validation on the first chunk with anchors: long windows are oracle.run's filter
            res = oracle.run(world, probs, S, obs, latents=['side'], ks=(1,))['side']
            pp, ts = np.meshgrid(np.arange(m_), np.array([0, 1, 5, 20, 60, 120, 199]), indexing='ij')
            pp, ts = pp.ravel(), ts.ravel()
            w = windowed_post(world.start, p, L, la, TT, PT, probs, YT, pp, ts, T1 + 1)
            val['full_window_vs_oracle_maxabs'] = float(np.abs(w - res['post'][pp, ts]).max())
            w1 = windowed_post(world.start, p, L, la, TT, PT, probs, YT, pp, ts, 1)
            b1 = p[ts] * L[pp, ts]
            b1 /= b1.sum(1, keepdims=True)
            val['m1_vs_pL_maxabs'] = float(np.abs(w1 - (YT @ b1.T).T).max())
            val['oracle_lag_matches_anchors'] = bool(all(res['lag_discriminating'][path[i] - lo, tt[i]] == lag[i] for i in idx))
            del res
            if val['full_window_vs_oracle_maxabs'] > 1e-9 or val['m1_vs_pL_maxabs'] > 1e-9 or not val['oracle_lag_matches_anchors']:
                raise SystemExit(f'instrument validation failed: {val}')
        if len(idx):
            pp, ts = path[idx] - lo, tt[idx]
            if not np.array_equal(S[pp, ts], st_anchor[idx]):
                raise SystemExit('anchor states differ from the held-out paths')
            for m in WINDOWS:
                A[m][idx] = windowed_post(world.start, p, L, la, TT, PT, probs, YT, pp, ts, m).max(1)
            A_full[idx] = windowed_post(world.start, p, L, la, TT, PT, probs, YT, pp, ts, T1 + 1).max(1)
        del L, la, obs
        hb.beat(f'{lo + m_}/{ometa["paths"]} paths')
    with open(fz, 'xb') as f:
        np.savez_compressed(f, path=path, t=tt, lag=lag, state=st_anchor, is_value=is_value, A_full=A_full,
                            in_derived_m4=m4[st_anchor], **{f'A_m{m}': A[m] for m in WINDOWS})
    doc = dict(validation=val, windows=WINDOWS, n_anchors=len(path), n_value=int(is_value.sum()),
               n_in_derived_m4=int(m4[st_anchor].sum()), A_full_min=float(np.nanmin(A_full)),
               seconds=round(time.time() - t0, 1), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
               script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), manifest=provenance.manifest(vars(a)))
    with open(fj, 'x') as f:
        json.dump(r4._jsonable(doc), f, indent=1, default=str)
    hb.beat('done', force=True)
    print(json.dumps(r4._jsonable({k: doc[k] for k in ('validation', 'n_anchors', 'n_in_derived_m4', 'A_full_min', 'seconds', 'peak_rss_mb')})), flush=True)


def derived_m4_multi(world):
    """(N,) bool: states in a derived_m4 group with two classes (retention_l4.l3_world, which checks that the label
    is side there); all False if l3_world's world differs from this one."""
    from project7_retention.analysis import retention_l4 as r4
    w3, _, _, _, m4, _ = r4.l3_world()
    if w3.spec_hash() != world.spec_hash():
        return np.zeros(world.N, bool)
    return np.asarray(m4['multi'], bool)


DECODE = {'M5': ('L3_20261119/heldout_a3', range(20, 28)), 'store': ('causal_cohortA_store_20261121/decode', range(28, 33))}


def stage_compare(a):
    from project7_retention.analysis.retention_l4 import _t_interval
    out = Path(a.out)
    fb, fs = out / 'window_by_bin.csv', out / 'window_summary.json'
    for f in (fb, fs):
        if f.exists():
            raise FileExistsError(f'{f} exists; a result is never overwritten')
    z = dict(np.load(out / 'window_anchors.npz'))
    root = Path(a.results_root)
    rows = []
    for arm, (rel, seeds) in DECODE.items():
        for s in seeds:
            fdec = root / rel / f'heldout3_rooms_translation_s{s}.csv'
            for r in csv.DictReader(open(fdec)):
                if r['lag_def'] != 'amendment3_secondary' or int(r['lo']) < 1 or int(float(r['n_scored'] or 0)) < MIN_SPLIT:
                    continue
                lo, hi = int(r['lo']), int(r['hi'])
                F, B, rho = float(r['F']), float(r['B']), float(r['rho_net_logit'])
                for subset in ('registered', 'derived_m4_only'):
                    mk = (z['lag'] >= lo) & (z['lag'] <= hi)
                    if subset == 'derived_m4_only':
                        mk &= z['in_derived_m4']
                    row = dict(arm=arm, seed=s, subset=subset, lo=lo, hi=hi, n_scored=int(float(r['n_scored'])),
                               n_anchors=int(mk.sum()), F=F, B=B, rho_net=rho, source=str(fdec))
                    for m in WINDOWS:
                        Am = float(np.mean(z[f'A_m{m}'][mk])) if mk.any() else np.nan
                        row[f'A_m{m}'] = Am
                        row[f'rho_m{m}'] = (Am - F) / (B - F)
                        row[f'e_m{m}'] = rho - row[f'rho_m{m}']
                    rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(fb, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    summ = dict(registration=str(out / 'window_registration.json'), tol=TOL, min_nets=MIN_NETS, subsets={})
    for subset in ('registered', 'derived_m4_only'):
        R = [r for r in rows if r['subset'] == subset and r['n_anchors'] > 0]
        bins = sorted({(r['lo'], r['hi']) for r in R})
        per = {}
        for lo, hi in bins:
            rb = [r for r in R if (r['lo'], r['hi']) == (lo, hi)]
            if len(rb) < MIN_NETS:
                continue
            e = dict(n_networks=len(rb), rho_net_mean=float(np.mean([r['rho_net'] for r in rb])),
                     lag_lo=lo, lag_hi=hi)
            for m in WINDOWS:
                mm, l_, h_ = _t_interval([r[f'e_m{m}'] for r in rb])
                e[f'm{m}'] = dict(e_mean=mm, e_lo=l_, e_hi=h_, rho_m_mean=float(np.mean([r[f'rho_m{m}'] for r in rb])))
            per[f'{lo}-{hi}'] = e
        suff = {m: bool(per) and all(v[f'm{m}']['e_hi'] <= TOL for v in per.values()) for m in WINDOWS}
        mstar = next((m for m in WINDOWS if suff[m]), None)
        persists = (mstar is None) and any(v['m32']['e_lo'] > 0 for v in per.values())
        if mstar is not None and mstar <= 4:
            reading = 'short-window re-inference suffices, consistent with the measured linearised memory'
        elif mstar is not None and mstar <= 16:
            reading = 're-inference within m* steps suffices for the information; holding m* steps needs memory beyond the linearised dynamics (open)'
        elif mstar == 32:
            reading = 'only a 32-step window suffices: not settled'
        elif persists:
            reading = 'something persists: the network retains more than any window up to 32 carries'
        else:
            reading = 'inconclusive'
        summ['subsets'][subset] = dict(per_bin=per, suffices={str(m): v for m, v in suff.items()}, m_star=mstar,
                                       reading=reading, registered=subset == 'registered')
    with open(fs, 'x') as f:
        json.dump(summ, f, indent=1, default=float)
    for subset, v in summ['subsets'].items():
        print(subset, 'm* =', v['m_star'], '|', v['reading'], flush=True)
        for b, e in v['per_bin'].items():
            print('  bin', b, 'n', e['n_networks'], 'rho_net %.3f' % e['rho_net_mean'],
                  ' '.join('m%d: rho %.3f e [%.3f, %.3f]' % (m, e[f'm{m}']['rho_m_mean'], e[f'm{m}']['e_lo'], e[f'm{m}']['e_hi'])
                           for m in WINDOWS), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=('window', 'compare'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--oracle-dir', default=str(Path.home() / 'symm/results/project7/causal_rooms_20261120'))
    ap.add_argument('--results-root', default=str(Path.home() / 'symm/results/project7'))
    ap.add_argument('--chunk', type=int, default=40)
    a = ap.parse_args(argv)
    dict(window=stage_window, compare=stage_compare)[a.stage](a)


if __name__ == '__main__':
    main()
