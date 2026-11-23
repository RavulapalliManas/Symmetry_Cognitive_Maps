#!/usr/bin/env python3
"""Real-twin donor test of a nonlinear hold of side (registered: weights_20261121/donor_registration.json,
2026-11-21T18:48:58Z, before this code was written). CPU analysis, no training. Outputs only under --out.

network stage (one checkpoint):
  donor pass   the donor held-out paths (the first --donor-paths of causal_rooms_20261120's oracle stage), the network's
               states with causal_geometry's initial states (same generator and chunk skips), oracle.run's side
               lag_discriminating per step; pool: up to CAP states per (state, lag) for side cells and lags 0..DMAX.
  recipients   value anchors, chains = anchors sharing (path, cue c = t - l). Patch step c + delta, delta the smallest in
               0..DMAX with a twin donor (twin(s), lag delta) and a same-room donor (s, lag delta), s = S[c + delta].
               Conditions: twin, same, push1 (+sign x the per-cell A-to-B mean difference of the causal fit, pooled when
               the cell is not fitted), push_eps (the same x ALPHA_EPS). Real network, real inputs, from c + delta to each
               anchor t with l > delta.
  measures     F: per anchor proj = (p'_t - p_t) . dq_t and dqq = dq . dq (p: 5-step rollout, causal_geometry.rollout;
               dq: oracle value_dq); per bin F = sum proj / sum dqq. r: <h'_t - h_t, Delta> / |Delta|^2.
  outputs      parts/s<seed>_donor.{csv,json,npz}.
aggregate stage: the registered reading rule over the networks -> donor_summary.json, donor_per_network.csv.

Peak memory (network): the causal fit pass (0.8 GB, freed before the pass), the donor pool (side states x 4 lags x
CAP x 500 x 4 B, at most 2,068 x 4 x 4 x 2 kB = 66 MB), value_dq 19,109 x 735 x 4 B = 56 MB, one chunk of 100 paths
(52 MB), oracle.run on 100 paths (beliefs 100 x 2,068 x 8 B per step; outputs 100 x 201 x 8 B per array), per-chunk
propagation rows (chains x 4 conditions x 500 x 4 B, under 10 MB). Bound 1.3 GB.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from project7_retention.analysis.weights import jacobian_retention as jr  # noqa: E402

DMAX, CAP, ALPHA_EPS = 3, 4, 1e-3
CONDS = ('twin', 'same', 'push1', 'push_eps')
BAND = 1.5


def propagate_states(step, Hs, Xs, start_rows, h_start, anchors_of):
    """Nonlinear forward of start states. start_rows: (G, 2) array (path, step s0); h_start (G, H) torch; anchors_of: list
    of lists of (anchor index, anchor step t > s0) per row. Returns {anchor index: (row, h'_t)} with h'_t torch."""
    import torch
    G = len(start_rows)
    tmax = np.array([max(t for _, t in a) for a in anchors_of])
    hp = h_start.clone()
    out = {}
    by = {}
    for g, a in enumerate(anchors_of):
        for i, t in a:
            by.setdefault(int(t - start_rows[g, 1]), []).append((i, g))
    kp, ks = torch.from_numpy(start_rows[:, 0]), torch.from_numpy(start_rows[:, 1])
    with torch.no_grad():
        for tau in range(1, int((tmax - start_rows[:, 1]).max()) + 1):
            act = torch.from_numpy(np.flatnonzero(tmax - start_rows[:, 1] >= tau))
            hp[act] = step(Xs[kp[act], ks[act] + tau], hp[act])
            for i, g in by.get(tau, ()):
                out[i] = (g, hp[g].clone())
    if len(out) != sum(len(a) for a in anchors_of):
        raise RuntimeError('an anchor was not reached')
    del G
    return out


def stage_network(a):
    import torch
    from project7_retention import provenance
    from project7_retention.analysis import causal_geometry as cg
    from project7_retention.analysis import retention_l4 as r4
    from project7_retention.analysis import side_retention as sr
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import oracle
    from project7_retention.training import bridge
    torch.set_num_threads(min(4, a.threads))
    out = Path(a.out)
    world, _ = r4.heldout_world('rooms_translation')
    core, seed, kind, ck, init_sigma, ident = cg.load_network(a.checkpoint, world)
    files = {k: out / 'parts' / f's{seed}_donor.{k}' for k in ('csv', 'json', 'npz')}
    for f in files.values():
        if f.exists():
            raise FileExistsError(f'{f} exists; a result is never overwritten')
    hb = r4.Heartbeat(out / f'heartbeat_donor_s{seed}.txt')
    t0 = time.time()
    odir = Path(a.oracle_dir)
    orc = dict(np.load(odir / 'oracle_anchors.npz'))
    ometa = json.loads((odir / 'oracle_anchors.json').read_text())
    n_donor_paths = int(ometa['donor_paths'])
    perm, tab = cg.twin_perm(world)
    lay = bridge.layout(world)
    H, K, D = core.rnn.cell.hidden_size, cg.K, 147
    probs = RandomWalk().p[:world.A]
    n_cells = int(tab['loc'][tab['label'] >= 0, 0].max() + 1) * sr.WIDTH
    sums, counts, cov, n_all = cg.fit_pass(core, a.store, a.r2, seed, a.fit_paths, tab, n_cells, hb)
    ok = (counts >= cg.MIN_CELL).all(1)
    diff = np.zeros((n_cells, H))
    diff[ok] = sums[ok, 1] / counts[ok, 1][:, None] - sums[ok, 0] / counts[ok, 0][:, None]
    pooled = diff[ok].mean(0)
    del sums, cov
    cell_of = np.where(tab['label'] >= 0, tab['loc'][:, 0] * sr.WIDTH + tab['loc'][:, 1], -1)
    step, readout = cg.prnn_functions(core)
    vp, vt, vl, vdq = orc['value_path'], orc['value_t'], orc['value_lag'], orc['value_dq']
    if vp.min() < n_donor_paths:
        raise SystemExit('value anchors on donor paths')
    need_all = set(int(p) for p in np.concatenate([orc[f'{s}_path'] for s in ('value', 'zero', 'donor')]))
    rng = np.random.default_rng([seed, 0xD0E0])
    pool, pool_n = {}, {}
    proj = {c: np.full(len(vp), np.nan) for c in CONDS}
    rr = {c: np.full(len(vp), np.nan) for c in CONDS}
    dqq = (vdq.astype(np.float64) ** 2).sum((1, 2))
    delta_of = np.full(len(vp), -1)
    stats = dict(chains=0, chains_matched=0, chains_no_twin_state=0, delta_hist=[0] * (DMAX + 1), anchors_scored=0,
                 cue_lag_check_fail=0)
    gen = torch.Generator().manual_seed(seed + 7)
    n_paths = int(ometa['paths'])
    for lo in range(0, n_paths, a.chunk):
        m = min(a.chunk, n_paths - lo)
        if not any(j in need_all for j in range(lo, lo + m)):
            continue
        h0 = torch.rand(m, H, generator=gen) * init_sigma
        is_donor = lo + m <= n_donor_paths
        idx = np.flatnonzero((vp >= lo) & (vp < lo + m))
        if not is_donor and not len(idx):
            continue
        if lo < n_donor_paths < lo + m:
            raise SystemExit('a chunk straddles the donor boundary')
        st, obs, views, act = cg.heldout_inputs(world, lay, lo, m)
        X = torch.cat([torch.from_numpy(views[:, :act.shape[1]]), torch.from_numpy(act)], 2)
        with torch.no_grad():
            Hc = core._forward_main_trajectory(torch.from_numpy(views[:, :cg.T1]), torch.from_numpy(act), state=h0)
        S = st[:, :cg.T1].astype(np.int64)
        if is_donor:
            res = oracle.run(world, probs, S, obs, latents=['side'], ks=(1,))['side']
            lag = res['lag_discriminating'][:, :cg.T_READ]
            ii, ss = np.nonzero((lag >= 0) & (lag <= DMAX) & (tab['label'][S[:, :cg.T_READ]] >= 0))
            for i, s in zip(ii, ss):
                key = (int(S[i, s]), int(lag[i, s]))
                if pool_n.get(key, 0) < CAP:
                    pool.setdefault(key, []).append(Hc[i, s].clone())
                    pool_n[key] = pool_n.get(key, 0) + 1
            del res
            hb.beat(f'donor pass {lo + m}/{n_donor_paths}, pool keys {len(pool)}')
            continue
        # recipients: chains of this chunk
        pp, tt, ll = vp[idx] - lo, vt[idx], vl[idx]
        cue = tt - ll
        keys, inv = np.unique(np.stack([pp, cue], 1), axis=0, return_inverse=True)
        inv = inv.ravel()
        starts, anchors_of, h_starts = [], [], {c: [] for c in CONDS}
        for g, (p, c) in enumerate(keys):
            stats['chains'] += 1
            members = np.flatnonzero(inv == g)
            lmax = ll[members].max()
            chosen = None
            for d in range(0, min(DMAX, lmax - 1) + 1):
                s = int(S[p, c + d])
                if tab['label'][s] < 0 or tab['twin'][s] < 0:
                    continue
                tw = int(perm[s])
                if (tw, d) in pool and (s, d) in pool:
                    chosen = (d, s, tw)
                    break
            if chosen is None:
                if tab['label'][S[p, c]] < 0:
                    stats['chains_no_twin_state'] += 1
                continue
            d, s, tw = chosen
            stats['chains_matched'] += 1
            stats['delta_hist'][d] += 1
            mem = [(int(idx[i]), int(tt[i])) for i in members if ll[i] > d]
            if not mem:
                continue
            delta_of[[i for i, _ in mem]] = d
            starts.append((p, c + d))
            anchors_of.append(mem)
            h = Hc[p, c + d]
            twin_h = pool[(tw, d)][int(rng.integers(len(pool[(tw, d)])))]
            same_h = pool[(s, d)][int(rng.integers(len(pool[(s, d)])))]
            sign = 1.0 if tab['label'][S[p, tt[members[0]]]] == 0 else -1.0
            cell = cell_of[s]
            dv = torch.from_numpy((diff[cell] if cell >= 0 and ok[cell] else pooled).astype(np.float32)) * sign
            h_starts['twin'].append(twin_h); h_starts['same'].append(same_h)
            h_starts['push1'].append(h + dv); h_starts['push_eps'].append(h + ALPHA_EPS * dv)
        if starts:
            starts = np.asarray(starts)
            for c in CONDS:
                hs = torch.stack(h_starts[c])
                Delta = hs - Hc[starts[:, 0], starts[:, 1]]
                got = propagate_states(step, Hc, X, starts, hs, anchors_of)
                ai = np.array(sorted(got))
                g_ = np.array([got[i][0] for i in ai])
                hpt = torch.stack([got[i][1] for i in ai])
                t_ai = vt[ai]
                pa = vp[ai] - lo
                h_t = Hc[pa, t_ai]
                seq = torch.from_numpy(np.stack([act[p_, t_:t_ + K + 1] for p_, t_ in zip(pa, t_ai)]))
                with torch.no_grad():
                    dp = (cg.rollout(step, readout, hpt, seq, D) - cg.rollout(step, readout, h_t, seq, D)).double().numpy()
                proj[c][ai] = (dp * vdq[ai].astype(np.float64)).sum((1, 2))
                dl = Delta[g_]
                rr[c][ai] = ((hpt - h_t) * dl).sum(1).double().numpy() / (dl * dl).sum(1).double().numpy()
        del Hc, views, act, X
        hb.beat(f'recipients {lo + m}/{n_paths}, chains matched {stats["chains_matched"]}/{stats["chains"]}')
    sc = delta_of >= 0
    stats['anchors_scored'] = int(sc.sum())
    stats['match_rate'] = stats['chains_matched'] / max(stats['chains'], 1)
    stats['pool_keys'] = len(pool)
    rows, summ = [], dict(seed=seed, **stats)
    for c in CONDS:
        for nm in ('F', 'r'):
            cur = []
            for lo_, hi_ in cg.bins():
                if lo_ < 1:
                    continue
                mk = sc & (vl >= lo_) & (vl <= hi_)
                if mk.sum() < cg.MIN_SPLIT:
                    continue
                val = (proj[c][mk].sum() / dqq[mk].sum()) if nm == 'F' else float(np.mean(rr[c][mk]))
                if nm == 'F' and c == 'push_eps':
                    val /= ALPHA_EPS
                cur.append((float(vl[mk].mean()), float(val), int(mk.sum()), lo_, hi_))
            x, y = [q[0] for q in cur], [q[1] for q in cur]
            t_rel, t_abs = jr.half_lives(x, y)
            summ[f'{nm}_{c}_T_rel'], summ[f'{nm}_{c}_T_abs'] = t_rel, t_abs
            summ[f'{nm}_{c}_first'] = y[0] if y else np.nan
            summ[f'{nm}_{c}_censor_lag'] = max(x) if x else np.nan
            rows += [dict(seed=seed, cond=c, measure=nm, lo=q[3], hi=q[4], lag_mean=q[0], value=q[1], n=q[2]) for q in cur]
    jr._write(files['csv'], rows)
    with open(files['npz'], 'xb') as f:
        np.savez_compressed(f, delta=delta_of, dqq=dqq, **{f'proj_{c}': proj[c] for c in CONDS}, **{f'r_{c}': rr[c] for c in CONDS})
    doc = summ | dict(checkpoint=str(a.checkpoint), checkpoint_sha256=jr._sha(a.checkpoint), script_sha256=jr._sha(__file__),
                      seconds=round(time.time() - t0, 1), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                      manifest=provenance.manifest(vars(a)))
    with open(files['json'], 'x') as f:
        json.dump(jr._jsonable(doc), f, indent=1, default=str)
    hb.beat('done', force=True)
    print(json.dumps(jr._jsonable({k: v for k, v in summ.items() if k.startswith('F_') or k in ('match_rate', 'anchors_scored',
                                                                                              'delta_hist')})), flush=True)


def stage_aggregate(a):
    from project7_retention.analysis.retention_l4 import _t_interval
    out = Path(a.out)
    fs, fc = out / 'donor_summary.json', out / 'donor_per_network.csv'
    for f in (fs, fc):
        if f.exists():
            raise FileExistsError(f'{f} exists; a result is never overwritten')
    ref = {}
    for arm, (rel, _) in jr.VERDICTS.items():
        for n in json.loads((Path(a.results_root) / rel).read_text())['networks']:
            ref[int(n['seed'])] = dict(arm=arm, T_dec=float(n['half_decode']), T_causal=float(n['half_causal_sidek']))
    fl = lambda v: np.inf if v == 'inf' else (np.nan if v is None else float(v))  # noqa: E731
    rows = []
    for f in sorted((out / 'parts').glob('s*_donor.json')):
        d = json.loads(f.read_text())
        s = int(d['seed'])
        row = dict(seed=s, arm=ref[s]['arm'], T_dec=ref[s]['T_dec'], T_causal=ref[s]['T_causal'], match_rate=d['match_rate'],
                   anchors_scored=d['anchors_scored'], delta_hist=d['delta_hist'], source=str(f))
        for c in CONDS:
            for nm in ('F', 'r'):
                for q in ('T_abs', 'T_rel', 'first', 'censor_lag'):
                    row[f'{nm}_{c}_{q}'] = fl(d.get(f'{nm}_{c}_{q}'))
        for c in ('twin', 'push1'):
            v = row[f'F_{c}_T_abs']
            row[f'F_{c}_censored'] = bool(np.isinf(v))
            row[f'F_{c}_T'] = row[f'F_{c}_censor_lag'] if np.isinf(v) else v
        rows.append(row)
    T = np.array([r['F_twin_T'] for r in rows]); Dd = np.array([r['T_dec'] for r in rows]); P = np.array([r['F_push1_T'] for r in rows])
    first = np.array([r['F_twin_first'] for r in rows])
    x, y = np.log(T / Dd), np.log(T / P)
    xm, xlo, xhi = _t_interval(x)
    ym, ylo, yhi = _t_interval(y)
    lb = np.log(BAND)
    if int((first < 0.5).sum()) >= 7:
        verdict = 'no switch: the twin patch does not switch side; the test is uninformative'
    elif xlo > -lb:
        verdict = 'nonlinear manifold holds side'
    elif xhi < -lb and ylo > lb:
        verdict = 'partial'
    elif xhi < -lb and yhi < lb:
        verdict = 'no: no longer than the mean-difference push'
    else:
        verdict = 'inconclusive'
    summ = dict(registration=str(out / 'donor_registration.json'), n_networks=len(rows), verdict=verdict,
                x_log_T_over_decode=dict(mean=xm, lo=xlo, hi=xhi, values=x.tolist()),
                y_log_T_over_push1=dict(mean=ym, lo=ylo, hi=yhi, values=y.tolist()),
                n_first_below_half=int((first < 0.5).sum()), n_twin_censored=int(sum(r['F_twin_censored'] for r in rows)),
                n_push1_censored=int(sum(r['F_push1_censored'] for r in rows)),
                match_rate=dict(median=float(np.median([r['match_rate'] for r in rows])), min=float(min(r['match_rate'] for r in rows))),
                medians={k: float(np.nanmedian([r[k] for r in rows if np.isfinite(r[k])])) if any(np.isfinite(r[k]) for r in rows) else None
                         for k in rows[0] if k.endswith(('_T_abs', '_T_rel', '_first'))})
    jr._write(fc, rows)
    with open(fs, 'x') as f:
        json.dump(jr._jsonable(summ), f, indent=1)
    print(json.dumps(jr._jsonable({k: v for k, v in summ.items() if k != 'medians'}), indent=1))
    print(json.dumps(jr._jsonable(summ['medians']), indent=0))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=('network', 'aggregate'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--checkpoint')
    ap.add_argument('--oracle-dir', default=str(Path.home() / 'symm/results/project7/causal_rooms_20261120'))
    ap.add_argument('--store', default=str(Path.home() / 'symm/scratch/p7_side_inputs/data/compartment/translation'))
    ap.add_argument('--r2', default=str(Path.home() / 'symm/results/project7/side_retention_20261118_r2'))
    ap.add_argument('--results-root', default=str(Path.home() / 'symm/results/project7'))
    ap.add_argument('--fit-paths', type=int, default=2_000)
    ap.add_argument('--chunk', type=int, default=100)
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args(argv)
    dict(network=stage_network, aggregate=stage_aggregate)[a.stage](a)


if __name__ == '__main__':
    main()
