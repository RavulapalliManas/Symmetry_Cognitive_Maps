#!/usr/bin/env python3
"""Exploratory test of mechanism (a), a nonlinear hold of side (21 November 2026), extending jacobian_retention's
finite stage. That stage pushed the state along side1 alone; a code spread over many dimensions could pull a 1-D push
back. Here the push is the full per-cell A-to-B difference of mean states: at each value anchor's cue step c,
h_c + sign alpha D_cell, D_cell = mean_B,cell - mean_A,cell of the causal fit (training store, causal_geometry's fit
pass, cells with >= MIN_CELL states per side), cell = the cue state's twin-shared cell (the pooled mean difference
when the cue state is not a fitted side cell), sign toward the other room. The real network then runs with the real
inputs. Response at the anchor: r = D^T (h'_t - h_t) / D^T (sign alpha D) along the push's own direction, and r1 along
side1. alpha in (0.01, 0.5, 1, 1.5). A hold would keep r near 1 at long lags for alpha >= 1 while alpha = 0.01 decays.

usage: finite_full.py --out DIR --checkpoint CK [--tag trained]  -> DIR/parts/s<seed>_<tag>_finitefull.{csv,json}
Peak memory: the causal fit pass (about 0.8 GB), one chunk of 100 held-out paths (52 MB), per-cell means
43 x 2 x 500 x 8 B. Bound 1.2 GB.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from project7_retention.analysis.weights import jacobian_retention as jr  # noqa: E402

ALPHAS = (0.01, 0.5, 1.0, 1.5)


def finite_rows(step, Hs, Xs, path, t, lag, deltas, s1):
    """Nonlinear propagation of per-anchor displacements deltas (m, H) torch, applied at each anchor's cue step
    (anchors sharing (path, cue) must share a displacement). Returns r (along the displacement) and r1 (along s1)."""
    import torch
    path, t, lag = (np.asarray(v) for v in (path, t, lag))
    cue = t - lag
    keys, first, inv = np.unique(np.stack([path, cue], 1), axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    D = deltas[torch.from_numpy(first)]
    if not torch.allclose(deltas, D[torch.from_numpy(inv)]):
        raise ValueError('anchors sharing a cue step need one displacement')
    gmax = np.zeros(len(keys), int)
    np.maximum.at(gmax, inv, lag)
    kp, kc = torch.from_numpy(keys[:, 0]), torch.from_numpy(keys[:, 1])
    hp = Hs[kp, kc] + D
    dn = D / torch.linalg.norm(D, dim=1, keepdim=True)
    d_self, d_1 = (dn * D).sum(1), D @ s1
    r, r1 = np.full(len(path), np.nan), np.full(len(path), np.nan)
    by_off = {}
    for i, (g, l_) in enumerate(zip(inv, lag)):
        by_off.setdefault(int(l_), []).append((i, g))
    with torch.no_grad():
        for tau in range(1, int(gmax.max()) + 1):
            act = torch.from_numpy(np.flatnonzero(gmax >= tau))
            hp[act] = step(Xs[kp[act], kc[act] + tau], hp[act])
            for i, g in by_off.get(tau, ()):
                diff = hp[g] - Hs[kp[g], kc[g] + tau]
                r[i] = float(dn[g] @ diff) / float(d_self[g])
                r1[i] = float(s1 @ diff) / float(d_1[g])
    return r, r1


def main(argv=None):
    import torch
    from project7_retention import provenance
    from project7_retention.analysis import causal_geometry as cg
    from project7_retention.analysis import retention_l4 as r4
    from project7_retention.analysis import side_retention as sr
    from project7_retention.training import bridge
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--tag', default='trained')
    ap.add_argument('--oracle-dir', default=str(Path.home() / 'symm/results/project7/causal_rooms_20261120'))
    ap.add_argument('--store', default=str(Path.home() / 'symm/scratch/p7_side_inputs/data/compartment/translation'))
    ap.add_argument('--r2', default=str(Path.home() / 'symm/results/project7/side_retention_20261118_r2'))
    ap.add_argument('--fit-paths', type=int, default=2_000)
    ap.add_argument('--chunk', type=int, default=100)
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args(argv)
    torch.set_num_threads(min(4, a.threads))
    out = Path(a.out)
    world, _ = r4.heldout_world('rooms_translation')
    core, seed, kind, ck, init_sigma, ident = cg.load_network(a.checkpoint, world)
    files = {k: out / 'parts' / f's{seed}_{a.tag}_finitefull.{k}' for k in ('csv', 'json')}
    for f in files.values():
        if f.exists():
            raise FileExistsError(f'{f} exists; a result is never overwritten')
    hb = r4.Heartbeat(out / f'heartbeat_finitefull_s{seed}_{a.tag}.txt')
    t0 = time.time()
    orc = dict(np.load(Path(a.oracle_dir) / 'oracle_anchors.npz'))
    ometa = json.loads((Path(a.oracle_dir) / 'oracle_anchors.json').read_text())
    perm, tab = cg.twin_perm(world)
    lay = bridge.layout(world)
    H = core.rnn.cell.hidden_size
    n_cells = int(tab['loc'][tab['label'] >= 0, 0].max() + 1) * sr.WIDTH
    sums, counts, cov, n_all = cg.fit_pass(core, a.store, a.r2, seed, a.fit_paths, tab, n_cells, hb)
    sub = cg.fit_subspaces(sums, counts, cov, n_all)
    ok = (counts >= cg.MIN_CELL).all(1)
    diff = np.zeros((n_cells, H))
    diff[ok] = sums[ok, 1] / counts[ok, 1][:, None] - sums[ok, 0] / counts[ok, 0][:, None]
    pooled = diff[ok].mean(0)
    cell_of = np.where(tab['label'] >= 0, tab['loc'][:, 0] * sr.WIDTH + tab['loc'][:, 1], -1)
    s1 = torch.from_numpy(sub['side1'][:, 0].astype(np.float32))
    step, _ = cg.prnn_functions(core)
    vp, vt, vl = orc['value_path'], orc['value_t'], orc['value_lag']
    need_all = set(int(p) for p in np.concatenate([orc[f'{s}_path'] for s in ('value', 'zero', 'donor')]))
    R = {(al, q): np.full(len(vp), np.nan) for al in ALPHAS for q in ('r', 'r1')}
    n_pooled, gen = 0, torch.Generator().manual_seed(seed + 7)
    for lo in range(0, int(ometa['paths']), a.chunk):
        m = min(a.chunk, int(ometa['paths']) - lo)
        if not any(j in need_all for j in range(lo, lo + m)):
            continue
        h0 = torch.rand(m, H, generator=gen) * init_sigma
        idx = np.flatnonzero((vp >= lo) & (vp < lo + m))
        if not len(idx):
            continue
        st, _, views, act = cg.heldout_inputs(world, lay, lo, m)
        X = torch.cat([torch.from_numpy(views[:, :act.shape[1]]), torch.from_numpy(act)], 2)
        with torch.no_grad():
            Hc = core._forward_main_trajectory(torch.from_numpy(views[:, :cg.T1]), torch.from_numpy(act), state=h0)
        pp, tt, ll = vp[idx] - lo, vt[idx], vl[idx]
        sign = np.where(tab['label'][st[pp, tt]] == 0, 1.0, -1.0)
        cc = cell_of[st[pp, tt - ll]]
        use = (cc >= 0) & ok[np.maximum(cc, 0)]
        n_pooled += int((~use).sum())
        base = np.where(use[:, None], diff[np.maximum(cc, 0)], pooled[None]) * sign[:, None]
        for al in ALPHAS:
            r, r1 = finite_rows(step, Hc, X, pp, tt, ll, torch.from_numpy((al * base).astype(np.float32)), s1)
            R[(al, 'r')][idx], R[(al, 'r1')][idx] = r, r1
        del Hc, views, act, X
        hb.beat(f'finite full {lo + m}/{ometa["paths"]} paths')
    rows, summ = [], dict(seed=seed, tag=a.tag, n_value=len(vp), n_pooled_push=n_pooled,
                          D_norm_median=float(np.median(np.linalg.norm(diff[ok], axis=1))))
    for (al, q), g in R.items():
        cur = jr.binned_curve(vl, g, cg.MIN_SPLIT)
        x, y = [c[0] for c in cur], [c[1] for c in cur]
        t_rel, t_abs = jr.half_lives(x, y)
        summ[f'{q}_a{al}_T_rel'], summ[f'{q}_a{al}_T_abs'] = t_rel, t_abs
        rows += [dict(seed=seed, tag=a.tag, alpha=al, measure=q, lo=c[3], hi=c[4], lag_mean=c[0], mean=c[1], n=c[2]) for c in cur]
    jr._write(files['csv'], rows)
    doc = summ | dict(checkpoint=str(a.checkpoint), checkpoint_sha256=jr._sha(a.checkpoint), script_sha256=jr._sha(__file__),
                      seconds=round(time.time() - t0, 1), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                      manifest=provenance.manifest(vars(a)))
    with open(files['json'], 'x') as f:
        json.dump(jr._jsonable(doc), f, indent=1, default=str)
    hb.beat('done', force=True)
    print(json.dumps(jr._jsonable({k: v for k, v in summ.items() if 'T_abs' in k} | dict(peak_rss_mb=doc['peak_rss_mb']))), flush=True)


if __name__ == '__main__':
    main()
