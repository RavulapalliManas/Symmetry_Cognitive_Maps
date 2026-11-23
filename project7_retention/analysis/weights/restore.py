#!/usr/bin/env python3
"""Causal test of the S2 erasure (registered: weights_20261121/restore_registration.json, 2026-11-21T20:14:45Z, before
this code was written). CPU analysis, no training. One job per (tag, seed); outputs only under --out.

  d0          step-0 network's unit class-mean difference at the cue steps (erasure.analyse on the Q3 path set:
              --cal-paths held-out paths of T steps).
  targets     the step-0 network's cue write along d0 and mean one-step Jacobian gain along d0 (erasure.analyse).
  edits       on the trained network: a_input W_ih[:, sense] += c_in d0 w0^T (w0 = W_ih0[:, sense]^T d0); b_recurrent
              W_hh += c_rec d0 d0^T; c_both; controls with a random unit u in place of d0 and the same coefficients.
              c_in, c_rec: secant iterations (from c = 0 and c = 1) on measure_along until the write or gain matches
              the target (at most N_CAL evaluations each).
  measures    sep_cue, write and gain along d0 on --cal-paths paths (measure_along); the registered S2 q
              (senses_retention.collect + score_network, S2 settings, every variant in one pass); next-step loss
              (core(obs, act), masked MSE of the predicted columns, --loss-paths paths, batches of LOSS_BATCH, torch seed
              0 for every variant).
Outputs: DIR/restore/<tag>_s<seed>.json.

Peak memory: senses_retention.collect for 8 variants (kept states 2,000 paths x 20.6 x 500 x 4 B x 8 = 0.66 GB; one
chunk's forward per variant 0.2 GB, sequential; the oracle on a chunk about 0.25 GB); measure_along one chunk of
50 paths x 1,000 x 500 x 4 B = 100 MB; loss batches of 25 paths: predictions 25 x 6 x 995 x 147 x 4 B = 88 MB.
Bound 1.6 GB (cap 1.9 GB).
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from project7_retention.analysis.weights import erasure as er  # noqa: E402
from project7_retention.analysis.weights import jacobian_retention as jr  # noqa: E402

N_CAL = 6
LOSS_BATCH = 25
CHUNK = 50


def cue_meta(world, lay, n_paths, T):
    """Per chunk: (lo, m, i, t, lag, label) of the cue anchors (erasure's definition), from one oracle pass."""
    from project7_retention.analysis import senses_retention as sr
    from project7_retention.pomdp import oracle
    from project7_retention.pomdp.calibrate import WALK
    from project7_retention.pomdp.lagged import chunk_for
    from project7_retention.training import bridge
    lat = world.latents['last_room']
    out = []
    for b, lo in enumerate(range(0, n_paths, CHUNK)):
        m = min(CHUNK, n_paths - lo)
        st, ac = bridge.paths(world, m, T, (bridge.HELDOUT_STREAM,), start=lo)
        obs = world.observe(st, ac, bridge.HELDOUT_STREAM, batch=b)
        res = oracle.run(world, WALK, st, obs, latents=['last_room'], ks=(1,), chunk=chunk_for(world.N))
        sc = sr.scored_mask('S2', world, 'last_room', res, st, T - 5)
        lagd = res['last_room']['lag_discriminating'][:, :T - 5]
        i, t = np.nonzero(sc & (lagd >= 1))
        l_ = lagd[i, t].astype(int)
        ok = t - l_ >= 1
        out.append((b, lo, m, i[ok], t[ok], l_[ok], lat.label[st[i[ok], t[ok]]]))
        del res, obs
    return out


def measure_along(core, world, lay, meta, d, T, seed):
    """Along the unit direction d (numpy): cue write d^T mean(dF/dx Delta_x), mean one-step gain d^T J_{c+1} d, class
    separation of h_c . d in pooled-SD units. Same paths and initial states for every network (torch generator)."""
    import torch
    from project7_retention.analysis import causal_geometry as cg
    from project7_retention.analysis import senses_retention as sr
    from project7_retention.training import bridge
    step, _ = cg.prnn_functions(core)
    H = core.rnn.cell.hidden_size
    gen = torch.Generator().manual_seed(seed)
    dT = torch.from_numpy(d.astype(np.float32))
    hc, hcm1, xc, lab, g1 = [], [], [], [], []
    for b, lo, m, i, t, l_, y in meta:
        st, ac = bridge.paths(world, m, T, (bridge.HELDOUT_STREAM,), start=lo)
        enc = bridge.encode(world, lay, st, ac, bridge.HELDOUT_STREAM, batch=b)
        X = torch.cat([torch.from_numpy(sr.net_inputs(enc)[:, :T]), torch.from_numpy(enc['act'][:, :T])], 2)
        h0 = torch.rand(m, H, generator=gen) * float(core.rnn.hidden_init_sigma)
        if not len(i):
            continue
        with torch.no_grad():
            Hc = core._forward_main_trajectory(X[..., :lay.obs_dim], X[..., lay.obs_dim:], state=h0)
        c = t - l_
        hc.append(Hc[i, c]); hcm1.append(Hc[i, c - 1]); xc.append(X[i, c]); lab.append(y)
        g1.append(jr.jvp_rows(step, X[i, c + 1], Hc[i, c], dT.expand(len(i), -1)) @ dT)
        del Hc, X
    hc, hcm1, xc, g1 = torch.cat(hc), torch.cat(hcm1), torch.cat(xc), torch.cat(g1)
    y = np.concatenate(lab)
    dx = xc[torch.from_numpy(y == 1)].mean(0) - xc[torch.from_numpy(y == 0)].mean(0)
    w = er.input_jvp(step, xc, hcm1, dx.expand(len(xc), -1)).mean(0)
    p = (hc @ dT).numpy()
    sd = np.sqrt(0.5 * (p[y == 1].var() + p[y == 0].var()))
    return dict(write=float(w @ dT), gain1=float(g1.mean()), sep=float((p[y == 1].mean() - p[y == 0].mean()) / sd),
                n=int(len(y)))


def edited(core, sense_cols, d, w0, c_in=0.0, c_rec=0.0):
    """A copy of core with W_ih[:, sense] += c_in d w0^T and W_hh += c_rec d d^T."""
    import torch
    e = copy.deepcopy(core)
    with torch.no_grad():
        dt = torch.from_numpy(d).to(e.rnn.cell.weight_ih.dtype)
        if c_in:
            e.rnn.cell.weight_ih[:, sense_cols] += c_in * torch.outer(dt, torch.from_numpy(w0).to(dt.dtype))
        if c_rec:
            e.rnn.cell.weight_hh += c_rec * torch.outer(dt, dt)
    e.eval()
    return e


def calibrate(f, target, n=N_CAL, tol=0.02):
    """Secant search for c with f(c) = target, from c = 0 and c = 1. Returns (c, achieved, history)."""
    hist = [(0.0, f(0.0)), (1.0, f(1.0))]
    for _ in range(n - 2):
        (c0, y0), (c1, y1) = hist[-2], hist[-1]
        if abs(y1 - target) <= tol * abs(target) or y1 == y0:
            break
        c2 = c1 + (target - y1) * (c1 - c0) / (y1 - y0)
        hist.append((c2, f(c2)))
    best = min(hist, key=lambda h: abs(h[1] - target))
    return best[0], best[1], hist


def next_step_loss(core, world, lay, n_paths, T):
    """Mean over batches of train's masked MSE of core(obs, act) on held-out paths (torch seed 0 for the initial states)."""
    import torch
    from project7_retention.analysis import senses_retention as sr
    from project7_retention.training import bridge, train
    cols = None if lay.loss_mask is None else torch.from_numpy(np.flatnonzero(lay.loss_mask))
    torch.manual_seed(0)
    tot = []
    for b, lo in enumerate(range(0, n_paths, LOSS_BATCH)):
        m = min(LOSS_BATCH, n_paths - lo)
        st, ac = bridge.paths(world, m, T, (bridge.HELDOUT_STREAM,), start=lo)
        enc = bridge.encode(world, lay, st, ac, bridge.HELDOUT_STREAM, batch=b)
        with torch.no_grad():
            pred, _, target = core(torch.from_numpy(sr.net_inputs(enc)), torch.from_numpy(enc['act']))
            tot.append(float(train.ens.masked_mse(pred, target, cols)))
    return float(np.mean(tot))


def main(argv=None):
    import torch
    from project7_retention import provenance
    from project7_retention.analysis import senses_retention as sr
    from project7_retention.analysis import symmetry_part1 as sp
    from project7_retention.training import bridge
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag', choices=er.TAGS, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--scores', default=str(Path.home() / 'symm/results/project7/senses_fig4_20261120/scores'))
    ap.add_argument('--cal-paths', type=int, default=1000)
    ap.add_argument('--T', type=int, default=1000)
    ap.add_argument('--loss-paths', type=int, default=200)
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args(argv)
    torch.set_num_threads(min(4, a.threads))
    out = Path(a.out) / 'restore'
    out.mkdir(parents=True, exist_ok=True)
    fo = out / f'{a.tag}_s{a.seed}.json'
    if fo.exists():
        raise FileExistsError(f'{fo} exists; a result is never overwritten')
    t0 = time.time()
    train_world, world, latent, orc = sr.world_of('S2', a.tag)
    train_world._tag = a.tag
    lay = bridge.layout(train_world)
    sc = json.loads((Path(a.scores) / f'S2_{a.tag}.json').read_text())
    sense = sc['oracle']['sense']
    rd = Path(sc['checkpoints'][str(a.seed)]).parent
    coreT, cfg = sp.load_network(rd, 'final')
    core0, _ = sp.load_network(rd, '0')
    cols = er.sense_columns(lay, sense)
    r0, d0 = er.analyse(core0, train_world, lay, sense, a.cal_paths, a.seed, a.T)       # d0 and the step-0 values
    d0 = d0.astype(np.float64)
    w0 = core0.rnn.cell.weight_ih.detach().double().numpy()[:, cols].T @ d0
    meta = cue_meta(train_world, lay, a.cal_paths, a.T)
    m_step0 = measure_along(core0, train_world, lay, meta, d0, a.T, a.seed)
    m_trained = measure_along(coreT, train_world, lay, meta, d0, a.T, a.seed)
    target_w, target_g = m_step0['write'], m_step0['gain1']
    c_in, ach_w, hist_in = calibrate(lambda c: measure_along(edited(coreT, cols, d0, w0, c_in=c), train_world, lay, meta, d0,
                                                             a.T, a.seed)['write'], target_w)
    c_rec, ach_g, hist_rec = calibrate(lambda c: measure_along(edited(coreT, cols, d0, w0, c_rec=c), train_world, lay, meta, d0,
                                                               a.T, a.seed)['gain1'], target_g)
    rng = np.random.default_rng([a.seed, er.TAGS.index(a.tag), 0x5E57])
    u = rng.standard_normal(len(d0)); u /= np.linalg.norm(u)
    wu = w0                                                       # same input pattern, so the same edit norm
    variants = {'trained': coreT, 'step0': core0,
                'a_input': edited(coreT, cols, d0, w0, c_in=c_in), 'b_recurrent': edited(coreT, cols, d0, w0, c_rec=c_rec),
                'c_both': edited(coreT, cols, d0, w0, c_in=c_in, c_rec=c_rec),
                'a_rand': edited(coreT, cols, u, wu, c_in=c_in), 'b_rand': edited(coreT, cols, u, wu, c_rec=c_rec),
                'c_rand': edited(coreT, cols, u, wu, c_in=c_in, c_rec=c_rec)}
    res = {}
    for nm, core in variants.items():
        res[nm] = dict(along_d0=measure_along(core, train_world, lay, meta, d0, a.T, a.seed),
                       loss=next_step_loss(core, train_world, lay, a.loss_paths, a.T))
    arr, Hd = sr.collect(train_world, world, latent, 'S2', variants)
    for nm in variants:
        s_ = sr.score_network(arr, Hd[nm], a.seed, sr.K_CLASSES['S2'])
        res[nm]['q'] = s_['at_scored']['q']
        res[nm]['score_at_scored'] = s_['at_scored']
    del Hd, arr
    doc = dict(tag=a.tag, seed=a.seed, sense=sense, checkpoint_dir=str(rd), sense_columns=len(cols),
               step0_erasure_row=r0, cos_u_d0=float(u @ d0), targets=dict(write=target_w, gain1=target_g),
               calibration=dict(c_in=c_in, achieved_write=ach_w, history_in=hist_in, c_rec=c_rec, achieved_gain1=ach_g,
                                history_rec=hist_rec),
               edit_norms=dict(input=float(abs(c_in) * np.linalg.norm(w0)), recurrent=float(abs(c_rec))),
               variants=res, seconds=round(time.time() - t0, 1),
               peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, script_sha256=jr._sha(__file__),
               manifest=provenance.manifest(vars(a)))
    with open(fo, 'x') as f:
        json.dump(jr._jsonable(doc), f, indent=1, default=str)
    print(json.dumps(jr._jsonable({nm: dict(q=v['q'], loss=v['loss'], **v['along_d0']) for nm, v in res.items()}
                                  | dict(c_in=c_in, c_rec=c_rec, targets=doc['targets'], peak_rss_mb=doc['peak_rss_mb'],
                                         seconds=doc['seconds'])), indent=0), flush=True)


if __name__ == '__main__':
    main()
