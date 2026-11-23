#!/usr/bin/env python3
"""Q3 of the weights brief (21 November 2026), exploratory: the weight change that accompanies erasure in S2 at
L = 8 (trained networks keep less of last_room at the prediction step than their step-0 networks). For each
world (odour, touch, vision), seed and network (step 0 = the run's ckpt_0.pt, trained = ckpt_final.pt):

  anchors   prediction steps (senses_retention.scored_mask, S2: timer = payoff lag) of held-out paths with
            oracle lag_discriminating l >= 1 on last_room; cue step c = t - l.
  d         unit class-mean difference of the hidden state at the cue steps (label 1 minus label 0), the
            distinction where it is written; norm |Delta_c|.
  write     the input's effect on the state at the cue, through the cell: w = mean over anchors of
            dF/dx(x_c, h_{c-1}) (x_c(1) - x_c(0)) with x_c(1) - x_c(0) the class-mean difference of the inputs at the
            cue steps; reported |w| and d^T w (the drive into the retained direction), and the sense-column weights
            |d^T W_ih[:, sense]| (W_ih alone, before LayerNorm).
  gain      linearised: mean over anchors of d^T G d, G = J_t ... J_{c+1} (jacobian_retention.propagate); per step
            (geometric mean over the lag); and the mean one-step d^T J d at the cue-to-scored steps.
  survive   empirical: d^T Delta_t / |Delta_c|, Delta_t the class-mean difference at the scored steps.
  sep       class separation along d at the scored steps in pooled-SD units (d' of the projection).
Per (world, seed): step 0, trained and trained minus step 0; per world: 95% t-interval over seeds.

Held-out paths: 1,000 paths of 1,000 steps (S2's scoring used 2,000 x 1,000; a first pass with 300 x 200 gave 17
anchors per network and is superseded). Two passes regenerate each chunk (anchors and class means, then the Jacobian
products along d), so no chunk's states are kept.
Peak memory: one network at a time; one chunk of 50 paths x 1,000 steps x 500 x 4 B = 100 MB of states, the inputs
(50 x 1,000 x 160 x 4 B = 32 MB) and the oracle filter on the chunk (beliefs 50 x N x 8 B per step, N = 2,068,
outputs 50 x 1,001 x 8 B per array); kept per anchor four vectors (about 600 x 4 x 500 x 4 B = 5 MB); torch
350 MB. Bound 1.0 GB.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

TAGS = ('s2_odour_L8', 's2_touch_L8', 's2_vision_L8')
CHUNK = 50


def sense_columns(lay, sense):
    """Input columns (into W_ih, obs first then act) of the named sense channel."""
    off = 0
    for col in lay.obs:
        if col.name == sense:
            return list(range(off, off + col.width))
        off += col.width
    raise KeyError(sense)


def input_jvp(step, x, h, v):
    """Row-wise dF/dx(x_i, h_i) v_i."""
    import torch
    with torch.no_grad():
        return torch.func.jvp(lambda xx: step(xx, h), (x,), (v,))[1]


def analyse(core, world, lay, sense, n_paths, seed, T=1000):
    import torch
    from project7_retention.analysis import causal_geometry as cg
    from project7_retention.analysis import senses_retention as sr
    from project7_retention.analysis.weights import jacobian_retention as jr
    from project7_retention.pomdp import oracle
    from project7_retention.pomdp.calibrate import WALK
    from project7_retention.pomdp.lagged import chunk_for
    from project7_retention.training import bridge
    step, _ = cg.prnn_functions(core)
    H = core.rnn.cell.hidden_size
    lat = world.latents['last_room']
    def chunks():
        """Per chunk: forward states, inputs, initial state and the anchors (i, t, lag, label); the same draws on every
        pass (a pass regenerates the chunk instead of keeping its states)."""
        gen = torch.Generator().manual_seed(seed)
        for b, lo in enumerate(range(0, n_paths, CHUNK)):
            m = min(CHUNK, n_paths - lo)
            st, ac = bridge.paths(world, m, T, (bridge.HELDOUT_STREAM,), start=lo)
            obs = world.observe(st, ac, bridge.HELDOUT_STREAM, batch=b)
            enc = bridge.encode(world, lay, st, ac, bridge.HELDOUT_STREAM, batch=b)
            res = oracle.run(world, WALK, st, obs, latents=['last_room'], ks=(1,), chunk=chunk_for(world.N))
            sc = sr.scored_mask('S2', world, 'last_room', res, st, T - 5)
            lagd = res['last_room']['lag_discriminating'][:, :T - 5]
            X = torch.cat([torch.from_numpy(sr.net_inputs(enc)[:, :T]), torch.from_numpy(enc['act'][:, :T])], 2)
            h0 = torch.rand(m, H, generator=gen) * float(core.rnn.hidden_init_sigma)
            with torch.no_grad():
                Hc = core._forward_main_trajectory(X[..., :lay.obs_dim], X[..., lay.obs_dim:], state=h0)
            i, t = np.nonzero(sc & (lagd >= 1))
            l_ = lagd[i, t].astype(int)
            ok = t - l_ >= 1
            i, t, l_ = i[ok], t[ok], l_[ok]
            del res, obs, enc
            yield Hc, X, h0, i, t, l_, lat.label[st[i, t]]

    kept = dict(hc=[], ht=[], xc=[], hcm1=[], lab=[], lag=[])
    for Hc, X, h0, i, t, l_, lab in chunks():
        c = t - l_
        kept['hc'].append(Hc[i, c].numpy()); kept['ht'].append(Hc[i, t].numpy()); kept['xc'].append(X[i, c].numpy())
        kept['hcm1'].append(Hc[i, c - 1].numpy()); kept['lab'].append(lab); kept['lag'].append(l_)
        del Hc, X
    arr = {k: np.concatenate(v) for k, v in kept.items()}
    y = arr['lab']
    if set(np.unique(y)) != {0, 1}:
        raise SystemExit(f'last_room labels at the scored steps: {np.unique(y)}')
    dc = arr['hc'][y == 1].mean(0) - arr['hc'][y == 0].mean(0)
    dt = arr['ht'][y == 1].mean(0) - arr['ht'][y == 0].mean(0)
    d = dc / np.linalg.norm(dc)
    dx = arr['xc'][y == 1].mean(0) - arr['xc'][y == 0].mean(0)
    dT = torch.from_numpy(d.astype(np.float32))
    # write: the cell's response at the cue to the class difference of the inputs
    w = input_jvp(step, torch.from_numpy(arr['xc']), torch.from_numpy(arr['hcm1']),
                  torch.from_numpy(np.broadcast_to(dx, arr['xc'].shape).copy())).numpy().mean(0)
    cols = sense_columns(lay, sense)
    Wih = core.rnn.cell.weight_ih.detach().double().numpy()
    # gain: Jacobian products cue -> scored step along d
    g, g1 = [], []
    for Hc, X, h0, i, t, l_, _ in chunks():                       # second pass, same draws
        if not len(i):
            continue
        M, _ = jr.propagate(step, Hc, X, h0, i, t, l_, dT[:, None])
        g.append(M[:, 0, 0])
        M1, _ = jr.propagate(step, Hc, X, h0, i, t - l_ + 1, np.ones(len(i), int), dT[:, None])
        g1.append(M1[:, 0, 0])
    g, g1 = np.concatenate(g), np.concatenate(g1)
    lag = arr['lag']
    proj_t = arr['ht'] @ d
    sd = np.sqrt(0.5 * (proj_t[y == 1].var() + proj_t[y == 0].var()))
    pc = arr['hc'] @ d
    sdc = np.sqrt(0.5 * (pc[y == 1].var() + pc[y == 0].var()))
    return dict(n_anchors=int(len(y)), n_class1=int((y == 1).sum()), lag_median=float(np.median(lag)),
                lag_min=int(lag.min()), lag_max=int(lag.max()),
                Delta_cue=float(np.linalg.norm(dc)), sep_cue=float((pc[y == 1].mean() - pc[y == 0].mean()) / sdc),
                write_norm=float(np.linalg.norm(w)), write_on_d=float(d @ w), write_cos=float(d @ w / np.linalg.norm(w)),
                dx_norm=float(np.linalg.norm(dx)), Wih_sense_on_d=float(np.linalg.norm(d @ Wih[:, cols])),
                Wih_sense_norm=float(np.linalg.norm(Wih[:, cols])),
                gain_lag=float(np.mean(g)), gain_per_step=float(np.mean(np.sign(g) * np.abs(g) ** (1 / lag))),
                gain_one_step_first=float(np.mean(g1)),
                survive=float(d @ dt / np.linalg.norm(dc)), sep_scored=float((proj_t[y == 1].mean() - proj_t[y == 0].mean()) / sd),
                W_hh_quadratic=float(d @ core.rnn.cell.weight_hh.detach().double().numpy() @ d)), d


def stage_s2(a):
    import torch
    from project7_retention import provenance
    from project7_retention.analysis import senses_retention as sr
    from project7_retention.analysis import symmetry_part1 as sp
    from project7_retention.training import bridge
    torch.set_num_threads(min(4, a.threads))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f'q3_{a.tag}.jsonl'
    if f.exists():
        raise FileExistsError(f'{f} exists; a result is never overwritten')
    t0 = time.time()
    train_world, world, latent, orc = sr.world_of('S2', a.tag)
    lay = bridge.layout(train_world)
    sense = orc.get('sense') or json.loads(Path(a.scores).joinpath(f'S2_{a.tag}.json').read_text())['oracle']['sense']
    ck = json.loads((Path(a.scores) / f'S2_{a.tag}.json').read_text())['checkpoints']
    rows = []
    for s, path in sorted(ck.items()):
        rd = Path(path).parent
        ds = {}
        for tag, step in (('step0', '0'), ('trained', 'final')):
            core, cfg = sp.load_network(rd, step)
            if cfg['spec_hash'] != train_world.spec_hash():
                raise SystemExit('checkpoint of another world')
            r, ds[tag] = analyse(core, train_world, lay, sense, a.n_paths, int(s), a.T)
            rows.append(dict(tag=a.tag, sense=sense, seed=int(s), net=tag, checkpoint=str(rd / f'ckpt_{step}.pt'), **r))
            del core
        cos = float(abs(ds['step0'] @ ds['trained']))
        for r in rows[-2:]:
            r['cos_d_step0_trained'] = cos
        (out / f'HEARTBEAT_q3_{a.tag}').write_text(f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} seed {s}\n')
    with open(f, 'x') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')
    (out / f'q3_{a.tag}.json').open('x').write(json.dumps(dict(
        seconds=round(time.time() - t0, 1), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), manifest=provenance.manifest(vars(a))),
        indent=1, default=str))
    for r in rows:
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != 'checkpoint'}), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=('s2',))
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag', choices=TAGS, required=True)
    ap.add_argument('--scores', default=str(Path.home() / 'symm/results/project7/senses_fig4_20261120/scores'))
    ap.add_argument('--n-paths', type=int, default=1000)
    ap.add_argument('--T', type=int, default=1000)
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args(argv)
    stage_s2(a)


if __name__ == '__main__':
    main()
