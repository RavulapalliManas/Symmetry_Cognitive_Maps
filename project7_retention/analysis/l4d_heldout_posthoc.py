#!/usr/bin/env python3
"""Post hoc held-out prediction loss of a trained network, as train.py's HeldOut.loss computes it for fixed-data
runs (parent decision, 21 November 2026; L4d_amendment2): the 1,000 paths of bridge.heldout_paths(world, 1000, 200),
encoded once with bridge.encode_paths(..., HELDOUT_STREAM, ids 0..999, report None); torch.manual_seed(HELDOUT_STREAM);
chunks of B = 8 paths; draw_noise(S = 1, ...) (initial state, main and rollout noise, anchors) per chunk; the network
in train mode (dropout 0.15); the prediction loss alone (ensemble.masked_mse, no loss mask), weighted by chunk size.

Differences from the logged value that this script cannot remove: train.py draws on the training device (CUDA)
with the whole ensemble at once (vmap, randomness 'different', S networks); this script draws on the CPU for one
network. The paths and encodings are identical; the dropout, noise and anchor draws are not. reproduce therefore
also reports the spread of the post hoc loss over --spread other seeds, so a difference can be read against it.

Online Delta (L4d_amendment2): both online arms, the forced L4d networks (online_w1) and the folded L4 networks
(online_w0), are measured with this procedure on the CPU, each as the mean over the fixed noise seeds 1-10
(POSTHOC_SEEDS), at the final checkpoint; Delta_online = mean(forced) - mean(folded), same world and seed. The
store arms keep their logged values (T1-T3 unchanged). Calibration, not a gate: for each online forced network
the logged value is reported next to the post hoc value at HELDOUT_STREAM and the 10-seed mean and spread.

    python project7_retention/analysis/l4d_heldout_posthoc.py online --root <L4d staged root> --out <root>/posthoc_online.json
    python project7_retention/analysis/l4d_heldout_posthoc.py reproduce --run <one L4d run dir> --spread 10 --out <json>
Peak memory: the encoded held-out paths of one world (1,000 x 201 x 147 B = 30 MB) and one network; under 1 GB.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

N_HELDOUT = 1000
PATH_LEN = 200
B = 8
ANCHORS = 32
POSTHOC_SEEDS = tuple(range(1, 11))


def world_of(cfg):
    from project7_retention.analysis import retention_l4 as L
    tag = L.world_tags_by_hash().get(cfg['spec_hash'])
    if tag is None:
        raise SystemExit(f'world {cfg["spec_hash"]} is not registered')
    w, _ = L.heldout_world(tag)
    if w.spec_hash() != cfg['spec_hash']:
        raise SystemExit('rebuilt world differs from the run config')
    return tag, w


def encoded(world):
    from project7_retention.training import bridge
    lay = bridge.layout(world)
    st, ac = bridge.heldout_paths(world, N_HELDOUT, PATH_LEN)
    return bridge.encode_paths(world, lay, st, ac, bridge.HELDOUT_STREAM, np.arange(N_HELDOUT), None)


def heldout_loss(run_dir, enc, seed=None, step='final'):
    """Mean prediction loss over the held-out paths of one network, train mode, draws from `seed` (default
    HELDOUT_STREAM)."""
    import torch
    from torch import nn
    from project5_symmetry.training import ensemble as ens
    from project7_retention.analysis.symmetry_part1 import load_network
    from project7_retention.training import bridge, train
    from project7_retention.training.sampler import to_device
    core, cfg = load_network(Path(run_dir), step)
    net = train.r3.R3Net(core, nn.Linear(int(cfg["hidden"]), 2))
    net.train()
    k, H = int(cfg['k']), int(cfg['hidden'])
    tot = 0.0
    with torch.no_grad():
        torch.manual_seed(bridge.HELDOUT_STREAM if seed is None else int(seed))
        for lo in range(0, N_HELDOUT, B):
            part = {kk: v[lo:lo + B] if isinstance(v, np.ndarray) else v for kk, v in enc.items()}
            obs, act, _ = to_device([part], 'cpu')
            nb = act.shape[1]
            state, nm, nr, aidx = train.draw_noise(1, nb, act.shape[2], ANCHORS, k, H, torch.device('cpu'))
            pred, target, _ = net(obs[0], act[0], aidx, state[0], nm[0], nr[0])
            tot += float(ens.masked_mse(pred, target, None)) * nb
    return tot / N_HELDOUT, cfg


def logged_final(run_dir):
    d = json.loads((Path(run_dir) / 'training_log.json').read_text())
    return d['heldout_steps'][-1], d['heldout_loss'][-1]


def reproduce(a):
    import torch
    torch.set_num_threads(a.threads)
    run = Path(a.run).expanduser()
    cfg = json.loads((run / 'config.json').read_text())
    tag, world = world_of(cfg)
    enc = encoded(world)
    t0 = time.time()
    post, _ = heldout_loss(run, enc)
    at, logged = logged_final(run)
    spread = [heldout_loss(run, enc, seed=s)[0] for s in range(1, a.spread + 1)]
    out = dict(run=str(run), world=tag, seed=cfg['seed'], logged_step=at, logged=logged, posthoc=post,
               abs_diff=abs(post - logged), rel_diff=abs(post - logged) / abs(logged),
               float_tolerance=1e-6, reproduces=bool(abs(post - logged) <= 1e-6 * max(1.0, abs(logged))),
               spread_seeds=list(range(1, a.spread + 1)), spread=spread,
               spread_sd=float(np.std(spread, ddof=1)) if len(spread) > 1 else np.nan,
               logged_within_spread_range=bool(min(spread + [post]) <= logged <= max(spread + [post])),
               seconds=round(time.time() - t0, 1))
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


def posthoc_network(run, enc, calibrate=False):
    """Post hoc held-out losses of one network over POSTHOC_SEEDS, their mean and standard deviation; with calibrate,
    also the loss at HELDOUT_STREAM and the logged value."""
    losses = [heldout_loss(run, enc, seed=s)[0] for s in POSTHOC_SEEDS]
    out = dict(seeds=list(POSTHOC_SEEDS), losses=losses, mean=float(np.mean(losses)), sd=float(np.std(losses, ddof=1)))
    if calibrate:
        at, logged = logged_final(run)
        out |= dict(heldout_stream_loss=heldout_loss(run, enc)[0], logged_step=at, logged=logged,
                    logged_minus_mean=logged - out['mean'])
    return out


def online(a):
    """Both online arms of a staged L4d root (runs_online_w0: L4 folded; runs_online_w1: L4d forced)."""
    import torch
    torch.set_num_threads(a.threads)
    out = Path(a.out).expanduser()
    if out.exists():
        raise FileExistsError(out)
    root = Path(a.root).expanduser()
    rows, encs = [], {}
    for arm in ('online_w0', 'online_w1'):
        for cfgf in sorted((root / f'runs_{arm}').glob('*/seed_*/config.json')):
            cfg = json.loads(cfgf.read_text())
            tag, world = world_of(cfg)
            if tag not in encs:
                encs[tag] = encoded(world)
            t0 = time.time()
            r = posthoc_network(cfgf.parent, encs[tag], calibrate=(arm == 'online_w1'))
            rows.append(dict(arm=arm, run=str(cfgf.parent.resolve()), world=tag, seed=int(cfg['seed']),
                             seconds=round(time.time() - t0, 1)) | r)
            print({k: v for k, v in rows[-1].items() if k not in ('losses',)}, flush=True)
    out.write_text(json.dumps(dict(rows=rows, posthoc_seeds=list(POSTHOC_SEEDS), n_heldout=N_HELDOUT, chunk=B,
                                   method='l4d_heldout_posthoc.heldout_loss on the CPU, train mode, final checkpoint',
                                   registration='predictions/L4d_amendment2.json'), indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('reproduce', 'online'))
    ap.add_argument('--run')
    ap.add_argument('--root')
    ap.add_argument('--spread', type=int, default=10)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    dict(reproduce=reproduce, online=online)[a.mode](a)


if __name__ == '__main__':
    main()
