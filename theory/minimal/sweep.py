"""Simulation sweep for L5. Trains one linear RNN per (cell, seed) and writes one .npz per ensemble.

Usage (cpu-angad, from ~/symm/repo, 4 threads, nice 19):
    python -m theory.minimal.sweep --grid reduced --init aligned --out RESULTS_DIR
Each output directory gets cells.csv (one row per network), ens_<k>.npz and manifest.json.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import platform
import socket
import sys
from pathlib import Path

import numpy as np

from theory.minimal import rnn
from theory.minimal.process import Process

V_ALL = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
D_ALL = (0, 1, 2, 3, 4, 6, 8)
DP_ALL = (0.5, 1.0, 2.0, 4.0)
SIG_ALL = (0.0, 0.1, 0.2, 0.4)
DP_FIX, SIG_FIX = 2.0, 0.2          # the (v, D) phase-diagram slice


def grid(name):
    """List of (v, D, dprime, sigma)."""
    if name == 'full':
        return [(v, D, dp, sg) for v in V_ALL for D in D_ALL for dp in DP_ALL for sg in SIG_ALL]
    if name == 'reduced':
        cells = [(v, D, DP_FIX, SIG_FIX) for v in V_ALL for D in (0, 1, 2, 3, 4)]
        cells += [(1.0, D, dp, sg) for D in (0, 1, 2) for dp in DP_ALL for sg in SIG_ALL]
        return sorted(set(cells))
    if name == 'no_w_input':  # diagnostic: aligned departure without the payoff fed back as input
        return [(v, D, DP_FIX, SIG_FIX) for v in (1.0, 2.0, 4.0) for D in (1, 2)]
    if name == 'limits':     # D = 0 with W_h trained or frozen is run by the caller with --freeze-wh
        return [(v, 0, DP_FIX, sg) for v in (0.0, 0.5, 1.0, 2.0) for sg in (0.0, 0.2)]
    raise ValueError(name)


def learning_rate(p: Process, base=0.02):
    """Per-network step size: lr * 2 s <= 0.02 keeps discrete steps close to gradient flow."""
    return min(base, 0.01 / p.s) if p.s > 0 else base


def manifest(args):
    here = Path(__file__).resolve().parent
    files = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(here.glob('*.py'))}
    import torch
    return dict(args=args, files=files, host=socket.gethostname(), python=platform.python_version(),
                numpy=np.__version__, torch=torch.__version__, argv=sys.argv,
                utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--grid', default='reduced')
    ap.add_argument('--init', default='aligned', choices=['aligned', 'random'])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--steps', type=int, default=100000)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--hidden', type=int, default=16)
    ap.add_argument('--scale', type=float, default=0.1)
    ap.add_argument('--log-every', type=int, default=5)
    ap.add_argument('--kernel-every', type=int, default=500)
    ap.add_argument('--ens-size', type=int, default=240)
    ap.add_argument('--freeze-wh', action='store_true')
    ap.add_argument('--no-w-input', action='store_true')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)          # never overwrite a run directory
    (out / 'manifest.json').write_text(json.dumps(manifest(vars(args)), indent=1))

    rows = [dict(v=v, D=D, dprime=dp, sigma=sg, seed=sd) for sd in args.seeds
            for (v, D, dp, sg) in grid(args.grid)]
    for k0 in range(0, len(rows), args.ens_size):
        k = k0 // args.ens_size
        part = rows[k0:k0 + args.ens_size]
        procs = [Process(r['v'], r['D'], r['dprime'], r['sigma'], w_input=not args.no_w_input) for r in part]
        lr = [learning_rate(p) for p in procs]
        # one generator seed per ensemble; the network seed column records (ensemble, member)
        res = rnn.train(procs, n_hidden=args.hidden, scale=args.scale, init=args.init, lr=lr,
                        steps=args.steps, batch=args.batch, log_every=args.log_every,
                        kernel_every=args.kernel_every, seed=1000 * k + 7, freeze_wh=args.freeze_wh)
        acc0 = rnn.probe_decodability(*res['weights_init'], procs)
        acc1 = rnn.probe_decodability(*res['weights'], procs)
        np.savez_compressed(out / f'ens_{k}.npz', t=res['t'].astype(np.float32), gain=res['gain'],
                            loss=res['loss'], mode=res['mode'], kern=res['kern'],
                            t_kern=res['t_kern'].astype(np.float32), lr=res['lr'],
                            probe_init=acc0, probe_final=acc1)
        for j, r in enumerate(part):
            r.update(ensemble=k, member=j, lr=lr[j], init=args.init, freeze_wh=args.freeze_wh,
                     w_input=not args.no_w_input)
        print(f'ensemble {k} done: {len(part)} networks', flush=True)
    with open(out / 'cells.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    (out / 'DONE').write_text(datetime.datetime.now(datetime.timezone.utc).isoformat())


if __name__ == '__main__':
    main()
