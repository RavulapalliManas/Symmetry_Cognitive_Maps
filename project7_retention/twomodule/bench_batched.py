"""Benchmark of the batched closed loop (batched.py): ms per update and per network-update, split
into collect, actor-critic step and prediction step, for rooms_goal, regime 'separate', width 8,
B 8, T 200, hidden 500, refractory 20, at S networks per process. bench_gpu_batched.sh runs one
process per S in PHASES (default 1, 5, 10). bench.py (the first benchmark, S = 1 System) is kept
unchanged as the source of its result.

    python -m project7_retention.twomodule.bench_batched run --seeds 0-9 --csv OUT/s10.csv
    python -m project7_retention.twomodule.bench_batched summarize --out OUT

`run` warms up for --warm seconds, then times every update for --measure seconds (the GPU
synchronised after each part) and appends one CSV row per update, flushed; it also stops at
--deadline (unix seconds). A sidecar <csv>.json records the device, peak host and GPU memory.
`summarize` writes OUT/summary.json: per-S medians and a projection to 10 networks x 80,000
updates at $0.40-0.45 per hour plus 25%, for one process holding S networks (10 / S processes in
sequence). The projection is an estimate; it assumes the measured rate holds for 80,000 updates.

Peak memory of one process: host about 1 GB plus about 0.1 GB per network; GPU recorded.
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
import torch

from project5_symmetry.experiments.run_ensemble_sweep import _enable_tf32
from project7_retention.twomodule import batched as bt
from project7_retention.twomodule import train as tm

RATE = (0.40, 0.45)
MARGIN = 1.25
UPDATES = 80_000
NETWORKS = 10
FIELDS = ['S', 'update', 'collect_ms', 'rl_step_ms', 'prediction_step_ms', 'total_ms', 'per_network_ms', 'unix_end']


def run(a):
    dev = torch.device(a.device)
    args = bt.parser().parse_args(['--seeds', a.seeds, '--width', str(a.width), '--regime', 'separate',
                                   '--refractory', str(a.refractory), '--device', a.device, '--threads',
                                   str(a.threads), '--out', '/dev/null', '--no-ckpt'])
    _enable_tf32(dev)
    torch.set_num_threads(a.threads)
    seeds = bt.parse_seeds(a.seeds)
    args.seed = seeds[0]
    env, _ = tm.make_task(args)
    E = bt.Ensemble(args, env, seeds)
    S = len(seeds)
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == 'cuda' else (lambda: None)
    deadline = a.deadline or float('inf')
    t0, b = time.time(), 0
    while (time.time() - t0 < a.warm or b < 2) and time.time() < deadline:
        b += 1
        E.update(b)
    sync()
    n = 0
    with open(a.csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        tm0 = time.time()
        while time.time() - tm0 < a.measure and time.time() < deadline:
            b += 1
            p0 = time.perf_counter()
            rec = E.collect(b)
            sync()
            p1 = time.perf_counter()
            E.rl_step(rec)
            sync()
            p2 = time.perf_counter()
            E.prediction_step(rec)
            sync()
            p3 = time.perf_counter()
            w.writerow([S, b] + [f'{1000 * x:.3f}' for x in (p1 - p0, p2 - p1, p3 - p2, p3 - p0, (p3 - p0) / S)]
                       + [f'{time.time():.3f}'])
            f.flush()
            n += 1
    side = dict(S=S, seeds=seeds, device=str(dev), threads=a.threads, warm_updates=b - n, timed_updates=n,
                peak_host_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                gpu=torch.cuda.get_device_name(dev) if dev.type == 'cuda' else None,
                peak_gpu_mb=torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == 'cuda' else None)
    Path(a.csv + '.json').write_text(json.dumps(side, indent=1))
    print(json.dumps(side), flush=True)


def summarize(a):
    out = Path(a.out)
    phases, proj = {}, {}
    for f in sorted(out.glob('s*.csv'), key=lambda p: int(p.stem[1:])):
        rows = list(csv.DictReader(open(f)))
        if not rows:
            continue
        S = int(rows[0]['S'])
        med = {k: float(np.median([float(r[k]) for r in rows])) for k in FIELDS[2:7]}
        phases[f'S{S}'] = dict(S=S, timed_updates=len(rows), median_ms=med)
        h = math.ceil(NETWORKS / S) * UPDATES * med['total_ms'] / 3.6e6
        proj[f'S{S}'] = dict(processes_in_sequence=math.ceil(NETWORKS / S), gpu_hours=h, usd=[h * r for r in RATE],
                             usd_with_margin=[h * r * MARGIN for r in RATE])
    side = {f.name: json.loads(f.read_text()) for f in sorted(out.glob('*.csv.json'))}
    env = (out / 'env.txt').read_text() if (out / 'env.txt').exists() else None
    s = dict(runner='batched', task='rooms_goal', regime='separate', width=8, batch=8, path_len=200, hidden=500,
             pfc_hidden=128, refractory=20, phases=phases, projection=proj,
             projection_basis=f'{NETWORKS} networks x {UPDATES} updates at the measured median rate, one process '
                              f'of S networks at a time; rates {RATE} $/h, margin {MARGIN}; an estimate',
             processes=side, env=env)
    (out / 'summary.json').write_text(json.dumps(s, indent=1))
    print(json.dumps(dict(phases=phases, projection=proj), indent=1))


def parser():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    r = sp.add_parser('run')
    r.add_argument('--seeds', required=True, help='lo-hi: S = hi - lo + 1 networks in this process')
    r.add_argument('--csv', required=True)
    r.add_argument('--width', type=int, default=8)
    r.add_argument('--refractory', type=int, default=20)
    r.add_argument('--device', default='cuda')
    r.add_argument('--threads', type=int, default=1)
    r.add_argument('--warm', type=float, default=45)
    r.add_argument('--measure', type=float, default=180)
    r.add_argument('--deadline', type=float, default=0, help='unix seconds; stop warming or timing at this time')
    s = sp.add_parser('summarize')
    s.add_argument('--out', required=True)
    return ap


if __name__ == '__main__':
    a = parser().parse_args()
    (run if a.cmd == 'run' else summarize)(a)
