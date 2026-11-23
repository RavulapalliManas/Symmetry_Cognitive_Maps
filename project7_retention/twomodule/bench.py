"""Benchmark of the two-module closed loop: ms per update, split into collect, actor-critic step and
prediction step, for rooms_goal, regime 'separate', width 8, B 8, T 200, hidden 500, refractory 20.
bench_gpu.sh runs it with 1 process, then with up to 10 concurrent processes.

    python -m project7_retention.twomodule.bench run --seed 0 --procs 1 --csv OUT/p1_seed00.csv
    python -m project7_retention.twomodule.bench summarize --out OUT

`run` builds one System (train.py's System, no checkpoints), runs untimed updates for --warm
seconds, then times every update for --measure seconds (the GPU synchronised after each part) and
appends one CSV row per update, flushed, so a killed process keeps its rows. It also stops at
--deadline (unix seconds). A sidecar <csv>.json records the device, peak host memory and peak GPU
memory. `summarize` reads every CSV in OUT and writes OUT/summary.json: per-phase medians, the
throughput over the window all processes share, and a projection to 10 networks x 80,000 updates.
The projection is an estimate; it assumes the measured rate holds for 80,000 updates.

Peak memory per process: host about 1 GB (measured on cpu-angad's CPU), GPU recorded in the sidecar.
"""
from __future__ import annotations

import argparse
import csv
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch

from project5_symmetry.experiments.run_ensemble_sweep import _enable_tf32
from project7_retention.twomodule import train as tm

RATE = (0.40, 0.45)        # $ per GPU-hour quoted for the instance
MARGIN = 1.25
UPDATES = 80_000           # per network, train.py's default
NETWORKS = 10              # first experiment: widths 0 and 8 x 5 seeds
FIELDS = ['procs', 'seed', 'update', 'collect_ms', 'rl_step_ms', 'prediction_step_ms', 'total_ms', 'unix_end']


def run(a):
    dev = torch.device(a.device)
    args = tm.parser().parse_args(['--seed', str(a.seed), '--width', str(a.width), '--regime', 'separate',
                                   '--refractory', str(a.refractory), '--device', a.device, '--threads', '1',
                                   '--out', '/dev/null', '--no-ckpt'])
    _enable_tf32(dev)
    torch.set_num_threads(1)
    env, _ = tm.make_task(args)
    S = tm.System(args, env)
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == 'cuda' else (lambda: None)
    deadline = a.deadline or float('inf')
    t0, b = time.time(), 0
    while time.time() - t0 < a.warm and time.time() < deadline:
        b += 1
        S.update(b)
    sync()
    n = 0
    with open(a.csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        tm0 = time.time()
        while time.time() - tm0 < a.measure and time.time() < deadline:
            b += 1
            p0 = time.perf_counter()
            rec = S.collect(b)
            sync()
            p1 = time.perf_counter()
            S.rl_step(rec)
            sync()
            p2 = time.perf_counter()
            S.prediction_step(rec)
            sync()
            p3 = time.perf_counter()
            w.writerow([a.procs, a.seed, b] + [f'{1000 * x:.3f}' for x in (p1 - p0, p2 - p1, p3 - p2, p3 - p0)]
                       + [f'{time.time():.3f}'])
            f.flush()
            n += 1
    side = dict(seed=a.seed, procs=a.procs, device=str(dev), warm_updates=b - n, timed_updates=n,
                peak_host_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                gpu=torch.cuda.get_device_name(dev) if dev.type == 'cuda' else None,
                peak_gpu_mb=torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == 'cuda' else None)
    Path(a.csv + '.json').write_text(json.dumps(side, indent=1))
    print(json.dumps(side), flush=True)


def _phase(rows):
    """Medians and the shared-window throughput of one phase's rows (one list per process)."""
    rows = [r for r in rows if r]
    if not rows:
        return None
    allr = [x for r in rows for x in r]
    med = {k: float(np.median([float(x[k]) for x in allr])) for k in FIELDS[3:7]}
    starts = [float(r[0]['unix_end']) - float(r[0]['total_ms']) / 1000 for r in rows]
    ends = [float(r[-1]['unix_end']) for r in rows]
    lo, hi = max(starts), min(ends)
    done = sum(lo <= float(x['unix_end']) <= hi for x in allr)
    return dict(procs=len(rows), timed_updates=len(allr), median_ms=med,
                per_process_median_total_ms=[float(np.median([float(x['total_ms']) for x in r])) for r in rows],
                shared_window_s=hi - lo, updates_per_s_all_procs=done / (hi - lo) if hi > lo else None)


def summarize(a):
    out = Path(a.out)
    phases = {}
    for tag in ('p1', 'p10'):
        rows = [list(csv.DictReader(open(f))) for f in sorted(out.glob(f'{tag}_seed*.csv'))]
        phases[tag] = _phase(rows)
    proj = {}
    p1, p10 = phases['p1'], phases['p10']
    if p1:
        h = NETWORKS * UPDATES * p1['median_ms']['total_ms'] / 3.6e6
        proj['one_process_per_gpu_sequential'] = dict(gpu_hours=h, usd=[h * r for r in RATE],
                                                      usd_with_margin=[h * r * MARGIN for r in RATE])
    if p10 and p10['updates_per_s_all_procs']:
        h = NETWORKS * UPDATES / p10['updates_per_s_all_procs'] / 3600
        proj[f"{p10['procs']}_processes_per_gpu"] = dict(gpu_hours=h, usd=[h * r for r in RATE],
                                                         usd_with_margin=[h * r * MARGIN for r in RATE])
    side = {f.name: json.loads(f.read_text()) for f in sorted(out.glob('*.csv.json'))}
    env = (out / 'env.txt').read_text() if (out / 'env.txt').exists() else None
    s = dict(task='rooms_goal', regime='separate', width=8, batch=8, path_len=200, hidden=500, pfc_hidden=128,
             refractory=20, phases=phases, projection=proj, projection_basis=f'{NETWORKS} networks x {UPDATES} '
             f'updates at the measured rate; rates {RATE} $/h, margin {MARGIN}; an estimate', processes=side, env=env)
    (out / 'summary.json').write_text(json.dumps(s, indent=1))
    print(json.dumps(dict(phases=phases, projection=proj), indent=1))


def parser():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    r = sp.add_parser('run')
    r.add_argument('--seed', type=int, required=True)
    r.add_argument('--procs', type=int, required=True, help='processes in this phase (recorded)')
    r.add_argument('--csv', required=True)
    r.add_argument('--width', type=int, default=8)
    r.add_argument('--refractory', type=int, default=20)
    r.add_argument('--device', default='cuda')
    r.add_argument('--warm', type=float, default=45)
    r.add_argument('--measure', type=float, default=300)
    r.add_argument('--deadline', type=float, default=0, help='unix seconds; stop warming or timing at this time')
    s = sp.add_parser('summarize')
    s.add_argument('--out', required=True)
    return ap


if __name__ == '__main__':
    a = parser().parse_args()
    (run if a.cmd == 'run' else summarize)(a)
