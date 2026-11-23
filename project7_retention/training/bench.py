#!/usr/bin/env python3
"""Packing benchmark on one GPU: P concurrent training processes of S networks each.

    python -m project7_retention.training.bench --tag rooms_translation --S 16 --procs 3 --out DIR [train options]

Process i + 1 starts once process i has run --lead seconds past its warm-up (STEADY steps after its
first, compiled step), so one launch measures 1, 2, ..., P concurrent processes. Every process
writes "step unix_time" after each synchronised step (train.py --step-times) and its losses
(--loss-log, every 10 steps). nvidia-smi is sampled every 0.5 s.

Window of level k: from the warm-up end of process k to the first step of process k + 1 (the last
level: --steady seconds). In it, process i made n_i steps: its rate is n_i / length (updates per
second per network), and the level's throughput is S x sum_i rate_i network-updates per second.
GPU utilisation is the mean of the nvidia-smi samples in the window, memory the largest sample
(all processes). summary.json holds every number; nothing is written outside --out.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

STEADY = 30          # steps after the first one excluded as warm-up (recompiles, allocator growth)


def read_times(path):
    out = []
    if Path(path).exists():
        for line in open(path):
            p = line.split()
            if len(p) == 2:
                out.append((int(p[0]), float(p[1])))
    return out


def smi_loop(path, stop):
    with open(path, 'w', buffering=1) as f:
        while not stop.is_set():
            r = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used',
                                '--format=csv,noheader,nounits'], capture_output=True, text=True)
            f.write(f'{time.time():.3f} {r.stdout.strip().replace(",", "")}\n')
            stop.wait(0.5)


def summarise(out, P, S):
    times = [read_times(out / f'p{i}.times') for i in range(1, P + 1)]
    smi = [tuple(map(float, l.split())) for l in open(out / 'smi.txt') if len(l.split()) == 3]
    first = [t[0][1] if t else None for t in times]
    warm = [t[STEADY][1] if len(t) > STEADY else None for t in times]
    end = max(t[-1][1] for t in times if t)
    levels = []
    for k in range(1, P + 1):
        if warm[k - 1] is None:
            levels.append(dict(procs=k, error='process did not reach steady state (see its log)'))
            break
        lo = warm[k - 1]
        hi = first[k] if k < P and first[k] is not None else end
        if k < P and first[k] is None:
            hi = end
        rates = []
        for i in range(k):
            n = sum(1 for _, x in times[i] if lo < x <= hi)
            rates.append(n / (hi - lo))
        win = [s for s in smi if lo <= s[0] <= hi]
        levels.append(dict(procs=k, window_s=round(hi - lo, 1), steps=[sum(1 for _, x in times[i] if lo < x <= hi)
                                                                         for i in range(k)],
                           updates_per_s_per_network=[round(r, 3) for r in rates],
                           network_updates_per_s=round(S * sum(rates), 2),
                           network_updates_per_h=round(3600 * S * sum(rates)),
                           gpu_util_mean=round(sum(s[1] for s in win) / len(win), 1) if win else None,
                           gpu_mem_max_mib=max(s[2] for s in win) if win else None, n_smi=len(win)))
    peaks = []
    for i in range(1, P + 1):
        log = (out / f'p{i}.log').read_text() if (out / f'p{i}.log').exists() else ''
        line = [l for l in log.splitlines() if l.startswith('first step')]
        peaks.append(dict(first_step_line=line[0] if line else None, error='Traceback' in log))
    return dict(S=S, procs=P, levels=levels, processes=peaks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--S', type=int, required=True)
    ap.add_argument('--procs', type=int, default=3)
    ap.add_argument('--out', required=True)
    ap.add_argument('--lead', type=float, default=60.0)
    ap.add_argument('--steady', type=float, default=120.0)
    ap.add_argument('--timeout', type=float, default=3600.0, help='per process, to reach steady state')
    a, rest = ap.parse_known_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'command.json').write_text(json.dumps(dict(argv=sys.argv, start=time.time())))
    stop = threading.Event()
    th = threading.Thread(target=smi_loop, args=(out / 'smi.txt', stop), daemon=True)
    th.start()
    procs = []
    try:
        for i in range(1, a.procs + 1):
            cmd = [sys.executable, '-m', 'project7_retention.training.train', '--nets', f'{a.tag}:0-{a.S - 1}',
                   '--out', str(out / f'p{i}_run'), '--no-ckpt', '--n-steps', '10000000', '--device', 'cuda',
                   '--step-times', str(out / f'p{i}.times'), '--log-every', '10',
                   '--loss-log', str(out / f'p{i}.loss.json'), *rest]
            t_launch = time.time()
            procs.append(subprocess.Popen(cmd, stdout=open(out / f'p{i}.log', 'w'), stderr=subprocess.STDOUT,
                                          start_new_session=True))
            (out / f'p{i}.launch').write_text(f'{t_launch:.3f}\n')
            wait = a.lead if i < a.procs else a.steady
            while True:
                t = read_times(out / f'p{i}.times')
                if procs[-1].poll() is not None:
                    raise RuntimeError(f'process {i} exited with {procs[-1].returncode}; see p{i}.log')
                if len(t) > STEADY and time.time() - t[STEADY][1] >= wait:
                    break
                if time.time() - t_launch > a.timeout:
                    raise TimeoutError(f'process {i} did not reach steady state in {a.timeout} s')
                time.sleep(2)
    except Exception as e:                      # noqa: BLE001 -- record and summarise what ran
        (out / 'error.txt').write_text(repr(e))
    finally:
        for p in procs:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGINT)
        time.sleep(3)
        for p in procs:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
        stop.set()
        th.join()
    launches = [float((out / f'p{i}.launch').read_text()) if (out / f'p{i}.launch').exists() else None
                for i in range(1, a.procs + 1)]
    s = summarise(out, len(procs), a.S)
    for i, (pr, t0) in enumerate(zip(s['processes'], launches)):
        times = read_times(out / f'p{i + 1}.times')
        pr['launch_to_first_step_s'] = round(times[0][1] - t0, 1) if times and t0 else None
    (out / 'summary.json').write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == '__main__':
    main()
