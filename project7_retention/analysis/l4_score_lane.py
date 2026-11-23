#!/usr/bin/env python3
"""Run the score jobs that `retention_l4.py drive` would run, without its final `analyze`, under the cpu-angad rules
(at most --jobs at once; no new job while the 1-minute load average is above --max-load, rechecked every 60 s; each
job through guarded_run.sh: 1,900 MB cgroup cap, success only with exit 0, no signal and the score file present).
Use: score the networks of a set that have landed, then run the registered `drive` command once every planned
network is scored; drive skips every score file that exists and runs `analyze`. The job list is built with
retention_l4's own functions (drive_runs, count_score_jobs) and the same argument lists as stage_drive, so each
job is the command drive would issue. Written 22 November 2026 for cohort A figure 3 (parent instruction: score
complete worlds now, analyze only when every planned network is scored).

    count mode (L4 sections 1-9):  --runs R --out O --count-table CSV --cache-root C --window --max-ckpts 10
    path mode (L4x section 10):    --runs R --out O --pilot-paths 20000 --chunk 100 --window --max-ckpts 10
    --tags limits the runs to the listed world tags (complete worlds only).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
GUARD = Path(__file__).resolve().parent / 'guarded_run.sh'


def jobs(a, L):
    """[(name, cmd, marker)]: cache jobs (path mode, missing caches only), then score jobs whose file is missing."""
    out = Path(a.out)
    base = [sys.executable, str(Path(L.__file__).resolve())]
    runs = [r for r in L.drive_runs(a.runs, a.window, a.max_ckpts, a.step) if not a.tags or r[0] in a.tags]
    sid = lambda p: Path(p).parent.name.split('_')[-1].lstrip('0') or '0'      # noqa: E731
    if a.count_table:
        L.verify_count_table(a.count_table)
        sc = L.count_score_jobs(runs, L.count_plan(a.count_table), Path(a.cache_root), out, base, a.threads, [])
        return [], [(n, c, Path(c[c.index('--out') + 1]) / f'score_{n.split("_seed_")[0][len("score_"):]}'
                     f'_s{sid(c[c.index("--checkpoint") + 1])}_{n.split("_")[-2]}.json') for n, c in sc]
    tags = sorted({t for t, _, _ in runs})
    cache = [('cache_' + t, base + ['cache', '--out', str(out), '--world-tag', t, '--pilot-paths', str(a.pilot_paths),
                                    '--chunk', str(a.chunk)], out / f'cache_{t}.json')
             for t in tags if not (out / f'cache_{t}.json').exists()]
    sc = [(f'score_{t}_{Path(p).parent.name}_{s_}', base + ['score', '--out', str(out), '--cache-dir', str(out),
                                                            '--checkpoint', str(p), '--threads', str(a.threads)],
           out / f'score_{t}_s{sid(p)}_{s_}.json')
          for t, s_, p in runs if not (out / f'score_{t}_s{sid(p)}_{s_}.json').exists()]
    return cache, sc


def run_all(js, a, logs, status):
    running, failed = [], 0
    for i, (name, cmd, marker) in enumerate(js):
        while True:
            for r in running[:]:
                if r[1].poll() is not None:
                    failed += r[1].returncode != 0
                    running.remove(r)
            if len(running) < a.jobs and os.getloadavg()[0] <= a.max_load:
                break
            time.sleep(60 if os.getloadavg()[0] > a.max_load else 2)
        env = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTHONPATH='.')
        running.append((name, subprocess.Popen(['bash', str(GUARD), name, str(logs / f'{name}.log'), str(status),
                                                str(marker), '--', *cmd], env=env)))
        print(f'{time.strftime("%H:%M:%S")} started {name} ({i + 1} of {len(js)})', flush=True)
    for _, p in running:
        p.wait()
        failed += p.returncode != 0
    return failed


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tags', nargs='*', default=[])
    ap.add_argument('--count-table')
    ap.add_argument('--cache-root')
    ap.add_argument('--pilot-paths', type=int, default=20000)
    ap.add_argument('--chunk', type=int, default=100)
    ap.add_argument('--window', action='store_true')
    ap.add_argument('--max-ckpts', type=int, default=10)
    ap.add_argument('--step', type=int, default=None)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--max-load', type=float, default=40.0)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    from project7_retention.analysis import retention_l4 as L
    cache, sc = jobs(a, L)
    print(f'{len(cache)} cache jobs, {len(sc)} score jobs', flush=True)
    if a.dry_run:
        for n, c, m in (cache + sc)[:3] + sc[-2:]:
            print(n, ' '.join(c), '->', m)
        return 0
    logs = Path(a.out) / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    status = Path(a.out) / 'lane_status.txt'
    bad = run_all(cache, a, logs, status)
    if bad:
        raise SystemExit(f'{bad} cache jobs failed; no score job started')
    bad = run_all(sc, a, logs, status)
    print(f'{time.strftime("%H:%M:%S")} done: {len(sc)} score jobs, {bad} failed', flush=True)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
