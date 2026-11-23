#!/usr/bin/env python3
"""GPU queue for the full-paper brief (20 November 2026): spread experiments over a pool of instances.

    python -m project7_retention.training.gpu_queue assign --experiment M1 --predictions <file> \\
        --pool 61640297 61640301 61643656 61643660 --load-dir <dir> --out <dir> [--extra ...]
    python -m project7_retention.training.gpu_queue worker [--root /workspace/queue]      # on each instance

assign (cpu-angad): plans the experiment with launch.plan, prices each ensemble (launch.model_ms x SCALE
x n_steps, plus launch.COMPILE_S), and gives the ensembles, largest first, to the instance with the least
queued work (counted from the job files already in <load-dir>/<instance>/). It writes one job file per
instance that gets work: <out>/<instance>/<time>_<experiment>.json, holding the launcher command
(launch.py --run --runs /workspace/runs --jobs <its ensemble ids> plus --extra) and the predicted hours.
The Mac copies them to /workspace/queue/pending/ on the instance. Ensembles of one experiment on several
instances write into /workspace/runs/<experiment> on each; the configs and checkpoints are keyed by
config hash and seed, so the pulled mirrors merge without collision.

worker (each instance): runs the job files of /workspace/queue/pending in name order, one at a time
(pending -> running -> done or failed by the launcher's exit code), the launcher's log in
/workspace/runs/<experiment>/launcher_<job>.log, and a heartbeat (time, job, queue lengths) in
/workspace/guards/hb/queue_worker.hb every 60 s. It stops nothing; a job file removed from pending
before it starts is not run. Budget guards stay on L4 only (brief); cost is tracked from instance hours.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SCALE = 36.5 / 32.863          # measured / bench step time at S = 25 (L4 on the RTX 4090, 20 November 2026)


def price(job):
    """Predicted GPU hours of one ensemble."""
    from project7_retention.training import launch
    return (job['n_steps'] * launch.model_ms(job) * SCALE / 1000 + launch.COMPILE_S) / 3600


class Load(float):
    """Queued hours of one instance, carrying the ensemble ids already in its job files."""
    ids: frozenset = frozenset()


def queued_hours(d: Path) -> Load:
    """Hours and ensemble ids of every job file in d (any depth: pending, running, done and failed)."""
    files = sorted(Path(d).rglob('*.json')) if Path(d).exists() else []
    jobs = [json.load(open(f)) for f in files]
    out = Load(sum(j.get('hours', 0.0) for j in jobs))
    # 'dropped': ensembles removed from a job because another experiment trains the same networks (never reassigned)
    out.ids = frozenset(e['id'] for j in jobs for e in j.get('ensembles', []) + j.get('dropped', []))
    return out


def assign(experiment, predictions, pool, load, S=32, tags=None):
    """{instance: [jobs]}: ensembles largest first to the least-loaded instance (LPT). An ensemble whose id
    is already in a job file (Load.ids of any instance) is skipped and reported, never queued twice."""
    from project7_retention.training import launch
    queued = frozenset().union(*(getattr(v, 'ids', frozenset()) for v in load.values()))
    jobs = sorted(launch.plan(predictions, experiment, None, S, tags), key=price, reverse=True)
    skipped = [j['id'] for j in jobs if j['id'] in queued]
    if skipped:
        print(f'{experiment}: {len(skipped)} ensembles already queued, skipped: {skipped}')
    jobs = [j for j in jobs if j['id'] not in queued]
    load = {i: float(v) for i, v in load.items()}
    out = {i: [] for i in pool}
    for j in jobs:
        i = min(pool, key=lambda x: (load[x], pool.index(x)))
        out[i].append(j)
        load[i] += price(j)
    return out, load


def job_file(experiment, predictions, jobs, extra, S=32):
    from project7_retention.training import bridge, launch
    argv = ['/venv/main/bin/python', '-m', 'project7_retention.training.launch', '--experiment', experiment,
            '--predictions', predictions, '--run', '--runs', '/workspace/runs', '--workers', '16',   # profile: sampler <1%
            '--S', str(S),                   # the launcher must re-plan with the S of the assignment (ids depend on it)
            '--jobs', *[j['id'] for j in jobs], *extra]
    if any(p != 'random_walk' for p in launch.job_policies(predictions, jobs).values()):
        argv += ['--policy-sha256', bridge.file_sha256(bridge.RODENT_FILE)]   # the launcher refuses another copy
    return dict(experiment=experiment, argv=argv, hours=round(sum(price(j) for j in jobs), 3),
                ensembles=[dict(id=j['id'], S=len(j['nets']), hours=round(price(j), 3)) for j in jobs])


def cmd_assign(a):
    pool = list(a.pool)
    load = {i: queued_hours(Path(a.load_dir) / i) for i in pool} if a.load_dir else {i: 0.0 for i in pool}
    plan, after = assign(a.experiment, a.predictions, pool, load, a.S, a.tags)
    stamp = time.strftime('%Y%m%dT%H%M%S', time.gmtime())
    for i, jobs in plan.items():
        if not jobs:
            continue
        d = Path(a.out) / i
        d.mkdir(parents=True, exist_ok=True)
        f = d / f'{stamp}_{a.experiment}.json'
        json.dump(job_file(a.experiment, a.predictions, jobs, a.extra, a.S), open(f, 'w'), indent=1)
        print(f'{i}: {len(jobs)} ensembles, {sum(len(j["nets"]) for j in jobs)} networks, '
              f'{sum(price(j) for j in jobs):.2f} h -> {f}')
    print('queued hours after:', {i: round(h, 2) for i, h in after.items()})


def heartbeat(path, text):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(f'{time.strftime("%FT%TZ", time.gmtime())} pid {os.getpid()} {text}\n')
    os.replace(tmp, p)


def cmd_worker(a):
    root = Path(a.root)
    dirs = {k: root / k for k in ('pending', 'running', 'done', 'failed')}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    counts = lambda: ' '.join(f'{k}={len(list(d.glob("*.json")))}' for k, d in dirs.items())   # noqa: E731
    while True:
        todo = sorted(dirs['pending'].glob('*.json'))
        if not todo:
            heartbeat(a.hb, f'idle; {counts()}')
            if a.exit_when_empty:
                return
            time.sleep(a.tick)
            continue
        try:                    # a file still being copied in (empty or cut) is not a job yet: wait (20 Nov fix)
            job = json.load(open(todo[0]))
            job['argv'], job['experiment']
        except (json.JSONDecodeError, KeyError, TypeError, OSError) as e:
            heartbeat(a.hb, f'waiting: {todo[0].name} is not a complete job file yet ({type(e).__name__}); {counts()}')
            time.sleep(a.tick)
            continue
        f = dirs['running'] / todo[0].name
        os.replace(todo[0], f)
        log = Path(a.runs) / job['experiment'] / f'launcher_{f.stem}.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        p = subprocess.Popen(job['argv'], cwd=a.code, env=dict(os.environ, PYTHONPATH='.'), stdout=open(log, 'a'),
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        t0 = time.time()
        while p.poll() is None:
            heartbeat(a.hb, f'running {f.name} (launcher pid {p.pid}, {(time.time() - t0) / 3600:.2f} h, '
                            f'{job.get("hours")} h predicted); {counts()}')
            time.sleep(a.tick)
        os.replace(f, dirs['done' if p.returncode == 0 else 'failed'] / f.name)
        heartbeat(a.hb, f'finished {f.name} exit {p.returncode}; {counts()}')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('assign')
    s.add_argument('--experiment', required=True)
    s.add_argument('--predictions', required=True)
    s.add_argument('--pool', nargs='+', required=True)
    s.add_argument('--load-dir', default=None, help='job files already queued, one folder per instance')
    s.add_argument('--out', required=True)
    s.add_argument('--tags', nargs='+', default=None)
    s.add_argument('--S', type=int, default=32)
    s.add_argument('--extra', nargs=argparse.REMAINDER, default=[], help='more launcher arguments (last)')
    w = sub.add_parser('worker')
    w.add_argument('--root', default='/workspace/queue')
    w.add_argument('--code', default='/workspace/code')
    w.add_argument('--hb', default='/workspace/guards/hb/queue_worker.hb')
    w.add_argument('--tick', type=float, default=60.0)
    w.add_argument('--runs', default='/workspace/runs')
    w.add_argument('--exit-when-empty', action='store_true', help='tests: stop when pending is empty')
    a = ap.parse_args()
    {'assign': cmd_assign, 'worker': cmd_worker}[a.cmd](a)


if __name__ == '__main__':
    main()
