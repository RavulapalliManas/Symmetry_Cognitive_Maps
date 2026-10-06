#!/usr/bin/env python3
"""Round-4 evaluation worker (r3_eval_worker.py with round-4 paths and the cue wrappers). Analysis only.

Each job runs in its own process under `nice -n 19`, BLAS/OpenMP threads = 4, torch threads = 4, measured by
/usr/bin/time -v. Resumable: a job whose output exists is skipped.
Job lines:
  retention TAG CKPT   r4_eval_retention.py --knn  -> OUT/parts/TAG_{summary,bins}.csv (cache OUT/cache_w<W>)
  dynamics ARM         r4_eval_dynamics.py --parts rotation --seeds 20..25 on ckpt_final -> OUT/dyn_ARM/
Peak memory: retention 0.70 GB, dynamics 0.82 GB in round 3 (same code paths); one child per worker, two workers.
usage: r4_eval_worker.py --jobs FILE --worker W [--out ~/symm/results/round4_eval]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path

HOME = Path.home()
REPO = HOME / 'symm/repo'
PY = str(HOME / 'symm/venv/bin/python')
RUNS = HOME / 'symm/runs_round4/gpu/runs'
SEEDS = range(20, 26)
ENV = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTHONPATH=str(REPO))


def run(cmd, log):
    with open(log, 'w') as f:
        return subprocess.run(['nice', '-n', '19', '/usr/bin/time', '-v', PY] + cmd, cwd=REPO, env=ENV,
                              stdout=f, stderr=subprocess.STDOUT).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', required=True)
    ap.add_argument('--worker', required=True)
    ap.add_argument('--out', type=Path, default=HOME / 'symm/results/round4_eval')
    ap.add_argument('--scripts', type=Path, default=REPO / 'project5_symmetry/analysis')
    ap.add_argument('--extra', default='', help='extra flags for dynamics (smoke tests only)')
    a = ap.parse_args()
    for d in ('parts', 'logs'):
        (a.out / d).mkdir(parents=True, exist_ok=True)
    wlog = a.out / 'logs' / f'worker_{a.worker}.log'
    for line in Path(a.jobs).read_text().splitlines():
        if not line.strip():
            continue
        kind, *rest = line.split()
        if kind == 'retention':
            tag, ck = rest
            if (a.out / 'parts' / f'{tag}_summary.csv').exists():
                continue
            cmd = [str(a.scripts / 'r4_eval_retention.py'), '--checkpoint', ck,
                   '--out-prefix', str(a.out / 'parts' / tag), '--knn', '--threads', '4',
                   '--cache-dir', str(a.out / f'cache_w{a.worker}')]
        elif kind == 'dynamics':
            (arm,) = rest
            tag = f'dyn_{arm}'
            out = a.out / tag
            if (out / 'DONE').exists():
                continue
            link = a.out / 'links' / arm / 'rotation'
            link.mkdir(parents=True, exist_ok=True)
            for s in SEEDS:
                if not (link / f'seed_{s}').exists():
                    (link / f'seed_{s}').symlink_to(RUNS / arm / f'seed_{s}')
            cmd = [str(a.scripts / 'r4_eval_dynamics.py'), '--runs', str(a.out / 'links' / arm),
                   '--parts', 'rotation', '--seeds', *map(str, SEEDS), '--out', str(out), '--threads', '4']
            cmd += a.extra.split()
        else:
            raise ValueError(line)
        with open(wlog, 'a') as f:
            f.write(f'{time.strftime("%F %T")} start {tag}\n')
        rc = run(cmd, a.out / 'logs' / f'{tag}.log')
        if kind == 'dynamics' and rc == 0:
            (out / 'DONE').touch()
        rss = [x for x in open(a.out / 'logs' / f'{tag}.log') if 'Maximum resident' in x]
        with open(wlog, 'a') as f:
            f.write(f'{time.strftime("%F %T")} exit {rc} {tag} {rss[-1].strip() if rss else ""}\n')
    with open(wlog, 'a') as f:
        f.write(f'{time.strftime("%F %T")} DONE\n')


if __name__ == '__main__':
    main()
