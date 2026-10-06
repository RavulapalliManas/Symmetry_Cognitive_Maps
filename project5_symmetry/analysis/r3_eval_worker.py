#!/usr/bin/env python3
"""Round-3 evaluation worker (program/DESIGN_round3_20261005.md, section B). Analysis only; no training.

Runs one job at a time from a job list, each in its own process under `nice -n 19` with BLAS/OpenMP threads = 4
and torch threads = 4, measured by /usr/bin/time -v. Resumable: a job whose output exists is skipped.

Job lines:
  retention TAG CKPT        analysis/stage2_retention.py --knn (program pipeline, Definition 5 lag clock, exact
                            ceiling, path-held-out decoder, memoryless/path-identity floors, 15-NN check)
                            -> OUT/parts/TAG_{summary,bins}.csv. Null-code cache: OUT/cache_w<W> (one per worker,
                            so two workers never write one cache file).
  dynamics ARM              analysis/dynamics_jacobian.py --parts rotation --seeds 20..25 on ckpt_final of ARM,
                            the j3_comp protocol (defaults unchanged) -> OUT/dyn_ARM/. The runs directory is a
                            symlink tree OUT/links/ARM/rotation/seed_S -> RUNS/ARM/seed_S.

Peak memory: stage2_retention measured 0.84-0.89 GB (translation, --knn), 0.70 GB (rotation); dynamics_jacobian
rotation 0.79-0.80 GB (j3_comp runs). One child process per worker; at most two workers.

usage: r3_eval_worker.py --jobs FILE --worker W [--out ~/symm/results/round3_eval]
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
RUNS = HOME / 'symm/runs_round3/gpu/runs'
SEEDS = range(20, 26)
ENV = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4')


def run(cmd, log):
    with open(log, 'w') as f:
        return subprocess.run(['nice', '-n', '19', '/usr/bin/time', '-v', PY] + cmd, cwd=REPO, env=ENV,
                              stdout=f, stderr=subprocess.STDOUT).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', required=True)
    ap.add_argument('--worker', required=True)
    ap.add_argument('--out', type=Path, default=HOME / 'symm/results/round3_eval')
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
            cmd = ['project5_symmetry/analysis/stage2_retention.py', '--checkpoint', ck,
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
            cmd = ['project5_symmetry/analysis/dynamics_jacobian.py', '--runs', str(a.out / 'links' / arm),
                   '--parts', 'rotation', '--seeds', *map(str, SEEDS), '--out', str(out), '--threads', '4']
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
