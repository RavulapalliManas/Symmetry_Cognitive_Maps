#!/usr/bin/env python3
"""Job list and runner for workstream M (ledger section 40): the registered L4 instrument (retention_l4.py score) and the
twin-swap hold (weights/latch.py network, through arms_world.py) on every network of M1, M3, M7, N2, N2b, N2c.

Nothing here computes a score. Each job is one existing script run on one checkpoint, under guarded_run.sh (1,900 MB
cgroup cap, nice 19, 4 threads), at most --max-procs at once (default 2), no new job while the 1-minute load average is above
--max-load. A job whose result file exists is skipped, and no job writes into an existing file.

Result folders (all below --out):
  score/<config_hash>/c<step>/score_<tag>_s<seed>_<step>.json       retention_l4.py score
  score_step0/<tag>_h<hidden>_s<seed>_<tensorhash8>/...               step-0 network, once per distinct initial weights and world
  latch/<config_hash>/c<step>/parts_all/<tag>_s<seed>_c<step>.json    latch.py network (oracle_all files linked in)
  latch_step0/<tag>_h<hidden>_s<seed>_<tensorhash8>/...               same for step 0

Peak memory per job: retention_l4 score 0.7 to 1.4 GB (documented, 0.68 to 0.80 GB measured on a 500-unit contrast network);
latch network 0.8 GB measured (500 units, rooms). One network is in memory per process.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
GUARD = REPO / 'project7_retention' / 'analysis' / 'guarded_run.sh'
PY = sys.executable
HOME = Path.home()
L4X = HOME / 'symm/results/project7/L4_scoring_seeds20-24/L4x'                 # existing caches of the cue-lag worlds (read only)
ROOMS_ORACLE = HOME / 'symm/results/project7/weights_20261121/latch/table'     # oracle_all_rooms_translation (read only)
PRED = REPO / 'project7_retention' / 'predictions'

CONTRAST = ('contrast_corrected_c5', 'contrast_corrected_c40', 'contrast_corrected_c144')
CUE_LAG = ('l4_cue_lag_refractory_L8', 'l4_cue_lag_refractory_L32')
LATCH_WORLDS = ('rooms_translation',) + CONTRAST + ('l4_cue_lag_refractory_L8',)
TAG_OF_N2 = {'rooms_translation': 'rooms_translation'}


def world_tag(row: dict) -> str | None:
    """Registered world tag of an inventory row. M-arm configs carry the tag; N2 configs carry the entry name
    (N2_<world>_<policy>), mapped to its world; arena and compartments worlds have no scorer here (None)."""
    w = row['world']
    if row['experiment'] in ('N2', 'N2b', 'N2c'):
        return 'rooms_translation' if w.startswith(('N2_rooms_translation', 'N2b_rooms_translation', 'N2c_rooms_translation')) else None
    return w


def cache_dir(tag: str, out: Path) -> Path:
    return L4X if tag in CUE_LAG else (out / 'cache40k' if tag in CONTRAST else out / 'cache')


def priority(row: dict) -> int:
    """Order of information (owner brief): rooms M1 and M7 first, then contrast M7, N2 rooms, then the cue-lag worlds."""
    tag = world_tag(row)
    if tag == 'rooms_translation' and row['experiment'] in ('M1', 'M7'):
        return 1
    if tag in CONTRAST:
        return 2
    if tag == 'rooms_translation':
        return 3
    return 4


def ck_step(row: dict, which: str) -> int:
    return 0 if which == 'ckpt_0' else int(row['n_steps'])


def run_dirs(row: dict, which: str, out: Path, kind: str) -> Path:
    """Result folder of one checkpoint: finals by config hash and seed; step 0 once per world, size, seed and weights."""
    tag = world_tag(row)
    if which == 'ckpt_0':
        return out / f'{kind}_step0' / f'{tag}_h{row["hidden"]}_s{row["seed"]}_{row["ckpt_0_tensor_sha256"][:8]}'
    return out / kind / f'{row["config_hash"]}_s{row["seed"]}' / f'c{ck_step(row, which)}'


def score_job(row: dict, which: str, out: Path):
    tag = world_tag(row)
    d = run_dirs(row, which, out, 'score')
    cmd = [PY, '-I', str(REPO / 'project7_retention/analysis/retention_l4.py'), 'score', '--out', str(d), '--cache-dir',
           str(cache_dir(tag, out)), '--checkpoint', row['ckpt_0' if which == 'ckpt_0' else 'ckpt_final'], '--threads', '4']
    if tag == 'rooms_translation' or tag in CONTRAST:
        cmd += ['--predictions', str(PRED / 'M7.json')]
    return f'score_{row["config_hash"]}_s{row["seed"]}_{which}', cmd, d, 'score_*.json'


def oracle_dir(tag: str, out: Path) -> Path:
    return ROOMS_ORACLE if tag == 'rooms_translation' else out / 'latch_world'


def latch_job(row: dict, which: str, out: Path):
    tag = world_tag(row)
    d = run_dirs(row, which, out, 'latch')
    step = ck_step(row, which)
    cmd = [PY, '-I', str(REPO / 'project7_retention/analysis/arms_followup/arms_world.py'), 'latch', 'network', '--anchors', 'all',
           '--chunk', '40', '--out', str(d), '--tag', tag, '--checkpoint',
           row['ckpt_0' if which == 'ckpt_0' else 'ckpt_final'], '--threads', '4']
    return f'latch_{row["config_hash"]}_s{row["seed"]}_{which}', cmd, d, f'parts_all/{tag}_s{row["seed"]}_c{step}.json'


def prepare_latch_dir(d: Path, tag: str, out: Path):
    d.mkdir(parents=True, exist_ok=True)
    for ext in ('json', 'npz'):
        src = oracle_dir(tag, out) / f'oracle_all_{tag}.{ext}'
        dst = d / f'oracle_all_{tag}.{ext}'
        if not dst.exists():
            dst.symlink_to(src)


def build(rows, out: Path, kinds=('score', 'latch'), max_priority=4, only_priority=None, seeds=None, hidden=None):
    """[(name, cmd, folder, marker glob, priority)] in priority order; one step-0 job per distinct (world, size, seed, weights)."""
    jobs, seen = [], set()
    for r in sorted(rows, key=lambda r: (priority(r), r['experiment'], r['config_hash'], r['seed'])):
        tag, pr = world_tag(r), priority(r)
        if tag is None or pr > max_priority or (only_priority is not None and pr != only_priority):
            continue
        if (seeds is not None and r['seed'] not in seeds) or (hidden is not None and r['hidden'] != hidden):
            continue
        for kind in kinds:
            if kind == 'latch' and tag not in LATCH_WORLDS:
                continue
            for which in ('ckpt_0', 'ckpt_final'):
                d = run_dirs(r, which, out, kind)
                if d in seen:
                    continue
                seen.add(d)
                name, cmd, folder, marker = (score_job if kind == 'score' else latch_job)(r, which, out)
                jobs.append((name, cmd, folder, marker, pr))
    return jobs


def done(folder: Path, marker: str) -> bool:
    return any(folder.glob(marker))


def run(jobs, out: Path, max_procs=2, max_load=40.0, dry=False):
    logs = out / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    status = logs / 'status_jobs.txt'
    running, n_ok, n_fail = [], 0, 0
    todo = [j for j in jobs if not done(j[2], j[3])]
    print(f'{len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run', flush=True)
    if dry:
        return
    env = dict(os.environ, PYTHONPATH=str(REPO), OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4')
    for name, cmd, folder, marker, pr in todo:
        while True:
            for p in running[:]:
                if p[1].poll() is not None:
                    n_ok += p[1].returncode == 0
                    n_fail += p[1].returncode != 0
                    running.remove(p)
            if len(running) < max_procs and os.getloadavg()[0] <= max_load:
                break
            time.sleep(5)
        folder.mkdir(parents=True, exist_ok=True)
        if 'arms_world.py' in ' '.join(cmd):
            tag = cmd[cmd.index('--tag') + 1]
            prepare_latch_dir(folder, tag, out)
        mk = '-'
        p = subprocess.Popen(['bash', str(GUARD), name, str(logs / f'{name}.log'), str(status), mk, '--'] + cmd, env=env,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=str(REPO))
        running.append((name, p))
    for _, p in running:
        p.wait()
        n_ok += p.returncode == 0
        n_fail += p.returncode != 0
    print(f'finished: ok {n_ok}, failed {n_fail}', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--inventory', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--kinds', default='score,latch')
    ap.add_argument('--only-priority', type=int, default=None)
    ap.add_argument('--seeds', default=None, help='comma list; subsample by seed (time cap)')
    ap.add_argument('--hidden', type=int, default=None, help='only networks of this hidden size (time cap)')
    ap.add_argument('--max-procs', type=int, default=2)
    ap.add_argument('--max-load', type=float, default=40.0)
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args(argv)
    rows = json.loads(Path(a.inventory).read_text())['rows']
    jobs = build(rows, Path(a.out), tuple(a.kinds.split(',')), only_priority=a.only_priority,
                 seeds=None if a.seeds is None else {int(x) for x in a.seeds.split(',')}, hidden=a.hidden)
    run(jobs, Path(a.out), a.max_procs, a.max_load, a.dry)


if __name__ == '__main__':
    main()
