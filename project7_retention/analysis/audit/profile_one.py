#!/usr/bin/env python3
"""Profile and identity check for repchange.py and images.py on one network (owner request, 21 November 2026:
cut wall time without changing any computed value).

  profile_one.py profile --manifest FILE --experiment Y2 --world Y2_mirror_const --seed 20 --out DIR
      cProfile of repchange.measure_network on that network: DIR/<tag>.prof and the top 30 functions by cumulative
      time in DIR/<tag>.txt; the measured row in DIR/<tag>.json (sorted keys) with its sha256.
  profile_one.py images --manifest FILE --experiment Y2 --world Y2_mirror_const --out DIR
      wall time of images.draw_condition on the condition's two lowest seeds; the PNG and its sha256.
Peak memory: as repchange.py and images.py (under 0.6 GB).
"""
from __future__ import annotations

import argparse
import cProfile
import csv
import hashlib
import io
import json
import pstats
import time
from pathlib import Path


def rows_for(manifest, exp, world):
    return sorted([r for r in csv.DictReader(open(manifest)) if r['experiment'] == exp and r['world'] == world
                   and r['complete'] == 'True'], key=lambda r: int(r['seed']))


def stage_profile(a):
    from project7_retention.analysis.audit import repchange as rc
    if a.main_only:
        rc.MAIN_ONLY = True
    r = next(x for x in rows_for(a.manifest, a.experiment, a.world) if int(x['seed']) == a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    tag = f'{a.experiment}_{a.world}_s{a.seed}_{a.label}'
    pr = cProfile.Profile()
    t0 = time.time()
    pr.enable()
    res = rc.measure_network(r, Path('.'), 200)
    pr.disable()
    wall = time.time() - t0
    pr.dump_stats(a.out / f'{tag}.prof')
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats('cumulative').print_stats(30)
    (a.out / f'{tag}.txt').write_text(f'wall {wall:.2f} s\n' + s.getvalue())
    blob = json.dumps(res, sort_keys=True, default=float).encode()
    (a.out / f'{tag}.json').write_bytes(blob)
    print(f'{tag} wall {wall:.2f} s sha256 {hashlib.sha256(blob).hexdigest()}')


def stage_images(a):
    from project7_retention.analysis.audit import images as im
    rs = rows_for(a.manifest, a.experiment, a.world)[:im.N_SEEDS]
    a.out.mkdir(parents=True, exist_ok=True)
    png = a.out / f'{a.experiment}__{a.world}_{a.label}.png'
    t0 = time.time()
    im.draw_condition(rs, Path('.'), png)
    wall = time.time() - t0
    print(f'{png.name} wall {wall:.2f} s ({wall / len(rs):.2f} s per network) sha256 {hashlib.sha256(png.read_bytes()).hexdigest()}')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('profile', 'images'))
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--experiment', required=True)
    ap.add_argument('--world', required=True)
    ap.add_argument('--seed', type=int, default=20)
    ap.add_argument('--label', default='before')
    ap.add_argument('--main-only', action='store_true', help='test repchange.MAIN_ONLY = True')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    {'profile': stage_profile, 'images': stage_images}[a.stage](a)


if __name__ == '__main__':
    main()
