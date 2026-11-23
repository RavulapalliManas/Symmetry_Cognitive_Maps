#!/usr/bin/env python3
"""CPU gain check for the causal inheritance test (parent decision "Inheritance test", 22 Nov 2026). No training.

For each original Y3 network of the candidate worlds (registered seeds 20-24): load ckpt_0, multiply the recurrent
matrix rnn.cell.weight_hh (alias pRNN_th.W; after the full initialisation, including the 0.5 I term) by gain g, and
measure the step-0 code: timing_strength.strength of the step-0 states against themselves (S0, L0, S*0, below_limit) on
the registered held-out paths (timing.PATHS, Y3 400 x 200, torch seed 0). Step-0 in range: S0 >= L0, S0 > 0 and
log10 S*0 >= FLOOR (the lowest pooled clean-plant reference median of the original seeds, -2.2332; timing_cohort).
Check: at g = 1.0 the values equal the 'step0' entries of the T_timing_clean rows of the same runs.

CLI: inherit_gain_check.py --manifest M --world W --gains 0.5 1 ... --clean-rows DIR --out FILE.jsonl
Peak memory: one network, the step-0 states (400 x 195 x 500 x 4 bytes = 156 MB), class sums in 20,000-row chunks:
under 1.2 GB. 4 BLAS threads, nice 19, under guarded_run.sh.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch

from project7_retention.analysis.audit import repchange as rc
from project7_retention.analysis.audit import timing as tm
from project7_retention.analysis.audit import timing_cohort as tco
from project7_retention.analysis.audit import timing_strength as ts

FLOOR = -2.2332176995212336


def step0(core, world, cfg, exp):
    n_paths, T = tm.paths_for(exp)
    st, ac = rc.run_paths(world, cfg.get('policy', 'random_walk'), n_paths, T)
    H0 = rc.hidden_many([core], world, st, ac, 0)[0]
    n, Tl = H0.shape[:2]
    lat = rc.EXP_LATENTS[exp][0]
    cls_state, g, nc = rc.latent_arrays(world, lat, st[:, :Tl])
    X0 = H0.reshape(-1, H0.shape[-1])
    del H0
    m0 = rc.distinction_measures(X0, X0, cls_state.ravel(), g, np.repeat(np.arange(n), Tl), nc)
    s = ts.strength(m0, tco.tot_var(X0))
    s['in_range'] = bool(not s['below_limit'] and s['S'] > 0 and np.log10(s['S_star']) >= FLOOR)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--world', required=True)
    ap.add_argument('--gains', type=float, nargs='+', required=True)
    ap.add_argument('--clean-rows', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    rows = [r for r in csv.DictReader(open(a.manifest)) if r['world'] == a.world and r['registered_seed'] == 'True'
            and r['complete'] == 'True']
    clean = {json.loads(l)['run']: json.loads(l) for f in glob.glob(str(a.clean_rows / 'clean_*.jsonl')) for l in open(f)}
    for r in sorted(rows, key=lambda r: int(r['seed'])):
        run = Path(r['run'])
        for gn in a.gains:
            t0 = time.time()
            core, _, cfg = rc.load_core(run, 0)
            world = rc.cached_world(r['experiment'], cfg, Path('.'))
            with torch.no_grad():
                core.rnn.cell.weight_hh.mul_(gn)
            assert core.W is core.rnn.cell.weight_hh
            s = step0(core, world, cfg, r['experiment'])
            out = dict(world=a.world, seed=int(r['seed']), run=str(run), gain=gn, **s,
                       seconds=round(time.time() - t0, 1),
                       peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20)
            if gn == 1.0 and str(run) in clean:
                c = clean[str(run)]['step0']
                out['matches_clean_step0'] = bool(abs(c['S'] - s['S']) <= 1e-9 * max(abs(c['S']), 1e-30)
                                                  and abs(c['L'] - s['L']) <= 1e-9 * max(abs(c['L']), 1e-30))
            with open(a.out, 'a') as f:
                f.write(json.dumps(out, default=float) + '\n')
            del core


if __name__ == '__main__':
    main()
