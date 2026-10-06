#!/usr/bin/env python3
"""Check that every round-3 checkpoint loads and builds a pRNN_th with finite weights.
Peak memory: one 3 MB checkpoint and one model at a time (< 0.5 GB with torch).
usage: r3_eval_loadcheck.py [RUNS] > loadcheck.csv"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path.home() / 'symm/repo'))
from project5_symmetry.analysis.run_spectrum import model_from_checkpoint  # noqa: E402

torch.set_num_threads(4)
runs = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / 'symm/runs_round3/gpu/runs')
print('arm,seed,ckpt,step,meta_arm,meta_seed,ok,error')
bad = 0
for f in sorted(runs.glob('*/seed_*/ckpt_*.pt')):
    arm, seed, ck = f.parent.parent.name, f.parent.name, f.stem
    try:
        c = torch.load(f, map_location='cpu', weights_only=False)
        m = model_from_checkpoint(c, torch.device('cpu'))
        finite = all(torch.isfinite(p).all() for p in m.parameters())
        ok = finite and c['meta']['arm'] == arm and f'seed_{c["meta"]["seed"]}' == seed
        print(f'{arm},{seed},{ck},{c["step"]},{c["meta"]["arm"]},{c["meta"]["seed"]},{ok},')
        bad += not ok
        del c, m
    except Exception as e:  # report and continue
        bad += 1
        print(f'{arm},{seed},{ck},,,,False,{type(e).__name__}: {str(e)[:80]}')
print(f'# bad={bad}', file=sys.stderr)
