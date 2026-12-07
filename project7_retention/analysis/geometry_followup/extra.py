#!/usr/bin/env python3
"""Post-freeze addition (G/frozen_amendment_1.json): the Y1 measure on the N1 natural-texture rodent arena
networks (n1_arena_s4_natural_rodent), which stand in for the missing N3a row n3_Y1_s4_full (same world, same
policy; N3a.json design note). Same call as the rows job: symmetry_part1.measure_network(..., 'Y1', step).
usage: extra.py --out DIR"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from project7_retention.analysis.geometry_followup import score as sc          # noqa: E402


def main():
    import torch
    from project7_retention.analysis import symmetry_part1 as sp
    from project7_retention.training import bridge
    torch.set_num_threads(4)
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out).expanduser() / 'rows'
    out.mkdir(parents=True, exist_ok=True)
    for rd, cfg, exp, tag, doc in sc.population(('N1',)):
        if tag != 'n1_arena_s4_natural_rodent':
            continue
        w = bridge.world_from_entry(doc)
        for step in ('0', 'final'):
            dest = out / f'N1Y1__{tag}__seed{cfg["seed"]}__{step}.json'
            if dest.exists():
                continue
            row = dict(id=dest.stem, exp='N1Y1', tag=tag, seed=int(cfg['seed']), step=step, run=str(rd), policy=cfg.get('policy'))
            try:
                row['measure'] = sp.measure_network(rd, w, 'Y1', step)
            except Exception as e:
                row['error'] = repr(e)
            dest.open('x').write(json.dumps(row, default=sc.js))


if __name__ == '__main__':
    main()
