#!/usr/bin/env python3
"""Run real_planted.py collect-l4 for many checkpoints in one process (one job start under the load gate), in order,
skipping a checkpoint whose .done marker exists. Each checkpoint is collected exactly as one collect-l4 call
(same function, same arguments, its own output and marker). Peak memory: one collect-l4 (0.43 GB measured);
the sets are freed between checkpoints. Writes DIR/<marker> when every listed checkpoint has its own marker.

CLI: collect_many.py --world TAG --seeds 20 .. --steps 32000 .. --score-dir D --cache-dir C --dir OUT --marker NAME
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from project7_retention.analysis.diagnostics import real_planted as rp  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--world', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', required=True)
    ap.add_argument('--steps', type=int, nargs='+', required=True)
    ap.add_argument('--score-dir', required=True)
    ap.add_argument('--cache-dir', required=True)
    ap.add_argument('--dir', required=True)
    ap.add_argument('--marker', required=True)
    a = ap.parse_args(argv)
    d = Path(a.dir)
    for s in a.seeds:
        for st in a.steps:
            out = d / f'H_{a.world}_s{s}_{st}.npz'
            if Path(str(out) + '.done').exists():
                continue
            rp.main(['collect-l4', '--score-file', str(Path(a.score_dir) / f'score_{a.world}_s{s}_{st}.json'),
                     '--cache-dir', a.cache_dir, '--out', str(out)])
            gc.collect()
    missing = [f'{s}_{st}' for s in a.seeds for st in a.steps if not (d / f'H_{a.world}_s{s}_{st}.npz.done').exists()]
    if missing:
        raise SystemExit(f'missing collections: {missing}')
    (d / a.marker).write_text(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) + '\n')


if __name__ == '__main__':
    main()
