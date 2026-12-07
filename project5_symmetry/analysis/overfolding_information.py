"""Exploratory decoder-accessible room information on saved checkpoints.

Peak collection estimate: 4*n_states*(hidden_size+168)*4 bytes, or
427520000 bytes at 40000 states and H=500, plus decoder copies.
Use MemoryMax=2G; one checkpoint per process. No hidden-state bank is saved.
Bits above a balanced prior are held-out decoder scores, not exact mutual
information. A difference between decoder losses is not conditional MI.
"""
import argparse
import json
from pathlib import Path

import torch

from project5_symmetry.analysis.overfolding import collect
from project5_symmetry.analysis.overfolding_interpret import corrected_lags, decoding_rows, rendered_silence
from project5_symmetry.environments.overfolding import Condition, Maze


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--n-states', type=int, default=40000)
    p.add_argument('--length', type=int, default=600)
    p.add_argument('--seed', type=int, default=100000)
    p.add_argument('--max-mem-gb', type=float, default=2.)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    torch.set_num_threads(2)
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    maze = Maze(Condition(**ck['meta']['overfolding']))
    del ck
    d, ck = collect(a.checkpoint, maze, n_states=a.n_states, length=a.length,
                    seed=a.seed, max_mem_gb=a.max_mem_gb, include_state_ids=True)
    d['lag'] = corrected_lags(d['state_ids'], d['paths'], rendered_silence(maze))
    report = dict(protocol='pilot_information_v1', condition=maze.condition.name,
                  step=ck['step'], network_seed=ck['meta']['seed'], evaluation_seed=a.seed,
                  arguments=vars(a) | {'out': str(a.out)},
                  limits='Exploratory fixed-decoder scores, not exact mutual information or causal use. '
                         'Whole-path holdout; local-cell balance within each fold and lag bin; '
                         'B>=0.99 silent room steps. Negative scores remain unclipped. '
                         'Decoder calibration and restricted expressiveness affect scores. '
                         'Gain over memoryless is a log-loss difference, not conditional MI.',
                  rows=decoding_rows(d, a.seed, information=True), complete=True)
    temp = a.out.with_suffix('.partial')
    temp.write_text(json.dumps(report, indent=2)+'\n')
    temp.replace(a.out)
    print(json.dumps(dict(complete=True, output=str(a.out))), flush=True)


if __name__ == '__main__':
    main()
