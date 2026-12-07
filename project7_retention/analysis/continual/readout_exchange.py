"""Evaluate both cross-checkpoint readout exchanges on the same old-world paths."""
import argparse
import json
from pathlib import Path

import torch

from project7_retention.analysis.audit import repchange
from project7_retention.analysis.continual.core_measures import NEW, REPO
from project7_retention.analysis.symmetry_part1 import load_network
from project7_retention.training import bridge


def measure(pair, batches, world):
    original, config = load_network(Path(pair['source']))
    adapted, cfg = load_network(Path(pair['target']))
    assert config['layout']['obs'] == cfg['layout']['obs']
    column = config['layout']['obs'][0]
    assert column['name'] == 'vision'
    modules = [original.outlayer, adapted.outlayer]
    for i, core in enumerate((original, adapted)):
        for j, readout in enumerate(modules):
            core.outlayer = readout
            torch.manual_seed(0)
            errors = []
            for obs, act in batches:
                pred, _, target = core(obs, act)
                residual = (pred-target)[:,1:,:,:column['width']]
                errors.extend(residual.square().flatten(1).mean(1).tolist())
            yield dict(world=world, seed=pair['seed'], arm=pair['arm'], core=i, head=j,
                       source=pair['source'],target=pair['target'],mse_by_path=errors)
        core.outlayer = modules[i]


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('pairs', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    rows = [json.loads(s) for s in args.pairs.read_text().splitlines()]
    with torch.inference_mode(), args.output.open('x') as out:
        for name in NEW:
            pairs = [r for r in rows if r['arm'] in ('SEQ_B','CONT_A') and r['world']==name]
            assert len(pairs)==len({(r['seed'],r['arm']) for r in pairs})==10
            cfg = json.loads((Path(pairs[0]['source'])/'config.json').read_text())
            world = repchange.world_for('Y3',cfg,REPO)
            st,ac = bridge.paths(world,32,100,(2026112501,))
            batches = repchange.encode_batches(world,st,ac,batch=8)
            for pair in pairs:
                for result in measure(pair,batches,name):
                    print(json.dumps(result),file=out,flush=True)
