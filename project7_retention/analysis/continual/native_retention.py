"""Exploratory native forecast rescore of the five H2 worlds under wall-texture changes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from project7_retention.analysis.audit import repchange
from project7_retention.analysis.continual.core_measures import NEW, REPO
from project7_retention.analysis.symmetry_part1 import load_network
from project7_retention.training import bridge

ARMS = ('CONT_A', 'SEQ_B', 'INT_AB')
PATH_KEY = 2026112501


def score(rows, scene):
    rows = [r for r in rows if r['world'] in NEW and r['arm'] in ARMS]
    pairs = {(r['world'], r['seed'], r['arm']): r for r in rows}
    assert len(rows) == len(pairs) == len(NEW) * 5 * len(ARMS)
    for name in NEW:
        source = Path(pairs[name, 20, 'SEQ_B']['source'])
        cfg = json.loads((source / 'config.json').read_text())
        world = repchange.world_for('Y3', cfg, REPO)
        if scene != 'original':
            b_path = Path(pairs[name, 20, 'SEQ_B']['target'])
            b = json.loads((b_path / 'config.json').read_text())
            params = dict(b['world_params'])
            assert params['walls'] == 'natural' and params['scene_seed'] == 1
            if scene == 'trained':
                world = bridge.world_from_entry(dict(params=params, spec_hash=b['spec_hash']))
            else:
                params['scene_seed'] = int(scene)
                world = bridge.world_from_entry(dict(params=params))
                assert world.spec_hash() not in (cfg['spec_hash'], b['spec_hash'])
        st, ac = bridge.paths(world, 32, 100, (PATH_KEY,))
        batches = repchange.encode_batches(world, st, ac, batch=8)
        cols = bridge.layout(world).predicted
        for seed in range(20, 25):
            selected = [pairs[name, seed, arm] for arm in ARMS]
            assert len({r['source'] for r in selected}) == 1
            runs = [('source', selected[0]['source'])] + [(r['arm'], r['target']) for r in selected]
            for arm, path in runs:
                run = Path(path)
                core, config = load_network(run)
                assert config['layout']['obs'] == cfg['layout']['obs']
                assert config['layout']['act'] == cfg['layout']['act']
                torch.manual_seed(0)
                losses = []
                future = {c.name: [] for c in bridge.layout(world).obs if c.predicted}
                for obs, act in batches:
                    pred, _, target = core(obs, act)
                    assert pred.shape == target.shape
                    error = (pred[..., cols] - target[..., cols]).square()
                    losses.extend(error.flatten(1).mean(1).tolist())
                    offset = 0
                    for c in config['layout']['obs']:
                        end = offset + c['width']
                        if c['predicted']:
                            residual = pred[:, 1:, :, offset:end] - target[:, 1:, :, offset:end]
                            future[c['name']].extend(residual.square().flatten(1).mean(1).tolist())
                        offset = end
                assert len(losses) == 32 and np.isfinite(losses).all()
                yield dict(scene=scene, spec_hash=world.spec_hash(), world=name, seed=seed, arm=arm, path=path, hidden=config['hidden'],
                           sha256=hashlib.sha256((run / 'ckpt_final.pt').read_bytes()).hexdigest(),
                           path_key=PATH_KEY, mse_by_path=losses, future_mse_by_channel=future)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('survival_rows', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--scene', choices=('original', 'trained', '2', '3', '4'), default='original')
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows = [json.loads(line) for line in args.survival_rows.read_text().splitlines()]
    with torch.inference_mode(), args.output.open('x') as out:
        for result in score(rows, args.scene):
            print(json.dumps(result), file=out, flush=True)
