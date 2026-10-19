"""How much of the history gain a short input window earns, per arena, before any training.

For each world (objects:layout) the exact observers forecast the evaluation bank with
future movement given. The windowed observer reads only the inputs of the last w
frames before each anchor (w = 0 is the current observer; w past the first anchor is
the full history). The fraction of E_current - E_history that window w closes says
what a w-frame memory can earn without a map (protocol fidelity_v4_L4.yaml, F4).
Writes windows.json to --output, which must be new and outside the checkout.

    python scripts/windowed_observer_sweep.py --output /tmp/windows none:open card:open s1:open

Memory: beliefs n x S x 8 bytes (1024 x 1296: 10.6 MB); forecasts 1024 x 5 x 5 x 147 x 8
bytes (30 MB); one world resident at a time.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'configs/protocols/fidelity_v4_L4.yaml'
WINDOWS = (0, 1, 2, 4, 8, 16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trajectories', type=int, default=1024)
    parser.add_argument('--masks', type=float, nargs='+', default=[0.0], help='view-hiding probabilities')
    parser.add_argument('--headings', nargs='+', default=['given'], choices=['given', 'withheld'])
    parser.add_argument('worlds', nargs='+', help='objects:layout')
    args = parser.parse_args()
    if ROOT in args.output.resolve().parents:
        raise SystemExit('Write results outside the checkout')
    args.output.mkdir(parents=True, exist_ok=False)

    from map_dynamics.legacy import LegacyModules
    from map_dynamics.observer_bounds import forecasts, targets
    from map_dynamics.topology_arenas import _group_of
    from map_dynamics.torus_study import build_world, make_bank, policy, withhold_heading

    legacy = LegacyModules(ROOT / 'legacy_reference')
    config = yaml.safe_load(PROTOCOL.read_text())
    probabilities = policy(legacy)
    anchors, horizon = config['anchors'], config['horizon']
    records = []
    import itertools
    for spec, mask, heading in itertools.product(args.worlds, args.masks, args.headings):
        objects, layout = spec.split(':')
        world = build_world(legacy, layout, _group_of(layout), objects)
        starts = np.random.default_rng(config['evaluation']['bank_seed']).choice(len(world.states), args.trajectories)
        bank = make_bank(world, probabilities, config['evaluation']['bank_seed'] + 1, frames=config['frames'],
                         starts=starts, mask=mask)
        shown = heading == 'given'
        bank = bank if shown else withhold_heading(bank)
        target = targets(bank, anchors, horizon)
        full = forecasts(world, bank, anchors, horizon, probabilities, future='given', heading=shown)
        error = {name: float(((full[name][0] - target) ** 2).mean()) for name in ('history', 'current')}
        gap = error['current'] - error['history']
        windows = {}
        for w in WINDOWS:
            result = forecasts(world, bank, anchors, horizon, probabilities, future='given', heading=shown, window=w)
            e = float(((result['history'][0] - target) ** 2).mean())
            windows[w] = {'MSE': e, 'fraction_of_gap_closed': float((error['current'] - e) / gap) if gap > 0 else None,
                          'entropy_bits': float(result['history'][1].mean())}
        record = {'world': spec, 'mask': mask, 'heading': heading, 'states': len(world.states), 'trajectories': args.trajectories,
                  'MSE_current': error['current'], 'MSE_history': error['history'], 'gap': gap, 'windows': windows}
        records.append(record)
        print(json.dumps(record), flush=True)
    (args.output / 'windows.json').write_text(json.dumps({'protocol': str(PROTOCOL.relative_to(ROOT)),
                                                          'future_movement': 'given', 'worlds': records}, indent=2) + '\n')


if __name__ == '__main__':
    main()
