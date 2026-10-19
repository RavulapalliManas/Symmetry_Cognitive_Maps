"""Environment cards: actual renders and exact information fields, before any training.

For each world (objects:layout) one row shows the MiniGrid top-down render with
passable sham cells outlined, anchor occupancy under the legacy policy, single-view
posterior entropy, exact history-observer entropy at the anchors, the map value
(current-input minus history forecast error, future movement given), and four
egocentric views. Each column shares one colour scale across rows. Numbers go to
cards.json next to cards.png. The output directory must be new and outside the checkout.

    python scripts/render_environment_cards.py --output /tmp/cards none:open card:open s1:open

Memory: per world, beliefs 256 x S x 8 bytes (2.7 MB at S = 1296) and forecasts
256 x 5 x 5 x 147 x 8 bytes (7.5 MB); one world is resident at a time.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'configs/protocols/torus_anchoring_v2_A10G.yaml'
FIELDS = (('occupancy', 'Anchor occupancy', 'Greys'),
          ('view_entropy', 'Single-view entropy (bits)', 'Blues'),
          ('history_entropy', 'History entropy (bits)', 'Blues'),
          ('map_value', 'Map value (MSE removed)', 'Purples'))
EXAMPLE_CELLS = ((9, 4), (9, 1), (3, 9), (16, 16))


def grid_image(world, values, size):
    image = np.full((size, size), np.nan)
    for (x, y), v in zip(world.cells, values):
        image[y, x] = v
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trajectories', type=int, default=2048, help='uniform-start trajectories for sampled fields')
    parser.add_argument('worlds', nargs='+', help='objects:layout, for example card:sham_ring')
    args = parser.parse_args()
    if ROOT in args.output.resolve().parents:
        raise SystemExit('Write cards outside the checkout')
    args.output.mkdir(parents=True, exist_ok=False)

    from map_dynamics.legacy import LegacyModules
    from map_dynamics.observer_bounds import anchor_occupancy, cell_fields, forecasts, targets
    from map_dynamics.topology_arenas import SIZE, TopologyArena, _group_of, sham_mask, single_view_entropy, view_table
    from map_dynamics.torus_study import build_world, make_bank, policy

    legacy = LegacyModules(ROOT / 'legacy_reference')
    config = yaml.safe_load(PROTOCOL.read_text())
    probabilities = policy(legacy)
    anchors, horizon = config['anchors'], config['horizon']
    rows, records = [], []
    for spec in args.worlds:
        objects, layout = spec.split(':')
        group = _group_of(layout)
        world = build_world(legacy, layout, group, objects)
        starts = np.random.default_rng(config['evaluation']['bank_seed']).choice(len(world.states), args.trajectories)
        bank = make_bank(world, probabilities, config['evaluation']['bank_seed'] + 1, frames=config['frames'], starts=starts)
        result = forecasts(world, bank, anchors, horizon, probabilities, future='given')
        target = targets(bank, anchors, horizon)
        fields = cell_fields(world, bank, anchors, result, target)
        fields['occupancy'] = anchor_occupancy(world, probabilities, anchors)
        env = TopologyArena(layout, objects, group)
        try:
            poses, views = view_table(env)
            entropy = single_view_entropy(views)
            index = {tuple(c): i for i, c in enumerate(world.cells)}
            per_cell = np.zeros(len(world.cells))
            np.add.at(per_cell, [index[(x, y)] for x, y, _ in poses], entropy / 4)
            fields['view_entropy'] = per_cell
            env.reset(seed=0)
            env.agent_pos = np.array([1, 1])
            render = env.get_frame(highlight=False, tile_size=12)
            examples = []
            for x, y in EXAMPLE_CELLS:
                x, y = min(world.cells, key=lambda c: (c[0] - x) ** 2 + (c[1] - y) ** 2)   # nearest passable cell
                env.agent_pos, env.agent_dir = np.array([x, y]), 3
                examples.append(((x, y), env.get_frame(tile_size=8, agent_pov=True)))
        finally:
            env.close()
        error = {name: float(((result[name][0] - target) ** 2).mean()) for name in ('history', 'current')}
        records.append({'world': spec, 'group': group, 'states': len(world.states),
                        'distinct_views': int(len(np.unique(world.views, axis=0))),
                        'mean_single_view_entropy_bits': float(entropy.mean()),
                        'mean_history_entropy_bits': float(result['history'][1].mean()),
                        'mean_current_entropy_bits': float(result['current'][1].mean()),
                        'history_MSE_future_given': error['history'], 'current_MSE_future_given': error['current'],
                        'trajectories': args.trajectories,
                        'cells_without_anchor_samples': int(np.isnan(fields['map_value']).sum()),
                        'exact_occupancy_min_over_max': float(fields['occupancy'].min() / fields['occupancy'].max())})
        rows.append((spec, world, render, fields, examples, sham_mask(layout)))

    scales = {key: np.nanmax([np.nanmax(r[3][key]) for r in rows]) for key, _, _ in FIELDS}
    fig, axes = plt.subplots(len(rows), 2 + len(FIELDS), figsize=(2.3 * (2 + len(FIELDS)), 2.4 * len(rows)),
                             squeeze=False, constrained_layout=True)
    for r, (spec, world, render, fields, examples, sham) in enumerate(rows):
        ax = axes[r, 0]
        ax.imshow(render)
        for x, y in np.argwhere(sham):
            ax.add_patch(plt.Rectangle((x * 12, y * 12), 12, 12, fill=False, ec='#d6604d', lw=1.2, ls='--'))
        ax.set_ylabel(spec, fontsize=9)
        for c, (key, title, cmap) in enumerate(FIELDS, start=1):
            colormap = plt.get_cmap(cmap).copy()
            colormap.set_bad('#5a5a5a')
            im = axes[r, c].imshow(grid_image(world, fields[key], SIZE), cmap=colormap, vmin=0, vmax=scales[key])
            if r == len(rows) - 1:
                fig.colorbar(im, ax=axes[:, c], location='bottom', shrink=0.8, label=title)
        mosaic = np.ones((2 * 56 + 4, 2 * 56 + 4, 3), np.uint8) * 255
        for k, (_, frame) in enumerate(examples[:4]):
            i, j = divmod(k, 2)
            mosaic[i * 60:i * 60 + 56, j * 60:j * 60 + 56] = frame[:56, :56]
        axes[r, -1].imshow(mosaic)
        if r == 0:
            axes[r, 0].set_title('Render (sham cells dashed)', fontsize=8)
            for c, (_, title, _) in enumerate(FIELDS, start=1):
                axes[r, c].set_title(title, fontsize=8)
            axes[r, -1].set_title('Egocentric views facing north', fontsize=8)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.savefig(args.output / 'cards.png', dpi=130)
    (args.output / 'cards.json').write_text(json.dumps({'protocol': str(PROTOCOL.relative_to(ROOT)),
                                                        'future_movement': 'given', 'worlds': records}, indent=2) + '\n')
    for rec in records:
        print(json.dumps(rec))


if __name__ == '__main__':
    main()
