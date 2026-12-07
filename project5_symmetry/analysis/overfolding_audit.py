"""Audit the pilot's paired-action value and corridor silence definitions.

This decomposes an existing estimand; it does not estimate a Bayes-risk gap.
Peak arrays: 12 * S * S * 8 bytes, plus S * 147 * 8 bytes.
At the explicit 600-state cap this is below 36 MB, excluding imports.
Run one condition at a time, under a 2 GiB process memory limit.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from project5_symmetry.environments.overfolding import Maze, conditions


def audit(condition, k=5, max_states=600):
    maze = Maze(condition)
    if len(maze.states) > max_states:
        raise ValueError('state cap exceeded')
    pairs = maze.pairs[maze.silent[maze.pairs[:, 0]]]
    # Direct subtraction avoids cancellation in the distance identity.
    cost = np.empty((len(maze.states), len(maze.states)))
    for i, view in enumerate(maze.views):
        cost[i] = np.mean((maze.views - view)**2, axis=1) / 4
    interior = (maze.room[:, None] >= 0) & (maze.room[None, :] >= 0)
    components = []
    for mask in (interior, ~interior):
        future = cost * mask
        values = [float(future[pairs[:, 0], pairs[:, 1]].mean())]
        for _ in range(k):
            future = sum(p * future[maze.next[:, a, None], maze.next[None, :, a]]
                         for a, p in enumerate(maze.probs))
            values.append(float(future[pairs[:, 0], pairs[:, 1]].mean()))
        components.append(values)
    rendered_silent = np.zeros(len(maze.states), dtype=bool)
    for i, (r, c, h) in enumerate(maze.states):
        twin = (r + 13 if r <= 11 else r - 13, c, h)
        j = maze.index.get(twin)
        if j is not None:
            rendered_silent[i] = (np.allclose(maze.views[i], maze.views[j], rtol=0, atol=1e-10)
                                  and np.array_equal(maze.heading_code[i], maze.heading_code[j]))
    old = maze.value(k)
    total = float(np.mean(np.sum(components, axis=0)))
    np.testing.assert_allclose(total, old['V'], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(rendered_silent[maze.room >= 0], maze.silent[maze.room >= 0])
    return dict(condition=condition.name, n_states=len(maze.states), n_silent_pairs=len(pairs),
                V=total, V_both_targets_interior=float(np.mean(components[0])),
                V_any_target_outside=float(np.mean(components[1])),
                by_lag_both_interior=components[0], by_lag_any_outside=components[1],
                n_corridor_states=int((maze.room < 0).sum()),
                n_corridor_silent_rendered=int(((maze.room < 0) & rendered_silent).sum()),
                n_silence_disagreements=int((rendered_silent != maze.silent).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-states', type=int, default=600)
    args = parser.parse_args()
    names = ('baseline', 'landmark_wall_c0.1', 'landmark_centre_c0.25', 'landmark_corner_c1')
    rows = [audit(conditions()[name], max_states=args.max_states) for name in names]
    result = dict(estimand='paired primitive actions, uniform silent starts, trainer lags 0..5',
                  checks='direct squared differences match existing value; interior silence agrees', rows=rows)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
