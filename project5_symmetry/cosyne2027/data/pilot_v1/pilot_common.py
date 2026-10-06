"""Shared helpers for the Cosyne pilot reanalysis (cosyne_pilot_v1). No training.

Imports the UNCHANGED modules of ~/symm/repo (stage2_retention, ceiling_exact, worth_exact) and the
UNCHANGED overfolding environment of ~/symm/overfolding_dev (loaded by file path; it is absent from the
repo copy; every module it imports is byte-identical in both trees, checked 2026-10-06 with cmp).

Landmark world: the exact-filter world of ceiling_exact.build_world (translation geometry, N = 400 states)
with its observation table replaced by the overfolding Maze float views of the condition. The observation
key (obs_id) is recomputed from those float views. Geometry, transitions, room labels and twins are unchanged.
Memory: views 400 x 147 x 8 B = 0.5 MB; nothing else large here.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

HOME = Path.home()
REPO = HOME / 'symm/repo'
DEV = HOME / 'symm/overfolding_dev'
sys.path.insert(0, str(REPO))

from project5_symmetry.analysis import ceiling_exact as ce  # noqa: E402
from project5_symmetry.analysis import stage2_retention as s2  # noqa: E402

_spec = importlib.util.spec_from_file_location('overfolding_env', DEV / 'project5_symmetry/environments/overfolding.py')
ofe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ofe)


def condition(name):
    return ofe.conditions()[name]


def maze_for(cond):
    return ofe.Maze(cond)


def landmark_world(maze, base=None):
    """ceiling_exact world with the Maze float views. Returns (W2, views_w (N,147) float64, map w->maze)."""
    W = base if base is not None else ce.build_world(ce.make_world_env('translation'))
    m = np.array([maze.index[(int(r), int(c), int(h))] for c, r, h in W['states']])
    views = maze.views[m].astype(np.float64)
    # Exact float equality defines one observation (the pilot is noise-free).
    _, obs_id = np.unique(views, axis=0, return_inverse=True)
    W2 = dict(W, obs=views * 255.0, obs_id=obs_id.ravel())
    return W2, views, m


def stage2_tables(maze):
    """stage2_retention.render_table, with the Maze float views: same keys (r, c, h), same informative rule
    (paired cell not passable, or views differ, or heading differs)."""
    views = {(int(r), int(c), int(h)): maze.views[i].astype(np.float32) for i, (r, c, h) in enumerate(maze.states)}
    informative = {}
    for s, v in views.items():
        q = s2.pair('translation', *s)
        informative[s] = q not in views or not np.array_equal(v, views[q]) or q[2] != s[2]
    return views, informative


class MazeDataset:
    """Drop-in for LazyTrajectoryDataset: path j is generated on demand from its own rng (seed, j), with the
    pilot's training generator (Maze.sample: uniform start state, paper action probabilities, no noise).
    Returns (obs (T+1,147) float32, act_enc (T,5) float32, pos (T+1,2) float32 (col,row), heading (T+1,))."""

    def __init__(self, maze, n_paths=10000, T=200, seed=0):
        self.maze, self.n, self.T, self.seed = maze, n_paths, T, seed

    def __len__(self):
        return self.n

    def __getitem__(self, j):
        p = self.maze.sample(self.T, np.random.default_rng([self.seed, int(j)]))
        return (torch.from_numpy(p['obs']), torch.from_numpy(p['act_enc']),
                torch.from_numpy(p['pos'].astype(np.float32)), torch.from_numpy(p['heading'].astype(np.int32)))


def maze_paths(maze, W, n, T, seed):
    """Training-generator paths (run_overfolding.path_bank logic) as W-indexed states and speed bits."""
    rng = np.random.default_rng(seed)
    actions = rng.choice(4, (n, T), p=maze.probs)
    st = np.empty((n, T + 1), np.int64)
    st[:, 0] = rng.integers(len(maze.states), size=n)
    for t in range(T):
        st[:, t + 1] = maze.next[st[:, t], actions[:, t]]
    to_w = np.array([W['index'][(int(c), int(r), int(h))] for r, c, h in maze.states])
    return to_w[st[:, :T]], (actions == 2).astype(np.int8), st[:, :T]
