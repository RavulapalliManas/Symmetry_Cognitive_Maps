"""Trajectory generation that steps a policy one action at a time.

`collect_path` is generate_trajectories.collect_trajectory with one change: the independent draw
of all T actions (generate_trajectories.py:80-83) is replaced by `policy.act` at every step. The
random-number order is kept (policy.begin, env.reset, start cell, start heading), so
`RandomWalk` reproduces collect_trajectory exactly for the same Generator.

`table_path` runs the same loop on the exact-filter tables (ceiling_exact.build_world) and returns
state indices; it must equal `collect_path` state for state (tests). `PathSet` stores paths as state
indices and actions and renders views from the table on demand, in the tensor format of
training.dataset.TrajectoryDataset, so stage2_retention.collect reads it unchanged.

Memory: a PathSet holds N x (T+1) int32 states and N x T int8 actions (10,000 x 201 paths: 8 MB);
views are rendered per path (201 x 147 float32 = 118 kB).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from project5_symmetry.environments.generate_trajectories import _encode_speed_hd


def collect_path(wrapped_env, T: int, policy, rng: np.random.Generator) -> dict:
    inner = wrapped_env.unwrapped
    if float(getattr(inner, 'tint_b', 0.0)):
        raise ValueError('tinted rooms are not supported here')
    obs_size = inner.agent_view_size ** 2 * 3
    policy.begin(rng, T)
    obs = np.empty((T + 1, obs_size), np.float32)
    pos = np.empty((T + 1, 2), np.int32)
    head = np.empty((T + 1,), np.int32)
    actions = np.empty(T, np.int64)
    wrapped_env.reset()
    passable = inner.passable_positions
    start_col, start_row = passable[int(rng.integers(len(passable)))]
    inner.agent_pos = np.array([start_col, start_row])
    inner.agent_dir = int(rng.integers(4))
    obs[0] = wrapped_env.observation(inner.gen_obs())['image'].reshape(-1).astype(np.float32) / 255.0
    pos[0], head[0] = inner.agent_pos, inner.agent_dir
    for t in range(T):
        a = policy.act(t, (int(inner.agent_pos[0]), int(inner.agent_pos[1]), int(inner.agent_dir)), rng)
        actions[t] = a
        raw, *_ = wrapped_env.step(int(a))
        obs[t + 1] = raw['image'].reshape(-1).astype(np.float32) / 255.0
        pos[t + 1], head[t + 1] = inner.agent_pos, inner.agent_dir
    return dict(obs=obs, act_enc=_encode_speed_hd(actions, head), pos=pos, heading=head, actions=actions)


def table_path(world: dict, T: int, policy, rng: np.random.Generator):
    """(states (T+1,), actions (T,)) with states indexing world['states'] = (col, row, heading)."""
    policy.begin(rng, T)
    passable = world['inner'].passable_positions
    c, r = passable[int(rng.integers(len(passable)))]
    s = world['index'][(int(c), int(r), int(rng.integers(4)))]
    states = np.empty(T + 1, np.int32)
    actions = np.empty(T, np.int8)
    states[0] = s
    S = world['states']
    for t in range(T):
        a = policy.act(t, (int(S[s, 0]), int(S[s, 1]), int(S[s, 2])), rng)
        actions[t] = a
        s = int(world['nxt'][a, s])
        states[t + 1] = s
    return states, actions


class PathSet:
    """N paths of length T as state indices; the dataset interface stage2_retention.collect expects."""

    def __init__(self, world: dict, states: np.ndarray, actions: np.ndarray, meta: dict):
        self.world, self.states, self.actions, self.meta = world, states, actions, meta
        self._views = world['obs'].astype(np.float32) / 255.0

    @classmethod
    def generate(cls, world, policy, n: int, T: int, seed: int, meta: dict | None = None):
        """Path j uses its own Generator default_rng([seed, j])."""
        st = np.empty((n, T + 1), np.int32)
        ac = np.empty((n, T), np.int8)
        for j in range(n):
            st[j], ac[j] = table_path(world, T, policy, np.random.default_rng([seed, j]))
        return cls(world, st, ac, dict(meta or {}, policy=getattr(policy, 'name', type(policy).__name__),
                                       n=n, T=T, seed=seed))

    def __len__(self):
        return len(self.states)

    def __getitem__(self, j):
        s, a = self.states[int(j)], self.actions[int(j)].astype(np.int64)
        S = self.world['states'][s]
        head = S[:, 2].astype(np.int32)
        return (torch.from_numpy(self._views[s]), torch.from_numpy(_encode_speed_hd(a, head)),
                torch.from_numpy(S[:, :2].astype(np.float32)), torch.from_numpy(head))

    def digest(self) -> str:
        h = hashlib.sha256()
        h.update(self.states.tobytes()); h.update(self.actions.tobytes())
        return h.hexdigest()

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, states=self.states, actions=self.actions)
        meta = dict(self.meta, sha256=self.digest())
        path.with_suffix('.json').write_text(json.dumps(meta, indent=1, sort_keys=True))

    @classmethod
    def load(cls, world, path):
        path = Path(path)
        d = np.load(path)
        meta = json.loads(path.with_suffix('.json').read_text())
        out = cls(world, d['states'], d['actions'], meta)
        if out.digest() != meta['sha256']:
            raise ValueError(f'{path}: checksum differs from its manifest')
        return out
