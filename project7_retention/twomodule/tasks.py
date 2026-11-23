"""Reward tasks of the two-module system. Each is a batched environment with the interface
system.collect uses:

    n_actions, obs_dim, act_dim, T, terminal      (terminal: the episode ends at T, no bootstrap)
    reset(rng, B) -> s
    observe(s, a, t, key) -> obs_t (B, obs_dim), efference_t (B, act_dim), label_t (B,)
    step(s, a, rng, t) -> s', reward (B,)
    observe_last(s, T, key) -> obs_T (B, obs_dim)

Bandit and CuedTMaze are the known-answer tests of the actor-critic (optimum known in closed
form). RoomGoal is the first task of the program: the translated rooms (deciding_run.json,
rooms_translation), reward on each entry into a goal cell of room A. Its twin cell in room B
looks the same from inside the room, so the reward depends on `room`, which the ideal observer
identifies after the junction (section 5.9) and which the random-walk networks partly fold.
"""
from __future__ import annotations

import numpy as np

from project7_retention.training import bridge
from project7_retention.training.sampler import to_device


def _onehot(a, n):
    return np.eye(n, dtype=np.float32)[np.asarray(a, np.int64)]


class Bandit:
    """Two arms with Bernoulli rewards p; T pulls per episode; the observation is a constant 1.
    Optimum: T x max(p) per episode."""

    n_actions, obs_dim, act_dim, terminal = 2, 1, 2, True

    def __init__(self, p=(0.2, 0.8), T=10):
        self.p, self.T = np.asarray(p, float), int(T)
        self.optimum = self.T * float(self.p.max())

    def reset(self, rng, B):
        return np.zeros(B, np.int64)

    def observe(self, s, a, t, key):
        return np.ones((len(s), 1), np.float32), _onehot(a, 2), np.full(len(s), -1)

    def observe_last(self, s, T, key):
        return np.ones((len(s), 1), np.float32)

    def step(self, s, a, rng, t):
        return s, (rng.random(len(s)) < self.p[a]).astype(np.float32)


class CuedTMaze:
    """A cue (left or right) at t = 0, `delay` blank corridor steps, the junction seen at
    t = T - 2, the choice at t = T - 1 (T = delay + 3); reward 1 when the choice equals the cue.
    The choice is made from the state that has read the junction view (system.py: timing).
    Optimum: 1 per episode; a policy without the cue gets 0.5."""

    n_actions, obs_dim, act_dim, terminal = 2, 3, 2, True

    def __init__(self, delay=2):
        self.delay, self.T = int(delay), int(delay) + 3
        self.optimum = 1.0

    def reset(self, rng, B):
        return rng.integers(0, 2, B)

    def observe(self, s, a, t, key):
        o = np.zeros((len(s), 3), np.float32)
        if t == 0:
            o[np.arange(len(s)), s] = 1.0
        if t == self.T - 2:
            o[:, 2] = 1.0
        return o, _onehot(a, 2), s.copy()

    def observe_last(self, s, T, key):
        return np.zeros((len(s), 3), np.float32)

    def step(self, s, a, rng, t):
        r = (a == s).astype(np.float32) if t == self.T - 1 else np.zeros(len(s), np.float32)
        return s, r


class RoomGoal:
    """A pomdp World with reward 1 on entry into a goal cell (from another cell; turning in place
    is not entry), with `refractory` steps after a reward during which entries pay nothing.
    Observations and efference copy are bridge.encode's for the World's layout (train.py's input),
    one step at a time, observation noise keyed by (network seed, update * (T + 1) + t)."""

    terminal = False

    def __init__(self, world, goal_cells=((9, 2),), refractory=0, T=200):
        self.world, self.lay, self.T = world, bridge.layout(world), int(T)
        self.nxt = world.deterministic_next()
        if self.nxt is None:
            raise ValueError('RoomGoal steps deterministic worlds only')
        cells = {tuple(int(x) for x in c) for c in goal_cells}
        self.goal = np.array([(int(c), int(r)) in cells for c, r, _ in world.pose])
        if not self.goal.any():
            raise ValueError(f'no state of the world lies in the goal cells {sorted(cells)}')
        self.goal_cells, self.refractory = sorted(cells), int(refractory)
        self.n_actions, self.obs_dim, self.act_dim = world.A, self.lay.obs_dim, self.lay.act_dim
        self._since = None

    def reset(self, rng, B):
        self._since = np.full(B, 10 ** 9)
        return np.array([self.world.sample_start(rng) for _ in range(B)], np.int64)

    def _enc(self, s, a, t, key):
        b = int(key[1]) * (self.T + 1) + int(t)
        enc = bridge.encode(self.world, self.lay, np.stack([s, s], 1), np.asarray(a, np.int8)[:, None],
                            int(key[0]), b, 'room')
        obs, act, lab = to_device([enc], 'cpu')
        return obs[0, :, 0], act[0, :, 0], lab[0, :, 0]

    def observe(self, s, a, t, key):
        o, e, lb = self._enc(s, a, t, key)
        return o, e, lb.numpy()

    def observe_last(self, s, T, key):
        return self._enc(s, np.zeros(len(s), np.int64), T, key)[0]

    def step(self, s, a, rng, t):
        s2 = self.nxt[np.asarray(a, np.int64), s]
        self._since += 1
        hit = self.goal[s2] & ~self.goal[s] & (self._since > self.refractory)
        self._since[hit] = 0
        return s2, hit.astype(np.float32)
