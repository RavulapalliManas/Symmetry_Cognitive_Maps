"""The shared interface: every world is a finite partially observable Markov process.

A `World` holds six things, and every analysis reads the same six:

  layout      `params` (family, parameters, seed) rebuild the world exactly; `spec_hash` pins the tables.
  registry    `latents`: every hidden variable, declared as a labelling of the Markov states.
              Nothing counts as a hidden variable unless it is in the registry.
  channels    `channels`: each sense, with a known emission model that returns a likelihood.
  actions     `actions` and one sparse transition matrix per action; action channels carry the
              efference copy.
  policy      not stored here. A policy is a named object (see `Policy`); the oracle needs its
              action probabilities per state, because the stream depends on the policy.
  oracle      `project7_retention.pomdp.oracle`, which reads only this interface.

Markov state. A state index s in [0, N) is the full hidden state: pose (col, row, heading) plus
any latent that is not a function of pose (trial type, a resampled context) plus any finite
sensor memory (an odour trace). `pose[s]` gives the physical part; several states may share a
pose. A latent is a labelling `label[s]`, so the posterior on a latent is a marginal of the
belief over states.

Filter this interface defines (exact for the model, given the sampled observations):
    b_0(s)      ∝ start(s) L_0(s)
    b_{t+1}(s') ∝ L_{t+1}(s') sum_s b_t(s) sum_a pi(a | s) l_t(a) T_a(s, s')
L_t(s) is the product of the state channels' likelihoods of the observations at step t, and
l_t(a) is the product of the action channels' likelihoods of the efference observation of the
action taken at step t. With a state-independent policy and a noise-free efference copy this is
the filter of project5_symmetry/analysis/ceiling_exact.py.

Memory: a world holds A sparse N x N transitions (nnz = N per action when deterministic) and,
per channel, an N x D table. For the paper's worlds N <= 3,000 and D = 147: under 4 MB.
"""
from __future__ import annotations

import hashlib
import json
import zlib
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import scipy.sparse as sp

OBS_STREAM = 0x0B5E7            # separates observation noise from path draws
DYNAMICS = ('function_of_pose', 'fixed_per_episode', 'changes_at_doorway', 'drifts', 'sensor_memory')


@dataclass(frozen=True)
class Latent:
    """One registry entry.

    label     (N,) int, the value index at each Markov state.
    values    names of the values, len K.
    base      (N,) int. States with the same `base` differ only in this latent (and in what the
              latent implies): the twin states. Resetting the latent to its prior moves belief
              mass within a `base` class and never across classes. A state whose class has one
              member is untouched by a reset (a corridor cell outside both rooms).
    dynamics  how the value changes; one of DYNAMICS.
    """
    name: str
    values: tuple
    label: np.ndarray
    base: np.ndarray
    dynamics: str
    note: str = ''

    def __post_init__(self):
        if self.dynamics not in DYNAMICS:
            raise ValueError(f'{self.name}: dynamics must be one of {DYNAMICS}')
        if self.label.shape != self.base.shape or self.label.ndim != 1:
            raise ValueError(f'{self.name}: label and base must be (N,)')
        if self.label.min() < 0 or self.label.max() >= len(self.values):
            raise ValueError(f'{self.name}: label out of range')
        key = self.base.astype(np.int64) * len(self.values) + self.label
        if len(np.unique(key)) != len(key):
            raise ValueError(f'{self.name}: two states share a base class and a value')

    @property
    def K(self) -> int:
        return len(self.values)


class StateChannel(Protocol):
    """A sense whose emission depends on the current Markov state.

    name        channel name.
    depends_on  the direct arguments of the emission: 'pose' or 'heading', a sensor-memory
                latent, a flag. The worlds of layouts, matched and terrain also name each
                symmetry or context latent whose twin states differ in the channel's mean;
                the odour and head-direction channels name only their direct argument. For
                which latents a channel separates, and how well, use `oracle.precision`.
    predicted   True when the network is trained to predict this channel (enters the loss).
    """
    name: str
    depends_on: tuple
    predicted: bool

    def sample(self, states: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Observations for an array of state indices, shape states.shape + obs_shape."""

    def likelihood(self, obs: np.ndarray) -> np.ndarray:
        """(n, N) array proportional to P(obs[i] | s) for obs of shape (n,) + obs_shape.
        Any factor constant in s may be dropped. A row must not be all zero for an observation
        the channel can emit."""

    def mean(self) -> np.ndarray:
        """(N, D) expected emission per state, in the units the network is trained on."""

    def dprime(self, s0: np.ndarray, s1: np.ndarray) -> np.ndarray:
        """Sensitivity index of one observation for telling state s0[i] from s1[i]."""

    def spec(self) -> bytes:
        """Everything that defines the emission model (tables, noise, flags), for spec_hash."""


class ActionChannel(Protocol):
    """The efference copy: an observation of the action taken at step t."""
    name: str

    def sample(self, actions: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Observations for an array of action indices."""

    def likelihood(self, obs: np.ndarray) -> np.ndarray:
        """(n, A) array proportional to P(obs[i] | a)."""

    def spec(self) -> bytes:
        """Everything that defines the emission model, for spec_hash."""


class Policy(Protocol):
    """Movement policy: a named, logged component (project7_retention/policies.py interface).

    `probs(world)` returns the (N, A) action probabilities when the policy is Markov in the
    world state. The oracle needs it. A policy with internal memory has no `probs`; its memory
    must be declared in the Markov state before the oracle can use it.
    """
    name: str

    def begin(self, rng: np.random.Generator, T: int) -> None: ...

    def act(self, t: int, key: tuple, rng: np.random.Generator) -> int: ...


@dataclass
class World:
    name: str
    params: dict                      # family, parameters, seed: enough to rebuild the world
    actions: tuple                    # action names, len A
    transition: list                  # A sparse (N, N) row-stochastic matrices, T[a][s, s']
    start: np.ndarray                 # (N,) start distribution
    pose: np.ndarray                  # (N, 3) int: col, row, heading (MiniGrid convention)
    latents: dict = field(default_factory=dict)        # name -> Latent
    channels: dict = field(default_factory=dict)       # name -> StateChannel
    action_channels: dict = field(default_factory=dict)  # name -> ActionChannel
    legacy_start: bool = False        # start drawn as (cell, heading), the paper generator's order

    def __post_init__(self):
        N = self.N
        self.transition = [sp.csr_matrix(T) for T in self.transition]
        if len(self.transition) != len(self.actions):
            raise ValueError('one transition matrix per action')
        for a, T in zip(self.actions, self.transition):
            if T.shape != (N, N) or np.abs(np.asarray(T.sum(1)).ravel() - 1).max() > 1e-12:
                raise ValueError(f'transition for {a!r} is not (N, N) row-stochastic')
        if self.start.shape != (N,) or abs(self.start.sum() - 1) > 1e-12 or self.start.min() < 0:
            raise ValueError('start must be a distribution over the N states')
        if self.legacy_start and (N % 4 or np.abs(self.start - 1.0 / N).max() > 1e-15):
            raise ValueError('legacy_start draws a uniform (cell, heading): it needs a uniform start '
                             'over 4 headings per cell')
        for lat in self.latents.values():
            if lat.label.shape != (N,):
                raise ValueError(f'latent {lat.name}: label must be (N,)')

    @property
    def N(self) -> int:
        return len(self.pose)

    @property
    def A(self) -> int:
        return len(self.actions)

    def deterministic_next(self):
        """(A, N) int next-state table when every transition is deterministic, else None."""
        if any(not np.all(np.diff(T.indptr) == 1) for T in self.transition):
            return None
        return np.stack([T.indices.astype(np.int64) for T in self.transition])

    def policy_matrix(self, probs: np.ndarray) -> sp.csr_matrix:
        """P[s, s'] = sum_a pi(a | s) T_a(s, s') for (N, A) or (A,) action probabilities."""
        probs = np.broadcast_to(np.asarray(probs, float), (self.N, self.A))
        return sum(sp.diags(probs[:, a]) @ T for a, T in enumerate(self.transition)).tocsr()

    def spec_hash(self) -> str:
        """sha256 over the parameters and every table that defines the process."""
        h = hashlib.sha256()
        h.update(json.dumps(self.params, sort_keys=True, default=str).encode())
        h.update(self.pose.astype(np.int64).tobytes())
        h.update(self.start.astype(np.float64).tobytes())
        for T in self.transition:
            T = T.tocsr(); T.sort_indices()
            h.update(T.indptr.astype(np.int64).tobytes())
            h.update(T.indices.astype(np.int64).tobytes())
            h.update(T.data.astype(np.float64).tobytes())
        h.update(bytes([self.legacy_start]))
        for name in sorted(self.latents):
            lat = self.latents[name]
            h.update(repr((name, lat.values, lat.dynamics)).encode())
            h.update(lat.label.astype(np.int64).tobytes())
            h.update(lat.base.astype(np.int64).tobytes())
        for name in sorted(self.channels):
            h.update(name.encode()); h.update(self.channels[name].spec())
        for name in sorted(self.action_channels):
            h.update(name.encode()); h.update(self.action_channels[name].spec())
        return h.hexdigest()

    # ------------------------------------------------------------------ generation
    def sample_start(self, rng: np.random.Generator) -> int:
        if self.legacy_start:                 # collect_trajectory's order: cell, then heading
            cell = int(rng.integers(self.N // 4))
            return 4 * cell + int(rng.integers(4))
        return int(rng.choice(self.N, p=self.start))

    def step(self, s: int, a: int, rng: np.random.Generator) -> int:
        T = self.transition[a]
        lo, hi = T.indptr[s], T.indptr[s + 1]
        if hi - lo == 1:
            return int(T.indices[lo])
        return int(rng.choice(T.indices[lo:hi], p=T.data[lo:hi]))

    def sample_path(self, policy, T: int, rng: np.random.Generator):
        """(states (T+1,) int32, actions (T,) int8). Random-number order: policy.begin, start,
        then per step policy.act and, for a stochastic transition only, the next state."""
        policy.begin(rng, T)
        s = self.sample_start(rng)
        states = np.empty(T + 1, np.int32)
        actions = np.empty(T, np.int8)
        states[0] = s
        for t in range(T):
            a = policy.act(t, tuple(int(x) for x in self.pose[s]), rng)
            actions[t] = a
            s = self.step(s, a, rng)
            states[t + 1] = s
        return states, actions

    def sample_paths(self, policy, n: int, T: int, seed: int):
        """n paths; path j uses default_rng([seed, j]), as generate.PathSet does."""
        st = np.empty((n, T + 1), np.int32)
        ac = np.empty((n, T), np.int8)
        for j in range(n):
            st[j], ac[j] = self.sample_path(policy, T, np.random.default_rng([seed, j]))
        return st, ac

    def observe(self, states: np.ndarray, actions: np.ndarray, seed: int, batch: int = 0) -> dict:
        """Sampled observations of every channel along paths: name -> array. State channels
        observe states[:, :T+1]; action channels observe actions. Each channel draws from its
        own Generator default_rng([seed, OBS_STREAM, batch, crc32(name)]), so adding a channel
        does not change another channel's noise, the noise is independent of the path draws of
        `sample_paths` (default_rng([seed, j])), and a caller that observes paths in batches
        passes the batch index to get independent noise per batch."""
        out = {}
        names = sorted(self.channels) + sorted(self.action_channels)
        for name in names:
            rng = np.random.default_rng([seed, OBS_STREAM, batch, zlib.crc32(name.encode())])
            if name in self.channels:
                out[name] = self.channels[name].sample(states, rng)
            else:
                out[name] = self.action_channels[name].sample(actions, rng)
        return out
