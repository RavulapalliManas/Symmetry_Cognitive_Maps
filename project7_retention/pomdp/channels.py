"""Basic sense channels with known emission models (the StateChannel and ActionChannel
protocols of model.py). Every channel has the three knobs the plan names: what it depends on
(`depends_on`, audited by tests), when it is informative (its table over states), and its noise.

Sensory precision. `dprime(s0, s1)` is the sensitivity index of one observation for two states.
For Gaussian noise it is |mean difference| / sigma. For a symbol channel it is defined through
the best single-observation decision between the two states at equal priors, whose accuracy is
PC = 1/2 + TV/2 (TV = total variation between the two emission distributions), converted with
d' = 2 z(PC). For Gaussian noise PC = Phi(d'/2), so the two definitions agree.

Memory: a likelihood call returns (n, N) float64. Callers chunk n.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _dprime_from_tv(tv: np.ndarray) -> np.ndarray:
    with np.errstate(divide='ignore'):
        return 2.0 * norm.ppf(0.5 + 0.5 * np.clip(tv, 0.0, 1.0))


def _symbols(obs, M: int) -> np.ndarray:
    obs = np.asarray(obs)
    if not np.issubdtype(obs.dtype, np.integer) or (obs.size and (obs.min() < 0 or obs.max() >= M)):
        raise ValueError(f'symbol observations must be integers in [0, {M})')
    return obs.astype(np.int64)


class TableChannel:
    """Vector emission: mean[s] plus independent Gaussian noise of standard deviation sigma on
    every dimension. sigma = 0 is a deterministic emission with an indicator likelihood; it
    matches observations to table rows by their float64 bytes, so pass observations as sampled
    (a round trip through float32 or uint8 no longer matches)."""

    def __init__(self, name: str, mean: np.ndarray, sigma: float = 0.0,
                 depends_on: tuple = ('pose',), predicted: bool = True):
        if sigma < 0:
            raise ValueError('sigma must be >= 0')
        self.name, self.sigma = name, float(sigma)
        self.depends_on, self.predicted = tuple(depends_on), bool(predicted)
        self._mean = np.ascontiguousarray(mean, dtype=np.float64) + 0.0   # -0.0 -> 0.0: rows match by bytes
        if self._mean.ndim != 2:
            raise ValueError('mean must be (N, D)')
        self._rows, self._row_id = np.unique(self._mean, axis=0, return_inverse=True)
        self._row_id = self._row_id.ravel()
        self._sq = (self._rows ** 2).sum(1)
        self._lookup = {r.tobytes(): i for i, r in enumerate(self._rows)}

    def with_sigma(self, sigma: float) -> 'TableChannel':
        return TableChannel(self.name, self._mean, sigma, self.depends_on, self.predicted)

    def mean(self) -> np.ndarray:
        return self._mean

    def spec(self) -> bytes:
        return repr(('table', self.sigma, self.depends_on, self.predicted)).encode() + self._mean.tobytes()

    def sample(self, states: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = self._mean[states]
        if self.sigma:
            out = out + self.sigma * rng.standard_normal(out.shape)
        return out

    def likelihood(self, obs: np.ndarray) -> np.ndarray:
        obs = np.ascontiguousarray(obs, dtype=np.float64)
        if self.sigma == 0:
            try:
                ids = np.fromiter((self._lookup[o.tobytes()] for o in obs), np.int64, len(obs))
            except KeyError:
                raise ValueError(f'{self.name}: an observation matches no state (sigma = 0)') from None
            return (self._row_id[None, :] == ids[:, None]).astype(np.float64)
        d2 = (obs ** 2).sum(1)[:, None] - 2.0 * obs @ self._rows.T + self._sq[None, :]
        d2 -= d2.min(1, keepdims=True)                 # a factor constant in s is dropped
        return np.exp(-0.5 * d2 / self.sigma ** 2)[:, self._row_id]

    def dprime(self, s0: np.ndarray, s1: np.ndarray) -> np.ndarray:
        d = np.linalg.norm(self._mean[s0] - self._mean[s1], axis=-1)
        if self.sigma == 0:
            return np.where(d > 0, np.inf, 0.0)
        return d / self.sigma


class CategoricalChannel:
    """Symbol emission: symbol m with probability P[s, m]. Observations are int symbol indices."""

    def __init__(self, name: str, P: np.ndarray, depends_on: tuple = ('pose',),
                 predicted: bool = False):
        self.name, self.depends_on, self.predicted = name, tuple(depends_on), bool(predicted)
        self.P = np.ascontiguousarray(P, dtype=np.float64)
        if self.P.ndim != 2 or np.abs(self.P.sum(1) - 1).max() > 1e-12 or self.P.min() < 0:
            raise ValueError('P must be (N, M) with rows that sum to 1')
        self._cum = np.cumsum(self.P, axis=1)

    def mean(self) -> np.ndarray:
        return self.P

    def spec(self) -> bytes:
        return repr(('categorical', self.depends_on, self.predicted)).encode() + self.P.tobytes()

    def sample(self, states: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        u = rng.random(np.shape(states))
        return (u[..., None] > self._cum[states][..., :-1]).sum(-1).astype(np.int64)

    def likelihood(self, obs: np.ndarray) -> np.ndarray:
        return self.P[:, _symbols(obs, self.P.shape[1])].T.copy()

    def dprime(self, s0: np.ndarray, s1: np.ndarray) -> np.ndarray:
        return _dprime_from_tv(0.5 * np.abs(self.P[s0] - self.P[s1]).sum(-1))


class ActionCategorical:
    """Efference copy: symbol m with probability C[a, m] given the action a taken."""

    def __init__(self, name: str, C: np.ndarray):
        self.name = name
        self.C = np.ascontiguousarray(C, dtype=np.float64)
        if self.C.ndim != 2 or np.abs(self.C.sum(1) - 1).max() > 1e-12 or self.C.min() < 0:
            raise ValueError('C must be (A, M) with rows that sum to 1')
        self._cum = np.cumsum(self.C, axis=1)

    def spec(self) -> bytes:
        return b'action_categorical' + self.C.tobytes()

    def sample(self, actions: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if np.all((self.C == 0) | (self.C == 1)):       # noise-free: no random numbers drawn
            return self.C.argmax(1)[actions].astype(np.int64)
        u = rng.random(np.shape(actions))
        return (u[..., None] > self._cum[actions][..., :-1]).sum(-1).astype(np.int64)

    def likelihood(self, obs: np.ndarray) -> np.ndarray:
        return self.C[:, _symbols(obs, self.C.shape[1])].T.copy()


def speed_bit(n_actions: int = 4, forward: int = 2) -> ActionCategorical:
    """The paper's efference copy: 1 when the action is forward, else 0 (act_enc[:, 0])."""
    C = np.zeros((n_actions, 2))
    C[:, 0] = 1.0
    C[forward] = (0.0, 1.0)
    return ActionCategorical('speed', C)
