"""The generative process of experiment L5 (master spec Part 8). NOTES.md section 2 defines it.

Indices are 0-based. One episode has observations o_0 .. o_T and actions a_0 .. a_{T-1}.

- Position: p_0 = 0, p_{t+1} = p_t + a_t, a_t = +1 or -1 with probability 1/2 (known actions).
  The position channel reports q_t = p_t / sqrt(T).
- Hidden binary variable z = +1 or -1 with probability 1/2, drawn once per episode.
- Cue channel u: u_{t0} = mu z + xi with xi ~ N(0, 1) and mu = d'/2 (precision d').
  At every other step u_t = sigma xi_t.
- Payoff channel w: w_{t0+D+1} = v z + sigma eta. At every other step w_t = sigma eta_t.
- Network input x_t = (q_t, a_t, u_t, w_t). Target y_t = o_{t+1} = (q_{t+1}, u_{t+1}, w_{t+1}).
  The output at step t that predicts the payoff is t = t0 + D, so the cue reaches it at lag D.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

IN_Q, IN_A, IN_U, IN_W = 0, 1, 2, 3     # input coordinates
OUT_Q, OUT_U, OUT_W = 0, 1, 2           # target coordinates
N_IN, N_OUT = 4, 3


@dataclass(frozen=True)
class Process:
    v: float
    D: int
    dprime: float
    sigma: float
    t0: int = 2
    T: int = 16
    w_input: bool = True     # False: the payoff channel is a target only (diagnostic, NOTES.md 3.7)

    def __post_init__(self):
        if not 0 <= self.D <= self.T - 1 - self.t0:
            raise ValueError(f'D={self.D} needs 0 <= D <= T-1-t0 = {self.T - 1 - self.t0}')

    @property
    def mu(self) -> float:
        return self.dprime / 2.0

    @property
    def t_out(self) -> int:
        """Output step whose target is the payoff observation."""
        return self.t0 + self.D

    @property
    def s(self) -> float:
        """Input-output correlation E[w_{t0+D+1} u_{t0}] = v mu (the only nonzero one of the z mode)."""
        return self.v * self.mu

    @property
    def beta_star(self) -> float:
        """Gain of the ideal linear observer: E[w_pay | u_t0] best linear = beta* u_t0."""
        return self.v * self.mu / (1.0 + self.mu ** 2)

    @property
    def value_linear(self) -> float:
        """Drop in payoff mean squared error when the linear observer uses the cue: v^2 mu^2 / (1 + mu^2)."""
        return self.v ** 2 * self.mu ** 2 / (1.0 + self.mu ** 2)

    def cue_variance(self) -> np.ndarray:
        """C_ii: variance of the cue-channel input at steps i = 0 .. T-1 (diagonal input covariance)."""
        c = np.full(self.T, self.sigma ** 2)
        c[self.t0] = 1.0 + self.mu ** 2
        return c


def sample(procs, batch: int, gen: torch.Generator, dtype=torch.float32):
    """Draw `batch` episodes for each process in `procs` (one per ensemble member).

    Returns x (E, B, T, 4), y (E, B, T, 3), z (E, B). All processes must share t0 and T.
    """
    T, t0 = procs[0].T, procs[0].t0
    assert all(p.T == T and p.t0 == t0 for p in procs)
    E = len(procs)
    v = torch.tensor([p.v for p in procs], dtype=dtype)[:, None]
    mu = torch.tensor([p.mu for p in procs], dtype=dtype)[:, None]
    sg = torch.tensor([p.sigma for p in procs], dtype=dtype)[:, None, None]
    pay = torch.tensor([p.t0 + p.D + 1 for p in procs])

    a = torch.randint(0, 2, (E, batch, T), generator=gen).to(dtype) * 2 - 1
    p = torch.zeros(E, batch, T + 1, dtype=dtype)
    p[:, :, 1:] = torch.cumsum(a, dim=2)
    q = p / np.sqrt(T)
    z = torch.randint(0, 2, (E, batch), generator=gen).to(dtype) * 2 - 1
    u = sg * torch.randn(E, batch, T + 1, generator=gen, dtype=dtype)
    u[:, :, t0] = mu * z + torch.randn(E, batch, generator=gen, dtype=dtype)
    w = sg * torch.randn(E, batch, T + 1, generator=gen, dtype=dtype)
    idx = pay[:, None, None].expand(E, batch, 1)
    w.scatter_(2, idx, (v * z)[:, :, None] + w.gather(2, idx))
    w_in = w[:, :, :T] * torch.tensor([float(p.w_input) for p in procs], dtype=dtype)[:, None, None]
    x = torch.stack([q[:, :, :T], a, u[:, :, :T], w_in], dim=-1)
    y = torch.stack([q[:, :, 1:], u[:, :, 1:], w[:, :, 1:]], dim=-1)
    return x, y, z
