"""Learned successor models for the competitor comparison (task of 21 Nov 2026), trained by TD(0) on the
same path stream as a network.

    TabularSR(N, gamma, alpha)          Stachenfeld et al. 2017: M over the true Markov states, learned by
                                        M[s] += alpha (e_s + gamma M[s'] - M[s]), one transition at a time in
                                        path order (classic TD(0), numba); the state is given
    LinearSF(D, gamma, alpha, K=1)      successor features (Barreto et al. 2017) over an observation vector phi:
                                        psi = W phi, W += alpha / (n c) sum_t delta_t phi_t^T with
                                        delta_t = phi_t + gamma W phi_{t+1} - W phi_t. K = 1 is one map for the
                                        whole world (the "environment-wide" SR of Pecirno and Keinath 2025);
                                        K > 1 keeps one W per compartment and uses the W of the compartment the
                                        agent occupies at t (their "multi-SR": the compartment is given)

Both start at the identity (M = I, W = I): the SR at gamma = 0, so the code at step 0 is the input itself
(the one-hot state, or the observation). The TD fixed point does not depend on this start. TabularSR updates
sequentially; LinearSF takes one step per batch along the batch-mean TD direction (every transition reads W from
before the batch). A synchronous batch sum for TabularSR diverged in the 8-cell track test (about 200 summed
updates per state per batch); it was replaced before any run.

c is the mean squared norm of phi over the first batch, fixed at the first update, so alpha is a step per unit
input energy. TD with a constant step leaves a residual error of order alpha in M; the analytic limit
(models/successor.py) is reported next to every learned value.

Memory: TabularSR N x N x 8 bytes (620^2 x 8 = 3.1 MB). LinearSF K x D x D x 8 (3 x 147^2 x 8 = 0.5 MB) plus (n, D) arrays (1,600 x 147 x 8 = 1.9 MB each).
"""
from __future__ import annotations

import numba
import numpy as np


@numba.njit(cache=True)
def _td_rows(M, s, s1, gamma, alpha):
    N = M.shape[1]
    d = np.empty(N)
    for i in range(len(s)):
        a, b = s[i], s1[i]
        for j in range(N):
            d[j] = gamma * M[b, j] - M[a, j]
        d[a] += 1.0
        for j in range(N):
            M[a, j] += alpha * d[j]


class TabularSR:
    def __init__(self, N: int, gamma: float = 0.95, alpha: float = 0.05):
        if not 0 <= gamma < 1:
            raise ValueError('gamma must be in [0, 1)')
        self.N, self.gamma, self.alpha = N, gamma, alpha
        self.M = np.eye(N)
        self.n_updates = 0

    def update(self, states: np.ndarray) -> None:
        """states (n, T + 1): one TD(0) sweep over every transition s_t -> s_{t+1} of the batch."""
        st = np.ascontiguousarray(states, np.int64)
        for i in range(len(st)):                         # path order: transitions of path i, then path i + 1
            _td_rows(self.M, st[i, :-1], st[i, 1:], self.gamma, self.alpha)
        self.n_updates += 1


class LinearSF:
    def __init__(self, D: int, gamma: float = 0.95, alpha: float = 0.05, K: int = 1):
        if not 0 <= gamma < 1:
            raise ValueError('gamma must be in [0, 1)')
        self.D, self.gamma, self.alpha, self.K = D, gamma, alpha, K
        self.W = np.stack([np.eye(D) for _ in range(K)])
        self.c = None
        self.n_updates = 0

    def update(self, phi: np.ndarray, comp: np.ndarray | None = None) -> None:
        """phi (n, T + 1, D) observation vectors of a batch of paths; comp (n, T + 1) compartment index of each
        step (K > 1), the compartment occupied at t selects the W for both psi_t and psi_{t+1} (the agent's
        current map predicts the future, as in the multi-SR)."""
        x = phi[:, :-1].reshape(-1, self.D).astype(np.float64)
        x1 = phi[:, 1:].reshape(-1, self.D).astype(np.float64)
        if self.c is None:
            self.c = float((x ** 2).sum(1).mean())
        k = np.zeros(len(x), int) if comp is None else comp[:, :-1].ravel()
        step = self.alpha / (len(x) * self.c)
        newW = self.W.copy()
        for j in range(self.K):
            m = k == j
            if not m.any():
                continue
            W = self.W[j]
            delta = x[m] + self.gamma * x1[m] @ W.T - x[m] @ W.T
            newW[j] += step * delta.T @ x[m] * (len(x) / max(int(m.sum()), 1))
        self.W = newW
        self.n_updates += 1

    def code(self, phi: np.ndarray, comp: np.ndarray | None = None) -> np.ndarray:
        """psi (..., D) for phi (..., D); comp (...) selects W per step when K > 1."""
        x = np.asarray(phi, np.float64)
        if self.K == 1 or comp is None:
            return x @ self.W[0].T
        out = np.empty_like(x)
        for j in range(self.K):
            m = comp == j
            out[m] = x[m] @ self.W[j].T
        return out


def lsf_fixed_point(phi: np.ndarray, gamma: float, comp: np.ndarray | None = None, K: int = 1,
                    ridge: float = 1e-8) -> np.ndarray:
    """The LSTD solution that LinearSF converges to on the transitions of phi (n, T + 1, D): per compartment,
    W^T = (X^T (X - gamma X1) + ridge I)^-1 X^T X. Returns (K, D, D)."""
    D = phi.shape[-1]
    x = phi[:, :-1].reshape(-1, D).astype(np.float64)
    x1 = phi[:, 1:].reshape(-1, D).astype(np.float64)
    k = np.zeros(len(x), int) if comp is None else comp[:, :-1].ravel()
    out = np.zeros((K, D, D))
    for j in range(K):
        m = k == j
        A = x[m].T @ (x[m] - gamma * x1[m]) + ridge * np.eye(D)
        out[j] = np.linalg.solve(A, x[m].T @ x[m]).T
    return out
