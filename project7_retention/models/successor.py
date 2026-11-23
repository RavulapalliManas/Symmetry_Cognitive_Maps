"""Rival model 1: the successor representation (SR) of a Markov policy on a `World`.

    sr_matrix(P, gamma)        M = sum_t gamma^t P^t = (I - gamma P)^-1, dense
    policy_sr(world, probs, g) M for the world's state chain under action probabilities `probs`
    eigen_code(M, n)           the n leading eigenvectors of the symmetrised SR, the constant mode dropped
    cell_columns(M, cell, K)   M summed over the states of each cell: M_cell[s, j] = sum_{s' in cell j} M[s, s']

The place code of the SR model (Stachenfeld, Botvinick and Gershman 2017): at state s the population
vector is the row M[s, :], so unit j has the tuning M[:, j] over the current state; or the population
is a set of eigenvectors of M. The SR is computed on the true Markov states, so it assumes the state
is known: it has no hidden-state inference. Known-answer tests: tests/project7_retention/test_twins.py.

Memory: N x N x 8 bytes for M (12.5 MB at N = 1,250), twice that during the solve.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def sr_matrix(P, gamma: float) -> np.ndarray:
    """(I - gamma P)^-1 for a row-stochastic P (dense or sparse) and 0 <= gamma < 1."""
    if not 0 <= gamma < 1:
        raise ValueError('gamma must be in [0, 1)')
    P = P.toarray() if sp.issparse(P) else np.asarray(P, float)
    N = P.shape[0]
    if P.shape != (N, N) or np.abs(P.sum(1) - 1).max() > 1e-9:
        raise ValueError('P must be square and row-stochastic')
    return np.linalg.solve(np.eye(N) - gamma * P, np.eye(N))


def policy_sr(world, probs, gamma: float) -> np.ndarray:
    return sr_matrix(world.policy_matrix(probs), gamma)


def eigen_code(M: np.ndarray, n: int) -> tuple:
    """(U (N, n), eigenvalues (n,)): eigenvectors of (M + M^T) / 2 by decreasing eigenvalue, with the
    first (the most constant one) dropped. The sign of each vector is fixed so its largest-|.| entry
    is positive."""
    w, U = np.linalg.eigh(0.5 * (M + M.T))
    order = np.argsort(w)[::-1]
    w, U = w[order], U[:, order]
    first = int(np.argmax(np.abs(U.T @ np.ones(len(M))) / np.sqrt(len(M))))
    keep = [i for i in range(len(w)) if i != first][:n]
    U, w = U[:, keep], w[keep]
    sign = np.sign(U[np.argmax(np.abs(U), 0), np.arange(U.shape[1])])
    return U * sign, w


def cell_columns(M: np.ndarray, cell: np.ndarray, K: int) -> np.ndarray:
    """(N, K): M[s, :] summed over the states of each cell (the SR of arriving at cell j)."""
    out = np.zeros((M.shape[0], K))
    for j in range(K):
        out[:, j] = M[:, cell == j].sum(1)
    return out
