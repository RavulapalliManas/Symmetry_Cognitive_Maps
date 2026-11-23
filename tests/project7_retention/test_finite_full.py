"""Known answers of analysis/weights/finite_full.py: per-anchor displacements on a linear network give the linear
gain along the displacement; on a two-state network a push across the boundary is held and a small one decays."""
import numpy as np
import torch

from project7_retention.analysis.weights import finite_full as ff
from project7_retention.analysis.weights import jacobian_retention as jr


def test_linear_gain_along_each_displacement():
    rng = np.random.default_rng(1)
    H = 8
    W = rng.standard_normal((H, H)) * 0.3
    Wt = torch.from_numpy(W)
    step = lambda x, h: h @ Wt.T + x[:, :H]  # noqa: E731
    Hs, X, _ = jr.simulate(step, 2, 20, H, H, rng)
    D = torch.from_numpy(rng.standard_normal((2, H)))
    s1 = torch.from_numpy(rng.standard_normal(H))
    path, t, lag = np.array([0, 1]), np.array([10, 15]), np.array([2, 5])
    r, r1 = ff.finite_rows(step, Hs, X, path, t, lag, D * 5.0, s1)
    for i in range(2):
        G = np.linalg.matrix_power(W, lag[i])
        d = D[i].numpy()
        assert np.isclose(r[i], d @ G @ d / (d @ d))
        assert np.isclose(r1[i], s1.numpy() @ G @ d / (s1.numpy() @ d))


def test_bistable_hold():
    A = torch.tensor([3.0, 0.3], dtype=torch.float64)
    step = lambda x, h: torch.tanh(h * A) + 0 * x[:, :2]  # noqa: E731
    X = torch.zeros(1, 40, 2, dtype=torch.float64)
    h = torch.tensor([[0.99, 0.0]], dtype=torch.float64)
    hs = []
    for s in range(40):
        h = step(X[:, s], h)
        hs.append(h)
    Hs = torch.stack(hs, 1)
    sep = 2 * float(Hs[0, -1, 0])
    e0 = torch.tensor([1.0, 0.0], dtype=torch.float64)
    path, t, lag = np.zeros(20, int), np.arange(11, 31), np.arange(1, 21)
    small, _ = ff.finite_rows(step, Hs, X, path, t, lag, (-0.01 * sep * e0).repeat(20, 1), e0)
    flip, _ = ff.finite_rows(step, Hs, X, path, t, lag, (-1.0 * sep * e0).repeat(20, 1), e0)
    assert small[-1] < 0.01 and abs(flip[-1] - 1) < 1e-3
