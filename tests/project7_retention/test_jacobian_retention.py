"""Known-answer tests of analysis/weights/jacobian_retention.py.

  jvp           the forward-mode product on the network's LayerNorm-ReLU cell equals the full autograd Jacobian.
  linear        the propagated product equals Q^T W^l Q exactly for a linear network.
  finite diff   on the LayerNorm-ReLU cell, the propagated perturbation equals the nonlinear twin difference.
  L5 linear     a cue mode of gain b: half-life ln 2 / ln(1/b) within 10% (absolute and relative to lag 1).
  planted       tanh RNN with a planted slow eigenvalue 0.9 or 0.95: same, within 10%.
  nulls         no slow mode (spectral radius 0.4), or a slow mode the probe does not touch: no half-life.
  overlap       the slow eigenvector span of a planted W holds the planted direction.
"""
import numpy as np
import pytest
import torch

from project7_retention.analysis.weights import jacobian_retention as jr


def _cell(H=40, n_in=7, seed=0):
    from utils.thetaRNN import LayerNormRNNCellEager
    torch.manual_seed(seed)
    cell = LayerNormRNNCellEager(n_in, H).double()
    with torch.no_grad():
        cell.weight_hh.add_(0.5 * torch.eye(H))
        cell.bias.normal_(0, 0.3)

    def step(x, h):
        return cell(x, torch.zeros(len(h), H, dtype=h.dtype), (h, 0))[0]
    return step


def test_jvp_equals_autograd_jacobian():
    step, H = _cell(), 40
    g = torch.Generator().manual_seed(1)
    x, h, v = torch.randn(3, 7, generator=g, dtype=torch.float64), torch.rand(3, H, generator=g, dtype=torch.float64), \
        torch.randn(3, H, generator=g, dtype=torch.float64)
    out = jr.jvp_rows(step, x, h, v)
    for i in range(3):
        J = torch.autograd.functional.jacobian(lambda hh: step(x[i:i + 1], hh[None])[0], h[i])
        assert torch.allclose(out[i], J @ v[i], atol=1e-10)


def test_linear_product_exact():
    rng = np.random.default_rng(0)
    H = 12
    W = rng.standard_normal((H, H)) * 0.3
    Wt = torch.from_numpy(W)
    step = lambda x, h: h @ Wt.T + x  # noqa: E731
    Hs, X, h0 = jr.simulate(lambda x, h: h @ Wt.T + x[:, :H], 2, 30, H, H, rng)
    Q = torch.from_numpy(np.linalg.qr(rng.standard_normal((H, 3)))[0])
    path, t, lag = np.array([0, 0, 1]), np.array([10, 20, 29]), np.array([1, 7, 15])
    M, N2 = jr.propagate(lambda x, h: h @ Wt.T + x[:, :H], Hs, X, h0, path, t, lag, Q)
    for i, l_ in enumerate(lag):
        G = np.linalg.matrix_power(W, l_)
        assert np.allclose(M[i], Q.numpy().T @ G @ Q.numpy(), atol=1e-10)
        assert np.allclose(N2[i], ((G @ Q.numpy()) ** 2).sum(0), atol=1e-10)


def test_propagation_matches_finite_difference_on_layernorm_cell():
    step, H = _cell(), 40
    rng = np.random.default_rng(2)
    X = torch.from_numpy(rng.standard_normal((1, 12, 7)))
    h = torch.from_numpy(rng.random((1, H)) * 0.1)
    hs = []
    for s in range(12):
        h = step(X[:, s], h)
        hs.append(h)
    Hs = torch.stack(hs, 1)
    q = torch.from_numpy(np.linalg.qr(rng.standard_normal((H, 1)))[0])
    eps = 1e-6
    hp = Hs[:, 2] + eps * q[:, 0]
    for s in range(3, 9):
        hp = step(X[:, s], hp)
    fd = (hp - Hs[:, 8])[0] / eps
    M, N2 = jr.propagate(step, Hs, X, torch.zeros(1, H, dtype=torch.float64), [0], [8], [6], q)
    assert np.isclose(M[0, 0, 0], float(fd @ q[:, 0]), rtol=1e-4, atol=1e-6)
    assert np.isclose(N2[0, 0], float(fd @ fd), rtol=1e-4)


@pytest.mark.parametrize('b', [0.75, 0.85, 0.93])
def test_l5_linear_known_half_life(b):
    rng = np.random.default_rng(3)
    step, Q = jr.l5_linear(b, rng=rng)
    r = jr.gt_case('L5', step, 16, 4, b, Q, rng, n=2, T=16, cues=(0,), max_lag=15)
    assert r['passed'], r


@pytest.mark.parametrize('lam', [0.9, 0.95])
def test_planted_slow_mode(lam):
    rng = np.random.default_rng(4)
    step, W, U, Q = jr.tanh_net(120, lam, 0.3, 5, 0.005, rng)
    r = jr.gt_case('planted', step, 120, 5, lam, Q, rng, n=6, T=120, max_lag=100)
    assert r['passed'], r


def test_nulls_report_none():
    rng = np.random.default_rng(5)
    step, W, U, Q = jr.tanh_net(120, 0.4, 0.4, 5, 0.005, rng)
    r = jr.gt_case('null', step, 120, 5, None, Q, rng, n=6, T=120, max_lag=100, slow=False)
    assert r['passed'] and r['T_abs'] < 1, r
    step, W, U, Q = jr.tanh_net(120, 0.97, 0.3, 5, 0.005, rng, probe_fast=True)
    r = jr.gt_case('null fast probe', step, 120, 5, None, Q, rng, n=6, T=120, max_lag=100, slow=False)
    assert r['passed'] and r['T_abs'] < 1, r


def test_reported_rule():
    assert jr.reported(12.0, 5.0) == 12.0
    assert np.isnan(jr.reported(12.0, 0.6))
    assert jr.reported(np.inf, np.inf) == np.inf


def test_slow_overlap_finds_planted_direction():
    rng = np.random.default_rng(6)
    _, W, _, Q = jr.tanh_net(80, 0.97, 0.3, 3, 0.01, rng)
    R = np.linalg.qr(rng.standard_normal((80, 1)))[0]
    res = jr.slow_overlap(W, {'slow': Q.numpy(), 'rand': R}, n_slow=1)
    assert res['moduli'][0] == pytest.approx(0.97)
    assert res['overlap']['slow'] == pytest.approx(1.0, abs=1e-8)
    assert res['overlap']['rand'] < 0.2


def test_finite_response_linear_equals_gain():
    """Linear network: the finite response equals side1^T W^l side1 for every displacement size."""
    rng = np.random.default_rng(7)
    H = 10
    W = rng.standard_normal((H, H)) * 0.25
    Wt = torch.from_numpy(W)
    step = lambda x, h: h @ Wt.T + x[:, :H]  # noqa: E731
    Hs, X, _ = jr.simulate(step, 2, 30, H, H, rng)
    s1 = torch.from_numpy(np.linalg.qr(rng.standard_normal((H, 1)))[0][:, 0])
    path, t, lag, sign = np.array([0, 1]), np.array([12, 25]), np.array([3, 9]), np.array([1.0, -1.0])
    for alpha in (0.01, 3.0):
        r1, rk = jr.finite_response(step, Hs, X, path, t, lag, sign, s1 * alpha, s1[:, None], s1)
        for i, l_ in enumerate(lag):
            g = float(s1 @ torch.from_numpy(np.linalg.matrix_power(W, l_)) @ s1)
            assert r1[i] == pytest.approx(g, rel=1e-8, abs=1e-12)
            assert rk[i] == pytest.approx(abs(g), rel=1e-8, abs=1e-12)


def test_finite_response_bistable_flip_persists():
    """Two stable states (h' = tanh(3 h) on one unit, plus a contracting unit): the linear gain at a stable state is
    small, so a small push decays, but a push across the boundary flips the state and the difference persists."""
    A = torch.tensor([3.0, 0.3], dtype=torch.float64)
    step = lambda x, h: torch.tanh(h * A) + 0 * x[:, :2]  # noqa: E731
    rng = np.random.default_rng(8)
    X = torch.zeros(1, 40, 2, dtype=torch.float64)
    h = torch.tensor([[0.99, 0.0]], dtype=torch.float64)
    hs = []
    for s in range(40):
        h = step(X[:, s], h)
        hs.append(h)
    Hs = torch.stack(hs, 1)
    e0 = torch.tensor([1.0, 0.0], dtype=torch.float64)
    sep = 2 * float(Hs[0, -1, 0])                                   # distance between the two stable states
    path, t, lag = np.zeros(20, int), np.arange(11, 31), np.arange(1, 21)
    small, _ = jr.finite_response(step, Hs, X, path, t, lag, -np.ones(20), e0 * 0.01 * sep, e0[:, None], e0)
    flip, _ = jr.finite_response(step, Hs, X, path, t, lag, -np.ones(20), e0 * 1.0 * sep, e0[:, None], e0)
    assert small[-1] < 0.01                                          # local linear decay
    assert flip[-1] == pytest.approx(1.0, abs=1e-3)                  # the flipped state is held
    del rng
