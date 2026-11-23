"""Planted checks for project7_retention/analysis/interp/interp.py (exploratory interpretability, 22 Nov 2026).
Each metric must recover a known answer and return the negative answer where the effect is absent."""
import numpy as np
import pytest

from project7_retention.analysis.interp import interp as ip


def _planted_groups(rng, G=30, K=2, H=40, n=50, axis=None, noise=0.1):
    """Group means at random positions; class c adds (c - mean) * axis (a fixed latent axis)."""
    sums, counts = np.zeros((G, K, H)), np.full((G, K), float(n))
    for g in range(G):
        m = rng.normal(size=H)
        for c in range(K):
            x = m + (c - (K - 1) / 2) * axis + noise * rng.normal(size=(n, H))
            sums[g, c] = x.sum(0)
    return sums, counts


def test_latent_subspace_recovers_planted_axis():
    rng = np.random.default_rng(0)
    u = np.zeros(40); u[3] = 1.0
    sums, counts = _planted_groups(rng, axis=2 * u)
    R, I = ip.residual_rows(sums, counts, 20)
    Q = ip.top_subspace(R.T)
    assert ip.subspace_overlap(Q, u[:, None]) > 0.95
    # negative: no latent axis -> the subspace holds no more of u than chance
    sums0, _ = _planted_groups(rng, axis=0 * u)
    R0, _ = ip.residual_rows(sums0, counts, 20)
    Q0 = ip.top_subspace(R0.T)
    assert ip.subspace_overlap(Q0, u[:, None]) < 0.5


def test_additive_shares_sum_to_one_and_recover_source():
    rng = np.random.default_rng(1)
    rec = rng.normal(size=(20, 10))
    parts = {'rec': rec, 'obs': 0 * rec, 'act': 0 * rec}
    sh = ip.additive_shares(parts, rec)
    assert sh['rec'] == pytest.approx(1.0) and sh['obs'] == pytest.approx(0.0)
    parts = {'rec': rec, 'obs': rng.normal(size=rec.shape), 'act': rng.normal(size=rec.shape)}
    sh = ip.additive_shares(parts, sum(parts.values()))
    assert sum(sh.values()) == pytest.approx(1.0)


def test_stationarity_separates_persistent_and_travelling_codes():
    rng = np.random.default_rng(2)
    rows = rng.normal(size=(30, 50))
    idx = np.stack([np.arange(30), np.zeros(30, int)], 1)
    c_same, _ = ip.matched_cosine(rows, idx, rows + 0.1 * rng.normal(size=rows.shape), idx)
    c_trav, _ = ip.matched_cosine(rows, idx, rng.normal(size=rows.shape), idx)
    assert c_same > 0.95 and abs(c_trav) < 0.15


def test_sequentiality_planted():
    H, B = 60, 6
    seq = np.full((H, B), 0.01)
    seq[np.arange(H), np.arange(H) % B] = 1.0         # each unit peaks at its own bin
    ent, ridge, _ = ip.sequentiality(seq)
    assert ent > 0.95 and ridge > 20
    rng = np.random.default_rng(3)
    flat = np.ones((H, B)) + 0.01 * rng.random((H, B))  # persistent code: every unit active at every lag
    ent_f, ridge_f, _ = ip.sequentiality(flat)
    assert ridge_f < 1.1


def test_schur_nonnormality_planted():
    rng = np.random.default_rng(4)
    A = rng.normal(size=(30, 30))
    S = A + A.T                                      # normal
    r, he = ip.schur_nonnormality(S)
    assert r < 1e-6 and he < 1e-6
    chain = np.diag(np.ones(29), -1) * 2 + 0.1 * np.eye(30)   # feedforward chain (Goldman 2009)
    r2, he2 = ip.schur_nonnormality(chain)
    assert r2 > 10 and he2 > 0.9


def test_eff_rank_and_concentration():
    rng = np.random.default_rng(5)
    U, _ = np.linalg.qr(rng.normal(size=(50, 3)))
    V, _ = np.linalg.qr(rng.normal(size=(50, 3)))
    assert ip.eff_rank(U @ V.T) == pytest.approx(3.0, rel=1e-6)
    u = np.zeros(100); u[:5] = 1
    n50, n90, pr = ip.concentration(u)
    assert n50 == 3 and n90 == 5 and pr == pytest.approx(0.05)


def test_fixed_points_bistable_tanh():
    torch = pytest.importorskip('torch')
    u = torch.tensor([1.0, 0.0], dtype=torch.float64)
    W = 2 * torch.outer(u, u)
    F = lambda h: torch.tanh(h @ W.T)  # noqa: E731
    H0 = torch.tensor([[0.3, 0.2], [-0.4, 0.1], [0.05, -0.3]], dtype=torch.float64)
    relaxed, fp, q0, q1 = ip.find_fixed_points(F, H0, n_iter=200, polish=50)
    xs = 0.957504                                    # root of x = tanh(2x)
    assert np.allclose(np.abs(fp[:, 0]), xs, atol=1e-4) and np.allclose(fp[:, 1], 0, atol=1e-6)
    assert np.sign(fp[0, 0]) == 1 and np.sign(fp[1, 0]) == -1
    ev, _, _ = ip.jacobian_eigs(F, torch.from_numpy(fp[0]))
    assert abs(ev[0]) == pytest.approx(2 * (1 - xs ** 2), abs=1e-4)
    # negative: a contracting linear map has the single fixed point 0
    F2 = lambda h: 0.5 * h  # noqa: E731
    _, fp2, _, _ = ip.find_fixed_points(F2, H0, n_iter=200, polish=20)
    assert np.abs(fp2).max() < 1e-8


def test_dark_pair_separation_planted():
    """The stage's attractor-memory measure: pairs that start +-0.1 along u keep their separation in a bistable net and
    lose it in a contracting one."""
    torch = pytest.importorskip('torch')
    u = torch.tensor([1.0, 0.0], dtype=torch.float64)
    for W, persists in ((2 * torch.outer(u, u), True), (0.5 * torch.eye(2, dtype=torch.float64), False)):
        ha = torch.tensor([[0.1, 0.0]], dtype=torch.float64)
        hb = -ha
        for _ in range(1000):
            ha, hb = torch.tanh(ha @ W.T), torch.tanh(hb @ W.T)
        ratio = float((ha - hb)[0, 0] / 0.2)
        assert (ratio > 5) if persists else (abs(ratio) < 1e-6)


def test_cca_planted():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(2000, 10))
    R, _ = np.linalg.qr(rng.normal(size=(10, 10)))
    assert ip.mean_cca(X, X @ R) > 0.999
    assert ip.mean_cca(X, rng.normal(size=(2000, 10))) < 0.1


def test_adjacency_rate_planted():
    G = 20
    adj = np.zeros((G, G), bool)
    for g in range(G):
        adj[g, (g + 1) % G] = adj[(g + 1) % G, g] = True
    rng = np.random.default_rng(7)
    walk = np.cumsum(rng.choice([-1, 1], size=300)) % G
    assert ip.adjacency_rate(walk, adj)[0] == 1.0
    jumps = rng.integers(0, G, size=300)
    assert ip.adjacency_rate(jumps, adj)[0] < 0.3


def test_readout_ablation_planted():
    """Removing the subspace the readout uses raises the loss; removing an orthogonal one does not."""
    rng = np.random.default_rng(8)
    H = 30
    Hs = rng.normal(size=(3000, H))
    w = np.zeros(H); w[0] = 3.0
    y = 1 / (1 + np.exp(-Hs @ w))
    mu = Hs.mean(0)
    mse = lambda Hm: float(((1 / (1 + np.exp(-Hm @ w)) - y) ** 2).mean())  # noqa: E731
    e0 = np.zeros((H, 1)); e0[0] = 1
    e5 = np.zeros((H, 1)); e5[5] = 1
    assert mse(Hs - (Hs - mu) @ e0 @ e0.T) > 0.05
    assert mse(Hs - (Hs - mu) @ e5 @ e5.T) == pytest.approx(0.0, abs=1e-12)


def test_make_step_matches_layernorm_cell():
    torch = pytest.importorskip('torch')
    from utils.thetaRNN import LayerNormRNNCellEager
    torch.manual_seed(0)
    cell = LayerNormRNNCellEager(12, 20)
    with torch.no_grad():
        cell.bias.normal_()
    x, h = torch.randn(5, 12), torch.rand(5, 20)
    ref = cell(x, torch.zeros(5, 20), (h, 0))[0]
    F = ip.make_step(cell.weight_ih.detach().double(), cell.weight_hh.detach().double(), cell.bias.detach().double())
    assert torch.allclose(F(x.double(), h.double()).float(), ref, atol=1e-5)
