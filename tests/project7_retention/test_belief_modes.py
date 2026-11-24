"""Planted checks of analysis/manifold/belief_modes.py (ledger section 39, analysis A). They pass before any network is read."""
import itertools

import numpy as np
import pytest
import scipy.sparse as sp

from project7_retention.analysis.manifold import belief_modes as bm

P_, M_ = 60, 40


# ---------------------------------------------------------------- windowed filter on a toy HMM
def toy(seed=0, N=5, A=2, T=6, n=3):
    rng = np.random.default_rng(seed)
    Ts = [rng.dirichlet(np.ones(N) * 0.4, N) for _ in range(A)]
    pi = np.tile(rng.dirichlet(np.ones(A)), (N, 1))
    C = np.array([[0.8, 0.2], [0.3, 0.7]])
    TT = [sp.csr_matrix(t.T) for t in Ts]
    PT = sp.csr_matrix(sum(pi[:, a][:, None] * Ts[a] for a in range(A)).T)
    Lt = rng.random((n, T, N)) + 0.05
    s = rng.integers(0, 2, (n, T - 1))
    return Ts, pi, C, TT, PT, Lt, s, C.T[s], rng.dirichlet(np.ones(N))


def brute_window(Ts, pi, C, start, Lt, s, t, k):
    """Belief over s_t from observations t-k..t and speed bits t-k..t-1 by enumeration of state paths."""
    N = len(start)
    Pm = sum(pi[:, a][:, None] * Ts[a] for a in range(len(Ts)))
    p = start @ np.linalg.matrix_power(Pm, t - k)
    out = np.zeros(N)
    step = [sum(pi[:, a][:, None] * C[a, b] * Ts[a] for a in range(len(Ts))) for b in (0, 1)]
    for path in itertools.product(range(N), repeat=k + 1):
        v = p[path[0]] * Lt[t - k, path[0]]
        for j in range(1, k + 1):
            v *= step[s[t - k + j - 1]][path[j - 1], path[j]] * Lt[t - k + j, path[j]]
        out[path[-1]] += v
    return out / out.sum()


def test_window_beliefs_match_enumeration_and_full_filter():
    Ts, pi, C, TT, PT, Lt, s, la, start = toy()
    full = bm.full_filter(TT, PT, pi, start, Lt, la)
    for k, B in bm.window_beliefs(TT, PT, pi, start, Lt, la, 5):
        for t in range(k, 6):
            assert np.allclose(B[1, t], brute_window(Ts, pi, C, start, Lt[1], s[1], t, k), atol=1e-12)
        assert np.allclose(B[:, :k + 1], full[:, :k + 1])
    assert np.allclose(B, full)


def test_linear_map_equals_average_over_future_bits():
    Ts, pi, C, TT, PT, Lt, s, la, start = toy()
    O = np.random.default_rng(1).random((5, 3))
    b = np.random.default_rng(2).dirichlet(np.ones(5), 4)
    G = bm.linear_map(PT, TT, pi, C, O, horizon=3)
    pb = pi[0] @ C
    for s0 in (0, 1):
        acc = 0
        for s1, s2 in itertools.product((0, 1), repeat=2):
            lab = np.broadcast_to(C.T[[s0, s1, s2]][None], (4, 3, 2))
            acc = acc + pb[s1] * pb[s2] * bm.roll(TT, PT, pi, O, b, lab, None, np.arange(4), np.zeros(4, int), horizon=3)
        assert np.allclose(b @ G[s0], acc, atol=1e-12)


def test_tower_property_memoryless_gain_zero():
    """A network that is any function of the current observation has gain 0 on every mode (simulated chain, exact observers)."""
    rng = np.random.default_rng(3)
    N, T, n = 4, 40, 1500
    Pm = rng.dirichlet(np.ones(N) * 0.5, N)
    E = rng.dirichlet(np.ones(2) * 0.8, N)                       # binary observation
    start = np.ones(N) / N
    S = np.zeros((n, T), int); S[:, 0] = rng.integers(0, N, n)
    for t in range(1, T):
        S[:, t] = (rng.random(n)[:, None] > Pm[S[:, t - 1]].cumsum(1)).sum(1).clip(max=N - 1)
    x = (rng.random((n, T)) > E[S, 0]).astype(int)
    Lt = E.T[x]
    la = np.ones((n, T - 1, 1))
    TT, PT, pi = [sp.csr_matrix(Pm.T)], sp.csr_matrix(Pm.T), np.ones((N, 1))
    b = bm.full_filter(TT, PT, pi, start, Lt, la)
    b0 = next(iter(bm.window_beliefs(TT, PT, pi, start, Lt, la, 0)))[1]
    O = E
    q, q0 = (b @ Pm @ O).reshape(-1, 2), (b0 @ Pm @ O).reshape(-1, 2)
    r = q - q0
    f = np.array([[0.9, 0.1], [0.2, 0.8]])[x.ravel()]             # an arbitrary memoryless readout
    num, den = ((f - q0) * r).sum(), (r * r).sum()
    assert abs(num / den) < 0.08
    assert ((q - q0) * r).sum() / den == pytest.approx(1.0)


# ---------------------------------------------------------------- planted filters
def planted(seed, n=6000):
    rng = np.random.default_rng(seed)
    # columns differ in cue share, as the world's modes do (8 cue modes, 32 others with a small cue part); with fully random U every
    # share is near 2/12, value and variance are nearly the same order, and no filter could show a value ordering (first run: 2 fails)
    X = rng.standard_normal((5, 12, M_))
    isc = np.zeros(M_, bool); isc[rng.permutation(M_)[:8]] = True
    X[:, :10, isc] *= 0.2
    X[:, 10:, ~isc] *= 0.1
    U = np.linalg.qr(X.reshape(P_, M_))[0]
    s2 = np.exp(-np.linspace(0, 7, M_))
    a = rng.standard_normal((n, M_)) * np.sqrt(s2)
    age = rng.permutation(M_).astype(float) + 1
    w = np.ones(12); w[-2:] = 20.0                                  # 12 columns x 5 horizons; 2 cue columns
    lam = bm.mode_value(s2, U, w)
    share = bm.cue_share(U, 12, w > 1)
    return rng, U, s2, a, age, lam, share, w


def run(a, keep, noise, rng):
    r = a * keep + noise * rng.standard_normal(a.shape)
    return (r * a).sum(0) / (a * a).sum(0)


def top(x, m):
    k = np.zeros(len(x)); k[np.argsort(x)[::-1][:m]] = 1.0
    return k


ALL = np.ones(M_, bool)


def test_mode_value_is_exact_loss_decrease():
    rng, U, s2, a, age, lam, share, w = planted(0)
    r = a @ U.T
    C_U = np.linalg.eigh(r.T @ r / len(r))
    V = C_U[1][:, ::-1][:, :M_]
    W = np.tile(w, 5)
    for i in (0, 5, 20):
        c = r @ V[:, i]
        drop = ((r ** 2 * W).sum(1) - ((r - np.outer(c, V[:, i])) ** 2 * W).sum(1)).mean() / P_
        assert drop == pytest.approx(bm.mode_value(C_U[0][::-1][:M_], V, w)[i], rel=1e-8)


def test_perfect_and_memoryless():
    rng, U, s2, a, age, lam, share, w = planted(1)
    assert np.allclose(run(a, ALL, 0, rng), 1)
    assert np.abs(run(a, ~ALL, 0.02, rng)).max() < 0.05


def test_top_m_gives_value_ordering():
    v = []
    for s in range(10):
        rng, U, s2, a, age, lam, share, w = planted(s)
        v.append(bm.a1_stat(run(a, top(lam, 15), 0.01, rng), lam, s2, age, ALL))
    assert np.mean(v) > 0.2 and min(v) > 0


def test_random_m_gives_no_value_ordering():
    v = []
    for s in range(200):
        rng, U, s2, a, age, lam, share, w = planted(s, n=1500)
        v.append(bm.a1_stat(run(a, rng.permutation(top(lam, 15)), 0.01, rng), lam, s2, age, ALL))
    assert abs(np.mean(v)) < 0.03                                   # sd of one draw about 0.16; se about 0.012


def test_top_variance_filter_is_not_value_ordering():
    v = []
    for s in range(100):
        rng, U, s2, a, age, lam, share, w = planted(s, n=1500)
        v.append(bm.a1_stat(run(a, top(s2, 15), 0.01, rng), lam, s2, age, ALL))
    assert abs(np.mean(v)) < 0.06


def test_low_variance_noise_does_not_create_ordering():
    """Every mode kept (gain 1) plus isotropic output noise up to the size of the largest mode: no value ordering."""
    for noise in (0.05, 0.3, 1.0):
        v = []
        for s in range(100):
            rng, U, s2, a, age, lam, share, w = planted(s, n=1500)
            v.append(bm.a1_stat(run(a, 1.0, noise, rng), lam, s2, age, ALL))
        assert abs(np.mean(v)) < 0.05


def test_unweighted_loss_makes_a1_undefined():
    rng, U, s2, a, age, lam, share, w = planted(2)
    assert np.isnan(bm.a1_stat(run(a, top(s2, 15), 0.01, rng), bm.mode_value(s2, U, np.ones(12)), s2, age, ALL))
    assert bm.a1_variance(run(a, top(s2, 15), 0.01, rng), s2, age, ALL) > 0.3


def test_a2_a3_capacity_versus_no_limit():
    a2c, a3c, a2n, a3n, a2v = [], [], [], [], []
    for s in range(40):
        rng, U, s2, a, age, lam, share, w = planted(s, n=1500)
        lam0 = bm.mode_value(s2, U, np.ones(12))
        g0 = run(a, top(lam0, 15), 0.01, rng)
        gL = run(a, top(lam, 15), 0.01, rng)                         # fixed capacity, ordered by each arm's value
        a2c.append(bm.a2_stat(gL, g0, lam * P_, s2, age, ALL))
        a3c.append(bm.a3_stat(gL, g0, share, s2, ALL, 0.1)['mean'])
        gN = run(a, np.maximum(top(lam0, 15), share > 0.2), 0.01, rng)  # cue modes added, nothing given up
        a2n.append(bm.a2_stat(gN, g0, lam * P_, s2, age, ALL))
        a3n.append(bm.a3_stat(gN, g0, share, s2, ALL, 0.1)['mean'])
        a2v.append(bm.a2_stat(run(a, top(lam0, 15), 0.01, rng), g0, lam * P_, s2, age, ALL))
    assert np.mean(a2c) > 0.2 and np.mean(a3c) < -0.02
    assert np.mean(a2n) > 0.2 and abs(np.mean(a3n)) < 0.005
    assert abs(np.mean(a2v)) < 0.06                                  # same filter twice: no A2


def test_a4_planted():
    rng, U, s2, a, age, lam, share, w = planted(5)
    r2 = np.full(M_, 0.9)
    assert bm.a4_stat(run(a, top(lam, 15), 0.0, rng), r2, lam, ALL, 0.5, 0.3)['diff'] > 0.5
    assert bm.a4_stat(run(a, ALL, 0.0, rng), r2, lam, ALL, 0.5, 0.3)['diff'] == 0
    assert np.isnan(bm.a4_stat(run(a, ALL, 0.0, rng), r2 * 0, lam, ALL, 0.5, 0.3)['diff'])


def test_age50():
    assert bm.age50((1, 2, 4), np.array([0.25, 0.5, 1.0])) == pytest.approx(2.0)
    assert bm.age50((1, 2), np.array([0.1, 0.2])) == np.inf


def test_mode_null_is_calibrated_and_detects():
    """Common mode permutation: with one fixed mode pattern shared by the seeds and unrelated to value, the seed interval alone is
    above 0 far more often than 2.5% of the time; the mode null rejects at about its level. A value ordering is detected."""
    ps, seed_only, det = [], [], []
    for k in range(60):
        rng, U, s2, a, age, lam, share, w = planted(k, n=200)
        shared = rng.standard_normal(M_)                              # one pattern over modes, the same for every seed
        G = shared + 0.1 * rng.standard_normal((9, M_))
        r = bm.mode_null(G, lam, (s2, age), n_perm=400, seed=k)
        ps.append(r['p']); seed_only.append(bm.t_interval(r['per_seed'])['lo'] > 0)
        det.append(bm.mode_null(lam / (lam + np.median(lam)) + 0.05 * rng.standard_normal((9, M_)), lam, (s2, age), n_perm=400, seed=k)['p'] < .05)
    assert np.mean(np.array(ps) < 0.05) < 0.15
    assert np.mean(seed_only) > 0.25
    assert np.mean(det) > 0.9
