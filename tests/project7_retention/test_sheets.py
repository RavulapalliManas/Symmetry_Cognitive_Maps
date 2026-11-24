"""Planted checks for project7_retention/analysis/manifold/sheets.py (Analysis B, ledger section 39): two sheets with a shared
offset, with a pose-specific offset, displaced along the pose tangent, a single sheet (must read 0), a nonlinear (XOR)
distinction, and a known contraction rate."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project7_retention.analysis.manifold import sheets as sh  # noqa: E402

H, SIDE, B = 120, 12, 3


def pose_map(rng):
    """(G, H) smooth embedding of a SIDE x SIDE pose grid (low-frequency random features)."""
    xy = np.stack(np.meshgrid(np.linspace(0, 1, SIDE), np.linspace(0, 1, SIDE), indexing='ij'), -1).reshape(-1, 2)
    Rf, ph = rng.standard_normal((2, H)) * 1.5, rng.uniform(0, 2 * np.pi, H)
    f = 3 * np.cos(xy @ Rf + ph)
    J = -3 * np.sin(xy @ Rf + ph)[:, None, :] * Rf[None].transpose(0, 1, 2)         # (G, 2, H) tangent vectors
    return xy, f, J


def make(case, offset=1.0, noise=0.3, n_paths=4000, seed=0, visits=1.0, path_dep=True):
    """Sheets with a planted displacement of norm `offset`. case: shared, specific, tangent, single. Returns (acc, T).
    Each path visits random (group, class) cells in bin 1 (and one bin 2); within-path dependence: a path offset."""
    rng = np.random.default_rng(seed)
    xy, f, J = pose_map(rng)
    G = SIDE * SIDE
    u = rng.standard_normal(H); u /= np.linalg.norm(u)
    rand_dirs = rng.standard_normal((G, H)); rand_dirs /= np.linalg.norm(rand_dirs, axis=1, keepdims=True)
    offs = np.zeros((G, H))
    if case == 'shared':
        offs[:] = offset * u
    elif case == 'specific':
        offs[:] = offset * rand_dirs
    elif case == 'tangent':
        a = rng.standard_normal((G, 2))
        d = (a[:, :, None] * J).sum(1)
        offs[:] = offset * d / np.linalg.norm(d, axis=1, keepdims=True)
    acc = sh.Acc(G, 2, B, H, cap=4)
    for lo in range(0, n_paths, 100):
        p = np.arange(lo, lo + 100)
        pn = rng.normal(0, 0.1, (100, H)) if path_dep else np.zeros((100, H))      # a path-wide random state (dependence)
        for _ in range(12):
            g, c = rng.integers(G, size=100), rng.integers(2, size=100)
            b = rng.integers(1, B, size=100)
            x = f[g] + pn + noise * rng.standard_normal((100, H)) + offs[g] * (c == 1)[:, None] * (b == 1)[:, None] \
                + offs[g] * (c == 1)[:, None] * (b == 2)[:, None]
            acc.add(x, g, c, b, p)
    acc.finish()
    acc.planted_u = u
    T = sh.tangent_lookup(sh.pose_means(acc))
    return acc, T, offset, noise


def energy_rows(acc, T, b):
    return sh.bin_stats(acc, b, T, None)


def test_single_sheet_reads_zero():
    acc, T, _, _ = make('single')
    r = energy_rows(acc, T, 1)
    assert r['n_rows'] >= 50
    assert abs(r['sep']) < 0.05 * 1
    assert abs(r['sep_shared']) < 0.05 and abs(r['null_sep']) < 0.05
    # the kNN two-sample statistic also reads 0
    raw = acc.raw
    m = raw['b'] == 1
    k = sh.knn_within_group(raw['h'][m], raw['g'][m], raw['c'][m], raw['p'][m], k=5, kmin=6)
    assert abs(k['knn']) < 0.1


def test_shared_offset():
    acc, T, off, noise = make('shared', offset=1.0)
    r = energy_rows(acc, T, 1)
    spread = r['spread2']
    expect = off ** 2 / spread
    assert abs(r['sep'] / expect - 1) < 0.15
    assert r['shared_frac'] > 0.85                      # constant over poses
    assert r['tangent_frac'] < 0.15                     # a random direction is nearly normal
    assert r['null_sep'] < 0.2 * r['sep']


def test_pose_specific_offset():
    acc, T, off, _ = make('specific', offset=1.0)
    r = energy_rows(acc, T, 1)
    assert abs(r['sep'] - off ** 2 / r['spread2']) < 0.15 * off ** 2 / r['spread2']
    assert r['shared_frac'] < 0.15
    assert r['sep_spec_normal'] > 0.7 * r['sep']


def test_tangent_displacement():
    acc, T, off, _ = make('tangent', offset=0.6)
    r = energy_rows(acc, T, 1)
    assert r['tangent_frac'] > 0.7
    acc2, T2, _, _ = make('specific', offset=0.6)
    assert energy_rows(acc2, T2, 1)['tangent_frac'] < 0.3


def test_two_bins_and_noise_floor_exceeds_null():
    """A finite-n raw distance is biased upwards; the cross-fold energy is not. The equal-n ratio reads 1 for a single sheet and
    above 1 when the sheets are separated."""
    acc, T, _, _ = make('single')
    r0 = energy_rows(acc, T, 2)
    acc1, T1, _, _ = make('shared', offset=1.0)
    r1 = energy_rows(acc1, T1, 2)
    assert 0.7 < r0['raw_between_over_within'] < 1.3
    assert r1['raw_between_over_within'] > 1.5


def test_knn_nonlinear_xor():
    """Two classes with equal means everywhere (XOR of two unit directions at random poses): the linear mean separation is 0,
    the kNN statistic is above 0.4."""
    rng = np.random.default_rng(3)
    G, n = 60, 40
    X, g, c, p = [], [], [], []
    for gg in range(G):
        base = rng.standard_normal(H) * 2
        for cl in (0, 1):
            for j in range(n):
                s1, s2 = rng.choice([-1, 1], 2)
                if (s1 * s2 > 0) != (cl == 0):
                    s1 = -s1
                v = np.zeros(H); v[0], v[1] = s1 * 1.5, s2 * 1.5
                X.append(base + v + 0.15 * rng.standard_normal(H)); g.append(gg); c.append(cl); p.append(len(p) % 4000)
    X, g, c, p = map(np.array, (X, g, c, p))
    k = sh.knn_within_group(X, g, c, p, k=5, kmin=12)
    assert k['knn'] > 0.4
    # class means agree
    for gg in range(5):
        m0, m1 = X[(g == gg) & (c == 0)].mean(0), X[(g == gg) & (c == 1)].mean(0)
        assert np.linalg.norm(m0 - m1) < 2.0


def test_known_contraction_rate():
    """A linear recurrence with gain 0.95 along u and 0.6 elsewhere: contraction rate -log 0.95 along u, -log 0.6 along a
    random normal direction."""
    import torch
    rng = np.random.default_rng(5)
    h_dim = 60
    u = rng.standard_normal(h_dim); u /= np.linalg.norm(u)
    W = 0.6 * np.eye(h_dim) + (0.95 - 0.6) * np.outer(u, u)
    Wt = torch.from_numpy(W).float()

    def step(x, h):
        return h @ Wt.T + x * 0
    n = 8
    Hs = np.zeros((n, sh.L_T, h_dim), np.float32)
    Xs = np.zeros((n, sh.L_T, h_dim), np.float32)
    U = torch.from_numpy(np.tile(u, (n, 1))).float()
    c = sh.contraction(step, torch.from_numpy(Xs), torch.from_numpy(Hs), U, sh.L_T).numpy()
    assert np.allclose(c, -np.log(0.95), atol=1e-3)
    v = rng.standard_normal((n, h_dim)); v -= np.outer(v @ u, u); v /= np.linalg.norm(v, axis=1, keepdims=True)
    c2 = sh.contraction(step, torch.from_numpy(Xs), torch.from_numpy(Hs), torch.from_numpy(v).float(), sh.L_T).numpy()
    assert np.allclose(c2, -np.log(0.6), atol=1e-2)


def test_twonn_known_dimension():
    rng = np.random.default_rng(7)
    X = np.concatenate([rng.uniform(0, 1, (2000, 2)), np.zeros((2000, 1))], 1) @ rng.standard_normal((3, 50))
    r = sh.twonn_pr(X, 2000)
    assert abs(r['twonn'] - 2) < 0.5
    Y = rng.standard_normal((1500, 8)) @ rng.standard_normal((8, 50))
    assert 4 < sh.twonn_pr(Y, 1500)['twonn'] < 12


def test_cv_inner_unbiased():
    rng = np.random.default_rng(0)
    v = rng.standard_normal(40)
    est = []
    for _ in range(300):
        D = v[None] + 2.0 * rng.standard_normal((2, 40))
        est.append(sh.cv_inner(D[:, None])[0])
    assert abs(np.mean(est) - (v @ v)) < 4
    z = [sh.cv_inner(2.0 * rng.standard_normal((2, 40))[:, None])[0] for _ in range(500)]
    assert abs(np.mean(z)) < 5


def _planted_step(acc, slow=0.9, fast=0.5):
    """A linear step, gain `slow` along the planted class direction, `fast` elsewhere (exact: the planted unit vector)."""
    import torch
    u = acc.planted_u
    W = fast * np.eye(H) + (slow - fast) * np.outer(u, u)
    Wt = torch.from_numpy(W).float()
    return (lambda x, h: h @ Wt.T + x * 0), W


def _anchors(n, seed=1):
    rng = np.random.default_rng(seed)
    a = dict(g=rng.integers(SIDE * SIDE, size=n), c=rng.integers(2, size=n), q=rng.integers(4, size=n))
    Z = np.zeros((n, sh.L_T, H), np.float32)
    return a, Z


def test_transport_cross_rate_unbiased_at_few_visits_naive_not():
    """Planted displacement rate -log 0.9 = 0.105. Record: the first transport test (unit-direction rates) demanded a margin
    above 0.3 from an assumed fast-mode rate and read 0.284; the bar was wrong (a random direction overlaps the slow
    mode; its exact rate over 10 steps is computed below) and was replaced by exact two-sided expectations. The parent
    then required the cross-product estimator. Averaged over independent plants, the cross rate is unbiased at 800 paths;
    the naive rate is biased upward by more than 0.02."""
    rates = {}
    for n_paths in (800, 12000):
        cr, nv, rel = [], [], []
        for seed in range(8 if n_paths == 800 else 2):
            acc, T, _, _ = make('shared', offset=1.0, n_paths=n_paths, seed=10 + seed)
            step, _ = _planted_step(acc)
            a, Z = _anchors(400, seed)
            r = sh.transport(step, acc, T, a, Z, Z, np.ones(H), seed, n_boot=20)
            assert r['n_anchors'] >= 50
            cr.append(r['c_cross']); nv.append(r['c_naive']); rel.append(r['reliability'])
        rates[n_paths] = (np.mean(cr), np.std(cr) / np.sqrt(len(cr)), np.mean(nv), np.mean(rel))
    true = -np.log(0.9)
    cross, se, naive, rel = rates[800]
    assert rel < 0.5                                                       # few visits: the estimate is mostly noise
    assert abs(cross - true) < max(0.01, 3 * se), rates
    assert naive - true > 0.02, rates
    assert abs(rates[12000][0] - true) < 0.01 and abs(rates[12000][2] - true) < 0.02, rates


def test_transport_controls_and_null():
    acc, T, _, _ = make('shared', offset=1.0, n_paths=3000)
    step, W = _planted_step(acc)
    a, Z = _anchors(400)
    r = sh.transport(step, acc, T, a, Z, Z, np.ones(H), 0, n_boot=50)
    rng = np.random.default_rng(0)
    V = rng.standard_normal((6000, H)); V /= np.linalg.norm(V, axis=1, keepdims=True)
    E = (V @ np.linalg.matrix_power(W, sh.L_T).T) ** 2
    exp_normal = float(-np.log(E.sum(1).mean()) / (2 * sh.L_T))             # pooled energy of a random direction
    assert abs(r['c_normal'] - exp_normal) < 0.05
    assert abs(r['c_cross'] + np.log(0.9)) < 0.02
    assert r['margin_normal_minus_cross'] > 0.1
    assert r['kept_frac'] > 0 and r['den_z'] > 2
    # isotropic step: the sheet contracts like every other direction
    import torch
    I = torch.from_numpy(0.7 * np.eye(H)).float()
    r0 = sh.transport(lambda x, h: h @ I.T + x * 0, acc, T, a, Z, Z, np.ones(H), 0, n_boot=20)
    assert abs(r0['margin_normal_minus_cross']) < 1e-4 and abs(r0['c_cross'] + np.log(0.7)) < 1e-4


def test_transport_single_sheet_is_below_the_noise_floor():
    """No sheet displacement: the pooled cross denominator is not above its noise floor (the network-level drop rule)."""
    acc, T, _, _ = make('single', n_paths=3000)
    import torch
    Wt = torch.from_numpy(0.6 * np.eye(H)).float()
    a, Z = _anchors(400)
    r = sh.transport(lambda x, h: h @ Wt.T + x * 0, acc, T, a, Z, Z, np.ones(H), 0, n_boot=200)
    assert abs(r['den_z']) < 2.5 and abs(r['reliability']) < 0.2


def _states(n, seed):
    """S2-like states: n x 500, a 40-dimensional correlated core plus small noise, and a pose sign s = sign of a core coordinate."""
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((40, 500))
    z = rng.standard_normal((n, 40))
    X = z @ M * 0.3 + 0.1 * rng.standard_normal((n, 500))
    return X, np.sign(z[:, 0]), z, rng


def test_decoders_linear_and_xor_and_null():
    """Linear code: all families read it (the nonlinear ones contain the linear one). Null: all read 0.5. A sign-flipped
    (pose-dependent) code, invisible to a linear readout, is read by a nonlinear family."""
    n = 1200
    X, s, z, rng = _states(n, 0)
    grp = np.arange(n) // 3
    c = rng.integers(0, 2, n)
    v = rng.standard_normal(500); v /= np.linalg.norm(v)
    def acc(Xp):
        pr = sh.decode_cv(Xp, c, grp)
        return {k: sh.balanced_acc(p, c)['bal'] for k, p in pr.items()}
    null = acc(X)
    assert all(0.44 < a < 0.56 for a in null.values()), null
    lin = acc(X + 1.5 * (2 * c - 1)[:, None] * v)
    assert lin['lin'] > 0.8 and lin['poly2'] > 0.8 and lin['rbf'] > 0.75, lin
    xor = acc(X + 2.5 * ((2 * c - 1) * s)[:, None] * v)
    assert abs(xor['lin'] - 0.5) < 0.08, xor
    assert max(xor['rbf'], xor['poly2'], xor['mlp']) > 0.65, xor
