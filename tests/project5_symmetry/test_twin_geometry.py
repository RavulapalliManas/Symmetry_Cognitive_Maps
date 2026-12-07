"""Known answers for the twin-geometry measures (analysis/twin_geometry.py).

The twin keys, the separations S and S_proj with their left-out-trajectory means, the label flip,
the clustered SE, the ideal-observer accuracy and the bin-averaged half-life fit are each pinned on
cases whose answer is fixed by construction. The last test runs the full selftest (real
trajectories and observer tables, synthetic codes); it needs the datasets on cpu-angad and is
skipped elsewhere.
"""
from __future__ import annotations

import argparse

import numpy as np
import pytest

from project5_symmetry.analysis import field_class as fc
from project5_symmetry.analysis import stage2_retention as s2
from project5_symmetry.analysis import twin_geometry as tg
from project5_symmetry.environments import compartment_arenas as ca


@pytest.mark.parametrize('mode', ca.MODES)
def test_twins_share_a_key(mode):
    st = [(ca.A0[0] + i, ca.A0[1] + j, h) for i in range(ca.SIZE) for j in range(ca.SIZE) for h in range(4)]
    tw = [s2.pair(mode, r, c, h) for r, c, h in st]
    room, key = tg.twin_keys(np.array([(c, r) for r, c, _ in st]), np.array([h for *_, h in st]), mode)
    room2, key2 = tg.twin_keys(np.array([(c, r) for r, c, _ in tw]), np.array([h for *_, h in tw]), mode)
    assert (room == 0).all() and (room2 == 1).all()
    assert np.array_equal(key, key2)
    assert len(np.unique(key)) == tg.NKEY


def test_separation_known_geometry():
    """One key; room A at (+delta + s w, y), room B at (-delta + s w, y), s, y = +-1; every trajectory
    holds all four states, so every left-out mean is exactly (+-delta, 0). Then d_own = sqrt(w^2 + 1),
    d_oth = sqrt((2 delta +- s w)^2 + 1), spread sqrt(w^2 + 1); the twin direction is axis 0, the
    projection from the midpoint is delta + s w (room A) or delta - s w (room B), and s_u = w."""
    delta, w, n_traj = 0.7, 0.4, 8
    H, room, tid, sgn = [], [], [], []
    for p in range(2 * n_traj):
        r = p % 2
        for s in (1.0, -1.0):
            for y in (1.0, -1.0):
                H.append([(delta if r == 0 else -delta) + s * w, y])
                room.append(r); tid.append(p); sgn.append(s if r == 0 else -s)
    H, room, tid, sgn = np.array(H, np.float32), np.array(room), np.array(tid), np.array(sgn)
    key = np.full(len(room), 3)
    P = tg.prepare_sums(H, room, key, tid, np.ones(len(room), bool))
    S, Sp, rms, sd_u = tg.twin_S(H, P)
    assert rms == pytest.approx(np.sqrt(w ** 2 + 1), abs=1e-6)
    assert sd_u == pytest.approx(w, abs=1e-6)
    d_own = np.sqrt(w ** 2 + 1)
    np.testing.assert_allclose(S, (np.sqrt((2 * delta + sgn * w) ** 2 + 1) - d_own) / d_own, atol=1e-6)
    np.testing.assert_allclose(Sp, (delta + sgn * w) / w, atol=1e-5)


def glued(rng, D=20, n_keys=40, n_traj=10, n_per=10, sig_c=1.0):
    """Both rooms drawn from one distribution per key; each trajectory adds its own offset."""
    H, room, key, tid = [], [], [], []
    t = 0
    for k in range(n_keys):
        mu = rng.normal(0, 3, D)
        for r in (0, 1):
            for _ in range(n_traj):
                c = rng.normal(0, sig_c, D)
                H.append(mu + c + rng.normal(0, 1, (n_per, D)))
                room += [r] * n_per; key += [k] * n_per; tid += [t] * n_per
                t += 1
    return np.concatenate(H).astype(np.float32), np.array(room), np.array(key), np.array(tid)


def test_left_out_trajectory_removes_self_bias():
    """In-sample means hold the state's own trajectory offset. Predicted (D = 20, 10 trajectories x
    10 states per room and key, offset and noise SD 1): S = (2/n_traj + 2/N) / (2 sqrt(2) sqrt(1.89))
    = 0.057; S_proj = D (1/n_traj + 1/N) / |m_A - m_B| / s_u = 2.2 / 2.1 / 1.37 = 0.77. Left-out
    means (finite-sample, n_traj = 10): S -0.003, S_proj -0.04."""
    H, room, key, tid = glued(np.random.default_rng(0))
    P = tg.prepare_sums(H, room, key, tid, np.ones(len(room), bool))
    S_naive, Sp_naive, _, _ = (np.nanmean(x) for x in tg.twin_S(H, P, lto=False))
    S_lto, Sp_lto, _, _ = (np.nanmean(x) for x in tg.twin_S(H, P))
    assert S_naive > 0.04
    assert abs(S_lto) < 0.01
    assert Sp_naive > 0.4
    assert abs(Sp_lto) < 0.15


def test_flip_all_trajectories_is_identity():
    """Swapping the room labels of every trajectory swaps the sheets, not the geometry."""
    H, room, key, tid = glued(np.random.default_rng(1), n_keys=10)
    H[room == 0] += 0.5
    P = tg.prepare_sums(H, room, key, tid, np.ones(len(room), bool))
    S0, Sp0, r0, u0 = tg.twin_S(H, P)
    S1, Sp1, r1, u1 = tg.twin_S(H, P, np.ones(len(P['utid']), bool))
    assert np.nanmean(S0) > 0.01 and np.nanmean(Sp0) > 0.1
    assert r0 == pytest.approx(r1, rel=1e-9) and u0 == pytest.approx(u1, rel=1e-9)
    np.testing.assert_allclose(S0, S1, atol=1e-9)
    np.testing.assert_allclose(Sp0, Sp1, atol=1e-9)


def test_cluster_se():
    assert tg.cluster_se([1, 1, 0, 0], [0, 0, 1, 1]) == pytest.approx(0.5)
    v = np.random.default_rng(2).normal(size=50)
    assert tg.cluster_se(v, np.arange(50)) == pytest.approx(v.std(ddof=1) / np.sqrt(50))


def test_ideal_accuracy_counts_ties_as_half():
    assert tg.ideal_accuracy(np.array([1.0, 0.5, 0.2, 0.9])) == pytest.approx(0.625)


def test_fit_half_life_bin_averaged():
    """Exact bin averages of 0.02 + 0.3 2^(-lag / 12) over stage2's wide bins: T, S_inf recovered."""
    hists, y = [], []
    for lo, hi in s2.BINS[4:]:
        v = np.arange(lo, min(hi, 195) + 1)
        c = np.round(1000 * np.exp(-v / 40)) + 1
        hists.append((v, c))
        y.append((c * (0.02 + 0.3 * 2.0 ** (-v / 12))).sum() / c.sum())
    fit = tg.fit_half_life(hists, y)
    assert fit['S_fit_status'] == 'ok'
    assert fit['S_half_life'] == pytest.approx(12, rel=1e-4)
    assert fit['S_inf'] == pytest.approx(0.02, abs=1e-5)


def test_selftest_known_answers(tmp_path):
    if not (fc.DATA / 'compartment/translation').exists():
        pytest.skip('datasets live on cpu-angad')
    a = argparse.Namespace(out_dir=str(tmp_path), max_paths=5000, max_elig=120_000, bin_quota=3000,
                           pre_quota=3000, n_perm=50, threads=4, run1_dir=None)
    checks = tg.selftest(a)
    assert all(c['passed'] for c in checks if c['gate'])
