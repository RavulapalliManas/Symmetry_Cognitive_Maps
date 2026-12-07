"""Geometry follow-up (project7_retention/analysis/geometry_followup/measures.py, section 40, workstream G).
Known answers only; no network is read. Run with -s to print measured values (lines start GFU)."""
from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.stats import t as t_dist

from project7_retention.analysis import geometry_g3 as g3
from project7_retention.analysis.geometry_followup import measures as ms


def _report(name, **v):
    print('GFU', name, ' '.join(f'{k}={x:.4f}' if isinstance(x, float) else f'{k}={x}' for k, x in v.items()))


# ---------------------------------------------------------------- statistics
def test_t_ci_matches_scipy():
    v = np.array([0.2, 0.5, 0.1, 0.9, 0.4])
    r = ms.t_ci(v)
    h = t_dist.ppf(0.975, 4) * v.std(ddof=1) / np.sqrt(5)
    assert r['mean'] == pytest.approx(v.mean()) and r['hi'] - r['mean'] == pytest.approx(h)
    assert ms.t_ci([np.nan, 1.0])['n'] == 1


def test_spearman_known_values():
    x = np.arange(20.0)
    assert ms.spearman(x, x ** 3) == pytest.approx(1.0)
    assert ms.spearman(x, -x) == pytest.approx(-1.0)
    assert np.isnan(ms.spearman(x, np.ones(20)))
    rng = np.random.default_rng(0)
    r = ms.spearman(rng.normal(size=4000), rng.normal(size=4000))
    _report('spearman_independent', rho=r)
    assert abs(r) < 0.05


def test_cluster_bootstrap_planted_and_null():
    rng = np.random.default_rng(1)
    cl = np.repeat(np.arange(12), 5)
    x = rng.normal(size=60) + np.repeat(rng.normal(size=12) * 3, 5)
    y = x + rng.normal(size=60) * 0.3                              # planted dependence
    r = ms.cluster_bootstrap_spearman(x, y, cl, n_boot=500)
    assert r['lo'] > 0.6 and r['rho'] > 0.8
    y0 = rng.normal(size=60) + np.repeat(rng.normal(size=12) * 3, 5)  # independent, shared cluster offsets
    r0 = ms.cluster_bootstrap_spearman(x, y0, cl, n_boot=500)
    _report('cluster_null', rho=r0['rho'], lo=r0['lo'], hi=r0['hi'])
    assert r0['lo'] < 0.05 < r0['hi'] + 0.6 and r0['lo'] < 0.5


def test_exact_permutation_p():
    x = np.arange(6.0)
    r = ms.exact_permutation_p(x, x)
    assert r['n_perm'] == 720 and r['p'] == pytest.approx(1 / 720)
    assert ms.exact_permutation_p(x, x[::-1])['p'] == pytest.approx(1.0)


# ---------------------------------------------------------------- ridge readout (G7)
def _cells(n_cells=100, heads=4, d=40, seed=0):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n_cells), heads)
    return rng, g, rng.normal(size=(n_cells * heads, d))


def test_ridge_recovers_a_planted_linear_map():
    rng, g, X = _cells()
    Y = X @ rng.normal(size=(40, 3)) + rng.normal(size=(400, 3)) * 0.05
    r = ms.ridge_cv_r2(X, Y, g, alpha=10.0)
    _report('ridge_planted', r2=r['mean_r2'])
    assert r['mean_r2'] > 0.97


def test_ridge_on_noise_gives_no_positive_r2():
    rng, g, X = _cells(seed=2)
    Y = rng.normal(size=(400, 5))
    r = ms.ridge_cv_r2(X, Y, g, alpha=100.0)
    _report('ridge_noise', r2=r['mean_r2'])
    assert r['mean_r2'] < 0.02


def test_ridge_folds_hold_whole_cells():
    """Targets that depend only on the cell, code a pure cell identifier: held-out cells cannot be read, so R^2 is
    not positive. With random folds over states (headings split) the same data would give R^2 near 1."""
    rng = np.random.default_rng(3)
    g = np.repeat(np.arange(100), 4)
    X = np.eye(100)[g] + rng.normal(size=(400, 100)) * 0.01
    Y = rng.normal(size=(100, 2))[g]
    r = ms.ridge_cv_r2(X, Y, g, alpha=1.0)
    _report('ridge_identity_code', r2=r['mean_r2'])
    assert r['mean_r2'] < 0.05


def test_ridge_handles_infinite_targets():
    rng, g, X = _cells(seed=4)
    Y = X @ rng.normal(size=(40, 2))
    Y[:50, 1] = np.inf
    r = ms.ridge_cv_r2(X, Y, g, alpha=10.0)
    assert r['r2'][0] > 0.99 and r['r2'][1] > 0.99 and r['n'] == [400, 350]


def test_goal_targets_are_manhattan_in_an_open_box():
    from project7_retention.pomdp import layouts
    w = layouts.make('box', width=12, height=12, barrier=0, hd='full', hd_noise=0.0, seed=0, vision_sigma=0.0)
    cells = np.unique(w.pose[:, :2], axis=0)
    goals = np.array([0, 17, 100])
    T, inv = ms.goal_targets(w.pose[:, :2], goals)
    man = np.abs(w.pose[:, None, :2] - cells[goals][None]).sum(-1)
    assert np.array_equal(T, man)


def test_g7_readout_place_code_high_and_shuffle_low():
    from project7_retention.pomdp import layouts
    w = layouts.make('box', width=12, height=12, barrier=0, hd='full', hd_noise=0.0, seed=0, vision_sigma=0.0)
    M = g3.place_code(w, units=200, width=2.0, seed=0)
    goals = ms.goal_cells(len(np.unique(w.pose[:, :2], axis=0)), 20, 0)
    T, inv = ms.goal_targets(w.pose[:, :2], goals)
    r = ms.g7_readout(M, np.arange(w.N), T, inv, alphas=(10.0,))
    _report('g7_place_code', r2=r['r2_alpha10'], shuffled=r['r2_shuffled_alpha10'], n=r['n_states'])
    assert r['r2_alpha10'] > 0.85 and r['r2_shuffled_alpha10'] < 0.05 and r['n_goals'] == 20


def test_g7_readout_random_code_has_no_readout():
    from project7_retention.pomdp import layouts
    w = layouts.make('box', width=12, height=12, barrier=0, hd='full', hd_noise=0.0, seed=0, vision_sigma=0.0)
    M = np.random.default_rng(0).normal(size=(w.N, 200))
    goals = ms.goal_cells(len(np.unique(w.pose[:, :2], axis=0)), 20, 0)
    T, inv = ms.goal_targets(w.pose[:, :2], goals)
    r = ms.g7_readout(M, np.arange(w.N), T, inv, alphas=(100.0,))
    assert r['r2_alpha100'] < 0.05


# ---------------------------------------------------------------- autocorrelation length (G4)
def _ou_paths(ell, P=60, T=200, D=64, seed=0):
    """Straight-line paths (one cell per step along x); D independent AR(1) processes with correlation
    exp(-lag / ell): the first 1/e crossing is exactly ell cells."""
    rng = np.random.default_rng(seed)
    phi = np.exp(-1.0 / ell)
    V = np.zeros((P, T, D))
    V[:, 0] = rng.normal(size=(P, D))
    for t in range(1, T):
        V[:, t] = phi * V[:, t - 1] + np.sqrt(1 - phi ** 2) * rng.normal(size=(P, D))
    xy = np.zeros((P, T, 2))
    xy[..., 0] = np.arange(T)
    return V.astype(np.float32), xy, np.zeros((P, T), int)


@pytest.mark.parametrize('ell', [4.0, 8.0, 16.0])
def test_autocorr_length_recovers_the_planted_length(ell):
    V, xy, hd = _ou_paths(ell)
    r = ms.autocorr_length(V, xy, hd, lags=range(1, 80), r_max=80)
    _report('autocorr_planted', ell=ell, length=r['length_cells'], steps=r['length_steps'])
    assert r['crossed'] and r['length_cells'] == pytest.approx(ell, rel=0.15)
    assert r['length_steps'] == pytest.approx(ell, rel=0.15)


def test_autocorr_white_views_cross_at_once_and_smooth_views_do_not_cross_in_range():
    V, xy, hd = _ou_paths(4.0)
    white = np.random.default_rng(1).normal(size=V.shape).astype(np.float32)
    r = ms.autocorr_length(white, xy, hd, lags=range(1, 40), r_max=40)
    assert r['crossed'] and r['length_cells'] <= 1.0
    V2, xy2, hd2 = _ou_paths(200.0)
    r2 = ms.autocorr_length(V2, xy2, hd2, lags=range(1, 20), r_max=20)
    assert not r2['crossed'] and np.isnan(r2['length_cells'])


def test_autocorr_heading_filter_drops_cross_heading_pairs():
    V, xy, hd = _ou_paths(8.0)
    hd2 = np.tile((np.arange(200) % 2)[None], (60, 1))             # alternate headings: odd lags change heading
    a = ms.autocorr_length(V, xy, hd, lags=range(1, 40), r_max=40)
    b = ms.autocorr_length(V, xy, hd2, lags=range(1, 40), r_max=40)
    assert b['n_pairs'] < a['n_pairs'] and b['length_cells'] == pytest.approx(a['length_cells'], rel=0.2)


# ---------------------------------------------------------------- Lee blocks and partition correlation (G2)
@pytest.fixture(scope='module')
def lee_world():
    from project7_retention.pomdp import layouts
    return layouts.make('lee_shapes', shape='all', hd='full', hd_noise=0.0, seed=0, vision_sigma=0.0)


def test_lee_blocks_match_the_shape_latent_and_the_open_partitions(lee_world):
    from project7_retention.pomdp import layouts
    w = lee_world
    cells, inv = np.unique(w.pose[:, :2], axis=0, return_inverse=True)
    bid, pid = ms.lee_block_index(cells)
    assert (bid >= 0).all() and pid.min() >= 0 and pid.max() == 35
    shape_cell = np.zeros(len(cells), int)
    shape_cell[inv.ravel()] = w.latents['shape'].label
    assert np.array_equal(bid // 9, shape_cell)                       # the same shape index as the world's latent
    n_open = [int(np.sum(np.array(m))) for m in layouts.LEE_SHAPES.values()]
    per_block = np.bincount(bid, minlength=90)
    for i, n in enumerate(n_open):
        assert (per_block[i * 9:(i + 1) * 9] > 0).sum() == n         # open partitions of each shape
        assert set(per_block[i * 9:(i + 1) * 9]) <= {0, 36}          # a partition is whole or absent
    _report('lee_blocks', open_partitions=int((per_block > 0).sum()), cells=len(cells))


def test_partition_pv_corr_known_answers(lee_world):
    w = lee_world
    cells, _ = np.unique(w.pose[:, :2], axis=0, return_inverse=True)
    bid, pid = ms.lee_block_index(cells)
    rng = np.random.default_rng(0)
    by_pos = rng.normal(size=(36, 30))
    F_same = by_pos[pid]                                              # features depend on the position in the partition only
    R = ms.partition_pv_corr(F_same, bid, pid)['R']
    present = np.bincount(bid, minlength=90) > 0
    assert np.allclose(R[np.ix_(present, present)], 1.0)
    assert np.isnan(R[~present]).all()
    F_ind = rng.normal(size=(len(cells), 30))                         # independent per cell
    R2 = ms.partition_pv_corr(F_ind, bid, pid)['R']
    off = R2[np.ix_(present, present)][np.triu_indices(present.sum(), 1)]
    _report('pv_independent', mean=float(off.mean()), sd=float(off.std()))
    assert abs(off.mean()) < 0.02 and off.std() < 0.2
    F_mix = by_pos[pid] + 1.0 * rng.normal(size=(len(cells), 30))     # shared pattern plus noise: between 0 and 1
    R3 = ms.partition_pv_corr(F_mix, bid, pid)['R']
    off3 = R3[np.ix_(present, present)][np.triu_indices(present.sum(), 1)]
    assert 0.2 < off3.mean() < 0.8


def test_matrix_spearman_known_answers():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(30, 30))
    A = A + A.T
    assert ms.matrix_spearman(A, A) == pytest.approx(1.0)
    assert ms.matrix_spearman(A, np.exp(A)) == pytest.approx(1.0)
    B = rng.normal(size=(30, 30))
    B = B + B.T
    assert abs(ms.matrix_spearman(A, B)) < 0.15
    shape = np.repeat(np.arange(6), 5)
    iu = np.triu_indices(30, 1)
    cross = shape[iu[0]] != shape[iu[1]]
    assert ms.matrix_spearman(A, A, shape, cross_only=True) == pytest.approx(1.0)
    A2 = A.copy()
    A2[np.ix_(range(5), range(5))] = rng.normal(size=(5, 5))          # change only within-shape entries of shape 0
    assert ms.matrix_spearman(A, A2, shape, cross_only=True) == pytest.approx(1.0)


# ---------------------------------------------------------------- field measures on planted codes (G1, reused function)
def _bump_code(w, sig_row, sig_col, centres):
    """One unit per (row, col) centre: a Gaussian bump over the cell, same for every heading."""
    r, c = w.pose[:, 1].astype(float), w.pose[:, 0].astype(float)
    return np.stack([np.exp(-((r - rc) ** 2) / (2 * sig_row ** 2) - ((c - cc) ** 2) / (2 * sig_col ** 2)) for rc, cc in centres], 1)


def test_field_elongation_of_a_planted_stretched_field():
    from project7_retention.pomdp import layouts
    w = layouts.make('box', width=12, height=48, barrier=0, hd='full', hd_noise=0.0, seed=0, vision_sigma=0.0)
    rng = np.random.default_rng(0)
    centres = np.stack([rng.uniform(10, 38, 60), rng.uniform(3, 9, 60)], 1)
    iso = g3.field_measures(*g3.cell_maps(w, _bump_code(w, 2.0, 2.0, centres), np.ones(w.N)))
    st = g3.field_measures(*g3.cell_maps(w, _bump_code(w, 6.0, 1.5, centres), np.ones(w.N)))
    _report('field_elongation', isotropic=iso['median_log2_elongation'], stretched=st['median_log2_elongation'],
            n_iso=iso['n_tuned'], n_st=st['n_tuned'])
    assert abs(iso['median_log2_elongation']) < 0.5
    assert st['median_log2_elongation'] > 1.5 and st['n_tuned'] > 30


def test_second_field_across_a_barrier_is_counted_for_two_field_units_only():
    from project7_retention.pomdp import layouts
    from project7_retention.analysis.geometry_followup.score import barrier_arg
    doc = dict(params=dict(family='box', width=18, height=18, barrier=8))
    w = layouts.make('box', width=18, height=18, barrier=8, hd='full', hd_noise=0.0, seed=0, vision_sigma=0.0)
    one = _bump_code(w, 1.5, 1.5, [(3, 9)] * 3)
    r, c = w.pose[:, 1].astype(float), w.pose[:, 0].astype(float)
    two = np.stack([np.exp(-((r - 4) ** 2 + (c - 9) ** 2) / 4.5) + np.exp(-((r - 15) ** 2 + (c - 9) ** 2) / 4.5)] * 3, 1)
    f1 = g3.field_measures(*g3.cell_maps(w, one, np.ones(w.N)), *barrier_arg(doc))
    f2 = g3.field_measures(*g3.cell_maps(w, two, np.ones(w.N)), *barrier_arg(doc))
    _report('second_field', one=f1['frac_second_field_across_barrier'], two=f2['frac_second_field_across_barrier'])
    assert f1['frac_second_field_across_barrier'] == 0.0 and f2['frac_second_field_across_barrier'] == 1.0


def test_bvc_code_gives_the_same_code_in_all_headings_and_is_wall_dependent():
    from project7_retention.pomdp import layouts
    w = layouts.make('box', width=12, height=12, barrier=0, hd='full', hd_noise=0.0, seed=0, vision_sigma=0.0)
    M = g3.bvc_code(w, seed=20)
    cells, inv = np.unique(w.pose[:, :2], axis=0, return_inverse=True)
    inv = inv.ravel()
    assert np.allclose(M, M[np.argmax(inv[None] == inv[:, None], 1)])
    corner = np.flatnonzero((w.pose[:, 0] == 1) & (w.pose[:, 1] == 1))[0]
    centre = np.flatnonzero((w.pose[:, 0] == 6) & (w.pose[:, 1] == 6))[0]
    assert not np.allclose(M[corner], M[centre])
