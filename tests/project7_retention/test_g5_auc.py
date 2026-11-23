"""G5 AUC measure (project7_retention/analysis/g5_auc.py). Known answers only; no network, no world.

Run with -s to print the measured values (lines start G5AUC)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.distance import pdist
from scipy.stats import t as t_dist
from sklearn.metrics import roc_auc_score

from project7_retention.analysis import g5_auc as g5


def _report(name, **v):
    print('G5AUC', name, ' '.join(f'{k}={x:.4f}' if isinstance(x, float) else f'{k}={x}' for k, x in v.items()))


def _states(n=150, seed=0):
    """n points in the plane: d5 stands for a continuous distance, geodesic for an integer, tie-heavy one."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 18, (n, 2))
    d5 = pdist(x)
    geo = np.floor(pdist(x, 'cityblock'))               # integers, many ties, zero for near points
    view = pdist(rng.normal(size=(n, 3)))               # unrelated to x
    return x, dict(pred_k5=d5, geodesic=geo, predv_k0=view)


# ---------------------------------------------------------------- the AUC itself
def test_auc_equals_sklearn_without_ties():
    rng = np.random.default_rng(1)
    d = rng.normal(size=3000)
    pos = rng.random(3000) < 0.1
    assert g5.auc_neg_distance(pos, d) == pytest.approx(roc_auc_score(pos, -d), abs=1e-12)


def test_auc_equals_sklearn_with_ties():
    rng = np.random.default_rng(2)
    d = np.round(rng.normal(size=3000), 1)               # about 60 distinct values: heavy ties
    pos = rng.random(3000) < 0.1
    assert g5.auc_neg_distance(pos, d) == pytest.approx(roc_auc_score(pos, -d), abs=1e-12)


def test_ties_count_half_and_a_constant_score_is_chance():
    pos = np.array([True, True, False, False, False, False])
    assert g5.auc_neg_distance(pos, np.zeros(6)) == 0.5
    # positives 0, 1; negatives 1, 2, 2, 3: wins 4 + 3 = 7... pairs (0 vs all)=4 wins, (1 vs 1)=0.5, (1 vs 2,2,3)=3 wins
    d = np.array([0., 1., 1., 2., 2., 3.])
    assert g5.auc_neg_distance(pos, d) == pytest.approx((4 + 0.5 + 3) / 8)
    assert np.isnan(g5.auc_neg_distance(np.ones(6, bool), d))
    assert np.isnan(g5.auc_neg_distance(np.zeros(6, bool), d))


# ---------------------------------------------------------------- the 1% rule and its tie rule
def test_closest_mask_takes_ceil_one_percent_and_includes_ties():
    dn = np.arange(1000, dtype=float)
    m = g5.closest_mask(dn, 0.01)
    assert m.sum() == 10 and m[:10].all()
    dn = np.arange(1000, dtype=float)
    dn[8:14] = 8.0                                         # ties straddle the 10th value
    m = g5.closest_mask(dn, 0.01)
    assert m.sum() == 14 - 8 + 8                           # values 0-7 plus the six tied at 8 -> 14
    assert m[dn <= 8.0].all() and not m[dn > 8.0].any()
    assert g5.closest_mask(np.zeros(500), 0.01).all()       # all tied: all positive (AUC then undefined)
    assert g5.closest_mask(np.arange(101.0), 0.01).sum() == 2   # ceil(1.01) = 2


# ---------------------------------------------------------------- planted networks
def test_network_following_d5_scores_one_and_geodesic_scores_less():
    x, dist = _states()
    r = g5.score_codes(x, dist)                            # the code IS the plane: network distance = d5
    _report('follows_d5', auc_d5=r['auc_pred_k5'], auc_geo=r['auc_geodesic'], auc_view=r['auc_predv_k0'])
    assert r['auc_pred_k5'] == pytest.approx(1.0, abs=1e-12)
    assert 0.9 < r['auc_geodesic'] < 1 - 1e-4              # nearly right, but its ties blur the top 1%
    assert r['auc_pred_k5'] - r['auc_geodesic'] > 0
    assert 0.35 < r['auc_predv_k0'] < 0.65


def test_network_following_geodesic_scores_one_for_geodesic_and_less_for_d5():
    """A code whose distance equals the integer geodesic distance exactly: the positives are every pair at or below
    the tied threshold, which -geodesic separates perfectly; d_5 cannot."""
    n = 150
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 18, (n, 2))
    geo = np.floor(pdist(x, 'cityblock'))
    dist = dict(pred_k5=pdist(x), geodesic=geo, predv_k0=pdist(rng.normal(size=(n, 3))))

    r = g5.score_codes(np.zeros((n, 1)), dist, dn=geo)
    _report('follows_geodesic', auc_d5=r['auc_pred_k5'], auc_geo=r['auc_geodesic'])
    assert r['auc_geodesic'] == pytest.approx(1.0, abs=1e-12)
    assert r['auc_pred_k5'] < 1.0
    assert r['auc_pred_k5'] - r['auc_geodesic'] < 0


def test_shuffled_network_is_at_chance_for_every_measure():
    x, dist = _states(n=300, seed=4)
    vals = []
    for s in range(20):
        perm = np.random.default_rng(100 + s).permutation(len(dist['pred_k5']))
        dn = pdist(x)[perm]                                # network distances unrelated to the oracle pairs
        r = g5.score_codes(np.zeros((300, 1)), dist, dn=dn)
        vals.append([r['auc_pred_k5'], r['auc_geodesic'], r['auc_predv_k0']])
    m = np.mean(vals, 0)
    _report('shuffle_mean_over_20', d5=float(m[0]), geo=float(m[1]), view=float(m[2]))
    assert np.all(np.abs(m - 0.5) < 0.02)


def test_pair_order_is_pdist_order():
    """A one-dimensional code: network distance |x_i - x_j|. d5 built from the same x in the same order scores 1; the
    geodesic built from a permutation of x scores near chance. A wrong pair order would reverse this."""
    rng = np.random.default_rng(5)
    x = rng.uniform(0, 10, (200, 1))
    dist = dict(pred_k5=pdist(x), geodesic=pdist(rng.permutation(x)), predv_k0=pdist(x))
    r = g5.score_codes(x, dist)
    assert r['auc_pred_k5'] == pytest.approx(1.0, abs=1e-12)
    assert r['auc_predv_k0'] == pytest.approx(1.0, abs=1e-12)
    assert abs(r['auc_geodesic'] - 0.5) < 0.1


def test_identical_states_make_ties_and_same_cell_fraction():
    """Duplicated hidden states give network distance 0 for the duplicate pairs: they are tied and all positive. The
    same-cell diagnostic is the share of positives with geodesic 0."""
    n = 60
    rng = np.random.default_rng(6)
    cell = np.repeat(np.arange(n // 4), 4)                 # four headings per cell
    pos_xy = rng.uniform(0, 20, (n // 4, 2))[cell]
    M = pos_xy.copy()                                      # code identical across the four headings of a cell
    geo = pdist(np.c_[cell, np.zeros(n)], lambda u, v: 0.0 if u[0] == v[0] else 1.0 + abs(u[0] - v[0]))
    dist = dict(pred_k5=pdist(pos_xy), geodesic=geo, predv_k0=pdist(rng.normal(size=(n, 2))))
    r = g5.score_codes(M, dist, frac=0.01)
    assert r['n_pos'] == 90                                # 15 cells x C(4,2) = 90 duplicate pairs, all at distance 0
    assert r['pos_same_cell_frac'] == 1.0
    assert r['auc_geodesic'] == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------- summary
def _part(tag, seed, d5, geo, view, same=0.5):
    return dict(tag=tag, seed=seed, auc_pred_k5=d5, auc_geodesic=geo, auc_predv_k0=view, pos_same_cell_frac=same)


def test_summary_recovers_planted_layout_means_and_the_interval():
    tr, s0 = [], []
    rng = np.random.default_rng(7)
    layouts = [f'g5_{f}_s{i}' for f in ('irregular', 'tree', 'loops') for i in range(7)]
    for li, g in enumerate(layouts):
        for sd in range(20, 25):
            e = 0.01 * li
            tr.append(_part(g, sd, 0.80 + e + 0.001 * sd, 0.70 + e, 0.60))
            s0.append(_part(g, sd, 0.75 + e + 0.001 * sd, 0.72 + e, 0.65))
    out = g5.summarize(tr, s0)
    t = out['trained']
    assert t['n_layouts'] == 21
    assert t['per_layout']['g5_tree_s2']['diff_d5_minus_geodesic']['mean'] == pytest.approx(0.122)
    assert t['per_layout']['g5_tree_s2']['diff_d5_minus_geodesic']['n'] == 5
    assert t['over_layouts']['diff_d5_minus_geodesic']['mean'] == pytest.approx(0.122)
    assert t['over_layouts']['diff_d5_minus_geodesic']['n'] == 21
    assert t['layouts_with_positive_mean']['diff_d5_minus_geodesic'] == 21
    d = out['trained_minus_step0']['over_layouts']['auc_d5']
    assert d['mean'] == pytest.approx(0.05) and d['lo'] == pytest.approx(0.05) and d['hi'] == pytest.approx(0.05)
    assert out['trained_minus_step0']['over_layouts']['auc_view']['mean'] == pytest.approx(-0.05)
    assert out['trained_minus_step0']['over_layouts']['diff_d5_minus_geodesic']['mean'] == pytest.approx(0.07)
    assert set(out['trained']['by_family']) == {'irregular', 'tree', 'loops'}


def test_summary_interval_matches_scipy_on_unequal_layouts():
    rng = np.random.default_rng(8)
    layouts = [f'g5_loops_s{i}' for i in range(21)]
    diffs = rng.normal(0.05, 0.03, 21)
    tr = [_part(g, sd, 0.5 + dd, 0.5, 0.5) for g, dd in zip(layouts, diffs) for sd in range(20, 25)]
    s0 = [_part(g, sd, 0.5, 0.5, 0.5) for g in layouts for sd in range(20, 25)]
    iv = g5.summarize(tr, s0)['trained']['over_layouts']['diff_d5_minus_geodesic']
    h = t_dist.ppf(0.975, 20) * diffs.std(ddof=1) / np.sqrt(21)
    assert iv['mean'] == pytest.approx(diffs.mean()) and iv['lo'] == pytest.approx(diffs.mean() - h) and iv['hi'] == pytest.approx(diffs.mean() + h)
