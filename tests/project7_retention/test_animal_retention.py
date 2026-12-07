"""animal_retention: the reconstruction of time order on synthetic sessions, the spike match, and the estimator on planted codes."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
pytest.importorskip('numba')
from project7_retention.analysis.animal_retention import core, rats as R, synth_path as SP  # noqa: E402


def tau_by_column(col):
    vid, V = R.visits(col, 1.0); t = np.full(len(col), np.nan)
    for i, (c, a, b) in enumerate(V):
        m = np.flatnonzero(vid == i); t[m] = (m - a) * R.DT
    return np.concatenate([t[col == c] for c in range(4)])


@pytest.mark.parametrize('seed', [11, 12])
def test_order_recovered(seed):
    P, r = SP.session(seed)
    raw, t, boxes, cen, th = SP.columns(P, r)
    col, ev, cost, dup = R.align(raw, R.door_flags(raw, cen, th, boxes))
    assert len(col) == len(r) and np.array_equal(np.bincount(col, minlength=5), np.bincount(r, minlength=5))
    a, b = tau_by_column(col.astype(int)), tau_by_column(r)
    assert np.mean(np.abs(a - b) < 0.5) > 0.95


def test_order_wrong_geometry_costs_more():
    P, r = SP.session(13)
    raw, t, boxes, cen, th = SP.columns(P, r)
    good = R.align(raw, R.door_flags(raw, cen, th, boxes))[2]
    bad = [cen[c] + (raw[c] - cen[c]) * [-1, 1] for c in range(4)] + [raw[4]]
    assert R.align(bad, R.door_flags(bad, cen, th, boxes))[2] > good


def test_spike_match_is_monotone_and_exact():
    rng = np.random.default_rng(0)
    Q = np.round(np.cumsum(rng.normal(0, 2, (3000, 2)), 0))
    truth = np.sort(rng.integers(0, 3000, 400))
    lo, hi = R.match(Q[truth], Q)
    assert (lo <= truth).all() and (truth <= hi).all() and (np.diff(lo) >= 0).all() and (np.diff(hi) >= 0).all()
    lo, hi = R.match(np.array([[1e6, 1e6]]), Q)
    assert lo[0] == -1 and hi[0] == -1


def test_visits_merge_short_exits():
    col = np.r_[np.zeros(100), np.full(20, 4), np.zeros(100), np.full(80, 4), np.ones(50)].astype(int)
    vid, V = R.visits(col, 1.0)
    assert [(c, b - a) for c, a, b in V] == [(0, 220), (1, 50)] and (vid[100:120] == -1).all()


def planted(amp, seed=0, V=120, N=15):
    rng = np.random.default_rng(seed)
    P, nd, B = 20, 2, 4
    Sm = core.smooth_matrix(4, 5)
    pos_of, dir_of = np.repeat(np.arange(P), nd), np.tile(np.arange(nd), P)
    label = np.arange(V) % 4
    D = rng.gamma(2, 0.08, (V, B, P * nd))
    base = np.exp(rng.normal(0, 1, (P, N))); base = Sm @ base
    eta = rng.normal(0, 0.7, (4, N))
    K = np.zeros((V, B, P * nd, N), np.float32)
    for b in range(B):
        lam = base[pos_of][None] * np.exp(amp[b] * eta[label])[:, None] * 0.6
        K[:, b] = rng.poisson(lam * D[:, b][..., None])
    return core.Session(K, D, label, pos_of, dir_of, pos_of % 5, Sm, 4, nd)


def curve(s, label=None):
    return core.alpha_curve([core.loglik_terms(s, s.label if label is None else label, core.ALPHAS).sum(-1)])


def test_constant_code_is_flat():
    a = curve(planted([1, 1, 1, 1]))
    assert (np.abs(a - 1) < 0.2).all()


def test_decaying_code_falls_to_zero():
    a = curve(planted([1, 0.6, 0.3, 0.0]))
    assert a[0] > 0.8 and abs(a[3]) < 0.25 and (np.diff(a) < 0.05).all()


def test_no_code_and_permuted_labels_are_zero():
    s = planted([0, 0, 0, 0], N=40)
    assert np.abs(np.mean(curve(s))) < 0.15
    s = planted([1, 1, 1, 1], N=40); rng = np.random.default_rng(1)
    assert np.abs(np.mean([curve(s, core.permuted(s.label, rng)) for _ in range(5)])) < 0.2


def test_rate_change_with_time_does_not_enter():
    s = planted([1, 1, 1, 1], seed=3)
    K = s.K.copy(); rng = np.random.default_rng(2)
    K[:, 3] = rng.binomial(K[:, 3].astype(int), 0.4)
    t = core.Session(K, s.D, s.label, s.pos_of, s.dir_of, s.zone, s.Sm, 4, 2)
    assert abs(curve(t)[3] - curve(s)[3]) < 0.25


def test_zones_equalise_bins():
    s = planted([1, 1, 1, 1])
    tot = [(s.w[b][None] * s.D[:, b]).sum() for b in range(4)]
    assert np.ptp(tot) < 1e-6
