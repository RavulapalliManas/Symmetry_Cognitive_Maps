"""Ground truth for analysis/unit_battery.py, before any network is read.

A heading-driven random walk on the 18 x 18 arena carries synthetic units of known type: place (one Gaussian
field away from the walls), head direction (one preferred heading), border (decay from the west wall), grid
(three plane waves at 60 degrees, spacing 7 cells) and noise (independent of cell and heading). Each type must
pass its own score in at least 90% of units, and noise must pass every score in at most 10%. Place and head-
direction units must not pass each other's score. The population checks: an isotropic 10-dimensional code has
participation ratio near 10; place-code cell vectors on an open arena give betti1 = 0 and on a square loop give
betti1 = 1; a room code that differs along one direction gives one room dimension.
"""
from __future__ import annotations

import numpy as np
import pytest

from project7_retention.analysis import unit_battery as B

N_NOISE = 200          # 40 noise units could not decide a 10% bar at a 5% nominal rate (P(>= 5 of 40) = 0.14);
                       # measured on 200: grid 5.5%, head direction 6.5%, place and border 0%, two seeds
STEP = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])      # heading 0 E (+col), 1 S (+row), 2 W, 3 N


def walk(n, seed, side=18):
    rng = np.random.default_rng(seed)
    p, h, P, Hd = np.array([9, 9]), 0, [], []
    for _ in range(n):
        if rng.random() < 0.3:
            h = (h + rng.choice([1, 3])) % 4
        q = p + STEP[h]
        if (q >= 1).all() and (q <= side).all() and rng.random() < 0.8:
            p = q
        P.append(p.copy()); Hd.append(h)
    return np.array(P), np.array(Hd)


def units(P, Hd, rng, n=40):
    x, y = P[:, 0].astype(float), P[:, 1].astype(float)
    out = {}
    c = rng.uniform(5, 14, size=(n, 2))
    out['place'] = np.exp(-((x[:, None] - c[:, 0]) ** 2 + (y[:, None] - c[:, 1]) ** 2) / (2 * 2.0 ** 2))
    pref = rng.integers(0, 4, n)
    out['hd'] = np.where(Hd[:, None] == pref, 1.0, 0.1)
    out['border'] = np.exp(-(x[:, None] - 1) / 1.0) * np.ones(n)
    ph = rng.uniform(0, 2 * np.pi, size=(n, 2))
    g = 0
    for a in (0, np.pi / 3, 2 * np.pi / 3):
        k = 4 * np.pi / (np.sqrt(3) * 7.0)
        g = g + np.cos(k * (np.cos(a) * (x[:, None] + ph[:, 0]) + np.sin(a) * (y[:, None] + ph[:, 1])))
    out['grid'] = np.maximum(g, 0)
    out['noise'] = rng.exponential(1.0, size=(len(P), N_NOISE))
    return {k: v + 0.02 * rng.normal(size=v.shape) for k, v in out.items()}


@pytest.fixture(scope='module')
def scored():
    rng = np.random.default_rng(0)
    P, Hd = walk(20_000, 1)
    U = units(P, Hd, rng)
    names = list(U)
    H = np.concatenate([U[k] for k in names], 1)
    lab = np.concatenate([[k] * U[k].shape[1] for k in names])
    obs, thr, passed = B.classify(H, P, Hd, n_shuf=20)
    return lab, passed


def test_skaggs_matches_fold_paper():
    from project5_symmetry.analysis.a2_spatial_info_shuffle import skaggs as a2
    P, Hd = walk(5_000, 2)
    H = units(P, Hd, np.random.default_rng(1))['place']
    H = H - H.min(0)
    idx = B.cell_of(P, (18, 18))
    assert np.abs(B.skaggs(H, idx, 324) - a2(H, idx)).max() < 1e-12


def test_rayleigh_matches_fold_paper():
    from project5_symmetry.analysis.cell_types import hd_rayleigh
    P, Hd = walk(5_000, 2)
    H = units(P, Hd, np.random.default_rng(1))['hd']
    means = np.stack([H[Hd == h].mean(0) for h in range(4)], 1)
    assert np.abs(B.rayleigh(means) - hd_rayleigh(H, Hd)).max() < 1e-12


@pytest.mark.parametrize('kind', ['place', 'hd', 'border', 'grid'])
def test_each_type_passes_its_score(scored, kind):
    lab, passed = scored
    assert passed[kind][lab == kind].mean() >= 0.9


@pytest.mark.parametrize('score', ['place', 'hd', 'border', 'grid'])
def test_noise_fails(scored, score):
    lab, passed = scored
    assert passed[score][lab == 'noise'].mean() <= 0.1


def test_place_and_hd_are_separate(scored):
    lab, passed = scored
    assert passed['hd'][lab == 'place'].mean() <= 0.1
    assert passed['place'][lab == 'hd'].mean() <= 0.1
    assert passed['border'][lab == 'place'].mean() <= 0.1


def test_population():
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(5000, 10)) @ np.linalg.qr(rng.normal(size=(100, 10)))[0].T
    P, Hd = walk(5000, 4)
    assert B.population(Z, P)['pr'] == pytest.approx(10, rel=0.15)
    c = rng.uniform(1, 18, size=(200, 2))
    code = lambda Q: np.exp(-((Q[:, :1] - c[:, 0]) ** 2 + (Q[:, 1:] - c[:, 1]) ** 2) / (2 * 2.5 ** 2))
    assert B.population(code(P.astype(float)), P)['betti1'] == 0
    loop = np.array([(x, 2) for x in range(2, 17)] + [(16, y) for y in range(3, 17)] +
                     [(x, 16) for x in range(15, 1, -1)] + [(2, y) for y in range(15, 2, -1)])
    L = np.tile(loop, (20, 1))
    assert B.population(code(L.astype(float)), L)['betti1'] == 1


def test_room_dims():
    rng = np.random.default_rng(5)
    size = 5
    loc = np.array([(i, j) for i in range(size) for j in range(size)] * 40)
    room = np.repeat([0, 1], len(loc) // 2)
    room = rng.permutation(np.r_[np.zeros(len(loc) // 2, int), np.ones(len(loc) - len(loc) // 2, int)])
    local = rng.normal(size=(size * size, 50))[loc[:, 0] * size + loc[:, 1]]
    v = rng.normal(size=50)
    H = local + np.outer(room, v) + 0.01 * rng.normal(size=local.shape)
    P = loc + 1
    out = B.population(H, P, room, loc, size)
    assert out['room_dims90'] == 1


def test_betti1_rule_on_folded_and_partial_codes():
    """Validation seed 3 of the betti1 rule: raw betti1 reads loops in folded and partly merged codes (C4: 1);
    betti1_valid reads 0 for all of them and 1 for the loop."""
    from project5_symmetry.analysis.srsa_reference import place_code
    P, _ = walk(20_000, 1)
    rng = np.random.default_rng(3)
    c = rng.uniform(1, 18, size=(300, 2))
    noise = lambda Q: 0.05 * np.random.default_rng(3).normal(size=(len(Q), 300))   # noqa: E731
    raw = []
    for f in (lambda Q: place_code(Q, c, 2.4), lambda Q: place_code(Q, c, 2.4, 'C2'), lambda Q: place_code(Q, c, 2.4, 'C4'),
              lambda Q: place_code(Q, c, 2.4, 'C4') + 0.3 * place_code(Q, c, 2.4)):
        out = B.population(f(P.astype(float)) + noise(P), P, seed=3)
        raw.append(out['betti1'])
        assert out['betti1_valid'] == 0
    assert max(raw) == 1                                   # the raw count does read false loops here
    loop = np.array([(x, 2) for x in range(2, 17)] + [(16, y) for y in range(3, 17)] +
                    [(x, 16) for x in range(15, 1, -1)] + [(2, y) for y in range(15, 2, -1)])
    L = np.tile(loop, (20, 1))
    assert B.population(place_code(L.astype(float), c, 2.4) + noise(L), L, seed=3)['betti1_valid'] == 1
