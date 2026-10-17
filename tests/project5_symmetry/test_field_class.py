"""Known answers for the extra-field classifier (analysis/field_class.py).

Field detection, the symmetry images, the shuffle baseline and the ideal-observer pair posterior
are each pinned on cases whose answer is fixed by construction. The last test runs the full
selftest (real trajectories, real observer tables, synthetic codes); it needs the datasets on
cpu-angad and is skipped elsewhere.
"""
from __future__ import annotations

import argparse

import numpy as np
import pytest

from project5_symmetry.analysis import field_class as fc
from project5_symmetry.environments import compartment_arenas as ca


def bump(R, r0, c0, amp=1.0, sigma=1.0):
    r, c = np.indices((R, R))
    return amp * np.exp(-((r - r0) ** 2 + (c - c0) ** 2) / (2 * sigma ** 2))


def open_mask(R):
    return ~fc.region_mask('s2')


def test_all_fields_counts_and_centroids():
    R = fc.grid_size('s2')
    regs = fc.regions('s2')
    mask = open_mask(R)
    m = bump(R, 5, 6) + bump(R, 14, 13, 0.8)       # a 0.6 bump keeps 1 cell above 50 %: no field
    F = fc.all_fields(m, mask, regs, 0.5)
    assert len(F) == 2
    assert np.allclose(F[0]['centroid'], (5, 6), atol=0.05)
    assert np.allclose(F[1]['centroid'], (14, 13), atol=0.05)
    assert F[1]['peak'] / F[0]['peak'] == pytest.approx(0.8, abs=0.01)
    assert len(fc.all_fields(m, mask, regs, 0.75)) == 1         # 1 cell of the second bump above 75 %
    assert len(fc.all_fields(bump(R, 9, 9), mask, regs, 0.3)) == 1
    assert fc.all_fields(np.zeros((R, R)), mask, regs, 0.5) == []
    tails = 0.02 * (bump(R, 5, 6) + bump(R, 14, 13))           # a visit set that misses the fields
    assert len(fc.all_fields(tails, mask, regs, 0.5)) == 2       # own peak: tails become fields
    assert fc.all_fields(tails, mask, regs, 0.5, ref_peak=0.55) == []


def test_rooms_are_labelled_separately():
    """A map that is high on both rooms AND the corridor between them is two fields, not one."""
    R = fc.grid_size('translation')
    m = np.zeros((R, R))
    for r, c in ca._cells('translation')[0]:
        m[r, c] = 1.0
    F = fc.all_fields(m, ~fc.region_mask('translation'), fc.regions('translation'), 0.5)
    assert len(F) == 2
    assert sorted(f['area'] for f in F) == [36, 36]


@pytest.mark.parametrize('mode', ca.MODES)
def test_room_images_match_group_action(mode):
    arena = ca.CompartmentArena(mode)
    cells = sorted(arena.room_a | arena.room_b)
    im = fc.image_points(mode, np.array(cells))[:, 0]
    want = np.array([arena.group_action(rc, 0)[0] for rc in cells])
    assert np.array_equal(im, want)
    assert np.isnan(fc.image_points(mode, np.array([[arena.door_a[0], arena.door_a[1] + 2]]))).all()


def test_open_images():
    rc = np.array([[r, c] for r in range(1, 19) for c in range(1, 19)])
    i2 = fc.image_points('s2', rc)
    assert i2.shape == (324, 1, 2) and np.array_equal(i2[:, 0], 19 - rc)
    i4 = fc.image_points('s4', rc)
    assert i4.shape == (324, 3, 2)
    assert np.array_equal(i4[:, 1], 19 - rc)                     # the half-turn is in C4
    assert not np.any([(i4[:, j] == rc).all(1).any() for j in range(3)])


@pytest.mark.parametrize('env,shifts', [('s2', [2]), ('s4', None), ('translation', [0]), ('rotation', [2])])
def test_images_are_exact_view_symmetries(env, shifts):
    S_ = fc.setup(env)                                           # raises if a view differs
    if shifts is None:
        assert sorted(S_['heading_shift']) == [1, 2, 3]
        assert sorted(S_['inv']) == [0, 1, 2] and S_['inv'][1] == 1
    else:
        assert S_['heading_shift'] == shifts and list(S_['inv']) == [0]


def test_hd_classes_match_ceiling_exact():
    from project5_symmetry.analysis.ceiling_exact import hd_class
    h = np.arange(4)
    for mode, sig in (('full', 'full'), ('parity', 'flip'), ('axis', 'axis'), ('const', 'const')):
        a, b = fc.hd_classes(mode), hd_class(sig, h)
        assert np.array_equal(a[:, None] == a[None, :], b[:, None] == b[None, :])


@pytest.mark.parametrize('sig', ['const', 'full'])
def test_pair_posterior_matches_run_filter_s2(sig):
    from project5_symmetry.analysis.ceiling_exact import half_four_labels, run_filter, sample_trajectories
    S_ = fc.setup('s2')
    env = fc.make_world_env('s2')
    W = S_['world']
    st, speed = sample_trajectories(env, W, 30, 60, seed=1)
    B = fc.pair_posteriors(S_, fc.hd_classes(sig), st, speed)[..., 0]
    lab = half_four_labels(W, 18)
    out, _ = run_filter(W, st, speed, sig, {'half': (lab['half'][0], 2, lab['half'][1])})
    np.testing.assert_allclose(np.maximum(B, 1 - B), out['half_pair'], atol=1e-9)
    if sig == 'const':
        np.testing.assert_allclose(B, 0.5, atol=1e-9)


def test_pair_posterior_matches_run_filter_rooms():
    from project5_symmetry.analysis.ceiling_exact import run_filter, sample_trajectories
    S_ = fc.setup('translation')
    env = fc.make_world_env('translation')
    W = S_['world']
    cells = S_['cells']
    y = np.full(len(cells), 2)
    orb = np.arange(len(cells)) + 36
    for k, (r, c) in enumerate(cells):
        for room, o in ((0, ca.A0), (1, ca.B0)):
            i, j = r - o[0], c - o[1]
            if 0 <= i < ca.SIZE and 0 <= j < ca.SIZE:
                y[k], orb[k] = room, i * ca.SIZE + j             # translation: same local cell
    st, speed = sample_trajectories(env, W, 60, 150, seed=2)
    B = fc.pair_posteriors(S_, fc.hd_classes('full'), st, speed)[..., 0]
    out, _ = run_filter(W, st, speed, 'full', {'pair': (np.repeat(y, 4), 3, np.repeat(orb, 4))})
    inroom = ~np.isnan(B)
    assert inroom.any() and (~inroom).any()
    np.testing.assert_allclose(np.maximum(B, 1 - B)[inroom], out['pair_pair'][inroom], atol=1e-9)
    assert (B[inroom] < 0.99).any() and (B[inroom] >= 0.99).any()  # per-visit, not per-cell


def test_placement_shuffle_in_rooms():
    """3 x 3 main field at room-A local (1..3, 1..3); a 3 x 3 extra field can sit at 16 places in
    room B (5 within 1 cell of the image) and nowhere in room A: rate 5 / 16."""
    R = fc.grid_size('translation')
    rmask = fc.region_mask('translation')
    ii, jj = np.meshgrid(np.arange(1, 4), np.arange(1, 4), indexing='ij')
    main_r, main_c = (ca.A0[0] + ii).ravel(), (ca.A0[1] + jj).ravel()
    valid = rmask & ~fc.dilate4(main_r, main_c, R)
    im0 = fc.image_points('translation', np.array([[ca.A0[0] + 2, ca.A0[1] + 2]]))[0]
    rows, cols = (ca.B0[0] + ii).ravel(), (ca.B0[1] + jj).ravel()    # any 3 x 3 placement
    f = dict(rows=rows, cols=cols, centroid=np.array([ca.B0[0] + 2.0, ca.B0[1] + 2.0]))
    assert fc.placement_hit_rate(f, valid, im0, R) == pytest.approx(5 / 16)


def test_selftest_known_answers(tmp_path):
    if not (fc.DATA / 'symmetry/s2').exists() or not (fc.DATA / 'compartment/translation').exists():
        pytest.skip('datasets live on cpu-angad')
    checks = fc.selftest(argparse.Namespace(out_dir=str(tmp_path), n_states=fc.N_STATES))
    assert all(c['passed'] for c in checks)


def test_heading_rates_constructed():
    """Unit 0 fires only at heading 2 on two cells; unit 1 is heading-untuned."""
    R = 4
    Sh = np.zeros((R * R * 4, 2))
    ch = np.zeros(R * R * 4)
    for cell in (5, 6):
        for h in range(4):
            ch[cell * 4 + h] = 10
            Sh[cell * 4 + h, 0] = 10.0 * (h == 2)
            Sh[cell * 4 + h, 1] = 10.0
    rows, cols = np.array([1, 1]), np.array([1, 2])
    np.testing.assert_allclose(fc.heading_rates(Sh, ch, 0, rows, cols, R), [0, 0, 1, 0])
    np.testing.assert_allclose(fc.heading_rates(Sh, ch, 1, rows, cols, R), [1, 1, 1, 1])


def test_heading_selftest_known_answers(tmp_path):
    if not (fc.DATA / 'symmetry/s2').exists() or not (fc.DATA / 'compartment/translation').exists():
        pytest.skip('datasets live on cpu-angad')
    checks = fc.selftest_heading(argparse.Namespace(out_dir=str(tmp_path), n_states=fc.N_STATES))
    assert all(c['passed'] for c in checks if c['gate'])
    # detection of unequal-occupancy wrong-heading fields is a recorded result, not a gate
    assert sum(not c['gate'] for c in checks) == 4


def test_borrow_null_constructed():
    """Two recipients; donors' fields sit at recipient 0's image only: rate 1 for its slot, 0 for
    recipient 1's; a donor field inside the recipient's dilated main field is never drawn."""
    R = 20
    dil = np.zeros((R, R), bool)
    dil[4:7, 4:7] = True
    im_all = {0: np.array([[14.0, 14.0]]), 1: np.array([[3.0, 3.0]]), 2: np.array([[9.0, 9.0]])}
    pool = [(0, np.array([2.0, 2.0]), 0), (1, np.array([5.0, 9.0]), 0), (2, np.array([14.0, 14.4]), 0),
            (2, np.array([5.0, 5.0]), 0)]
    recs = [(0, {0: (1, 0)}, dil), (1, {0: (1, 0)}, np.zeros((R, R), bool))]
    rates, slots, obs = fc.borrow_null(recs, pool, im_all, R, n_draws=200)
    # a slot borrows only from its own region: no donor in region 1
    r1, s1, _ = fc.borrow_null([(0, {1: (1, 0)}, dil)], pool, im_all, R, n_draws=10)
    assert r1 is None and s1 == 0
    # recipient 0: candidates are units 1, 2 outside dil -> (5, 9) miss, (14, 14.4) hit -> 0.5 per draw
    # recipient 1: candidates (2, 2) hit [d = 1.41 > 1: miss], (14, 14.4) miss, (5, 5) miss -> 0
    assert slots == 2 and obs == 0
    assert 0.1 < rates.mean() < 0.4 and rates.max() <= 0.5


def test_borrow_selftest_known_answers(tmp_path):
    if not (fc.DATA / 'symmetry/s2').exists() or not (fc.DATA / 'compartment/translation').exists():
        pytest.skip('datasets live on cpu-angad')
    checks = fc.selftest_borrow(argparse.Namespace(out_dir=str(tmp_path), n_states=fc.N_STATES))
    assert all(c['passed'] for c in checks)
