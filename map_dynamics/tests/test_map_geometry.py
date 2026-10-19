"""Ground truth for map_geometry: codes whose map, fold and loop count we chose."""
import numpy as np
import pytest

from map_dynamics.map_geometry import images, map_geometry, position_means, srsa
from map_dynamics.topology_arenas import LAYOUTS


def place_code(cells, sigma=2.4, units=500, fold=None, seed=0):
    """Gaussian place fields with centres uniform on [1, 18]^2. fold='c4' defines the fields on
    the quotient by the quarter turn (each field repeats at its four rotations)."""
    centres = np.random.default_rng(seed).uniform(1, 18, size=(units, 2))
    orbit = images(centres, fold) if fold else centres[:, None]
    d2 = ((cells[:, None, None] - orbit[None]) ** 2).sum(-1).min(-1)
    return np.exp(-d2 / (2 * sigma ** 2))


def room(layout):
    return np.asarray(np.argwhere(LAYOUTS[layout]), float)


def no_map(cells):
    return np.random.default_rng(1).normal(size=(len(cells), 500))


@pytest.fixture(scope='module')
def open_room():
    cells = room('open')
    return cells, {'full': map_geometry(place_code(cells), cells),
                   'c4': map_geometry(place_code(cells, fold='c4'), cells),
                   'none': map_geometry(no_map(cells), cells)}


def test_full_map_fits_the_room(open_room):
    r = open_room[1]['full']
    assert r['stress_X'] < 0.6 * r['stress_shuffled']
    assert r['stress_X'] < r['stress_XG_c4'] and r['stress_X'] < r['stress_XG_c2']
    assert r['b1'] == 0
    assert r['map_class'] == 'full'


def test_folded_map_fits_the_quotient_and_beats_the_sham(open_room):
    r = open_room[1]['c4']
    assert r['stress_XG_c4'] < r['stress_X']
    assert r['stress_XG_c4'] < r['stress_sham4']
    assert r['fold_cos_c4'] > 0.95
    assert open_room[1]['full']['fold_cos_c4'] < 0.8
    assert r['map_class'] == 'folded_c4'


def test_code_without_a_map_sits_at_the_shuffled_null(open_room):
    r = open_room[1]['none']
    assert abs(r['stress_X'] - r['stress_shuffled']) < 0.1
    assert r['stress_XG_c4'] > r['stress_sham4'] - 0.05
    assert r['map_class'] == 'none'


@pytest.mark.parametrize('sigma', [1.5, 3.5])
def test_classes_hold_across_field_width(sigma):
    cells = room('open')
    assert map_geometry(place_code(cells, sigma=sigma), cells, topology=False)['map_class'] == 'full'
    assert map_geometry(place_code(cells, sigma=sigma, fold='c4'), cells, topology=False)['map_class'] == 'folded_c4'


def test_srsa_scale():
    cells = room('open')
    xy = cells[np.random.default_rng(0).integers(len(cells), size=3000)]
    rng = np.random.default_rng(2)
    assert srsa(place_code(xy), xy) > 0.6
    assert abs(srsa(rng.normal(size=(len(xy), 500)), xy)) < 0.05
    assert srsa(place_code(xy, fold='c4'), xy) < srsa(place_code(xy), xy) - 0.2


@pytest.mark.parametrize('layout, b1', [('ring', 1), ('figure8', 2), ('theta', 2)])
def test_loop_count_on_ideal_codes(layout, b1):
    """The fields are defined on the open square; the loops come from sampling the passable
    cells only. This is why b1 is read against the untrained network and the view input."""
    cells = room(layout)
    assert map_geometry(place_code(cells), cells)['b1'] == b1


def test_code_without_a_map_has_no_loop_in_the_ring():
    cells = room('ring')
    assert map_geometry(no_map(cells), cells)['b1'] == 0


def test_position_means_drop_rare_cells():
    hidden = np.arange(12, dtype=float).reshape(6, 2)
    means, keep = position_means(hidden, np.array([0, 0, 1, 2, 2, 2]), 4, min_count=2)
    assert keep.tolist() == [0, 2]
    assert np.allclose(means, [[1, 2], [8, 9]])
