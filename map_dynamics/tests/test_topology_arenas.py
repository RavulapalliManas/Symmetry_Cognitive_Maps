"""Topology layouts: declared Betti numbers, minimal pairs, sham views, legal movement."""
import numpy as np
import pytest

from map_dynamics.topology_arenas import (CARD, CARD_COLOR, EXPECTED_BETTI, OBJECT_CONDITIONS, SIZE, GEOMETRY_CONTRASTS, GROUPS, LAYOUTS,
                                          MINIMAL_PAIRS, SHAM_PAIRS, TopologyArena, betti,
                                          geodesic_distances, sham_mask,
                                          single_view_entropy, view_table)


@pytest.mark.parametrize('layout', sorted(LAYOUTS))
def test_declared_betti_numbers(layout):
    assert betti(LAYOUTS[layout]) == EXPECTED_BETTI[layout]


def test_every_layout_belongs_to_a_group():
    assert set(LAYOUTS) == set().union(*GROUPS.values())


def test_betti_counts_a_filled_square_as_no_hole():
    mask = np.zeros((6, 6), bool)
    mask[1:5, 1:5] = True
    assert betti(mask) == (1, 0)
    mask[2:4, 2:4] = False
    assert betti(mask) == (1, 1)


def test_diagonally_touching_holes_bound_one_hole():
    mask = np.ones((9, 9), bool)
    mask[0], mask[-1], mask[:, 0], mask[:, -1] = False, False, False, False
    mask[2:4, 2:4] = False
    mask[4:6, 4:6] = False
    assert betti(mask) == (1, 1)


@pytest.mark.parametrize('first,second', MINIMAL_PAIRS)
def test_minimal_pairs_differ_in_few_cells(first, second):
    changed = int(np.sum(LAYOUTS[first] != LAYOUTS[second]))
    assert 0 < changed <= 12
    assert EXPECTED_BETTI[first][1] != EXPECTED_BETTI[second][1]


@pytest.mark.parametrize('first,second', GEOMETRY_CONTRASTS)
def test_geometry_contrasts_keep_topology(first, second):
    assert EXPECTED_BETTI[first] == EXPECTED_BETTI[second]


def test_corner_staircase_doubles_steps_and_keeps_topology():
    removed = [int(np.sum(LAYOUTS['open'] & ~LAYOUTS[f'corner_staircase_{k}'])) // 4 for k in range(4)]
    assert removed == [0, 16, 12, 10]
    assert all(EXPECTED_BETTI[f'corner_staircase_{k}'] == (1, 0) for k in range(4))


def test_legacy_lattice_view_and_l_shape_are_preserved():
    from map_dynamics.topology_arenas import ARENA, _legacy_arena
    legacy = _legacy_arena().SymmetryArena(shape='l_shape', size=18, U=0, F=7, seed=0,
                                           use_landmarks=False, symmetry_condition=None)
    assert ARENA == 18
    for x in range(1, 19):
        for y in range(1, 19):
            assert LAYOUTS['l_shape'][x, y] == legacy._is_passable(y, x)
    env = TopologyArena('open')
    try:
        assert env.agent_view_size == 7 and env.width == env.height == 20
    finally:
        env.close()


def test_open_arena_carries_all_94_legacy_object_tiles():
    from map_dynamics.topology_arenas import group_object_tiles, s1_objects
    assert sum(len(cells) for _, cells in s1_objects().values()) == 94
    assert len(group_object_tiles('topology')) <= 94


def test_geodesic_matches_known_paths():
    cells, d = geodesic_distances(LAYOUTS['open'])
    i, j = cells.index((1, 1)), cells.index((18, 18))
    assert d[i, j] == 34 and (d >= 0).all() and np.array_equal(d, d.T)


def test_cut_ring_removes_the_short_way_round_and_sham_keeps_it():
    a, b = (3, 8), (3, 11)
    for layout in ('ring', 'sham_ring'):
        cells, d = geodesic_distances(LAYOUTS[layout])
        assert d[cells.index(a), cells.index(b)] == 3
    cells, d = geodesic_distances(LAYOUTS['cut_ring'])
    assert d[cells.index(a), cells.index(b)] > 20


@pytest.mark.parametrize('objects', OBJECT_CONDITIONS)
@pytest.mark.parametrize('sham,cut', SHAM_PAIRS)
def test_sham_and_cut_render_identical_views_off_the_sham_cells(sham, cut, objects):
    sham_env, cut_env = TopologyArena(sham, objects), TopologyArena(cut, objects)
    try:
        assert sham_env.markers == cut_env.markers
        sham_poses, sham_views = view_table(sham_env)
        cut_poses, cut_views = view_table(cut_env)
        off = ~sham_mask(sham)[sham_poses[:, 0], sham_poses[:, 1]]
        assert np.array_equal(sham_poses[off], cut_poses)
        assert np.array_equal(sham_views[off], cut_views)
    finally:
        sham_env.close()
        cut_env.close()


@pytest.mark.parametrize('sham', sorted({s for s, _ in SHAM_PAIRS}))
def test_sham_cells_are_enterable_but_look_like_wall(sham):
    env = TopologyArena(sham)
    try:
        env.reset(seed=0)
        cells = list(map(tuple, np.argwhere(sham_mask(sham))))
        assert cells and all(env.grid.get(x, y).type == 'wall' for x, y in cells)
        assert all(env.grid.get(x, y).can_overlap() for x, y in cells)
    finally:
        env.close()


def test_single_view_entropy_counts_identical_views():
    views = np.zeros((4, 7, 7, 3), np.uint8)
    views[3, 0, 0, 0] = 1
    assert np.allclose(single_view_entropy(views), [np.log2(3)] * 3 + [0.0])


@pytest.mark.parametrize('group', sorted(GROUPS))
def test_group_layouts_share_identical_object_tiles(group):
    envs = [TopologyArena(layout, 's1', group) for layout in GROUPS[group]]
    try:
        assert len(envs[0].markers) >= 20
        assert all(env.markers == envs[0].markers for env in envs)
        assert len(set(envs[0].markers.values())) >= 2
        for env in envs:
            assert all(env.passable[c] and not env.sham[c] for c in env.markers)
    finally:
        for env in envs:
            env.close()


@pytest.mark.parametrize('layout', sorted(LAYOUTS))
def test_movement_respects_walls_and_enters_sham_cells(layout):
    env = TopologyArena(layout)
    try:
        env.reset(seed=0)
        mask = env.passable
        for x, y in map(tuple, np.argwhere(mask)):
            env.agent_pos, env.agent_dir = np.array([x, y]), 0
            env.step(2)
            assert tuple(env.agent_pos) == ((x + 1, y) if mask[x + 1, y] else (x, y))
    finally:
        env.close()


def test_card_marks_only_north_wall_tiles_and_changes_views_near_it():
    plain, card = TopologyArena('open', 'none'), TopologyArena('open', 'card')
    try:
        card.reset(seed=0)
        x0, x1, y0, y1 = CARD
        coloured = {(x, y) for x in range(SIZE) for y in range(SIZE) if card.grid.get(x, y).color == CARD_COLOR}
        assert coloured == {(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)}
        assert all(card.grid.get(x, y).type == 'wall' for x, y in coloured)
        assert np.array_equal(plain.passable, card.passable)
        poses, plain_views = view_table(plain)
        _, card_views = view_table(card)
        changed = np.any(plain_views != card_views, axis=(1, 2, 3))
        assert changed.any() and not changed.all()
        assert len(np.unique(card_views.reshape(len(poses), -1), axis=0)) > len(np.unique(plain_views.reshape(len(poses), -1), axis=0))
    finally:
        plain.close()
        card.close()


def test_east_card_is_the_north_card_rotated_90_degrees_clockwise():
    """Every view in card_east equals the card view at the pose rotated 90 degrees counterclockwise."""
    north, east = TopologyArena('open', 'card'), TopologyArena('open', 'card_east')
    try:
        north.reset(seed=0)
        east.reset(seed=0)
        poses, north_views = view_table(north)
        _, east_views = view_table(east)
        index = {tuple(p): i for i, p in enumerate(poses)}
        for i, (x, y, h) in enumerate(poses):
            # Clockwise rotation about the centre (9.5, 9.5) in MiniGrid axes (y down): (x, y) -> (19 - y, x);
            # heading index (E, S, W, N) advances by one.
            j = index[(19 - y, x, (h + 1) % 4)]
            assert np.array_equal(north_views[i], east_views[j])
    finally:
        north.close()
        east.close()
