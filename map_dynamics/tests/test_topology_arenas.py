"""Topology layouts: declared Betti numbers, minimal pairs, sham views, legal movement."""
import numpy as np
import pytest

from map_dynamics.topology_arenas import (EXPECTED_BETTI, GEOMETRY_CONTRASTS, GROUPS, LAYOUTS,
                                          MINIMAL_PAIRS, SHAM_PAIRS, TopologyArena, betti,
                                          geodesic_distances, landmark_region, sham_mask,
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
    assert 0 < changed <= 64
    assert EXPECTED_BETTI[first][1] != EXPECTED_BETTI[second][1]


@pytest.mark.parametrize('first,second', GEOMETRY_CONTRASTS)
def test_geometry_contrasts_keep_topology(first, second):
    assert EXPECTED_BETTI[first] == EXPECTED_BETTI[second]


def test_corner_staircase_doubles_steps_and_keeps_topology():
    removed = [int(np.sum(LAYOUTS['open'] & ~LAYOUTS[f'corner_staircase_{k}'])) // 4 for k in range(5)]
    assert removed == [0, 64, 48, 40, 36]
    assert all(EXPECTED_BETTI[f'corner_staircase_{k}'] == (1, 0) for k in range(5))


def test_geodesic_matches_known_paths():
    cells, d = geodesic_distances(LAYOUTS['open'])
    i, j = cells.index((1, 1)), cells.index((24, 24))
    assert d[i, j] == 46 and (d >= 0).all() and np.array_equal(d, d.T)
    cells, d = geodesic_distances(LAYOUTS['hairpin'])
    i, j = cells.index((1, 1)), cells.index((24, 24))
    assert d[i, j] > 2 * 46


def test_cut_ring_removes_the_short_way_round_and_sham_keeps_it():
    a, b = (4, 10), (4, 15)
    for layout in ('ring', 'sham_ring'):
        cells, d = geodesic_distances(LAYOUTS[layout])
        assert d[cells.index(a), cells.index(b)] == 5
    cells, d = geodesic_distances(LAYOUTS['cut_ring'])
    assert d[cells.index(a), cells.index(b)] > 30


@pytest.mark.parametrize('sham,cut', SHAM_PAIRS)
def test_sham_and_cut_render_identical_views_off_the_sham_cells(sham, cut):
    sham_env, cut_env = TopologyArena(sham), TopologyArena(cut)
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
def test_group_layouts_share_landmark_cells_away_from_walls(group):
    assert landmark_region(group).sum() >= 8
    for cues in ('distinct', 'relocated', 'sparse', 'dense'):
        envs = [TopologyArena(layout, cues, group) for layout in GROUPS[group]]
        try:
            assert all(env.markers == envs[0].markers for env in envs)
            cells = list(envs[0].markers)
            assert all(max(abs(a[0] - b[0]), abs(a[1] - b[1])) >= 4
                       for i, a in enumerate(cells) for b in cells[i + 1:])
            for env in envs:
                for x, y in env.markers:
                    assert env.passable[x - 1:x + 2, y - 1:y + 2].all()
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
