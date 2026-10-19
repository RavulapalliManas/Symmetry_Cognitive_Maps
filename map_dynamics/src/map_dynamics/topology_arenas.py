"""Arenas with controlled topology and geometry on the legacy 18 x 18 interior.

The lattice, the 7 x 7 egocentric view, the four s1 landmark objects (staircase,
cross, chevron, castle) and the L shape come unchanged from the pinned legacy
arena (legacy_reference/project5_symmetry/environments/arena.py), which follows
Levenstein et al. (2024). The cubical Betti count and the hole layouts (annulus,
theta, figure8) come from project5_symmetry/environments/topology_arenas.py.
These layouts enter no frozen campaign; rendering them authorizes no training.

Layouts are compared only inside a GROUP. Every layout in a group carries the
same object tiles: the s1 tiles that are passable and not sham in every member.
Object tiles therefore never differ inside a group; only walls differ.

    topology          open, ring, theta, figure8 (b1 0, 1, 2, 2); cut, sham and door pairs
    levenstein_shape  open and the L (legacy definition), U and T rooms
    triangle          right triangle with and without a loop; cut and sham
    corner_staircase  square whose 4 x 4 corners are refined self-similarly

Minimal pairs change b1 with a few wall cells. A cut also changes the views
near it, so each cut has a SHAM partner whose cut cells render exactly as wall
but are passable. Sham and cut layouts render identical views at every pose
off the sham cells and differ only in legal transitions.

Coordinates: masks are indexed [x, y] = [col, row] on a 20 x 20 lattice with
the interior at 1..18, as MiniGrid's grid.set(col, row) in the legacy arena.
Peak arrays: 20 x 20 x 8 bytes per mask; geodesic matrix at most
324^2 x 8 = 839,808 bytes; one view table n_poses x 147 bytes.
"""
from __future__ import annotations

import importlib.util
from collections import deque
from functools import lru_cache
from pathlib import Path

import numpy as np
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Floor, Wall
from minigrid.minigrid_env import MiniGridEnv

ARENA = 18
SIZE = ARENA + 2
LEGACY_ARENA = Path(__file__).resolve().parents[2] / 'legacy_reference/project5_symmetry/environments/arena.py'


@lru_cache(maxsize=1)
def _legacy_arena():
    spec = importlib.util.spec_from_file_location('legacy_arena_for_topology', LEGACY_ARENA)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def s1_objects():
    """{object name: (MiniGrid colour, set of (x, y) cells)} from the legacy builders."""
    legacy = _legacy_arena()
    objects = {}
    for name, build, rgb in (('staircase', legacy._staircase_q1, legacy.BLUE),
                             ('cross', legacy._cross_q2, legacy.RED),
                             ('chevron', legacy._chevron_q3, legacy.GREEN),
                             ('castle', legacy._castle_q4, legacy.YELLOW)):
        color = legacy._LANDMARK_RGB_TO_COLOR[tuple(rgb)]
        objects[name] = (color, frozenset((c, r) for r, c in build(rgb)))
    return objects


def _interior():
    x, y = np.indices((SIZE, SIZE))
    return x, y, (x >= 1) & (x <= ARENA) & (y >= 1) & (y <= ARENA)


def _walls(*blocks, base=None):
    """Interior (or `base`) mask with inclusive (x0, x1, y0, y1) wall blocks removed."""
    x, y, mask = _interior()
    mask = mask.copy() if base is None else base.copy()
    for x0, x1, y0, y1 in blocks:
        mask &= ~((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))
    return mask


def _triangle():
    """Right isosceles staircase triangle with legs on the top and left walls."""
    x, y, inside = _interior()
    return inside & (x + y <= ARENA + 1)


def _corner_staircase(level, side=4):
    """Remove cells under a 2^(level-1)-step staircase inside each side x side corner."""
    x, y, mask = _interior()
    if level == 0:
        return mask
    steps = 2 ** (level - 1)
    s = side // steps
    for cx in (1, ARENA):
        for cy in (1, ARENA):
            i, j = np.abs(x - cx), np.abs(y - cy)
            mask &= ~((i < side) & (j < side) & ((i // s) + (j // s) < steps))
    return mask


# project5 hole layouts, converted from (row, col) to (x, y) blocks.
RING_HOLE = (7, 12, 7, 12)
RING_CUT = (1, 6, 9, 10)
FIGURE8_HOLES = ((4, 7, 8, 11), (11, 14, 8, 11))
FIGURE8_BRIDGE = (8, 10, 9, 10)
THETA_HOLES = ((7, 12, 5, 8), (7, 12, 11, 14))
DOOR_WALLS = ((9, 10, 1, 1), (9, 10, 5, 14), (9, 10, 18, 18))
DOOR_SHUT = (9, 10, 15, 17)
TRIANGLE_HOLE = (5, 7, 5, 7)
TRIANGLE_CUT = (1, 4, 6, 6)
# Polarizing cue card on the north wall: 8 of the 18 north-wall tiles, centred, which subtend
# 47.9 degrees from the arena centre. Bjerknes et al. (2018, PMC5816199) used a 40 cm card
# in a 90 cm cylinder (50.9 degrees); Muller and Kubie (1987) used 100 degrees of arc.
# Purple because no s1 object uses it. Wall cells only; legal movement is unchanged.
CARD = (6, 13, 0, 0)
# The same card rotated 90 degrees clockwise about the arena centre: east wall, rows 6-13.
# A cue-rotation probe (Muller and Kubie 1987; Taube, Muller and Ranck 1990) moves a trained
# network from 'card' to 'card_east'.
CARDS = {'card': CARD, 'card_east': (19, 19, 6, 13)}
CARD_COLOR = 'purple'
OBJECT_CONDITIONS = ('s1', 'none', 'card', 'card_east')

LAYOUTS = {
    'open': _walls(),
    'ring': _walls(RING_HOLE),
    'cut_ring': _walls(RING_HOLE, RING_CUT),
    'sham_ring': _walls(RING_HOLE),
    'theta': _walls(*THETA_HOLES),
    'figure8': _walls(*FIGURE8_HOLES),
    'cut_figure8': _walls(*FIGURE8_HOLES, FIGURE8_BRIDGE),
    'two_doors': _walls(*DOOR_WALLS),
    'one_door': _walls(*DOOR_WALLS, DOOR_SHUT),
    'sham_door': _walls(*DOOR_WALLS),
    'l_shape': _walls((10, 18, 10, 18)),
    'u_shape': _walls((7, 12, 1, 12)),
    't_shape': _walls((1, 6, 7, 18), (13, 18, 7, 18)),
    'triangle': _triangle(),
    'triangle_ring': _walls(TRIANGLE_HOLE, base=_triangle()),
    'cut_triangle_ring': _walls(TRIANGLE_HOLE, TRIANGLE_CUT, base=_triangle()),
    'sham_triangle_ring': _walls(TRIANGLE_HOLE, base=_triangle()),
    **{f'corner_staircase_{k}': _corner_staircase(k) for k in range(4)},
}
# Passable cells rendered exactly as wall; sham layouts copy their cut partner's views.
SHAM = {'sham_ring': RING_CUT, 'sham_door': DOOR_SHUT, 'sham_triangle_ring': TRIANGLE_CUT}

EXPECTED_BETTI = {
    'open': (1, 0), 'ring': (1, 1), 'cut_ring': (1, 0), 'sham_ring': (1, 1),
    'theta': (1, 2), 'figure8': (1, 2), 'cut_figure8': (1, 1),
    'two_doors': (1, 1), 'one_door': (1, 0), 'sham_door': (1, 1),
    'l_shape': (1, 0), 'u_shape': (1, 0), 't_shape': (1, 0), 'triangle': (1, 0),
    'triangle_ring': (1, 1), 'cut_triangle_ring': (1, 0), 'sham_triangle_ring': (1, 1),
    **{f'corner_staircase_{k}': (1, 0) for k in range(4)},
}
GROUPS = {
    'topology': ('open', 'ring', 'cut_ring', 'sham_ring', 'theta', 'figure8', 'cut_figure8',
                 'two_doors', 'one_door', 'sham_door'),
    'levenstein_shape': ('open', 'l_shape', 'u_shape', 't_shape'),
    'triangle': ('triangle', 'triangle_ring', 'cut_triangle_ring', 'sham_triangle_ring'),
    'corner_staircase': tuple(f'corner_staircase_{k}' for k in range(4)),
}
# Few-cell edits that change b1; sham pairs also hold every off-sham view fixed.
MINIMAL_PAIRS = (('ring', 'cut_ring'), ('figure8', 'cut_figure8'), ('two_doors', 'one_door'),
                 ('triangle_ring', 'cut_triangle_ring'))
SHAM_PAIRS = (('sham_ring', 'cut_ring'), ('sham_door', 'one_door'),
              ('sham_triangle_ring', 'cut_triangle_ring'))
# Within-group, b1 fixed: homotopy-equivalent layouts with different geometry.
GEOMETRY_CONTRASTS = (('theta', 'figure8'),)


def betti(mask):
    """(b0, b1) of the planar region as a cubical complex: b1 = b0 - V + E - F.

    A unit square is filled when all four corner cells are passable. The cycle
    rank of the 4-connectivity graph is not b1; it counts every unit square.
    """
    cells = set(map(tuple, np.argwhere(mask)))
    V = len(cells)
    E = sum((x + 1, y) in cells for x, y in cells) + sum((x, y + 1) in cells for x, y in cells)
    F = sum({(x + 1, y), (x, y + 1), (x + 1, y + 1)} <= cells for x, y in cells)
    seen, b0 = set(), 0
    for start in cells:
        if start in seen:
            continue
        b0 += 1
        queue = deque([start])
        seen.add(start)
        while queue:
            x, y = queue.popleft()
            for step in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if step in cells and step not in seen:
                    seen.add(step)
                    queue.append(step)
    return b0, b0 - V + E - F


def geodesic_distances(mask):
    """Passable cells in argwhere order and their all-pairs shortest-path lengths."""
    cells = [tuple(c) for c in np.argwhere(mask)]
    index = {c: i for i, c in enumerate(cells)}
    distances = np.full((len(cells), len(cells)), -1, dtype=np.int64)
    for source, start in enumerate(cells):
        row = distances[source]
        row[source] = 0
        queue = deque([start])
        while queue:
            x, y = queue.popleft()
            here = row[index[(x, y)]]
            for step in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                j = index.get(step)
                if j is not None and row[j] < 0:
                    row[j] = here + 1
                    queue.append(step)
    return cells, distances


def sham_mask(layout):
    x, y, _ = _interior()
    if layout not in SHAM:
        return np.zeros((SIZE, SIZE), bool)
    x0, x1, y0, y1 = SHAM[layout]
    return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)


def group_object_tiles(group):
    """{(x, y): colour} for s1 tiles passable and non-sham in every layout of the group."""
    shared = np.logical_and.reduce([LAYOUTS[n] & ~sham_mask(n) for n in GROUPS[group]])
    return {cell: color for color, cells in s1_objects().values()
            for cell in cells if shared[cell]}


def _group_of(layout):
    return next(name for name, members in GROUPS.items() if layout in members)


class ShamWall(Wall):
    """Renders, encodes and occludes exactly as Wall, but the agent can enter it."""

    def can_overlap(self):
        return True


class TopologyArena(MiniGridEnv):
    """Legacy lattice, view and object colours on a topology layout; objects never block."""

    def __init__(self, layout, objects='s1', group=None):
        if layout not in LAYOUTS or objects not in OBJECT_CONDITIONS:
            raise ValueError('Unknown topology layout or object condition')
        self.group = group or _group_of(layout)
        if layout not in GROUPS[self.group]:
            raise ValueError(f'{layout} is not in group {self.group}')
        self.shape_name, self.object_condition = layout, objects
        self.passable = LAYOUTS[layout].copy()
        self.sham = sham_mask(layout)
        self.markers = group_object_tiles(self.group) if objects == 's1' else {}
        x, y, _ = _interior()
        x0, x1, y0, y1 = CARDS.get(objects, (-1, -1, -1, -1))
        self.card = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        super().__init__(mission_space=MissionSpace(mission_func=lambda: 'explore'),
                         width=SIZE, height=SIZE, max_steps=100000, agent_view_size=7)

    def _gen_grid(self, width, height):
        self.grid = Grid(width, height)
        for x in range(width):
            for y in range(height):
                if self.sham[x, y]:
                    tile = ShamWall()
                elif self.passable[x, y]:
                    tile = Floor(self.markers.get((x, y), 'grey'))
                else:
                    tile = Wall(CARD_COLOR) if self.card[x, y] else Wall()
                self.grid.set(x, y, tile)
        self.agent_pos = np.argwhere(self.passable & ~self.sham)[0]
        self.agent_dir = 0
        self.mission = 'explore'


def view_table(env):
    """Egocentric RGB view (agent_pov, tile_size 1) for every passable cell and heading.

    Uses the same get_frame call as the legacy PixelObsWrapper. Returns poses as
    (x, y, heading) rows and a uint8 array of shape (n_poses, 7, 7, 3).
    """
    env.reset(seed=0)
    poses, views = [], []
    for x, y in map(tuple, np.argwhere(env.passable)):
        for heading in range(4):
            env.agent_pos, env.agent_dir = np.array([x, y]), heading
            poses.append((x, y, heading))
            views.append(env.get_frame(tile_size=1, agent_pov=True))
    return np.asarray(poses), np.asarray(views, dtype=np.uint8)


def single_view_entropy(views):
    """Posterior entropy in bits over poses given one noiseless view, uniform prior.

    The zero-noise limit of the single-view observer in rearing-predictive-maps
    (project6_rearing/observer.py): the posterior is uniform over poses that share
    the view, so the entropy is log2 of that count. Returns one value per pose.
    """
    flat = views.reshape(len(views), -1)
    _, inverse, counts = np.unique(flat, axis=0, return_inverse=True, return_counts=True)
    return np.log2(counts[inverse.ravel()])
