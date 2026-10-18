"""Arenas with controlled topology and geometry for the topology-before-geometry extension.

Forked from project5_symmetry/environments/topology_arenas.py (cubical Betti
count, hole-size calibration) onto the PredictiveArena lattice and cue contract.
These layouts enter no frozen campaign; rendering them authorizes no training.

All layouts share one 26 x 26 lattice (24 x 24 interior). Loop corridors are at
least 4 cells wide, the width that kept a detectable H1 bar for an ideal place
code in project5. Layouts are compared only inside a GROUP; every layout in a
group carries identical landmark cells, so the group differs only in walls.
Landmark cells differ between groups, so cross-group contrasts are not matched.

    topology        b1 ladder 0, 1, 2, 4; cut and door minimal pairs; hairpin
    levenstein_shape  open and the L, U and T rooms of Levenstein et al. (2024)
    triangle        right triangle with and without a loop, cut and sham
    corner_staircase  square whose corners are refined self-similarly

Minimal pairs change b1 with a few wall cells. A cut also changes the views
near it, so each cut has a SHAM partner: the same cells look exactly like wall
but are passable. Sham and cut layouts render identical views at every pose
off the sham cells and differ only in legal transitions (connectivity).

    ring        vs cut_ring          b1 1 vs 0   one corridor blocked
    sham_ring   vs cut_ring          b1 1 vs 0   same views, connectivity only
    figure8     vs cut_figure8       b1 2 vs 1   middle bridge blocked
    two_doors   vs one_door          b1 1 vs 0   one door closed
    sham_door   vs one_door          b1 1 vs 0   same views, connectivity only

corner_staircase_k replaces each 8 x 8 corner square by a staircase of 2^(k-1)
steps (k = 1 removes the whole square, k = 4 is a one-cell diagonal chamfer).
The corner count doubles with k while the boundary length stays fixed; this is
self-similar refinement on a lattice, not a boundary of fractal dimension > 1.
Area also changes with k (576, 320, 384, 416, 432 cells), so corner count and
area are confounded in this series.

A periodic torus needs a wrapping movement contract and is not implemented.
Peak arrays: 26 x 26 x 8 bytes per mask; geodesic matrix n^2 x 8 bytes,
at most 576^2 x 8 = 2,654,208 bytes; one view table n_poses x 147 bytes.
"""
from __future__ import annotations

from collections import deque

import numpy as np
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Floor, Wall
from minigrid.minigrid_env import MiniGridEnv

from map_dynamics.predictive_arenas import CUES, PredictiveArena

SIZE = 26
CENTER = (SIZE - 1) / 2
MIN_SEPARATION = 4


def _interior():
    x, y = np.indices((SIZE, SIZE))
    return x, y, (x >= 1) & (x <= SIZE - 2) & (y >= 1) & (y <= SIZE - 2)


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
    return inside & (x + y <= SIZE - 1)


def _corner_staircase(level):
    """Remove cells under a 2^(level-1)-step staircase inside each 8 x 8 corner."""
    x, y, mask = _interior()
    if level == 0:
        return mask
    steps, side = 2 ** (level - 1), 8
    s = side // steps
    for cx in (1, SIZE - 2):
        for cy in (1, SIZE - 2):
            i, j = np.abs(x - cx), np.abs(y - cy)
            within = (i < side) & (j < side)
            mask &= ~(within & ((i // s) + (j // s) < steps))
    return mask


RING_HOLE = (9, 16, 9, 16)
RING_CUT = (1, 8, 12, 13)
DOOR_SHUT = (12, 13, 19, 22)
TRIANGLE_HOLE = (6, 9, 6, 9)
TRIANGLE_CUT = (1, 5, 7, 8)

LAYOUTS = {
    'open': _walls(),
    'ring': _walls(RING_HOLE),
    'cut_ring': _walls(RING_HOLE, RING_CUT),
    'sham_ring': _walls(RING_HOLE),
    'ring_small': _walls((11, 14, 11, 14)),
    'figure8': _walls((5, 10, 10, 15), (15, 20, 10, 15)),
    'cut_figure8': _walls((5, 10, 10, 15), (15, 20, 10, 15), (11, 14, 12, 13)),
    'pillars4': _walls((6, 9, 6, 9), (16, 19, 6, 9), (6, 9, 16, 19), (16, 19, 16, 19)),
    'two_doors': _walls((12, 13, 1, 2), (12, 13, 7, 18), (12, 13, 23, 24)),
    'one_door': _walls((12, 13, 1, 2), (12, 13, 7, 18), DOOR_SHUT, (12, 13, 23, 24)),
    'sham_door': _walls((12, 13, 1, 2), (12, 13, 7, 18), (12, 13, 23, 24)),
    'hairpin': _walls((5, 5, 1, 20), (10, 10, 5, 24), (15, 15, 1, 20), (20, 20, 5, 24)),
    'l_shape': _walls((13, 24, 13, 24)),
    'u_shape': _walls((9, 16, 1, 16)),
    't_shape': _walls((1, 8, 9, 24), (17, 24, 9, 24)),
    'triangle': _triangle(),
    'triangle_ring': _walls(TRIANGLE_HOLE, base=_triangle()),
    'cut_triangle_ring': _walls(TRIANGLE_HOLE, TRIANGLE_CUT, base=_triangle()),
    'sham_triangle_ring': _walls(TRIANGLE_HOLE, base=_triangle()),
    **{f'corner_staircase_{k}': _corner_staircase(k) for k in range(5)},
}
# Passable cells rendered exactly as wall; sham layouts copy their cut partner's views.
SHAM = {'sham_ring': RING_CUT, 'sham_door': DOOR_SHUT, 'sham_triangle_ring': TRIANGLE_CUT}

EXPECTED_BETTI = {
    'open': (1, 0), 'ring': (1, 1), 'cut_ring': (1, 0), 'sham_ring': (1, 1),
    'ring_small': (1, 1), 'figure8': (1, 2), 'cut_figure8': (1, 1), 'pillars4': (1, 4),
    'two_doors': (1, 1), 'one_door': (1, 0), 'sham_door': (1, 1), 'hairpin': (1, 0),
    'l_shape': (1, 0), 'u_shape': (1, 0), 't_shape': (1, 0), 'triangle': (1, 0),
    'triangle_ring': (1, 1), 'cut_triangle_ring': (1, 0), 'sham_triangle_ring': (1, 1),
    **{f'corner_staircase_{k}': (1, 0) for k in range(5)},
}
GROUPS = {
    'topology': ('open', 'ring', 'cut_ring', 'sham_ring', 'ring_small', 'figure8',
                 'cut_figure8', 'pillars4', 'two_doors', 'one_door', 'sham_door', 'hairpin'),
    'levenstein_shape': ('open', 'l_shape', 'u_shape', 't_shape'),
    'triangle': ('triangle', 'triangle_ring', 'cut_triangle_ring', 'sham_triangle_ring'),
    'corner_staircase': tuple(f'corner_staircase_{k}' for k in range(5)),
}
# Few-cell edits that change b1; sham pairs also hold every off-sham view fixed.
MINIMAL_PAIRS = (('ring', 'cut_ring'), ('figure8', 'cut_figure8'), ('two_doors', 'one_door'),
                 ('triangle_ring', 'cut_triangle_ring'))
SHAM_PAIRS = (('sham_ring', 'cut_ring'), ('sham_door', 'one_door'),
              ('sham_triangle_ring', 'cut_triangle_ring'))
# Within-group only: landmark cells differ between groups.
GEOMETRY_CONTRASTS = (('ring', 'ring_small'), ('open', 'hairpin'))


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


class ShamWall(Wall):
    """Renders, encodes and occludes exactly as Wall, but the agent can enter it."""

    def can_overlap(self):
        return True


def _group_of(layout):
    return next(name for name, members in GROUPS.items() if layout in members)


def landmark_region(group):
    """Cells whose 3 x 3 neighbourhood is passable and non-sham in every group layout."""
    shared = np.logical_and.reduce([LAYOUTS[name] & ~sham_mask(name) for name in GROUPS[group]])
    clear = np.zeros_like(shared)
    clear[1:-1, 1:-1] = np.logical_and.reduce(
        [shared[1 + dx:SIZE - 1 + dx, 1 + dy:SIZE - 1 + dy] for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    return clear


def sham_mask(layout):
    x, y, _ = _interior()
    if layout not in SHAM:
        return np.zeros((SIZE, SIZE), bool)
    x0, x1, y0, y1 = SHAM[layout]
    return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)


class TopologyArena(PredictiveArena):
    """PredictiveArena action and cue semantics on a topology layout."""

    def __init__(self, layout, cues='distinct', group=None):
        if layout not in LAYOUTS or cues not in CUES:
            raise ValueError('Unknown topology layout or cue condition')
        self.group = group or _group_of(layout)
        if layout not in GROUPS[self.group]:
            raise ValueError(f'{layout} is not in group {self.group}')
        self.shape_name, self.cue_condition = layout, cues
        self.passable = LAYOUTS[layout].copy()
        self.sham = sham_mask(layout)
        self.markers = self._markers(cues)
        MiniGridEnv.__init__(self, mission_space=MissionSpace(mission_func=lambda: 'explore'),
                             width=SIZE, height=SIZE, max_steps=100000, agent_view_size=7)

    def _markers(self, cues):
        """PredictiveArena placement rescaled to this lattice, on group-shared cells."""
        if cues == 'none':
            return {}
        count = 2 if cues == 'sparse' else 8 if cues == 'dense' else 4
        radius = (4.5 if cues == 'relocated' else 7.) * (SIZE - 2) / 18
        available = list(map(tuple, np.argwhere(landmark_region(self.group))))
        markers = {}
        colors = ('red', 'blue', 'green', 'yellow')
        for i, angle in enumerate(np.pi / 4 + np.arange(count) * 2 * np.pi / count):
            target = np.array([CENTER + radius * np.cos(angle), CENTER + radius * np.sin(angle)])
            point = min(available, key=lambda p: float(np.sum((np.asarray(p) - target) ** 2)))
            # Keep landmarks MIN_SEPARATION apart (Chebyshev) on sparse shared regions.
            available = [p for p in available
                         if max(abs(p[0] - point[0]), abs(p[1] - point[1])) >= MIN_SEPARATION]
            color = colors[(i + (1 if cues == 'conflict' else 0)) % 4]
            if cues in ('sparse', 'dense'):
                color = colors[i % 2]
            markers[point] = 'red' if cues == 'repeated' else color
        return markers

    def _gen_grid(self, width, height):
        self.grid = Grid(width, height)
        for x in range(width):
            for y in range(height):
                if self.sham[x, y]:
                    tile = ShamWall()
                elif self.passable[x, y]:
                    tile = Floor(self.markers.get((x, y), 'grey'))
                else:
                    tile = Wall()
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
