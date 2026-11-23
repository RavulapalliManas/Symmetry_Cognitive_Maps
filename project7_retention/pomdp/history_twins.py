"""Twin of Colgin et al. 2010 (J Neurophysiol 104:35-50): a square and a circle met at one location or at
two locations joined by a passage, and the morph series in which both groups were tested. Design source:
project5_symmetry/Report/CITATION_PROVENANCE.md, entry "History-dependent remapping and acquired
distinctions: source check (added 2026-11-21)", subsection "Colgin et al. 2010 protocol". The protocol
details there are agent-verified only (the parent check read the abstract). No network is trained here.

    make_colgin(condition, ...)   one World; condition 'double', 'single' or 'morph' (below)
    shape_cells(shape, side)      the floor of one enclosure in enclosure-local (row, col), 0-indexed
    enclosure_table(world)        per state: enclosure index (-1 outside), local row, local col

Every enclosure is a side x side box (side 12: the 62-cm square in about 5-cm bins, the paper's bin size)
with corners cut. The six shapes, in the paper's plot order (Fig. 10):
    circle  a digital disk of diameter `side` (cells whose centre lies within side / 2 of the box centre)
    4:4, 3:5, 2:6, 1:7   octagons: each corner cut by a staircase of c = 4, 3, 2, 1 cells (cell (i, j) of the
            top-left corner is removed when i + j < c, likewise at the other corners). With side 12 the ratio
            of diagonal to straight wall length, c sqrt(2) / (12 - 2c), is 0.14, 0.35, 0.71, 1.41, against
            the paper's 1/7, 2/6, 3/5, 4/4 segment ratios 0.14, 0.33, 0.60, 1.00.
    square  no cut.
The digital disk is not nested with the c = 3 and c = 4 octagons: per corner it removes 4, 2, 1, 1 cells
from the top row down (8 cells), the c = 4 octagon 4, 3, 2, 1 (10) and the c = 3 octagon 3, 2, 1 (6). In view
space the disk is far from the octagons: of the 4:4 octagon's 416 interior states, 15.4% show a view that the
circle also shows (cpu-angad:~/symm/results/project7/twins_design_20261121/superseded_arm7_nodoor/
colgin_stats.json). A network that copies its input would then change abruptly between the circle and 4:4,
at the end of the series and not at its midpoint.
The second series, 'morph_disk', steps toward the disk along the disk's own corner profile: shape d<k>
removes floor(k / 5 x p + 1/2) cells from corner row r, p the disk's count in that row (k = 1..4; at side
12 the profiles are (1), (2, 1), (2, 1, 1, 1), (3, 2, 1, 1)); d1 and d2 equal the 1:7 and 2:6 octagons.

What is held fixed across conditions (the twin varies location alone; the paper's groups also differed in
cue, early circle material and pretraining, which the twin does not model):
  * the cue: two blue floor tiles at the middle of the north wall (local (0, 5) and (0, 6) at side 12) in
    every enclosure of every condition, a stand-in for the double group's LED bars on the north wall of
    every enclosure; the allocentric head-direction input ('full') stands in for distal cues;
  * the doors: every enclosure has a one-cell door in the middle of its west and of its east wall
    (local row side // 2), each opening onto a straight one-cell-wide corridor of `arm` cells. The door cell
    holds an opaque, passable door panel (`twin_worlds.SaloonDoor`, the A4 twin's door), so no state inside an
    enclosure sees into its corridor, and every view from inside an enclosure is the same in all three
    conditions at any arm (tested). With `doors` = False the door cell is open floor; then the views inside
    stay equal only for arm >= 7 (tested), and under the random walk at arm 7 only 28 of 500 paths of 200
    steps (5.6%) visited both shapes of 'double' (2026-11-21, superseded design, results in
    cpu-angad:~/symm/results/project7/twins_design_20261121/superseded_arm7_nodoor/). The paper's single group
    had no doors and its double morph box had one gap per shape; doors on both sides of every shape are a
    deviation made so that no door is a shape cue and no view inside a shape depends on the condition.
The conditions differ only in where the corridors lead:
  double  square (west) and circle (east) at two locations: the square's east corridor is the circle's west
          corridor (one corridor of `arm` cells between the two doors); the other two corridors are dead ends.
          A path can walk from one shape to the other. The paper's 22.5-cm corridor is 0.36 of the 62-cm box
          side; ARM = 4 cells is 0.33 of side 12.
  single  square and circle, each alone with two dead-end corridors: no path joins them. A path starts in one
          and stays there (one session at one location).
  morph   the six shapes, each alone with two dead-end corridors (the test series at one location). The
          square and the circle here have the views of `single` inside the shapes (tested).
  morph_disk   the same with the disk series: circle, d4, d3, d2, d1, square.

Door width and start (added 2026-11-21, parent request): `door` = 1, 2 or 3 cells (door rows door_rows(); the
corridor is as wide as the door; every door cell holds a panel) and `start_corridor` = p (a path starts on a corridor
cell with probability p). Both enter `params` only when they differ from their defaults (1 and 0), so the worlds of the
first oracle tables keep their spec_hash (tested). Scan at 500 random-walk paths of 800 steps, seed 0
(cpu-angad:~/symm/results/project7/twins_design_20261121/colgin_door_scan.json): paths of 'double' that visit both
shapes, door 1, 2, 3 at p = 0: 131, 210, 262 of 500; at p = 0.25: 124, 199, 261; at p = 0.5: 154, 222, 275. The views
inside the shapes are equal between 'double' and 'single' at every setting (tested). Door 3 at p = 0, seeds 1 and 2:
257 and 282 of 500. Oracle (shape latent, 200 paths x 800 steps): the bound differs by at most 0.014% between the
conditions at every door width, but the memory value at k = 5 is higher in 'double' by 1.9% (door 1), 5.0% (door 2)
and 6.8% and 7.2% (door 3, seeds 0 and 1); door 1 at 2,000 steps (100 paths): 3.2%.

Latents (in addition to `position` and `heading`):
  shape   the enclosure the state is in (values: the condition's shapes, then 'outside' for door and corridor
          cells). Twin classes: the same local cell and heading in every enclosure that has that cell; a cell
          that only one shape has (a square corner) is a singleton, as are all outside states.
Channels: vision (the view table / 255, predicted), hd (`layouts.hd_channel`), speed (efference copy), as in
every grid world of this package. Start: uniform over states.

Memory: side 12: 'morph' has 6 enclosures (at most 144 cells each) plus 6 x (2 doors + 2 x arm corridor cells),
at most 4 x 960 = 3,840 states; the view table 3,840 x 147 bytes (0.6 MB); 'double' and 'single' about 1,300
states. The bounding square of 'morph' is 3 components wide (about 90 cells); build time is the MiniGrid
render of every state, seconds.
"""
from __future__ import annotations

import functools

import numpy as np
import scipy.sparse as sp

from project5_symmetry.analysis import ceiling_exact as ce
from project5_symmetry.environments.arena import BLUE, PixelObsWrapper
from project7_retention.pomdp.channels import TableChannel, speed_bit
from project7_retention.pomdp.layouts import ACTIONS, HD, HARMONIC, POSE, CellArena, hd_channel, varies
from project7_retention.pomdp.model import Latent, World
from project7_retention.pomdp.twin_worlds import SaloonDoor

SIDE = 12
ARM = 4                                                        # corridor cells; Colgin: 22.5 cm against a 62 cm box
MORPHS = ('circle', '4:4', '3:5', '2:6', '1:7', 'square')      # Colgin et al. 2010, Fig. 10 plot order
MORPHS_DISK = ('circle', 'd4', 'd3', 'd2', 'd1', 'square')
CUT = {'4:4': 4, '3:5': 3, '2:6': 2, '1:7': 1, 'square': 0}
CONDITIONS = {'double': ('square', 'circle'), 'single': ('square', 'circle'), 'morph': MORPHS,
              'morph_disk': MORPHS_DISK}
GRID_COLS = 3                                                  # separate components per row of the bounding box


def shape_cells(shape: str, side: int = SIDE) -> frozenset:
    """Floor of one enclosure, local (row, col), 0-indexed, 0 <= row, col < side."""
    s = int(side)
    if shape == 'circle':
        c0, r2 = (s - 1) / 2.0, (s / 2.0) ** 2
        return frozenset((i, j) for i in range(s) for j in range(s) if (i - c0) ** 2 + (j - c0) ** 2 <= r2)
    if shape in ('d1', 'd2', 'd3', 'd4'):
        prof = [int(np.floor(int(shape[1]) / 5 * p + 0.5)) for p in disk_profile(s)]
        def cut(i, j):
            r, c = min(i, s - 1 - i), min(j, s - 1 - j)
            return r < len(prof) and c < prof[r]
        return frozenset((i, j) for i in range(s) for j in range(s) if not cut(i, j))
    if shape not in CUT:
        raise ValueError(f'shape must be one of {MORPHS + MORPHS_DISK}, got {shape!r}')
    c = CUT[shape]
    return frozenset((i, j) for i in range(s) for j in range(s)
                     if min(i, s - 1 - i) + min(j, s - 1 - j) >= c)


def disk_profile(side: int = SIDE) -> tuple:
    """Cells the digital disk removes from each row of its top-left corner, top row first ((4, 2, 1, 1) at 12)."""
    s = int(side)
    disk = shape_cells('circle', s)
    prof = [sum((i, j) not in disk for j in range(s // 2)) for i in range(s // 2)]
    return tuple(p for p in prof if p)


def cue_cells(side: int = SIDE) -> tuple:
    m = int(side) // 2
    return ((0, m - 1), (0, m))


def door_row(side: int = SIDE) -> int:
    return int(side) // 2


def door_rows(side: int = SIDE, width: int = 1) -> tuple:
    """Local rows of a door of `width` cells: door_row - width // 2 onwards (1: (6,), 2: (5, 6), 3: (5, 6, 7))."""
    lo = door_row(side) - int(width) // 2
    return tuple(range(lo, lo + int(width)))


def _component(shapes: tuple, side: int, arm: int, r0: int, c0: int, door: int = 1) -> dict:
    """One connected component starting at global (r0, c0) (1-indexed top-left of its bounding box): the
    shapes in a row, west to east, each with a west and an east door of `door` cells; corridors `door` cells
    wide and `arm` cells long. Between two neighbouring shapes the corridor is shared; the outermost corridors
    are dead ends."""
    rows = door_rows(side, door)
    cells, tiles, enc, local, outside, doors, corridor = set(), {}, {}, {}, set(), set(), set()
    col = c0
    for k, name in enumerate(shapes):
        if k == 0:
            corridor |= {(r0 + dr, col + x) for dr in rows for x in range(arm)}      # west dead end
            col += arm
        doors |= {(r0 + dr, col) for dr in rows}                                     # west door
        col += 1
        for (i, j) in shape_cells(name, side):
            g = (r0 + i, col + j)
            cells.add(g)
            enc[g], local[g] = name, (i, j)
        for (i, j) in cue_cells(side):
            tiles[(r0 + i, col + j)] = BLUE
        col += side
        doors |= {(r0 + dr, col) for dr in rows}                                     # east door
        col += 1
        corridor |= {(r0 + dr, col + x) for dr in rows for x in range(arm)}          # east corridor
        col += arm
    outside = doors | corridor
    cells |= outside
    return dict(cells=cells, tiles=tiles, enc=enc, local=local, outside=outside, doors=doors, corridor=corridor,
                width=col - c0)


@functools.lru_cache(maxsize=16)
def layout(condition: str, side: int = SIDE, arm: int = ARM, door: int = 1) -> dict:
    """Global floor cells (1-indexed (row, col)), floor tiles, and per floor cell its enclosure name and
    local (row, col). 'double' is one component; 'single' and 'morph' one component per shape, laid out
    GRID_COLS to a row with one wall row or column between components."""
    if condition not in CONDITIONS:
        raise ValueError(f'condition must be one of {tuple(CONDITIONS)}, got {condition!r}')
    if int(arm) < 1 or int(side) < 6 or not 1 <= int(door) <= 3:
        raise ValueError('arm must be >= 1, side >= 6 and door in 1..3')
    side, arm, door = int(side), int(arm), int(door)
    groups = [CONDITIONS[condition]] if condition == 'double' else [(s,) for s in CONDITIONS[condition]]
    out = dict(cells=set(), tiles={}, enc={}, local={}, outside=set(), doors=set(), corridor=set())
    for g, shapes in enumerate(groups):
        rr, cc = divmod(g, GRID_COLS)
        width = len(shapes) * (side + 2 + arm) + arm
        part = _component(shapes, side, arm, 2 + rr * (side + 1), 2 + cc * (width + 1), door)
        for key in out:
            out[key] = out[key] | part[key] if isinstance(out[key], set) else {**out[key], **part[key]}
    out['cells'] = frozenset(out['cells'])
    return out


class DoorCellArena(CellArena):
    """CellArena with an opaque passable door panel on every cell of `doors`."""

    def __init__(self, cells, tiles: dict, doors):
        self._doors = frozenset(doors)
        super().__init__(cells, tiles)

    def _gen_grid(self, width, height):
        super()._gen_grid(width, height)
        for (r, c) in self._doors:
            self.grid.set(c, r, SaloonDoor(True))


@functools.lru_cache(maxsize=16)
def _tables(condition: str, side: int, arm: int, doors: bool, door: int = 1) -> dict:
    L = layout(condition, side, arm, door)
    arena = DoorCellArena(L['cells'], L['tiles'], L['doors']) if doors else CellArena(L['cells'], L['tiles'])
    return ce.build_world(PixelObsWrapper(arena, tile_size=1))


def enclosure_table(world: World) -> tuple:
    """(enc, row, col), each (N,) int: enclosure index into the condition's shapes (-1 for door and corridor
    states) and the enclosure-local cell (-1 outside)."""
    p = world.params
    L = layout(p['condition'], p['side'], p['arm'], p.get('door', 1))
    names = CONDITIONS[p['condition']]
    enc = np.full(world.N, -1, np.int64)
    loc = np.full((world.N, 2), -1, np.int64)
    for n, (c, r, _) in enumerate(world.pose):
        g = (int(r), int(c))
        if g in L['enc']:
            enc[n] = names.index(L['enc'][g])
            loc[n] = L['local'][g]
    return enc, loc[:, 0], loc[:, 1]


def _shape_latent(S: np.ndarray, L: dict, names: tuple) -> Latent:
    N = len(S)
    label = np.full(N, len(names), np.int64)
    key = np.empty(N, object)
    for n, (c, r, h) in enumerate(S):
        g = (int(r), int(c))
        if g in L['enc']:
            label[n] = names.index(L['enc'][g])
            key[n] = ('in',) + tuple(L['local'][g]) + (int(h),)
        else:
            key[n] = ('out', n)
    _, base = np.unique(np.array([repr(k) for k in key]), return_inverse=True)
    return Latent('shape', tuple(names) + ('outside',), label, base.ravel().astype(np.int64), POSE,
                  'twin is the same local cell and heading in another enclosure; door and corridor '
                  'states and cells that one shape alone has are singletons')


def make_colgin(condition: str = 'double', side: int = SIDE, arm: int = ARM, doors: bool = True, hd: str = 'full',
                hd_noise: float = 0.0, hd_sigma: float = 0.0, vision_sigma: float = 0.0, seed: int = 0,
                door: int = 1, start_corridor: float = 0.0) -> World:
    """The Colgin twin world of one condition (module docstring). `door`: door and corridor width in cells.
    `start_corridor` = p > 0: a path starts on a corridor cell (door cells excluded) with probability p, uniform
    over them, and otherwise uniform over every other state; p = 0 is the uniform start over all states."""
    if hd not in HD + tuple(HARMONIC):
        raise ValueError(f'hd must be one of {HD + tuple(HARMONIC)}')
    if not 0.0 <= float(start_corridor) < 1.0:
        raise ValueError('start_corridor must be in [0, 1)')
    side, arm, door = int(side), int(arm), int(door)
    W = _tables(condition, side, arm, bool(doors), door)
    L = layout(condition, side, arm, door)
    S, nxt, N = W['states'], W['nxt'], W['N']
    cell, h, rows = np.arange(N) // 4, S[:, 2].copy(), np.arange(N)
    cells = tuple((int(c), int(r)) for c, r in S[::4, :2])
    latents = {'position': Latent('position', cells, cell, h, POSE),
               'heading': Latent('heading', ('E', 'S', 'W', 'N'), h, cell, POSE),
               'shape': _shape_latent(S, L, CONDITIONS[condition])}
    mean = W['obs'] / 255.0
    twins = ('shape',) if varies(mean, latents['shape'].base) else ()
    channels = {'vision': TableChannel('vision', mean, float(vision_sigma), ('pose', *twins), True),
                'hd': hd_channel(h, hd, float(hd_noise), float(hd_sigma))}
    params = dict(family='colgin', condition=condition, side=side, arm=arm, doors=bool(doors), hd=hd, hd_noise=float(hd_noise),
                  hd_sigma=float(hd_sigma), vision_sigma=float(vision_sigma), seed=int(seed))
    # added 2026-11-21 after the first oracle tables: a key enters params only when it differs from its default,
    # so the worlds built before keep their spec_hash (the layouts.OPTIONAL rule)
    if door != 1:
        params['door'] = door
    start = np.full(N, 1.0 / N)
    if float(start_corridor) > 0:
        params['start_corridor'] = float(start_corridor)
        corr = np.array([(int(r), int(c)) in L['corridor'] for c, r, _ in S])
        start = np.where(corr, float(start_corridor) / corr.sum(), (1 - float(start_corridor)) / (~corr).sum())
    return World(name=f'colgin({condition}, side={side}, arm={arm}, doors={bool(doors)}, hd={hd})', params=params, actions=ACTIONS,
                 transition=[sp.csr_matrix((np.ones(N), (rows, nxt[a])), shape=(N, N)) for a in range(4)],
                 start=start, pose=S.copy(), latents=latents, channels=channels,
                 action_channels={'speed': speed_bit()}, legacy_start=float(start_corridor) == 0)


# ---------------------------------------------------------------- Carpenter et al. 2015, faithful twin (design 2026-11-21)
def make_carpenter(side: int = 9, start: str = 'link', stub: int = 7, link: int = 0, hd: str = 'full',
                   seed: int = 0) -> World:
    """Two identical connected compartments, entered from a corridor (Carpenter et al. 2015, Curr Biol 25:1176;
    CITATION_PROVENANCE.md, entry "History-dependent remapping and acquired distinctions", Carpenter subsection:
    two 90 x 90 cm compartments joined by a corridor, the rat placed in the corridor at the start of a trial).

    The world is layouts.make('rooms_contrast', contrast=0, ...): translated twin rooms whose junctions look the
    same, with dead ends of `stub` cells past both junctions (7, one more than the view depth, so no arm or
    junction view shows a dead end). The views inside the rooms are the same in both (tested), and nothing in the
    corridor marks a side: which room the agent enters is known only from the corridor history, the view of the
    near dead end carried to the door (twin predictions first differ min(stub - 5, link - 6) = 2 steps past a
    junction at the defaults; layouts.py). side 9 is 90 cm at rodent.CELL = 0.1 m.
    start 'link' (matched.link_start): uniform over the corridor states outside both sides (the link), as the rat
    was placed in the corridor; with the rodent policy home is the start cell, so home is in the corridor.
    start 'uniform': the layout's uniform start (the existing rooms_translation networks start this way).
    Design check (cpu-angad:~/symm/results/project7/twins_design_20261121/carpenter_world_check*.json; 200 paths x
    800 steps; exact filter with an exact efference copy): start 'link', room bound inside the rooms 0.962 (random
    walk), 0.981 ('rodent'), 0.949 ('rodent_no_home'); start 'uniform', 0.548, 0.501, 0.532. Under 'rodent' with home
    in the corridor, 181 of 200 paths never enter a room (0.35% of steps in rooms); 'rodent_no_home' gives 29.1%
    (73 of 200 paths never enter). At most 1 of 200 paths enters both rooms under any policy at 800 steps.
    Deviations: our rooms have a 7-cell arm between door and link (Carpenter's doorways opened onto the corridor);
    hd 'full' stands for the rat's head-direction signal; no floor rotation or compartment swap (every channel is
    enumerated and twin views are identical by construction)."""
    from dataclasses import replace
    from project7_retention.pomdp import layouts, matched
    if start not in ('link', 'uniform'):
        raise ValueError(f"start must be 'link' or 'uniform', got {start!r}")
    w = layouts.make('rooms_contrast', side=int(side), contrast=0, stub=int(stub), link=int(link), hd=hd, seed=int(seed))
    if start == 'link':
        w = matched.link_start(w)
    params = dict(family='carpenter', side=int(side), start=start, stub=int(stub), link=int(link), hd=hd, seed=int(seed))
    return replace(w, name=f'carpenter(side={int(side)}, start={start})', params=params)


def make(family: str = 'colgin', **params) -> World:
    """Factory for analysis/pomdp_quantities.py (--factory project7_retention.pomdp.history_twins:make)."""
    if family == 'carpenter':
        return make_carpenter(**params)
    if family != 'colgin':
        raise ValueError(f'family must be colgin or carpenter, got {family!r}')
    return make_colgin(**params)
