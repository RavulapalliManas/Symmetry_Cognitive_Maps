"""Layout generator: every rung-one environment as a `World`, from a family name and parameters.

    make(family, **params) -> World        FAMILIES[family]: description and default parameters

Every table (states, next states, rendered views) comes from a real MiniGrid arena through
`ceiling_exact.build_world`, so no rendering or transition rule is reimplemented here. The
existing arenas are used as they are; the three new layouts are `SymmetryArena` subclasses below.

What every world holds (the reason for each choice):
  * transitions: one deterministic matrix per action (left, right, forward, stop), uniform start,
    `legacy_start=True` so a sampled start uses the paper generator's random-number order.
  * `vision`: the view table / 255, Gaussian noise `vision_sigma`. Its `depends_on` is 'pose' plus
    every symmetry latent whose twin states have different views. An unnamed symmetry latent is
    a claim that the view is identical within each of its `base` classes; the claim is computed
    from the table, never asserted by hand, and the tests audit it.
  * `hd`: the head-direction class `ce.hd_class(signal, heading)` ('parity' here is 'flip' there).
    `hd_noise` = p rotates the heading by +90 or -90 degrees, each with probability p / 2, before
    the class is taken (the rule of run_hd_invariance.sample_batches). A harmonic signal
    (`hd` = 'harmonic1', 'harmonic2' or 'harmonic4') is the pair (cos n theta, sin n theta),
    theta = 90 degrees x heading, plus Gaussian noise `hd_sigma` on each number. With four
    headings n = 1 carries the heading, n = 2 the heading modulo 180 degrees and n = 4 nothing
    (tested). `staged_hd_sigma` gives the `hd_sigma` of a staged signal at a training step;
    STAGED holds the proposed schedule, which the owner has not confirmed.
    `hd` = 'absent': no head-direction channel at all (the oracle then has 0 bits of heading
    from it, as with 'const'; a network gets no heading input). `hd` = 'landmark_corrected'
    (family 'arena' only): the heading integrated from self-motion and corrected by the view,
    `integrated_hd`. Each turn adds an integration error of +90 or -90 degrees, each with
    probability `hd_drift` / 2; after every step the reading moves to the nearest heading the
    new view allows. A view allows the headings of every state with the same view, so only a
    view that tells the heading apart (in the square arena: a view that shows landmarks) corrects
    the reading. Under the fourfold arena's landmarks no view tells a quarter turn apart, so the
    correction never acts there (tested) and the reading drifts like a pure path integrator.
  * registry: `position` and `heading`, plus the family's symmetry latents. A symmetry latent is
    a permutation g of the states: `base` is the orbit of a state under g, `label` says which
    member of the orbit it is. A g that acts on the whole arena is checked against the
    transition tables when the world is built; a mismatch raises.
  * `seed`: recorded for every family so `make(**world.params)` rebuilds the world. Only `mirror`
    draws its layout from it; elsewhere it changes no table.

Families:
  arena           The open 18 x 18 square, `symmetry` s1 / s2 / s4 (SymmetryArena). Latents:
                  `half_turn` for s2 and s4, twin of (cell, h) = (rotated cell, h + 2);
                  `quarter_turn` for s4, the orbit under (col, row, h) -> (row, 19 - col, h - 1).
                  Labels are the phases of run_phase_decoding.orbit_and_phase.
  annulus         The 6 x 6 central hole. `landmarks` 's1' (topology_arenas, no symmetry, no
                  latent) or 's2' (topology_arenas_c2, `half_turn`).
  rooms           Two closed rooms and a corridor. `mode` 'translation' is
                  worlds.TwinRoomArena(side); 'rotation' exists only at side 6
                  (compartment_arenas). `tint_b` is added to the view of every state inside room
                  B in float, after the / 255, as stage2_retention.render_table does, so it stays
                  graded at any amplitude. Latent `room`: A / B / neither, `base` pairs each
                  room state with its group image; a state outside both rooms is a singleton.
                  Latent `side` (translation only): A on room A, door A, arm A and junction
                  cell A, B likewise, 'neither' on the rest of the link; `base` pairs each such
                  state with its translate (`_translation_twin`). The views that tell the rooms
                  apart are seen from the arm and the junction, after the agent left the room,
                  where `room` is 'neither': `side` is the latent those views pay for. Its twin
                  map commutes with every action but a forward step across the boundary with
                  the link (the tests state the set).
  rooms_contrast  The translated twin rooms with identical junctions. The vertical link runs
                  `stub` cells (default STUB = 7) past both arms as dead ends, one more than the
                  6-cell view depth, so no arm or junction state sees a dead end and both
                  junctions are the same T. `link` is the number of rows from junction A to
                  junction B (0, the default, is side + 7, the TwinRoomArena value). The world
                  sits low enough for the upper stub to fit (4 rows lower than TwinRoomArena at
                  the default). With no mark, the predictions of twin states first differ
                  min(stub - 5, link - 6) steps ahead: that many cells past a junction, one twin
                  sees the dead-end wall (stub + 1 cells from its junction) or the other
                  junction's arm opening (`link` cells) and the other sees corridor. The default
                  gives 2 steps, so `side` has a 5-step predictive value at contrast 0.
                  CORRECTED (stub 22, link 23, for side 6) gives 17 (tested on the tables).
                  The floor tile of arm A's junction cell is brighter by `contrast` / 255
                  on all three channels in every view that shows it. The mark is drawn by the
                  MiniGrid tile renderer (`MarkedFloor`), not patched into the table, so views
                  rendered by the env agree with the table. MiniGrid draws the agent, not the
                  floor, on the agent's own cell: the mark is seen from the arm and the link, not
                  from the marked cell. Latents `room` and `side` as in `rooms`; the `side`
                  twin map is `contrast_twin`. `cue_cells` = m marks the first m cells of
                  CUE_ORDER the same way (1, the default, is the junction cell alone). CUE_ORDER
                  holds every floor cell that a state on arm A sees together with the junction
                  and that no room state sees: the arm cell west of the junction (a room state
                  sees at most 5 arm cells, through the door) and the junction column 1 to 3
                  rows above and below. A larger m raises the room's predictive value and keeps
                  the views inside the rooms identical (tested). `contrast_b` marks the
                  translates of the same cells around junction B darker than plain floor by
                  contrast_b / 255 (at most 34: MiniGrid lights a seen floor to at least 77), so
                  the two junctions differ by contrast + contrast_b per pixel. `payoff_cells`
                  = n (0, the default, is off) marks the first n cells of PAYOFF_ORDER in place
                  of the `cue_cells` marks: the arm cell next to the junction, then the
                  junction, then the junction column 1 to 3 rows above and below. The door cell
                  sees that arm cell 6 cells ahead, so the first marked view of an agent that
                  leaves room A is the same for every n (tested); a larger n adds marked cells
                  further from the door.
  mirror          Open size x size square. PATCHES = 4 rectangular landmark patches (2 to 4
                  cells per side) are drawn with default_rng(seed) on the left half and
                  reflected; a draw whose map has any symmetry besides the left-right reflection
                  is redrawn from the same stream. Latent `mirror`: twin of (col, row, h) =
                  (size + 1 - col, row, h with E and W swapped). An odd size has an axis column,
                  kept plain: an axis state that faces E or W pairs with the same cell facing the
                  other way and is labelled by the side it faces; an axis state that faces N or S
                  is a fixed point, a singleton labelled 'axis'. An even size has neither.
  rectangle       Open width x height rectangle (unequal), made by blocking the rest of a
                  max(width, height) square through `_is_passable`. Landmarks: a blue L two
                  cells in from each corner and a red tile at the inner corner of each quadrant
                  (one central block when both sides are even), the four reflections of one
                  quadrant motif. Latents `half_turn` and `mirror` (left-right). Default
                  hd = 'const', the uninformative signal.
  box, irregular, maze_tree, maze_loops, and the optional arena `scale`
                  The geometry group (G1, G4, G5); see the section "geometry group" at the end.

Memory: one env and its tables per layout (N <= 3,000 states, N x 147 bytes of views, < 1 MB);
`_tables` keeps the 32 most recent layouts so a sweep over hd, noise or tint renders once.
"""
from __future__ import annotations

import functools
from dataclasses import replace

import numpy as np
import scipy.sparse as sp
from minigrid.core.grid import Grid
from minigrid.core.world_object import Floor
from minigrid.utils.rendering import fill_coords, point_in_rect

from project5_symmetry.analysis import ceiling_exact as ce
from project5_symmetry.environments import compartment_arenas as ca
from project5_symmetry.environments import topology_arenas as ta
from project5_symmetry.environments import topology_arenas_c2 as tc
from project5_symmetry.environments.arena import (BLUE, GREEN, PixelObsWrapper, RED,
                                                  SymmetryArena, YELLOW)
from project7_retention import scenes, worlds
from project7_retention.pomdp import senses
from project7_retention.pomdp.channels import CategoricalChannel, TableChannel, speed_bit
from project7_retention.pomdp.model import Latent, World

VIEW = worlds.VIEW
STUB = worlds.ARM              # dead-end length past each junction: one more than the view depth
PATCHES = 4                    # landmark patches drawn on the left half of a mirror arena
ACTIONS = ('left', 'right', 'forward', 'stop')
HD = ('full', 'axis', 'parity', 'const')
OTHER_HD = ('absent', 'landmark_corrected')      # no channel; integrated and corrected (arena only)
COLOURS = (BLUE, RED, YELLOW, GREEN)
POSE = 'function_of_pose'

_COMMON = dict(hd='full', hd_noise=0.0, vision_sigma=0.0, seed=0)
FAMILIES = {
    'arena': dict(
        description='open 18 x 18 square; landmarks with no (s1), half-turn (s2) or '
                    'quarter-turn (s4) symmetry',
        defaults=dict(symmetry='s2', **_COMMON)),
    'annulus': dict(
        description='18 x 18 square with a 6 x 6 central hole; landmarks s1 (no symmetry) or '
                    's2 (half turn)',
        defaults=dict(landmarks='s2', **_COMMON)),
    'rooms': dict(
        description='two closed rooms joined by a corridor, B the translate or the half-turn '
                    'image of A; tint_b is the graded cue on room B',
        defaults=dict(mode='translation', side=6, tint_b=0.0, **_COMMON)),
    'rooms_contrast': dict(
        description='translated twin rooms with identical junctions; the floor tile of arm A\'s '
                    'junction cell is brighter by contrast / 255',
        defaults=dict(side=6, contrast=0, **_COMMON)),
    'mirror': dict(
        description='open square; landmark patches drawn from the seed on the left half and '
                    'reflected: one reflection, no rotation',
        defaults=dict(size=18, **_COMMON)),
    'rectangle': dict(
        description='open width x height rectangle; landmarks symmetric under the half turn '
                    'and both reflections',
        defaults=dict(width=18, height=12, **{**_COMMON, 'hd': 'const'})),
    'box': dict(
        description='open width x height box (G1); four landmark patches at fixed fractions of the '
                    'box, so a stretched box stretches them; `barrier` > 0 walls off that many cells '
                    'of the middle row, centred',
        defaults=dict(width=12, height=12, barrier=0, **_COMMON)),
    'irregular': dict(
        description='size x size square with `notches` rectangular notches cut from its boundary '
                    '(G5); notches and landmark patches drawn from the seed',
        defaults=dict(size=18, notches=8, **_COMMON)),
    'maze_tree': dict(
        description='perfect maze (G5): `cells` x `cells` maze cells, corridors and walls one cell '
                    'wide, a spanning tree drawn from the seed; corridors and dead ends, no loops',
        defaults=dict(cells=6, **_COMMON)),
    'maze_loops': dict(
        description='the maze_tree of (cells, seed) with `loops` more walls between maze cells removed '
                    '(G5); each removal adds one independent loop',
        defaults=dict(cells=8, loops=8, **_COMMON)),
    'lee_shapes': dict(
        description='G2: the 3 x 3 partition shapes of Lee et al. 2025 (6 x 6 cells per partition); '
                    '`shape` is one shape, or all for the ten shapes as separate closed rooms of one world',
        defaults=dict(shape='all', **_COMMON)),
}
LAYOUT = {'arena': ('symmetry',), 'annulus': ('landmarks',), 'rooms': ('mode', 'side'),
          'rooms_contrast': ('side', 'contrast'), 'mirror': ('size', 'seed'),
          'rectangle': ('width', 'height'), 'box': ('width', 'height', 'barrier'),
          'irregular': ('size', 'notches', 'seed'), 'maze_tree': ('cells', 'seed'),
          'maze_loops': ('cells', 'loops', 'seed'), 'lee_shapes': ('shape',)}      # the parameters that decide the tables
# Table parameters added after worlds were hashed. One enters `params` (so the name and
# spec_hash) only when it differs from its default, so a world built before it existed keeps
# its hash.
OPTIONAL = {'rooms_contrast': dict(cue_cells=1, contrast_b=0, stub=STUB, link=0, payoff_cells=0),
            'arena': dict(scale=1)}
OPTIONAL_ALL = dict(hd_sigma=0.0, hd_drift=0.0)   # the same rule for every family; these decide no table of the layout
# Senses that break or keep the arena's symmetry (Y3, added 2026-11-20; section "senses across the
# symmetry" at the end). The same rule as OPTIONAL: a key enters `params` only when it differs from
# its default. They decide no table of the layout.
SENSE_OPTIONAL = {'arena': dict(touch_pattern='', touch_sigma=0.0, touch_target=False,
                                odour_pattern='', odour_confusion=0.0, odour_p_sniff=0.3, odour_trace=5,
                                odour_target=False, tint_pattern='', tint_amount=0.0,
                                floor_pattern='', floor_confusion=0.0, floor_rate=1.0, floor_target=False,
                                wall_pattern='', wall_confusion=0.0, wall_rate=1.0, wall_target=False)}
# Wall and floor scenes (N1, N3, added 2026-11-20; project7_retention/scenes.py): `walls` plain (the
# legacy world), random_cells, white or natural, and the texture parameters, for the families in
# scenes.FAMILIES. They decide the tables, so they follow the OPTIONAL rule; `_tables` redraws the env.
for _f in scenes.FAMILIES:
    OPTIONAL[_f] = {**OPTIONAL.get(_f, {}), **scenes.SCENE_DEFAULTS}
CORRECTED =dict(stub=22, link=23)   # side 6: twin predictions are equal for 16 steps with no mark (tested)
CUE_ORDER = ((0, 0), (0, -1), (-1, 0), (1, 0), (-2, 0), (2, 0), (-3, 0), (3, 0))   # (drow, dcol)
                       # from junction A: the junction (the original mark), then by path from door A
PAYOFF_ORDER = ((0, -1), (0, 0), (-1, 0), (1, 0), (-2, 0), (2, 0), (-3, 0), (3, 0))
                       # the arm cell next to the junction (the first one seen from the door), then
                       # away from the door: the junction, the junction column 1, 2, 3 rows each way
HARMONIC = {'harmonic1': 1, 'harmonic2': 2, 'harmonic4': 4}    # hd value -> n of (cos n theta, sin n theta)
# The staged head-direction signal (spec 2.7): hd = 'harmonic1' with hd_sigma = staged_hd_sigma(step, **STAGED).
# PROPOSED, NOT CONFIRMED BY THE OWNER. sigma0: the smallest hd_sigma of the grid 2, 4, 8, ..., 128
# at which the oracle bound on `quarter_turn` in the fourfold arena (500 random-walk paths of 200
# steps, seed 0) is within 0.02 of chance (0.25); sigma1 = 0, the full signal; n_steps: the first
# quarter of the deciding run, which trains four times the 80,000 updates of the existing
# networks; linear, the simpler of the two shapes the spec names. Measured on 2026-11-19
# (cpu-angad:~/symm/results/project7/sweeps_20261119/hd_arena/, n = 100,500 steps per row):
# bound 0.8131, 0.5302, 0.3427, 0.2765, 0.2574, 0.2522 at sigma 4, 8, 16, 32, 64, 128, so sigma0 = 64.
STAGED = dict(sigma0=64.0, sigma1=0.0, n_steps=80_000, shape='linear')


def optional(family: str) -> dict:
    """Every optional parameter of `family` with its default."""
    return {**OPTIONAL.get(family, {}), **OPTIONAL_ALL, **SENSE_OPTIONAL.get(family, {})}


# ---------------------------------------------------------------- rooms_contrast
class MarkedFloor(Floor):
    """Grey floor whose unlit value is `raw` on all three channels. `encode` carries `raw` in
    the state slot, which is part of MiniGrid's tile-cache key, so the tile never shares a
    cached render with plain floor."""

    def __init__(self, raw: int):
        super().__init__('grey')
        self.raw = int(raw)

    def encode(self):
        kind, colour, _ = super().encode()
        return kind, colour, self.raw

    def render(self, img):
        fill_coords(img, point_in_rect(0.031, 1, 0.031, 1), (self.raw,) * 3)


def _seen(tile) -> np.ndarray:
    """The view pixel of a floor tile the agent sees. MiniGrid lights every visible cell, so the
    unlit value is not the value in the view."""
    return Grid.render_tile(tile, highlight=True, tile_size=1)[0, 0].astype(np.uint8)


def marked_raw(contrast: int) -> int:
    """The unlit value whose view pixel is the plain floor's view pixel plus `contrast` on all
    three channels. Found by rendering, so it does not depend on MiniGrid's lighting rule."""
    want = _seen(Floor('grey')).astype(int) + contrast
    for raw in range(1, 256):
        if np.array_equal(_seen(MarkedFloor(raw)), want):
            return raw
    raise ValueError(f'no floor value renders at plain floor + {contrast} (view pixel {want})')


def contrast_geometry(s: int, stub: int = STUB, link: int = 0) -> dict:
    """All cells of the side-s rooms_contrast world, (row, col). Side A is the room, door and
    7-cell arm of worlds.geometry, moved down so the upper stub fits; side B is its translate
    `shift` rows below. The junction column runs from `stub` cells above junction A to `stub`
    cells below junction B. shift = `link`, the number of rows from junction A to junction B;
    link = 0 stands for s + worlds.ARM, the TwinRoomArena value. At the defaults the cells are
    those of worlds.cells(s) plus the two stubs."""
    g = worlds.geometry(s)
    shift = int(link) or g['shift']
    if stub < 0 or shift < s + 1:
        raise ValueError(f'stub must be >= 0 and link 0 or at least side + 1, got {stub}, {link}')
    off = max(stub + 1 - g['door_a'][0], 0)
    (ar, ac), (dr, dc), col = (g['a0'][0] + off, g['a0'][1]), (g['door_a'][0] + off, g['door_a'][1]), g['junction']
    room_a = {(ar + i, ac + j) for i in range(s) for j in range(s)}
    side_a = room_a | {(dr, c) for c in range(dc, col + 1)}

    def below(cells):
        return {(r + shift, c) for r, c in cells}
    column = {(r, col) for r in range(dr - stub, dr + shift + stub + 1)}
    return dict(s=s, stub=int(stub), a0=(ar, ac), b0=(ar + shift, ac), shift=shift, junction_a=(dr, col),
                junction_b=(dr + shift, col),
                arena=max(max(24, col + 2, g['a0'][0] + shift + s + 3) + off, dr + shift + stub),
                passable=side_a | below(side_a) | column, room_a=room_a, room_b=below(room_a),
                door_a=(dr, dc), door_b=(dr + shift, dc))


class ContrastRoomArena(worlds.TwinRoomArena):
    """TwinRoomArena with dead-end stubs past both junctions and a marked tile at junction A."""

    def __init__(self, s: int = worlds.BASE_SIDE, contrast: int = 0, cue_cells: int = 1,
                 contrast_b: int = 0, F: int = VIEW, seed: int = 0, stub: int = STUB, link: int = 0,
                 payoff_cells: int = 0):
        self.side, self.mode, self.tint_b, self.contrast = int(s), 'translation', 0.0, int(contrast)
        self.cue_cells = int(cue_cells)
        self.marks = PAYOFF_ORDER[:payoff_cells] if payoff_cells else CUE_ORDER[:self.cue_cells]
        self.raw_b = marked_raw(-int(contrast_b)) if contrast_b else None
        self.geom = contrast_geometry(self.side, stub, link)
        for k in ('passable', 'room_a', 'room_b', 'door_a', 'door_b'):
            setattr(self, k, self.geom[k])
        if any((r + dr, c + dc) not in self.passable for r, c in (self.geom['junction_a'], self.geom['junction_b'])
               for dr, dc in self.marks):
            raise ValueError(f'stub = {stub} is too short: a cell to mark is not floor')
        self.raw = marked_raw(self.contrast) if self.contrast else None
        SymmetryArena.__init__(self, shape='square', size=self.geom['arena'], U=0, F=F, seed=seed,
                               use_landmarks=True, symmetry_condition=None)

    def _gen_grid(self, width, height):
        super()._gen_grid(width, height)
        for (r, c), raw in ((self.geom['junction_a'], self.raw), (self.geom['junction_b'], self.raw_b)):
            if raw is not None:
                for dr, dc in self.marks:
                    self.grid.set(c + dc, r + dr, MarkedFloor(raw))


def _geometry_of(p: dict) -> dict:
    """contrast_geometry of a rooms_contrast parameter dict, an absent optional at its default."""
    return contrast_geometry(p['side'], p.get('stub', STUB), p.get('link', 0))


def _translation_twin(states: np.ndarray, junction_a: tuple, junction_b: tuple,
                      shift: int) -> np.ndarray:
    """(N,) int. The translate (row + shift or row - shift, same column and heading) of every
    state (col, row, heading) on a room, door, arm or junction cell, and -1 on the other cells of
    the junction column. junction_a and junction_b are (row, col)."""
    (ra, col), rb = junction_a, junction_b[0]
    states = [tuple(x) for x in np.asarray(states).tolist()]
    index = {x: i for i, x in enumerate(states)}
    out = np.full(len(states), -1, np.int64)
    for i, (c, r, h) in enumerate(states):
        if c != col:
            out[i] = index.get((c, r + shift, h), index.get((c, r - shift, h), -1))
        elif r in (ra, rb):         # named, not looked up: with stub >= shift the cell `shift`
            out[i] = index[(c, ra + rb - r, h)]     # rows past junction B is a stub cell
    return out


def contrast_twin(world: World) -> np.ndarray:
    """(N,) int. The translation twin of every state on a room, door, arm or junction cell of a
    rooms_contrast world, and -1 on the other cells of the vertical link. The link is left out
    because the translate of the upper stub lies on the link itself, and its states near a dead
    end see structure their translates do not."""
    g = _geometry_of(world.params)
    return _translation_twin(world.pose, g['junction_a'], g['junction_b'], g['shift'])


# ---------------------------------------------------------------- mirror and rectangle
class TileArena(SymmetryArena):
    """Open width x height arena with explicit floor tiles (row, col) -> colour. SymmetryArena is
    square, so a rectangle is the top-left block of a max(width, height) square, the rest wall."""

    def __init__(self, width: int, height: int, tiles: dict, F: int = VIEW):
        self.width_cells, self.height_cells, self._tiles = int(width), int(height), tiles
        super().__init__(shape='square', size=max(width, height), U=0, F=F, seed=0,
                         use_landmarks=True, symmetry_condition=None)

    def _is_passable(self, row: int, col: int) -> bool:
        return 1 <= row <= self.height_cells and 1 <= col <= self.width_cells

    def _get_landmark_tiles(self) -> dict:
        return dict(self._tiles)


def _tile_map(tiles: dict, rows: int, cols: int) -> np.ndarray:
    m = np.zeros((rows, cols), np.int64)
    for (r, c), v in tiles.items():
        m[r - 1, c - 1] = 1 + COLOURS.index(list(v))
    return m


def symmetries(m: np.ndarray) -> set:
    """Names of the elements of the symmetry group of the map's outline (8 for a square, 4 for
    a rectangle) that leave the landmark map unchanged."""
    images = {'identity': m, 'half_turn': m[::-1, ::-1], 'left_right': m[:, ::-1],
              'up_down': m[::-1]}
    if m.shape[0] == m.shape[1]:
        images.update(quarter_turn=np.rot90(m), three_quarter_turn=np.rot90(m, 3), diagonal=m.T,
                      anti_diagonal=m[::-1, ::-1].T)
    return {k for k, v in images.items() if np.array_equal(v, m)}


def mirror_tiles(size: int, seed: int) -> dict:
    """PATCHES rectangular patches on the left half, each with its left-right reflection. The
    axis column of an odd size stays plain. Patches are whole tiles of one colour, so the texture
    is structured, and a later patch may cover an earlier one."""
    half = size // 2
    if half < 2:
        raise ValueError('mirror: size must be at least 4')
    rng = np.random.default_rng(seed)
    for _ in range(100):
        tiles = {}
        for _ in range(PATCHES):
            h, w = (int(rng.integers(2, min(4, n) + 1)) for n in (size, half))
            r0, c0 = int(rng.integers(1, size - h + 2)), int(rng.integers(1, half - w + 2))
            colour = COLOURS[int(rng.integers(len(COLOURS)))]
            for r in range(r0, r0 + h):
                for c in range(c0, c0 + w):
                    tiles[(r, c)] = tiles[(r, size + 1 - c)] = colour
        if symmetries(_tile_map(tiles, size, size)) == {'identity', 'left_right'}:
            return tiles
    raise ValueError(f'mirror: no draw has only the left-right symmetry (size {size}, seed {seed})')


def rectangle_tiles(width: int, height: int) -> dict:
    """One quadrant motif and its three reflections. The L marks the corner, the inner tile the
    centre; a middle row or column of an odd side stays plain."""
    qh, qw = height // 2, width // 2
    if min(qh, qw) < 3 or width == height:
        raise ValueError('rectangle: width and height must be unequal and at least 6')
    motif = {(1, 1): BLUE, (1, 2): BLUE, (2, 1): BLUE, (qh - 1, qw - 1): RED}
    return {(r, c): v for (i, j), v in motif.items()
            for r in (1 + i, height - i) for c in (1 + j, width - j)}


# ---------------------------------------------------------------- tables
def _env(family: str, p: dict):
    if family in GEOMETRY_FAMILIES:
        return PixelObsWrapper(CellArena(*geometry_cells(family, p)), tile_size=1)
    if family == 'arena':
        if p['symmetry'] not in ('s1', 's2', 's4'):
            raise ValueError(f'arena: symmetry must be s1, s2 or s4, got {p["symmetry"]!r}')
        if p['scale'] != 1:
            return PixelObsWrapper(CellArena(*scaled_arena_cells(p['symmetry'], p['scale'])), tile_size=1)
        return ce.make_world_env(p['symmetry'])
    if family == 'annulus':
        if p['landmarks'] not in ('s1', 's2'):
            raise ValueError(f'annulus: landmarks must be s1 or s2, got {p["landmarks"]!r}')
        return (ta.make_topology_env('annulus') if p['landmarks'] == 's1'
                else tc.make_annulus_c2_env())
    if family == 'rooms':
        if p['mode'] == 'translation':
            return worlds.make_env(p['side'])
        if p['mode'] == 'rotation' and p['side'] == ca.SIZE:
            return ca.make_compartment_env('rotation')
        raise ValueError(f'rooms: translation at any side, rotation at side {ca.SIZE} only')
    if family == 'rooms_contrast':
        return PixelObsWrapper(ContrastRoomArena(p['side'], p['contrast'], p['cue_cells'], p['contrast_b'],
                                                 stub=p['stub'], link=p['link'],
                                                 payoff_cells=p['payoff_cells']), tile_size=1)
    if family == 'mirror':
        tiles = mirror_tiles(p['size'], p['seed'])
        return PixelObsWrapper(TileArena(p['size'], p['size'], tiles), tile_size=1)
    tiles = rectangle_tiles(p['width'], p['height'])
    return PixelObsWrapper(TileArena(p['width'], p['height'], tiles), tile_size=1)


def _layout_keys(family: str) -> tuple:
    return LAYOUT[family] + tuple(OPTIONAL.get(family, {}))


def _layout(family: str, p: dict) -> tuple:
    """The values of the table parameters, an optional one at its default when p lacks it."""
    return tuple(p.get(k, OPTIONAL.get(family, {}).get(k)) for k in _layout_keys(family))


@functools.lru_cache(maxsize=32)
def _tables(family: str, *key):
    p = dict(zip(_layout_keys(family), key))
    env = _env(family, p)
    if p.get('walls', 'plain') != 'plain':               # N1, N3 scenes: walls and floor redrawn
        env = scenes.textured_env(env, family, p)
    return ce.build_world(env)


def _fill(family: str, params: dict) -> dict:
    """Defaults filled in, every value cast to its default's type (so the JSON in spec_hash
    is the same for 6 and numpy.int64(6)); a value the cast would change is rejected."""
    if family not in FAMILIES:
        raise ValueError(f'family must be one of {tuple(FAMILIES)}, got {family!r}')
    defaults, opt = FAMILIES[family]['defaults'], optional(family)
    extra = sorted(set(params) - set(defaults) - set(opt))
    if extra:
        raise TypeError(f'{family}: unknown parameters {extra}; it takes {sorted({**defaults, **opt})}')
    p = {k: type(d)(params.get(k, d)) for k, d in defaults.items()}
    p.update({k: type(d)(params[k]) for k, d in opt.items()
              if k in params and type(d)(params[k]) != d})
    changed = sorted(k for k in params if p.get(k, opt.get(k)) != params[k])
    if changed:
        raise ValueError(f'{family}: {changed} must be of the type of the default')
    if p['hd'] not in HD + tuple(HARMONIC) + OTHER_HD:
        raise ValueError(f'hd must be one of {HD + tuple(HARMONIC) + OTHER_HD}, got {p["hd"]!r}')
    if (not 0 <= p['hd_noise'] <= 1 or p['vision_sigma'] < 0 or p.get('contrast', 0) < 0
            or p.get('contrast_b', 0) < 0 or p.get('hd_sigma', 0) < 0):
        raise ValueError('hd_noise must be in [0, 1]; vision_sigma, hd_sigma, contrast and contrast_b '
                         'must be >= 0')
    if p['hd'] in HARMONIC and p['hd_noise'] or p['hd'] in HD and p.get('hd_sigma'):
        raise ValueError('hd_noise turns the heading of a symbol signal (HD); hd_sigma is the Gaussian '
                         'noise of a harmonic signal (HARMONIC)')
    if p['hd'] in OTHER_HD and (p['hd_noise'] or p.get('hd_sigma')):
        raise ValueError(f'hd = {p["hd"]!r} takes neither hd_noise nor hd_sigma')
    if (p['hd'] == 'landmark_corrected') != bool(p.get('hd_drift')) or not 0 <= p.get('hd_drift', 0) <= 1:
        raise ValueError("hd_drift in (0, 1] goes with hd = 'landmark_corrected' and only with it")
    if p['hd'] == 'landmark_corrected' and family != 'arena':
        raise ValueError("hd = 'landmark_corrected' is built for the arena family only (spec 2.7)")
    if not 1 <= p.get('cue_cells', 1) <= len(CUE_ORDER):
        raise ValueError(f'cue_cells must be in 1..{len(CUE_ORDER)}')
    if not 0 <= p.get('payoff_cells', 0) <= len(PAYOFF_ORDER) or 'payoff_cells' in p and 'cue_cells' in p:
        raise ValueError(f'payoff_cells must be in 0..{len(PAYOFF_ORDER)}, and it replaces cue_cells: '
                         'give one of the two')
    if family == 'rooms_contrast':
        _geometry_of(p)                               # rejects a stub or link that does not fit
    return p


def landmark_map(family: str, **params) -> np.ndarray:
    """(rows, cols) int over the bounding box of the passable cells: -1 impassable, 0 plain
    floor, 1..4 the landmark colour (index into COLOURS, plus 1)."""
    p = _fill(family, params)
    inner = _tables(family, *_layout(family, p))['inner']
    cells = inner.passable_positions
    m = np.full((max(r for _, r in cells), max(c for c, _ in cells)), -1, np.int64)
    for c, r in cells:
        m[r - 1, c - 1] = 0
    tiles = _tile_map(inner._get_landmark_tiles(), *m.shape)
    return np.where(tiles > 0, tiles, m)


# ---------------------------------------------------------------- registry
def _perm(W: dict, move) -> np.ndarray:
    """State permutation from move(col, row, heading) -> (col, row, heading)."""
    return np.array([W['index'][move(int(c), int(r), int(h))] for c, r, h in W['states']], np.int64)


def _check(nxt: np.ndarray, g: np.ndarray, name: str, turns=(0, 1)) -> None:
    """g must commute with every action: g(T_a s) = T_a'(g s), where a' = a for a rotation and
    left and right swap for a reflection (turns = (1, 0)); forward and stop map to themselves."""
    for a, b in enumerate((*turns, 2, 3)):
        if not np.array_equal(g[nxt[a]], nxt[b][g]):
            raise AssertionError(f'{name}: the twin map does not commute with action {ACTIONS[a]}')


def _orbits(g: np.ndarray) -> np.ndarray:
    base, t = np.arange(len(g)), g
    for _ in range(3):                           # every map here has order 4 at most
        base, t = np.minimum(base, t), g[t]
    return np.unique(base, return_inverse=True)[1].ravel()


def _half_turn_latent(W: dict, width: int, height: int, label=None) -> Latent:
    """label None: 0 for the member of a pair with the smaller (col, row, heading), the order of
    orbit_and_phase with the heading as tie-break (a centre cell is its own half-turn image)."""
    g = _perm(W, lambda c, r, h: (width + 1 - c, height + 1 - r, (h + 2) % 4))
    _check(W['nxt'], g, 'half_turn')
    if label is None:
        c, r, h = W['states'].T
        key = (c * (height + 1) + r) * 4 + h
        label = (key > key[g]).astype(np.int64)
    return Latent('half_turn', (0, 1), label, _orbits(g), POSE,
                  'twin of (cell, h) is (cell rotated by 180 degrees, h + 2)')


def _turn_latents(W: dict, quarter: bool) -> dict:
    n = W['inner'].arena_size
    lab = ce.half_four_labels(W, n)
    out = {'half_turn': _half_turn_latent(W, n, n, lab['half'][0])}
    if quarter:
        g = _perm(W, lambda c, r, h: (r, n + 1 - c, (h - 1) % 4))
        _check(W['nxt'], g, 'quarter_turn')
        out['quarter_turn'] = Latent('quarter_turn', (0, 1, 2, 3), lab['four'][0], _orbits(g), POSE,
                                     'orbit of (col, row, h) -> (row, n + 1 - col, h - 1)')
    return out


def _mirror_latent(W: dict, width: int) -> Latent:
    g = _perm(W, lambda c, r, h: (width + 1 - c, r, (2 - h) % 4))
    _check(W['nxt'], g, 'mirror', turns=(1, 0))
    c, _, h = W['states'].T
    side = np.sign(2 * c - (width + 1))
    side = np.where(side == 0, np.array([1, 0, -1, 0])[h], side)     # axis cell: the side it faces
    label = np.select([side < 0, side > 0], [0, 1], 2)
    values = ('left', 'right', 'axis') if (label == 2).any() else ('left', 'right')
    return Latent('mirror', values, label, _orbits(g), POSE,
                  'twin of (col, row, h) is (width + 1 - col, row, h with E and W swapped)')


def _reflection_class_latent(W: dict, width: int, height: int) -> Latent:
    """Which coset of the half-turn subgroup a state of the rectangle is in: 0 on the top-left
    and bottom-right quadrants, 1 on the other two. Places related by a reflection differ in it;
    places related by the half turn do not. The `mirror` label (left or right of the axis) is
    swapped by the half turn too, so under an uninformative head-direction signal its bound is
    0.5 whether or not the filter separates mirror places; this label asks that question alone.
    Twin: the left-right reflection, as in `mirror`. A state on either axis is a singleton with
    the value 'axis'."""
    g = _perm(W, lambda c, r, h: (width + 1 - c, r, (2 - h) % 4))
    c, r, _ = W['states'].T
    parity = np.sign(2 * c - (width + 1)) * np.sign(2 * r - (height + 1))
    label = np.select([parity > 0, parity < 0], [0, 1], 2)
    base = _orbits(g)
    on_axis = np.flatnonzero(label == 2)
    base[on_axis] = base.max() + 1 + np.arange(len(on_axis))
    values = (0, 1, 'axis') if len(on_axis) else (0, 1)
    return Latent('reflection_class', values, label, np.unique(base, return_inverse=True)[1].ravel(),
                  POSE, 'coset of the half turn; twin is the left-right reflection')


def _room_latent(W: dict) -> Latent:
    inner, y = W['inner'], ce.room_label(W)
    g = np.arange(W['N'])
    for i, (c, r, h) in enumerate(W['states']):
        if y[i] < 2:
            (r2, c2), h2 = inner.group_action((int(r), int(c)), int(h))
            g[i] = W['index'][(c2, r2, h2)]
    return Latent('room', ('A', 'B', 'neither'), y, _orbits(g), POSE,
                  'twin is the group image in the other room; outside the rooms a singleton')


def _side_latent(W: dict, family: str, p: dict) -> Latent:
    """Which copy of (room, door, arm, junction cell) the state is on. A is the copy with the
    smaller row. A link state has no translate and is a singleton labelled 'neither'."""
    if family == 'rooms_contrast':
        g = _geometry_of(p)
        ja, jb = g['junction_a'], g['junction_b']
    else:
        g = worlds.geometry(p['side'])
        ja, jb = (g['door_a'][0], g['junction']), (g['door_b'][0], g['junction'])
    tw = _translation_twin(W['states'], ja, jb, g['shift'])
    i, row = np.arange(W['N']), W['states'][:, 1]
    label = np.where(tw < 0, 2, row[tw] < row).astype(np.int64)
    base = np.unique(np.where(tw < 0, i, np.minimum(i, tw)), return_inverse=True)[1].ravel()
    return Latent('side', ('A', 'B', 'neither'), label, base, POSE,
                  'twin is the translate on the other room, door, arm or junction cell; '
                  'the rest of the link is a singleton')


def _symmetry_latents(family: str, p: dict, W: dict) -> dict:
    if family == 'arena' and p['symmetry'] != 's1':
        return _turn_latents(W, quarter=p['symmetry'] == 's4')
    if family == 'annulus' and p['landmarks'] == 's2':
        return _turn_latents(W, quarter=False)
    if family in ('rooms', 'rooms_contrast'):
        out = {'room': _room_latent(W)}
        if family == 'rooms_contrast' or p['mode'] == 'translation':
            out['side'] = _side_latent(W, family, p)
        return out
    if family == 'lee_shapes' and p['shape'] == 'all':
        return {'shape': lee_shape_latent(W)}
    if family == 'mirror':
        return {'mirror': _mirror_latent(W, p['size'])}
    if family == 'rectangle':
        return {'half_turn': _half_turn_latent(W, p['width'], p['height']),
                'mirror': _mirror_latent(W, p['width']),
                'reflection_class': _reflection_class_latent(W, p['width'], p['height'])}
    return {}


# ---------------------------------------------------------------- channels
def harmonic_table(h: np.ndarray, n: int) -> np.ndarray:
    """(len(h), 2): (cos n theta, sin n theta) with theta = 90 degrees x h. The four headings give
    whole multiples of 90 degrees, so the values come from a table of -1, 0 and 1, not from cos
    and sin (cos(pi / 2) is 6e-17 in float64, which would tell headings apart at n = 4)."""
    q = (int(n) * np.asarray(h)) % 4
    return np.stack([np.array((1.0, 0.0, -1.0, 0.0))[q], np.array((0.0, 1.0, 0.0, -1.0))[q]], 1)


def staged_hd_sigma(step: float, sigma0: float, sigma1: float, n_steps: float,
                    shape: str = 'linear') -> float:
    """The `hd_sigma` of the staged head-direction signal (hd = 'harmonic1') at training step
    `step`: sigma0 at step 0, sigma1 from step n_steps on. With x = min(step / n_steps, 1),
    'linear' is sigma0 + (sigma1 - sigma0) x and 'exponential' is sigma0 (sigma1 / sigma0) ** x,
    which needs both above 0. A world holds one sigma: the trainer builds a world, or calls
    `with_sigma` on its hd channel, per stage."""
    if step < 0 or n_steps <= 0 or min(sigma0, sigma1) < 0:
        raise ValueError('step and both sigmas must be >= 0 and n_steps > 0')
    x = min(step / n_steps, 1.0)
    if shape == 'linear':
        return float(sigma0 + (sigma1 - sigma0) * x)
    if shape == 'exponential':
        if min(sigma0, sigma1) <= 0:
            raise ValueError('exponential: sigma0 and sigma1 must be > 0')
        return float(sigma0 * (sigma1 / sigma0) ** x)
    raise ValueError(f"shape must be 'linear' or 'exponential', got {shape!r}")


def hd_channel(h: np.ndarray, signal: str, noise: float, sigma: float = 0.0):
    """The head-direction channel. A symbol signal (HD) is a CategoricalChannel with the turn
    noise of the module docstring. A harmonic signal (HARMONIC) is a two-column TableChannel,
    `harmonic_table` plus Gaussian noise `sigma`, not a prediction target."""
    if signal in HARMONIC:
        return TableChannel('hd', harmonic_table(h, HARMONIC[signal]), sigma, ('heading',), False)
    signal = 'flip' if signal == 'parity' else signal
    P = np.zeros((len(h), int(ce.hd_class(signal, np.arange(4)).max()) + 1))
    for turn, w in ((0, 1.0 - noise), (1, noise / 2), (-1, noise / 2)):
        np.add.at(P, (np.arange(len(h)), ce.hd_class(signal, (h + turn) % 4)), w)
    return CategoricalChannel('hd', P, depends_on=('heading',))


def integrated_hd(world: World, drift: float) -> World:
    """The world with the landmark-corrected heading of the module docstring. A new state is
    (old state s, error e), index 4 s + e, e in 0..3 quarter turns; the reading is (h + e) mod 4.
    One step from (s, e) with action a: s' = the layout's next state; a turn adds +1 or -1 to e
    with probability drift / 2 each; then the reading h' + e moves to the nearest heading allowed
    by the view of s' (the headings of every state whose view equals it), a tie split evenly.
    The start is the layout's with e = 0. Latents are lifted with e in `base`; `hd_error` is the
    new latent (twins differ only in e). The hd channel is the 'full' symbol of the reading."""
    nxt, N = world.deterministic_next(), world.N
    if nxt is None or N % 4:
        raise ValueError('integrated_hd needs a deterministic layout with four headings per cell')
    h = world.latents['heading'].label
    vid = np.unique(world.channels['vision'].mean(), axis=0, return_inverse=True)[1].ravel()
    allowed = np.zeros((vid.max() + 1, 4), bool)
    allowed[vid, h] = True
    allowed = allowed[vid]                                            # (N, 4): headings the view allows
    snap = np.empty((N, 4, 4))                                        # [s', reading, corrected reading]
    for r in range(4):
        dist = np.where(allowed, np.minimum((np.arange(4) - r) % 4, (r - np.arange(4)) % 4), 9)
        best = dist == dist.min(1, keepdims=True)
        snap[:, r] = best / best.sum(1, keepdims=True)
    s, e = np.repeat(np.arange(N), 4), np.tile(np.arange(4), N)
    transition = []
    for a in range(world.A):
        moves = ((0, 1.0 - drift), (1, drift / 2), (-1, drift / 2)) if world.actions[a] in ('left', 'right') \
            else ((0, 1.0),)
        sn, rows, cols, vals = nxt[a][s], [], [], []
        for de, w in moves:
            r1 = (h[sn] + e + de) % 4
            for r2 in range(4):
                pr = w * snap[sn, r1, r2]
                rows.append(4 * s + e), cols.append(4 * sn + (r2 - h[sn]) % 4), vals.append(pr)
        T = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(4 * N, 4 * N))
        T.eliminate_zeros()
        transition.append(T)
    start = np.zeros(4 * N)
    start[4 * np.arange(N)] = world.start

    def classes(*keys):
        return np.unique(np.stack(keys, 1), axis=0, return_inverse=True)[1].ravel()

    latents = {name: replace(lat, label=lat.label[s], base=classes(lat.base[s], e))
               for name, lat in world.latents.items()}
    latents['hd_error'] = Latent('hd_error', ('0', '90', '180', '270'), e, s, 'drifts',
                                 'quarter turns between the integrated reading and the heading')
    channels = {name: senses.lift(ch, s) for name, ch in world.channels.items() if name != 'hd'}
    channels['hd'] = CategoricalChannel('hd', np.eye(4)[(h[s] + e) % 4], depends_on=('heading', 'hd_error'))
    return replace(world, transition=transition, start=start, pose=world.pose[s], latents=latents,
                   channels=channels, legacy_start=False)


def varies(mean: np.ndarray, base: np.ndarray) -> bool:
    _, first, inv = np.unique(base, return_index=True, return_inverse=True)
    return bool(np.any(mean != mean[first[inv.ravel()]]))


PART1_FAMILIES = ('hex_arena', 'graded_lag', 'track_linear', 'track_loop')   # Part 1 (Y1, Y4, Y6), symmetry_worlds.py


def make(family: str, **params) -> World:
    """The world of `family` with `params` (FAMILIES[family]['defaults'] filled in)."""
    if family in PART1_FAMILIES:                  # added 2026-11-20; built in symmetry_worlds.py
        from project7_retention.pomdp import symmetry_worlds
        return symmetry_worlds.make(family, **params)
    if family not in FAMILIES:                    # added 2026-11-20; the Part 5 twins, built in twin_worlds.py
        from project7_retention.pomdp import twin_worlds
        if family in twin_worlds.FAMILIES:
            return twin_worlds.FAMILIES[family](**params)
    p = _fill(family, params)
    W = _tables(family, *_layout(family, p))
    S, nxt, N = W['states'], W['nxt'], W['N']
    cell, h, rows = np.arange(N) // 4, S[:, 2].copy(), np.arange(N)
    cells = tuple((int(c), int(r)) for c, r in S[::4, :2])
    latents = {
        'position': Latent('position', cells, cell, h, POSE),
        'heading': Latent('heading', ('E', 'S', 'W', 'N'), h, cell, POSE)}
    latents.update(_symmetry_latents(family, p, W))
    mean = W['obs'] / 255.0
    if p.get('tint_b'):
        mean[latents['room'].label == 1] += p['tint_b']
    _check_senses(family, p)
    if p.get('tint_pattern'):                     # Y3: the view darkened by the cell's pattern level
        mean = mean * (1.0 - p.get('tint_amount', 0.0) * sense_levels(p['tint_pattern'], S[:, :2]))[:, None]
    twins = tuple(k for k in latents if k not in ('position', 'heading')
                  and varies(mean, latents[k].base))
    channels = {'vision': TableChannel('vision', mean, p['vision_sigma'], ('pose', *twins), True)}
    if p.get('walls', 'plain') == 'random_cells':      # N1: each wall and floor pixel redrawn every step
        channels['vision'] = scenes.noise_vision(mean, family, _layout(family, p), p, p['vision_sigma'],
                                                 ('pose', *twins))
    if p['hd'] != 'absent':
        channels['hd'] = hd_channel(h, 'full' if p['hd'] in OTHER_HD else p['hd'], p['hd_noise'],
                                    p.get('hd_sigma', 0.0))
    world = World(
        name=family + '(' + ', '.join(f'{k}={p[k]}' for k in _layout_keys(family) if k in p) + ')',
        params={'family': family, **p}, actions=ACTIONS,
        transition=[sp.csr_matrix((np.ones(N), (rows, nxt[a])), shape=(N, N)) for a in range(4)],
        start=np.full(N, 1.0 / N), pose=S.copy(), latents=latents, channels=channels,
        action_channels={'speed': speed_bit()}, legacy_start=True)
    if p['hd'] == 'landmark_corrected':
        return scenes.finish(integrated_hd(world, p['hd_drift']), family, p)
    return scenes.finish(with_arena_senses(world, p), family, p)   # distal cues, variable lighting


# ---------------------------------------------------------------- geometry group (G1, G4, G5)
# Added 2026-11-20. New families and the optional `scale` of `arena`; no earlier table changes.
#   box         G1. Open width x height box. BOX_PATCHES gives four landmark patches of four colours
#               as fractions of the box (a cell is in a patch when its centre is), so a box stretched
#               along one axis carries the same patches stretched. `barrier` = b > 0 walls off b
#               cells of row (height + 1) // 2, centred, with a gap at both ends.
#   irregular   G5. size x size square minus `notches` rectangles cut from the boundary (side, depth
#               1 to size // 4, width 2 to size // 3, position: default_rng([seed, 0])); a draw that
#               leaves under half the square or a disconnected floor is redrawn from the same stream.
#   maze_tree   G5. Recursive-backtracker spanning tree on cells x cells maze cells
#               (default_rng([seed, 0])); maze cell (i, j) is floor cell (2i + 1, 2j + 1), corridors
#               and walls one cell wide. Every dead end and corridor of a tree, no loop.
#   maze_loops  G5. The maze_tree of (cells, seed) with `loops` closed walls between adjacent maze
#               cells opened (default_rng([seed, 2]), without replacement); each opening adds one
#               independent loop. Its landmark patches are those of the tree.
#   patches     irregular and mazes: max(4, floor cells // PATCH_CELLS) 2 x 2 patches, top-left on a
#               floor cell drawn with default_rng([seed, 1]), one of COLOURS each; only floor cells
#               are coloured.
#   lee_shapes  G2. The ten 3 x 3 partition shapes of Lee, Keinath, Cianfarano and Brandon 2025 (Neuron
#               113: 307-320), copied from georepca1/src/utils.py get_env_mat (github.com/jquinnlee/
#               georepca1, commit 485494f, MIT); matrix row 0 is the north row. 'plus' is their '+',
#               'bit_donut' their 'bit donut'. A partition is LEE_PART x LEE_PART cells (6: the 18 x 18
#               arena), a blocked partition is wall. Landmarks: the s1 arena's tiles on the cells that
#               remain (one fixed cue layout across shapes; our choice). shape = 'all': the ten shapes
#               as closed rooms of one world, LEE_COLS per row, one wall cell apart (no view crosses
#               a wall), latent `shape` (twins: the same local cell and heading in another shape).
#   arena scale G4. scale = m > 1: the 18 m x 18 m square whose landmark map is the 18 x 18 map of
#               `symmetry` with every tile an m x m block. scale = 1 is the existing arena.
# Rendering: CellArena, a SymmetryArena whose floor is an explicit cell set; every other cell of
# the bounding square is wall (tested: on the 18 x 18 s1 cells and tiles it renders the tables of
# the existing s1 arena). These families declare no latent besides position and heading.
GEOMETRY_FAMILIES = ('box', 'irregular', 'maze_tree', 'maze_loops', 'lee_shapes')
BOX_PATCHES = ((0.10, 0.30, 0.10, 0.35, BLUE), (0.15, 0.30, 0.65, 0.90, RED),
               (0.65, 0.90, 0.15, 0.30, GREEN), (0.70, 0.85, 0.55, 0.85, YELLOW))   # row0, row1, col0, col1
PATCH_CELLS = 30
STEPS4 = ((1, 0), (-1, 0), (0, 1), (0, -1))


class CellArena(SymmetryArena):
    """SymmetryArena whose floor is the cell set `cells` ((row, col), 1-indexed) and whose floor
    tiles are `tiles` ((row, col) -> colour); the rest of the bounding square is wall."""

    def __init__(self, cells, tiles: dict, F: int = VIEW):
        self._floor, self._tiles = frozenset(cells), dict(tiles)
        if not self._floor or min(min(x) for x in self._floor) < 1:
            raise ValueError('CellArena: cells must be a non-empty set of 1-indexed (row, col)')
        size = max(max(r for r, _ in self._floor), max(c for _, c in self._floor))
        super().__init__(shape='square', size=size, U=0, F=F, seed=0, use_landmarks=True,
                         symmetry_condition=None)

    def _is_passable(self, row: int, col: int) -> bool:
        return (row, col) in self._floor

    def _get_landmark_tiles(self) -> dict:
        return dict(self._tiles)


def connected(cells) -> bool:
    """True when the floor cells form one 4-connected component."""
    cells = set(cells)
    start = next(iter(cells))
    seen, stack = {start}, [start]
    while stack:
        r, c = stack.pop()
        for dr, dc in STEPS4:
            nb = (r + dr, c + dc)
            if nb in cells and nb not in seen:
                seen.add(nb)
                stack.append(nb)
    return len(seen) == len(cells)


def box_cells(width: int, height: int, barrier: int = 0):
    if min(width, height) < 4:
        raise ValueError('box: width and height must be at least 4')
    cells = {(r, c) for r in range(1, height + 1) for c in range(1, width + 1)}
    if barrier:
        if not 0 < barrier <= width - 2:
            raise ValueError(f'box: barrier must be in 1..width - 2 (a gap at both ends), got {barrier}')
        row, c0 = (height + 1) // 2, (width - barrier) // 2 + 1
        cells -= {(row, c) for c in range(c0, c0 + barrier)}
    tiles = {}
    for r0, r1, c0, c1, colour in BOX_PATCHES:
        patch = {(r, c) for r in range(1, height + 1) if r0 <= (r - 0.5) / height < r1
                 for c in range(1, width + 1) if c0 <= (c - 0.5) / width < c1}
        if not patch or not patch <= cells:
            raise ValueError('box: a landmark patch is empty or meets the barrier')
        tiles.update({x: colour for x in patch})
    return cells, tiles


def _patches(cells, seed: int) -> dict:
    rng = np.random.default_rng([seed, 1])
    floor = sorted(cells)
    tiles = {}
    for _ in range(max(4, len(floor) // PATCH_CELLS)):
        r, c = floor[int(rng.integers(len(floor)))]
        colour = COLOURS[int(rng.integers(len(COLOURS)))]
        tiles.update({(r + dr, c + dc): colour for dr in (0, 1) for dc in (0, 1) if (r + dr, c + dc) in cells})
    return tiles


def irregular_cells(size: int, notches: int, seed: int):
    if size < 8 or notches < 0:
        raise ValueError('irregular: size must be at least 8 and notches >= 0')
    rng = np.random.default_rng([seed, 0])
    for _ in range(100):
        cells = {(r, c) for r in range(1, size + 1) for c in range(1, size + 1)}
        for _ in range(notches):
            side = int(rng.integers(4))
            depth = int(rng.integers(1, max(1, size // 4) + 1))
            width = int(rng.integers(2, max(2, size // 3) + 1))
            pos = int(rng.integers(1, size - width + 2))
            along, across = range(pos, pos + width), (range(1, depth + 1) if side % 2 == 0
                                                      else range(size - depth + 1, size + 1))
            cut = {(a, b) for a in across for b in along} if side < 2 else {(b, a) for a in across for b in along}
            cells -= cut
        if len(cells) >= size * size // 2 and connected(cells):
            return cells, _patches(cells, seed)
    raise ValueError(f'irregular: no connected draw (size {size}, notches {notches}, seed {seed})')


def _tree(cells: int, seed: int):
    """(floor cells, closed walls): recursive backtracker on cells x cells maze cells."""
    if cells < 2:
        raise ValueError('maze: cells must be at least 2')
    rng = np.random.default_rng([seed, 0])
    seen, stack = {(0, 0)}, [(0, 0)]
    floor = {(1, 1)}
    while stack:
        i, j = stack[-1]
        nbs = [(i + di, j + dj) for di, dj in STEPS4 if 0 <= i + di < cells and 0 <= j + dj < cells
               and (i + di, j + dj) not in seen]
        if not nbs:
            stack.pop()
            continue
        k = nbs[int(rng.integers(len(nbs)))]
        floor |= {(2 * k[0] + 1, 2 * k[1] + 1), (i + k[0] + 1, j + k[1] + 1)}
        seen.add(k)
        stack.append(k)
    walls = sorted({(2 * i + 1 + a, 2 * j + 1 + b) for i in range(cells) for j in range(cells)
                    for a, b in ((1, 0), (0, 1)) if i + a < cells and j + b < cells} - floor)
    return floor, walls


def maze_tree_cells(cells: int, seed: int):
    floor, _ = _tree(cells, seed)
    return floor, _patches(floor, seed)


def maze_loops_cells(cells: int, loops: int, seed: int):
    floor, walls = _tree(cells, seed)
    if not 1 <= loops <= len(walls):
        raise ValueError(f'maze_loops: loops must be in 1..{len(walls)} for {cells} cells, got {loops}')
    tiles = _patches(floor, seed)
    pick = np.random.default_rng([seed, 2]).choice(len(walls), loops, replace=False)
    return floor | {walls[int(k)] for k in pick}, tiles


def scaled_arena_cells(symmetry: str, scale: int):
    if int(scale) < 1:
        raise ValueError(f'arena: scale must be an integer >= 1, got {scale}')
    base = SymmetryArena(shape='square', size=18, U=0, F=VIEW, seed=0, use_landmarks=True,
                         symmetry_condition=symmetry)._get_landmark_tiles()
    n = 18 * scale
    cells = {(r, c) for r in range(1, n + 1) for c in range(1, n + 1)}
    tiles = {(scale * (r - 1) + 1 + i, scale * (c - 1) + 1 + j): v for (r, c), v in base.items()
             for i in range(scale) for j in range(scale)}
    return cells, tiles


def geometry_cells(family: str, p: dict):
    """(floor cells, landmark tiles) of a GEOMETRY_FAMILIES world."""
    if family == 'box':
        return box_cells(p['width'], p['height'], p['barrier'])
    if family == 'irregular':
        return irregular_cells(p['size'], p['notches'], p['seed'])
    if family == 'maze_tree':
        return maze_tree_cells(p['cells'], p['seed'])
    if family == 'lee_shapes':
        return lee_cells(p['shape'])
    return maze_loops_cells(p['cells'], p['loops'], p['seed'])


# ---------------------------------------------------------------- the data-matched twins (master spec A1, A2)
# Appended 2026-11-20. Neither builder goes through `make` or FAMILIES, so no existing world, name or
# spec_hash changes. Design numbers and their sources: project5_symmetry/Report/CITATION_PROVENANCE.md,
# section "Twin worlds A1 and A2" (Spiers et al. 2015; Plitt and Giocomo 2021).

class CompartmentRowArena(SymmetryArena):
    """`n` identical closed compartments in a row (the parallel arrangement of Spiers et al. 2015),
    each `width` cells along the corridor and `depth` cells deep, with a one-cell doorway in the
    middle of the wall that faces a `corridor`-row corridor running the length of the row. Plain
    floor and walls: no landmark inside any compartment, as in the paper (white, identical). The
    position of the gap along the compartment wall is not given in the paper's text; the middle
    cell is our choice. 1 cell = 10 cm gives the paper's 30 x 40 cm compartments, 10 cm gaps and a
    20 cm wide corridor; the corridor spans the row (12 + 3 divider cells at n = 4)."""

    R0, C0 = 2, 2

    def __init__(self, n: int = 4, width: int = 3, depth: int = 4, corridor: int = 2, F: int = VIEW):
        self.n_comp, self.cw, self.cd, self.cc = int(n), int(width), int(depth), int(corridor)
        if self.n_comp < 2 or self.cw < 1 or self.cd < 1 or self.cc < 1:
            raise ValueError('n >= 2 and width, depth, corridor >= 1')
        self.pitch = self.cw + 1
        self.door_row = self.R0 + self.cd
        self.compartments = []
        for k in range(self.n_comp):
            c0 = self.C0 + k * self.pitch
            cells = {(r, c) for r in range(self.R0, self.R0 + self.cd) for c in range(c0, c0 + self.cw)}
            cells.add((self.door_row, c0 + self.cw // 2))
            self.compartments.append(cells)
        last = self.C0 + self.n_comp * self.pitch - 2
        self.corridor_cells = {(r, c) for r in range(self.door_row + 1, self.door_row + 1 + self.cc)
                               for c in range(self.C0, last + 1)}
        self.passable = set().union(*self.compartments) | self.corridor_cells
        size = max(max(r for r, _ in self.passable), max(c for _, c in self.passable)) + 1
        super().__init__(shape='square', size=size, U=0, F=F, seed=0, use_landmarks=True,
                         symmetry_condition=None)

    def _is_passable(self, row: int, col: int) -> bool:
        return (row, col) in self.passable

    def _get_landmark_tiles(self) -> dict:
        return {}


@functools.lru_cache(maxsize=8)
def _compartment_tables(n, width, depth, corridor):
    env = PixelObsWrapper(CompartmentRowArena(n, width, depth, corridor), tile_size=1)
    return ce.build_world(env)


def make_compartments(n: int = 4, width: int = 3, depth: int = 4, corridor: int = 2, hd: str = 'full',
                      hd_noise: float = 0.0, vision_sigma: float = 0.0, seed: int = 0) -> World:
    """Twin A2 (parallel compartments): CompartmentRowArena with the channels of `make`.

    Latent `compartment`: values '1'..'n' and 'corridor'. A compartment state (interior or its
    doorway cell) and its translates by whole pitches (width + 1 columns) in the other
    compartments form one `base` class; corridor states are singletons. The translation keeps the
    heading, so a head-direction signal never tells the twins apart: degrading it (`hd` = 'const')
    tests the radial prediction of the spec in a world where the oracle predicts no effect. Views
    of twin states differ only where a state sees the corridor's end walls (the end compartments,
    near the doorway); `vision.depends_on` names `compartment` exactly when some twin views differ
    (computed, as in `make`). hd: one of HD (symbol signals). Random walk, uniform start, the
    paper's speed bit. Memory: N = 4 x cells (328 at the defaults), views N x 147 bytes."""
    if hd not in HD:
        raise ValueError(f'hd must be one of {HD}')
    W = _compartment_tables(int(n), int(width), int(depth), int(corridor))
    inner = W['inner']
    S, nxt, N = W['states'], W['nxt'], W['N']
    cell, h, rows = np.arange(N) // 4, S[:, 2].copy(), np.arange(N)
    cells = tuple((int(c), int(r)) for c, r in S[::4, :2])
    which = np.full(N, int(n), np.int64)
    for k, comp in enumerate(inner.compartments):
        which[[i for i, (c, r, _) in enumerate(S) if (int(r), int(c)) in comp]] = k
    base = np.arange(N)
    for i in np.flatnonzero(which < n):
        c, r, hh = (int(x) for x in S[i])
        base[i] = W['index'][(c - int(which[i]) * inner.pitch, r, hh)]
    base = np.unique(base, return_inverse=True)[1].ravel()
    latents = {
        'position': Latent('position', cells, cell, h, POSE),
        'heading': Latent('heading', ('E', 'S', 'W', 'N'), h, cell, POSE),
        'compartment': Latent('compartment', tuple(str(k + 1) for k in range(int(n))) + ('corridor',), which,
                              base, POSE, 'twin is the translate by whole pitches in another compartment; '
                              'corridor states are singletons')}
    mean = W['obs'] / 255.0
    twins = ('compartment',) if varies(mean, base) else ()
    channels = {'vision': TableChannel('vision', mean, float(vision_sigma), ('pose', *twins), True),
                'hd': hd_channel(h, hd, float(hd_noise))}
    params = dict(family='compartments', n=int(n), width=int(width), depth=int(depth), corridor=int(corridor),
                  hd=hd, hd_noise=float(hd_noise), vision_sigma=float(vision_sigma), seed=int(seed))
    return World(name=f'compartments(n={n}, width={width}, depth={depth}, hd={hd})', params=params,
                 actions=ACTIONS,
                 transition=[sp.csr_matrix((np.ones(N), (rows, nxt[a])), shape=(N, N)) for a in range(4)],
                 start=np.full(N, 1.0 / N), pose=S.copy(), latents=latents, channels=channels,
                 action_channels={'speed': speed_bit()}, legacy_start=True)


# Twin A1 (morph track). Values from Plitt and Giocomo 2021 (provenance record above).
MORPH_SHARED = (0.0, 0.25, 0.5, 0.75, 1.0)       # the five shared morph values
MORPH_JITTER = (-0.1, -0.05, 0.0, 0.05, 0.1)     # the uniform jitter on [-0.1, 0.1], on a 0.05 grid (our grid)
TRACK_BINS = 45                                  # 450 cm in 10 cm bins
DARK_BINS = 5                                    # dark corridor before the track: length not in the paper; our choice
RARE_INTERMEDIATE = 0.04                         # the paper's bound: "<4% of trials with intermediate morph values"
TRIAL_SD = 0.1046                                # likelihood SD in S units, derived (provenance record: assumes linear fh(S))
WALL_DIMS, WALL_GAIN, LANDMARK_DIMS = 8, 0.5, 8


def morph_prior(prior: str, rare_intermediate: float = RARE_INTERMEDIATE) -> np.ndarray:
    """P(shared morph) over MORPH_SHARED. 'rare': the two extremes, with `rare_intermediate` spread
    evenly over the three intermediate values; 'frequent': uniform (the paper's frequent condition);
    'imaging': the test distribution of the imaging sessions, 50% intermediate."""
    if prior == 'frequent':
        return np.full(5, 0.2)
    if prior == 'rare':
        q = float(rare_intermediate)
        return np.array([(1 - q) / 2, q / 3, q / 3, q / 3, (1 - q) / 2])
    if prior == 'imaging':
        return np.array([0.25, 1 / 6, 1 / 6, 1 / 6, 0.25])
    raise ValueError("prior must be 'rare', 'frequent' or 'imaging'")


def morph_wall_sigma(track_bins: int = TRACK_BINS, p_forward: float = 0.6, trial_sd: float = TRIAL_SD) -> float:
    """Noise of the wall channel such that the evidence about S summed over the expected track steps
    of one trial (track_bins / p_forward) has standard deviation `trial_sd`. One step gives Fisher
    information WALL_DIMS x WALL_GAIN^2 / sigma^2 per unit S (the wall mean is linear in S)."""
    steps = track_bins / p_forward
    return float(trial_sd * np.sqrt(steps * WALL_DIMS * WALL_GAIN ** 2))


def make_morph_track(prior: str = 'rare', rare_intermediate: float = RARE_INTERMEDIATE, track_bins: int = TRACK_BINS,
                     dark_bins: int = DARK_BINS, sigma: float | None = None, seed: int = 0) -> World:
    """Twin A1: a one-way virtual track. State (bin, morph): bins 0 .. dark_bins - 1 are the dark
    corridor, the rest the track; morph is one of 25 values S = shared + jitter (MORPH_SHARED x
    MORPH_JITTER), fixed for the trial. Actions are the paper's four with no turning on a track:
    forward moves one bin; left, right and stop stay. Forward from the last track bin teleports to
    dark bin 0 with a new morph drawn from the prior (shared morph from `morph_prior`, jitter uniform).
    The trial starts there: start = dark bin 0 x prior.

    Channels: `vision` (predicted, no noise) shows 8 landmark features per track bin (0 or 1,
    default_rng(seed), the same for every morph: the paper's landmarks do not move) and zeros in the
    dark; `wall` (predicted) shows 0.5 + WALL_GAIN (S - 0.5) u(bin) on the track, u in {-1, +1}^8
    from default_rng(seed), and 0.5 in the dark, plus Gaussian noise `sigma` (default
    `morph_wall_sigma`). The morph is in view at every track step, so its payoff is immediate: the
    next wall observation depends on S. Noise is independent per step, so memory of earlier steps
    has predictive value (with noise fixed per trial the current view would carry all of it and the
    oracle's value of memory would be 0). Speed bit as in `make`; no head-direction channel.
    Latents: position (base = morph), morph (25 values, base = bin), shared (5 values, base = bin and
    jitter). Reward is not modelled: in the paper it does not depend on the morph. N = 25 x bins
    (1,250 at the defaults)."""
    nb, nd = int(track_bins) + int(dark_bins), int(dark_bins)
    S = np.round(np.add.outer(np.array(MORPH_SHARED), np.array(MORPH_JITTER)).ravel(), 4)
    M = len(S)
    pm = np.repeat(morph_prior(prior, rare_intermediate), len(MORPH_JITTER)) / len(MORPH_JITTER)
    b, m = np.divmod(np.arange(nb * M), M)
    N = nb * M
    rng = np.random.default_rng([int(seed), 0xA1])
    land = rng.integers(0, 2, (nb, LANDMARK_DIMS)).astype(float)
    land[:nd] = 0.0
    u = rng.choice([-1.0, 1.0], (nb, WALL_DIMS))
    wall = np.where((b >= nd)[:, None], 0.5 + WALL_GAIN * (S[m] - 0.5)[:, None] * u[b], 0.5)
    sigma = morph_wall_sigma(track_bins) if sigma is None else float(sigma)
    stay = sp.identity(N, format='csr')
    rows, cols, vals = [], [], []
    for i in range(N):
        if b[i] < nb - 1:
            rows.append(i); cols.append(i + M); vals.append(1.0)
        else:
            rows += [i] * M; cols += list(range(M)); vals += list(pm)
    fwd = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))
    start = np.zeros(N)
    start[:M] = pm
    shared_idx, jit_idx = np.divmod(m, len(MORPH_JITTER))
    latents = {
        'position': Latent('position', tuple(range(nb)), b, m, POSE),
        'morph': Latent('morph', tuple(float(x) for x in S), m, b, 'fixed_per_episode',
                        'S = shared + jitter of the wall; resampled at the teleport'),
        'shared': Latent('shared', MORPH_SHARED, shared_idx, b * len(MORPH_JITTER) + jit_idx, 'fixed_per_episode',
                         'the shared morph value of the trial')}
    channels = {'vision': TableChannel('vision', land[b], 0.0, ('pose',), True),
                'wall': TableChannel('wall', wall, sigma, ('pose', 'morph'), True)}
    params = dict(family='morph_track', prior=prior, rare_intermediate=float(rare_intermediate),
                  track_bins=int(track_bins), dark_bins=int(dark_bins), sigma=sigma, seed=int(seed))
    pose = np.stack([b, np.zeros(N, np.int64), np.zeros(N, np.int64)], 1)
    return World(name=f'morph_track(prior={prior})', params=params, actions=ACTIONS,
                 transition=[stay, stay, fwd, stay], start=start, pose=pose, latents=latents, channels=channels,
                 action_channels={'speed': speed_bit()}, legacy_start=False)


# ---------------------------------------------------------------- senses across the symmetry (Y3)
# Added 2026-11-20. Options of the 'arena' family (scale 1) in SENSE_OPTIONAL. Each one adds a sense, or
# changes the view, by a floor pattern over the 18 x 18 square; no earlier world changes.
#   quadrant    q(col, row) with a = col - 9.5, b = row - 9.5: 0 (a < 0, b < 0), 1 (a < 0, b > 0),
#               2 (a > 0, b > 0), 3 (a > 0, b < 0). The quarter turn (col, row) -> (row, 19 - col) of
#               the quarter_turn latent maps quadrant q to q + 1 (mod 4) (tested).
#   patterns    'C1'     every cell, class q: breaks the quarter and the half turn.
#               'C2'     every cell, class q mod 2: breaks the quarter turn, keeps the half turn.
#               'C4'     a PATCH x PATCH corner patch in every quadrant (the patch of quadrant 0 and its
#                        three quarter turns), class 0: keeps every symmetry (the symmetric control).
#               'patch'  the corner patch of quadrant 0 only, class 0: breaks every symmetry, at the
#                        patch only (rare information).
#   level       sense_levels: C1 q / 3, C2 (q mod 2) / 3, C4 and patch 1 / 3 on a patch cell; 0 elsewhere.
#               Neighbouring classes differ by 1/3 in every pattern, and every level lies in [0, 1], so
#               a predicted touch fits the trainer's sigmoid output (training/bridge.py).
#   touch_pattern  senses.touch (contact ahead, left, right, then the floor texture = level), Gaussian
#               noise touch_sigma on every dimension; d' of one step between neighbouring classes is
#               (1/3) / touch_sigma. touch_target: the network predicts it (else input only).
#   odour_pattern  senses.with_odour with marks = the class of every marked cell (M = 4, 2, 1, 1),
#               odour_p_sniff, odour_confusion, odour_trace. A marked cell holds its odour; outside the
#               marks a trace lingers for odour_trace steps. odour_target: the network predicts it. The
#               odour record of with_odour is not kept in params: the options rebuild it, so
#               make(**world.params) rebuilds the world (bridge.world_from_entry).
#   tint_pattern   the view of a state is multiplied by 1 - tint_amount x level of its cell (the light
#               of that part of the arena is dimmer), before the vision channel is built, so the
#               vision `depends_on` audit sees it. With vision_sigma = 0 one step tells the classes
#               apart (d' infinite); vision_sigma > 0 grades it.
# Peak memory: odour C1 or C2 marks every cell, so no trace state is added (N = 1,296). C4 and patch add
# the trace states near the patches: at most N x (1 + 1 + odour_trace) = 9,072 states at trace 5.
PATTERNS = ('C1', 'C2', 'C4', 'patch')
PATCH = 3
ARENA_SIDE = 18


def quadrant(cells: np.ndarray, n: int = ARENA_SIDE) -> np.ndarray:
    """(m,) quadrant 0..3 of (col, row) cells of the n x n arena (comment above)."""
    a, b = cells[:, 0] - (n + 1) / 2, cells[:, 1] - (n + 1) / 2
    return np.where(a < 0, np.where(b < 0, 0, 1), np.where(b > 0, 2, 3)).astype(np.int64)


def pattern_classes(pattern: str, cells: np.ndarray, n: int = ARENA_SIDE) -> np.ndarray:
    """(m,) the class of each cell under `pattern` (comment above), -1 for an unmarked cell."""
    cells = np.asarray(cells, np.int64)
    q = quadrant(cells, n)
    if pattern == 'C1':
        return q
    if pattern == 'C2':
        return q % 2
    if pattern not in ('C4', 'patch'):
        raise ValueError(f'pattern must be one of {PATTERNS}, got {pattern!r}')
    patch = {(c, r) for c in range(1, PATCH + 1) for r in range(1, PATCH + 1)}
    if pattern == 'C4':
        for _ in range(3):
            patch |= {(r, n + 1 - c) for c, r in patch}
    return np.array([0 if (int(c), int(r)) in patch else -1 for c, r in cells], np.int64)


def sense_levels(pattern: str, cells: np.ndarray, n: int = ARENA_SIDE) -> np.ndarray:
    """(m,) the level in [0, 1] of each cell under `pattern`: C1 q / 3, C2 (q mod 2) / 3, C4 and patch
    1 / 3 on a marked cell, 0 elsewhere."""
    k = pattern_classes(pattern, cells, n)
    return np.where(k < 0, 0.0, (k + (pattern in ('C4', 'patch'))) / 3.0)


def _check_senses(family: str, p: dict) -> None:
    keys = SENSE_OPTIONAL.get('arena')
    used = sorted(k for k in keys if k in p)
    if not used:
        return
    if family != 'arena' or p.get('scale', 1) != 1 or p['hd'] == 'landmark_corrected':
        raise ValueError('the Y3 sense options need family arena, scale 1, and a heading other than '
                         'landmark_corrected')
    for sense in ('touch', 'odour', 'tint', 'floor', 'wall'):
        pat = p.get(f'{sense}_pattern', '')
        allowed = dict(floor=PATTERNS + ('quadrant',), wall=WALL_PATTERNS).get(sense, PATTERNS)
        if pat and pat not in allowed:
            raise ValueError(f'{sense}_pattern must be one of {allowed}, got {pat!r}')
        if not pat and any(k.startswith(sense + '_') for k in used):
            raise ValueError(f'{[k for k in used if k.startswith(sense + "_")]} need {sense}_pattern')
    if p.get('touch_sigma', 0.0) < 0 or not 0 <= p.get('tint_amount', 0.0) <= 1 or p.get('odour_trace', 5) < 0 \
            or not 0 <= p.get('odour_confusion', 0.0) <= 1 or not 0 <= p.get('odour_p_sniff', 0.3) <= 1:
        raise ValueError('touch_sigma >= 0, odour_trace >= 0; tint_amount, odour_confusion and odour_p_sniff '
                         'in [0, 1]')
    if p.get('tint_pattern') and not p.get('tint_amount'):
        raise ValueError('tint_pattern needs tint_amount > 0')
    for k in ('floor_confusion', 'floor_rate', 'wall_confusion', 'wall_rate'):
        if not 0 <= p.get(k, 0.0) <= 1:
            raise ValueError(f'{k} must be in [0, 1]')


def with_arena_senses(world: World, p: dict) -> World:
    """The world with the touch and odour options of `p` (comment above); unchanged without them."""
    if not (p.get('touch_pattern') or p.get('odour_pattern') or p.get('floor_pattern') or p.get('wall_pattern')):
        return world
    cells = world.pose[:, :2]
    sym = [k for k in world.latents if k not in ('position', 'heading')]
    channels = dict(world.channels)
    if p.get('touch_pattern'):
        level = sense_levels(p['touch_pattern'], cells)
        texture = {(int(c), int(r)): float(v) for (c, r), v in zip(cells, level)}
        mean = senses.touch(world, texture=texture).mean()
        twins = tuple(k for k in sym if varies(mean, world.latents[k].base))
        channels['touch'] = TableChannel('touch', mean, p.get('touch_sigma', 0.0), ('pose', *twins),
                                         bool(p.get('touch_target', False)))
    for sense in ('floor', 'wall'):
        if p.get(f'{sense}_pattern'):
            rough = (floor_rough if sense == 'floor' else wall_rough)(p[f'{sense}_pattern'], world)
            ch = sampled_binary(sense, rough, p.get(f'{sense}_confusion', 0.0), p.get(f'{sense}_rate', 1.0),
                                bool(p.get(f'{sense}_target', False)), ())
            channels[sense] = CategoricalChannel(sense, ch.P, ('pose', *(k for k in sym if varies(ch.P, world.latents[k].base))),
                                                 ch.predicted)
    world = replace(world, channels=channels)
    if p.get('odour_pattern'):
        k = pattern_classes(p['odour_pattern'], cells)
        marks = {(int(c), int(r)): int(v) for (c, r), v in zip(cells, k) if v >= 0}
        world = senses.with_odour(world, marks, p.get('odour_p_sniff', 0.3), p.get('odour_confusion', 0.0),
                                  p.get('odour_trace', 5), predicted=bool(p.get('odour_target', False)))
        world = replace(world, params={'family': 'arena', **p})
    return world


def informative_states(world: World, latent: str) -> dict:
    """channel -> (N,) bool: the state has a twin (same `base` class of `latent`) whose emission mean in
    that channel differs. It is where a channel can inform about the latent, read from the tables."""
    base = world.latents[latent].base
    out = {}
    for name, ch in world.channels.items():
        m = ch.mean().reshape(world.N, -1)
        _, inv = np.unique(np.concatenate([base[:, None].astype(np.float64), m], 1), axis=0, return_inverse=True)
        n_rows = np.bincount(np.unique(np.stack([base, inv.ravel()], 1), axis=0)[:, 0], minlength=base.max() + 1)
        out[name] = n_rows[base] > 1
    return out


def symmetry_quantities(world: World, latents=('quarter_turn', 'half_turn'), n=500, T=200, seed=0,
                        ks=(1, 5), reach=0.9) -> dict:
    """Y3 oracle quantities of the symmetry latents on n random-walk paths of T steps.

      summary[latent]       oracle.summary: bound, value per k, delays at the payoff onsets, precision
                            (d' per channel between twin states).
      informative[latent]   per channel, the fraction of visited (path, step) states where the channel
                            can inform (`informative_states`): where the sense breaks the symmetry.
      time_to_reach[latent] steps from the path start until the bound first reaches `reach`, over paths
                            (median, n reached of n).
      ablation[latent]      per channel, the mean bound with that channel switched off (absent from the
                            observations; oracle.py), and the drop from the full bound. The channel whose
                            removal lowers the bound is the one the ideal observer uses.
    Peak memory: the views, n x (T + 1) x 147 x 8 bytes (118 MB at 500 x 200), plus one oracle working set
    (chunk 500 x N x 8 bytes x 12 arrays: 62 MB at N = 1,296, 435 MB at N = 9,072)."""
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import oracle
    from project7_retention.pomdp.calibrate import WALK
    latents = [k for k in latents if k in world.latents]
    states, actions = world.sample_paths(RandomWalk(), n, T, seed)
    obs = world.observe(states, actions, seed)
    res = oracle.run(world, WALK, states, obs, latents=latents, ks=ks)
    out = dict(N=world.N, n=n, T=T, seed=seed, spec_hash=world.spec_hash(), summary={}, informative={},
               time_to_reach={}, ablation={})
    for k in latents:
        b = res[k]['bound']
        out['summary'][k] = oracle.summary(world, res, k)
        out['informative'][k] = {c: float(v[states].mean()) for c, v in informative_states(world, k).items()}
        hit = b >= reach
        first = np.where(hit.any(1), hit.argmax(1), -1)
        out['time_to_reach'][k] = dict(reach=reach, median=float(np.median(first[first >= 0])) if (first >= 0).any()
                                       else float('nan'), n_reached=int((first >= 0).sum()), n=n)
        out['ablation'][k] = {}
    del res
    for c in sorted(world.channels):
        sub = {name: o for name, o in obs.items() if name != c}
        r = oracle.run(world, WALK, states, sub, latents=latents, ks=(1,))
        for k in latents:
            full = out['summary'][k]['bound']['mean']
            out['ablation'][k][c] = dict(bound=float(r[k]['bound'].mean()), drop=float(full - r[k]['bound'].mean()))
        del r
    return out


# ---------------------------------------------------------------- Y3 under the full-paper brief (2026-11-20)
#   floor_pattern  a floor texture felt on every step: channel `floor`, symbols (plain, rough, none). Rough
#               cells: 'quadrant' (all of quadrant 0: breaks every rotation), 'patch' (the quadrant-0
#               corner patch), 'C4' (the patch in every quadrant: symmetric), or 'C1'/'C2' (every marked
#               cell of the pattern; class > 0 is rough). With probability floor_rate the floor is read;
#               a read reports the true symbol with probability 1 - floor_confusion, else the other one;
#               an unread step reports none. floor_target: the network predicts it.
#   wall_pattern   a wall texture felt only on contact: channel `wall`, the same symbols. Contact: a wall
#               cell ahead, left or right (reach 1, as senses.touch). A contact is rough when any touched
#               wall cell is textured. 'segment': the west wall next to quadrant 0 (col 0, rows 1 to 9),
#               breaks every rotation; 'C4': that segment and its three quarter turns, symmetric. With
#               probability wall_rate a contact is read; no contact, or an unread contact, reports none.
#   with_pi_twin   the self-motion arm: the heading integrated from self-motion (hd = 'landmark_corrected',
#               drift hd_drift). Its reading at (s, e) is h + e, the same as at (g s, e + 1) for the quarter
#               turn g, so the twin of (s, e) is (g s, e + 1): latent `quarter_turn_pi`. Only the start
#               (e = 0) breaks the pairing, and the drift erodes it: path integration alone carries the break.
WALL_PATTERNS = ('segment', 'C4')


def floor_rough(pattern: str, world: World) -> np.ndarray:
    """(N,) the state stands on a rough floor cell (comment above)."""
    cells = world.pose[:, :2]
    if pattern == 'quadrant':
        return quadrant(cells) == 0
    k = pattern_classes(pattern, cells)
    return k > 0 if pattern in ('C1', 'C2') else k >= 0


def wall_rough(pattern: str, world: World):
    """(N,) contact (a wall cell ahead, left or right) and (N,) rough contact (comment above)."""
    seg = {(0, r) for r in range(1, ARENA_SIDE // 2 + 1)}
    if pattern == 'C4':
        n = ARENA_SIDE
        for _ in range(3):
            seg |= {(r, n + 1 - c) for c, r in seg}
    elif pattern != 'segment':
        raise ValueError(f'wall_pattern must be one of {WALL_PATTERNS}, got {pattern!r}')
    free = {(int(c), int(r)) for c, r in world.pose[:, :2]}
    contact, rough = np.zeros(world.N, bool), np.zeros(world.N, bool)
    for i, (c, r, h) in enumerate(world.pose.tolist()):
        for d in (senses.STEP[h], senses.STEP[(h - 1) % 4], senses.STEP[(h + 1) % 4]):
            cell = (c + d[0], r + d[1])
            if cell not in free:
                contact[i] = True
                rough[i] |= cell in seg
    return contact, rough


def sampled_binary(name: str, rough, confusion: float, rate: float, predicted: bool, twins: tuple):
    """CategoricalChannel (plain, rough, none). `rough` is (N,) bool (every state can be read) or the pair
    (contact, rough) of wall_rough (only a contact can be read)."""
    if isinstance(rough, tuple):
        can, rough = rough
    else:
        can = np.ones(len(rough), bool)
    P = np.zeros((len(rough), 3))
    P[:, 2] = 1.0 - rate * can
    true = rough.astype(np.int64)
    P[np.arange(len(rough)), true] += rate * can * (1.0 - confusion)
    P[np.arange(len(rough)), 1 - true] += rate * can * confusion
    return CategoricalChannel(name, P, depends_on=('pose', *twins), predicted=predicted)


def with_pi_twin(world: World) -> World:
    """The world (hd = 'landmark_corrected', from `make`) with the latent `quarter_turn_pi` (comment
    above): label = the quarter_turn label of the layout state, base = the orbit of (s, e) -> (g s, e + 1)."""
    if 'hd_error' not in world.latents or 'quarter_turn' not in world.latents:
        raise ValueError('with_pi_twin needs the s4 arena with hd = landmark_corrected')
    s, e = np.arange(world.N) // 4, world.latents['hd_error'].label
    qt = world.latents['quarter_turn']
    n = ARENA_SIDE
    W = _tables('arena', *_layout('arena', _fill('arena', dict(symmetry='s4'))))
    g = _perm(W, lambda c, r, h: (r, n + 1 - c, (h - 1) % 4))       # the layout's quarter turn
    if len(g) * 4 != world.N:
        raise ValueError('with_pi_twin needs the 4 x N states of integrated_hd')
    base = _orbits(4 * g[s] + (e + 1) % 4)
    label = qt.label
    lat = Latent('quarter_turn_pi', qt.values, label, base, 'drifts',
                 'twin of (s, e) is (quarter turn of s, e + 1): equal views and equal heading readings')
    return replace(world, latents={**world.latents, 'quarter_turn_pi': lat})


LEE_SHAPES = {
    'square': ((1, 1, 1), (1, 1, 1), (1, 1, 1)), 'o': ((1, 1, 1), (1, 0, 1), (1, 1, 1)),
    't': ((0, 1, 0), (0, 1, 0), (1, 1, 1)), 'u': ((1, 1, 1), (1, 0, 0), (1, 1, 1)),
    'rectangle': ((0, 1, 1), (0, 1, 1), (0, 1, 1)), 'plus': ((0, 1, 0), (1, 1, 1), (0, 1, 0)),
    'i': ((1, 1, 1), (0, 1, 0), (1, 1, 1)), 'l': ((1, 1, 1), (1, 0, 0), (1, 0, 0)),
    'bit_donut': ((1, 1, 1), (1, 0, 1), (0, 1, 1)), 'glenn': ((1, 1, 0), (1, 1, 1), (0, 1, 1))}
LEE_PART, LEE_COLS = 6, 5


def _lee_offset(i: int):
    return (i // LEE_COLS) * (3 * LEE_PART + 1), (i % LEE_COLS) * (3 * LEE_PART + 1)


def lee_cells(shape: str):
    """(floor cells, tiles) of one shape, or of all ten (module section above)."""
    names = list(LEE_SHAPES) if shape == 'all' else [shape]
    if shape != 'all' and shape not in LEE_SHAPES:
        raise ValueError(f'lee_shapes: shape must be all or one of {tuple(LEE_SHAPES)}, got {shape!r}')
    base = SymmetryArena(shape='square', size=18, U=0, F=VIEW, seed=0, use_landmarks=True,
                         symmetry_condition='s1')._get_landmark_tiles()
    cells, tiles = set(), {}
    for i, name in enumerate(names):
        dr, dc = _lee_offset(i) if shape == 'all' else (0, 0)
        m = LEE_SHAPES[name]
        own = {(r, c) for r in range(1, 3 * LEE_PART + 1) for c in range(1, 3 * LEE_PART + 1)
               if m[(r - 1) // LEE_PART][(c - 1) // LEE_PART]}
        cells |= {(r + dr, c + dc) for r, c in own}
        tiles.update({(r + dr, c + dc): v for (r, c), v in base.items() if (r, c) in own})
    return cells, tiles


def lee_shape_latent(W: dict) -> Latent:
    """Which shape the state is in (shape = 'all'); twins: the same local (col, row, heading)."""
    block = 3 * LEE_PART + 1
    c, r, h = W['states'].T
    i = ((r - 1) // block) * LEE_COLS + (c - 1) // block
    local = (((r - 1) % block) * block + (c - 1) % block) * 4 + h
    base = np.unique(local, return_inverse=True)[1].ravel()
    return Latent('shape', tuple(LEE_SHAPES), i.astype(np.int64), base, POSE,
                  'twin is the same local cell and heading in another shape')
