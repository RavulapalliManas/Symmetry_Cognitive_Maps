"""Twin-room worlds for the retention study.

The paper's over-folding world is `compartment_arenas.CompartmentArena('translation')`: two closed
6 x 6 rooms, B the translate of A, each with one door on its right wall that opens into a 7-cell
corridor arm; a vertical link joins the arms at the junction column. That module fixes the room
side in module constants, so this file re-derives the same geometry for any side `s`, translation
only. At s = 6 it must reproduce the paper's world exactly (tests/project7_retention/test_worlds.py).

What scales and what does not (the reason for each choice):
  * Room interior: s x s.
  * Door: one cell, on the right wall, local row 2 (2 cells below the top wall), as in the paper.
    The corridor is one cell wide, so a wider door would change the corridor views; keeping the
    door's distance to the top wall keeps every view near the door identical to a training view.
  * Corridor arm: 7 cells, longer than the 6-cell view depth, so the two arms look identical
    until the junction. The junction is the only input that tells the rooms apart.
  * Floor pattern: anchored to the corners it sits in at s = 6 (blue L and yellow tile from the
    top-left corner, red L from the bottom-right corner), so views near those corners are training
    views; the interior that a larger room adds is plain floor.
  * Gap between the rooms: B starts s + 7 rows below A (13 at s = 6). Walls block sight, so the
    gap affects only the link length, which is s + 7.

Memory: one env, plus the exact-filter tables of ceiling_exact.build_world (N <= 3,000 states,
N x 147 bytes of views; < 1 MB).
"""
from __future__ import annotations

import numpy as np

from project5_symmetry.environments.arena import BLUE, PixelObsWrapper, RED, SymmetryArena, YELLOW

BASE_SIDE = 6
A0 = (2, 9)                    # top-left interior cell of room A, (row, col), 1-indexed
DOOR_ROW = 2                   # local row of the door on the right wall
ARM = 7                        # corridor arm length, cells
VIEW = 7                       # egocentric view F x F


def geometry(s: int) -> dict:
    """All coordinates of the side-s world, (row, col)."""
    if s < 3:
        raise ValueError('room side must be at least 3')
    b0 = (A0[0] + s + ARM, A0[1])
    door_a = (A0[0] + DOOR_ROW, A0[1] + s)
    door_b = (b0[0] + DOOR_ROW, b0[1] + s)
    junction = door_a[1] + ARM
    arena = max(24, junction + 2, b0[0] + s + 3)
    return dict(s=s, a0=A0, b0=b0, door_a=door_a, door_b=door_b, junction=junction, arena=arena,
                shift=b0[0] - A0[0])


def pattern(s: int) -> dict:
    """Floor tiles in room-local (i, j): the paper's PATTERN at s = 6, corner-anchored otherwise."""
    tiles = {(0, 0): BLUE, (0, 1): BLUE, (1, 0): BLUE, (2, 2): YELLOW}
    tiles.update({(s - 3, s - 2): RED, (s - 2, s - 2): RED, (s - 2, s - 3): RED})
    return tiles


def cells(s: int):
    g = geometry(s)
    (ar, ac), (br, bc) = g['a0'], g['b0']
    room_a = {(ar + i, ac + j) for i in range(s) for j in range(s)}
    room_b = {(br + i, bc + j) for i in range(s) for j in range(s)}
    ra, rb = g['door_a'][0], g['door_b'][0]
    run_a = {(ra, c) for c in range(g['door_a'][1] + 1, g['junction'] + 1)}
    run_b = {(rb, c) for c in range(g['door_b'][1] + 1, g['junction'] + 1)}
    link = {(r, g['junction']) for r in range(ra, rb + 1)}
    passable = room_a | room_b | {g['door_a'], g['door_b']} | run_a | run_b | link
    return passable, room_a, room_b, g['door_a'], g['door_b']


class TwinRoomArena(SymmetryArena):
    """Two closed s x s rooms joined by a corridor; B is the translate of A by `shift` rows."""

    def __init__(self, s: int = BASE_SIDE, F: int = VIEW, seed: int = 0):
        self.side = int(s)
        self.mode = 'translation'
        self.tint_b = 0.0
        self.geom = geometry(self.side)
        self.passable, self.room_a, self.room_b, self.door_a, self.door_b = cells(self.side)
        super().__init__(shape='square', size=self.geom['arena'], U=0, F=F, seed=seed,
                         use_landmarks=True, symmetry_condition=None)

    def _is_passable(self, row: int, col: int) -> bool:
        return (row, col) in self.passable

    def _get_landmark_tiles(self) -> dict:
        (ar, ac), (br, bc) = self.geom['a0'], self.geom['b0']
        tiles = {}
        for (i, j), v in pattern(self.side).items():
            tiles[(ar + i, ac + j)] = v
            tiles[(br + i, bc + j)] = v
        return tiles

    def group_action(self, pos_rc, heading):
        r, c = pos_rc
        d = self.geom['shift']
        if (r, c) in self.room_a:
            return (r + d, c), heading
        if (r, c) in self.room_b:
            return (r - d, c), heading
        raise ValueError(f'{pos_rc} is not inside a room')


def make_env(s: int = BASE_SIDE):
    """Picklable factory, as generate_trajectories expects."""
    return PixelObsWrapper(TwinRoomArena(s), tile_size=1)


# ---------------------------------------------------------------- geometry for the stage-2 pipeline
def label_rooms_for(s: int):
    """Same contract as run_compartments.label_rooms(pos, 'translation') for side s:
    pos is MiniGrid (col, row); returns room in {-1, 0, 1} and room-local (i, j)."""
    g = geometry(s)
    (ar, ac), (br, bc) = g['a0'], g['b0']

    def label_rooms(pos, mode='translation'):
        assert mode == 'translation'
        pos = np.asarray(pos)
        room = np.full(len(pos), -1)
        loc = np.full((len(pos), 2), -1)
        r, c = pos[:, 1], pos[:, 0]
        in_a = (r >= ar) & (r < ar + s) & (c >= ac) & (c < ac + s)
        in_b = (r >= br) & (r < br + s) & (c >= bc) & (c < bc + s)
        room[in_a] = 0
        loc[in_a] = np.stack([r[in_a] - ar, c[in_a] - ac], 1)
        room[in_b] = 1
        loc[in_b] = np.stack([r[in_b] - br, c[in_b] - bc], 1)
        return room, loc
    return label_rooms


def pair_for(s: int):
    """Same contract as stage2_retention.pair(mode, r, c, h): the whole-arena translation."""
    g = geometry(s)
    d, mid = g['shift'], g['a0'][0] + s + ARM // 2

    def pair(mode, r, c, h):
        assert mode == 'translation'
        return (r + d if r <= mid else r - d, c, h)
    return pair


def view_tables(world: dict, s: int):
    """stage2_retention.render_table's two dictionaries, from the exact-filter world tables:
    views[(r, c, h)] float32 in [0, 1], and informative[(r, c, h)] by stage-2's rule (paired cell
    not passable, or views differ, or heading differs)."""
    pair = pair_for(s)
    views = {(int(r), int(c), int(h)): world['obs'][i].astype(np.float32) / 255.0
             for i, (c, r, h) in enumerate(world['states'])}
    informative = {}
    for key, v in views.items():
        q = pair('translation', *key)
        informative[key] = q not in views or not np.array_equal(v, views[q]) or q[2] != key[2]
    return views, informative
