"""Ring-corridor control of the faithful Carpenter twin (design 2026-11-22; registration
project7_retention/predictions/T_carpenter_faithful.json). Kept out of history_twins.py so that the code hashes frozen
in T_colgin_twin.json stay valid.

    make_carpenter_ring(side, link, hd)   the two rooms of history_twins.make_carpenter on a corridor that closes on itself
    make(family='carpenter_ring', **p)    factory for analysis/pomdp_quantities.py

Checks (cpu-angad:~/symm/results/project7/twins_design_20261121/ring_check.json, ring_link_scan.txt; 2026-11-22): the
translation by `link` rows is a symmetry of views, transitions, heading and start (tests), so the exact room bound inside
the rooms is 0.5000 under any policy that does not read the walls. Random walk, 200 paths x 4000 steps, key
(2026, 11, 22, 5): paths entering both rooms, ring link 7, 9, 11, 13, 15: 130, 132, 114, 113, 96 of 200; the corridor-
start world (side 6, stub 7, link 7) 109 of 200. Link 11 gives the ring the 22 column cells of the corridor-start world.
rodent_no_home turns back at both window ends (forward 0 of 2,547 and 0 of 2,600 times facing out, against 0.27 and
0.29 at the translated poses; ring_check.json): its behaviour tells the rooms apart, so it is not used on the ring.

Memory: RING_COPIES x (36 room + 8 arm cells) + the column, x 4 headings: about 1,200 rendered states, 432 kept at
link 11; < 10 MB.
"""
from __future__ import annotations

import functools

import numpy as np
import scipy.sparse as sp

from project5_symmetry.analysis import ceiling_exact as ce
from project5_symmetry.environments.arena import PixelObsWrapper
from project7_retention.pomdp.channels import TableChannel, speed_bit
from project7_retention.pomdp.layouts import ACTIONS, HD, HARMONIC, POSE, CellArena, hd_channel, varies
from project7_retention.pomdp.model import Latent, World

RING_COPIES = 6                 # copies of the room unit rendered; the ring is copies 2 (room A) and 3 (room B)


def _ring_cells(side: int, period: int):
    """Floor cells and tiles of RING_COPIES room units stacked `period` rows apart along one vertical column, each
    unit the rooms_contrast side A (room, door, 7-cell arm, junction), and the room-unit index of every cell."""
    from project7_retention import worlds
    g = worlds.geometry(side)
    (ar, ac), (dr, dc), col = g['a0'], g['door_a'], g['junction']
    top = ar + period                                     # copy 0 starts one period below row ar, room for the view
    cells, tiles, unit = set(), {}, {}
    for k in range(RING_COPIES):
        off = top - ar + k * period
        part = {(ar + off + i, ac + j) for i in range(side) for j in range(side)} | \
               {(dr + off, c) for c in range(dc, col + 1)}
        cells |= part
        unit.update({x: k for x in part})
        for (i, j), v in worlds.pattern(side).items():
            tiles[(ar + off + i, ac + j)] = v
    rows = range(top - period, top + RING_COPIES * period + side)
    cells |= {(r, col) for r in rows}
    return cells, tiles, unit, dict(junction0=dr + top - ar, col=col, period=period)


@functools.lru_cache(maxsize=4)
def _ring_tables(side: int, period: int):
    cells, tiles, unit, g = _ring_cells(side, period)
    return ce.build_world(PixelObsWrapper(CellArena(cells, tiles), tile_size=1)), unit, g


def make_carpenter_ring(side: int = 6, link: int = 11, hd: str = 'full', seed: int = 0) -> World:
    """Ring-corridor control of the faithful Carpenter twin: the two rooms of make_carpenter(side, link) on a corridor
    that closes on itself, so that the translation by `link` rows that maps room A onto room B is a symmetry of the
    whole world (views, transitions, heading, start): the rooms cannot be told apart from any history.

    Construction: RING_COPIES copies of the room unit (room, door, 7-cell arm, junction) are stacked `link` rows apart
    along one column and rendered by MiniGrid. The ring keeps units 2 (room A) and 3 (room B) and the 2 x link column
    cells from junction A - (link - 1) // 2 onward; a forward step off one end of that column window lands on the cell
    at the other end. Views are those of the rendered stack, which is periodic within view range of the window (6
    cells; the stack extends at least one period beyond it), so a state and its translate show the same view (tested).
    The column has no dead ends; the corridor-start world has 7-cell dead ends past both junctions.
    Latents room and side as in rooms_contrast (side: room, door, arm, junction; base pairs translates); start:
    uniform over the column cells that are not junctions (side 'neither'), as matched.link_start.
    Movement: a policy that reads walls from the planar cell grid (rodent.py) sees the window ends as walls and turns
    there, which breaks the symmetry through behaviour; use a policy that does not read the walls (the random walk)."""
    if hd not in HD + tuple(HARMONIC):
        raise ValueError(f'hd must be one of {HD + tuple(HARMONIC)}')
    side, P = int(side), int(link)
    if P < side + 1:
        raise ValueError('link must be at least side + 1')
    W, unit, g = _ring_tables(side, P)
    S0, nxt0 = W['states'], W['nxt']
    jA = g['junction0'] + 2 * P
    lo, hi = jA - (P - 1) // 2, jA - (P - 1) // 2 + 2 * P            # column window rows [lo, hi)

    def keep(c, r):
        if c == g['col'] and (r, c) not in unit:
            return lo <= r < hi
        return unit.get((r, c)) in (2, 3) and not (c == g['col'] and not lo <= r < hi)

    def fold(c, r):
        """The only cells a window state steps out to are the column cells just past the two window ends."""
        if c != g['col'] or (r, c) in unit or r not in (lo - 1, hi):
            raise AssertionError(f'unexpected exit from the ring window: {(c, r)}')
        return c, lo + (r - lo) % (2 * P)
    idx = W['index']
    old = [i for i, (c, r, h) in enumerate(S0) if keep(int(c), int(r))]
    new_of = {o: n for n, o in enumerate(old)}
    N = len(old)
    S = S0[old].copy()
    nxt = np.empty((4, N), np.int64)
    for a in range(4):
        for n, o in enumerate(old):
            t = int(nxt0[a, o])
            if t not in new_of:
                c, r, h = (int(x) for x in S0[t])
                t = idx[(*fold(c, r), h)]
            nxt[a, n] = new_of[t]
    obs = W['obs'][old]
    cell, h, rows = np.arange(N) // 4, S[:, 2].copy(), np.arange(N)
    cellsT = tuple((int(c), int(r)) for c, r in S[::4, :2])
    ukey = np.array([unit.get((int(r), int(c)), -1) for c, r, _ in S])
    is_col = np.array([int(c) == g['col'] for c, _, _ in S])
    room_lab = np.where(is_col, 2, np.where(ukey == 2, 0, np.where(ukey == 3, 1, 2)))
    in_room = np.array([(unit.get((int(r), int(c)), -1) in (2, 3)) and int(c) < g['col'] - 7 for c, r, _ in S])
    room_lab = np.where(in_room, room_lab, 2)
    side_lab = np.where(is_col & ~np.isin(ukey, (2, 3)), 2, np.where(ukey == 2, 0, np.where(ukey == 3, 1, 2)))

    def twin_base(lab):
        key = []
        for n, (c, r, hh) in enumerate(S):
            if lab[n] == 2:
                key.append(('n', n))
            else:
                key.append(('t', int(c), int(r) - (P if lab[n] == 1 else 0), int(hh)))
        return np.unique(np.array([repr(k) for k in key]), return_inverse=True)[1].ravel().astype(np.int64)
    latents = {'position': Latent('position', cellsT, cell, h, POSE),
               'heading': Latent('heading', ('E', 'S', 'W', 'N'), h, cell, POSE),
               'room': Latent('room', ('A', 'B', 'neither'), room_lab.astype(np.int64), twin_base(room_lab), POSE,
                              'twin is the translate by link rows; a symmetry of the whole ring'),
               'side': Latent('side', ('A', 'B', 'neither'), side_lab.astype(np.int64), twin_base(side_lab), POSE,
                              'room, door, arm and junction; twin is the translate by link rows')}
    mean = obs / 255.0
    twins = tuple(k for k in ('room', 'side') if varies(mean, latents[k].base))
    channels = {'vision': TableChannel('vision', mean, 0.0, ('pose', *twins), True),
                'hd': hd_channel(h, hd, 0.0, 0.0)}
    on = side_lab == 2
    params = dict(family='carpenter_ring', side=side, link=P, hd=hd, seed=int(seed))
    return World(name=f'carpenter_ring(side={side}, link={P})', params=params, actions=ACTIONS,
                 transition=[sp.csr_matrix((np.ones(N), (rows, nxt[a])), shape=(N, N)) for a in range(4)],
                 start=on / on.sum(), pose=S, latents=latents, channels=channels,
                 action_channels={'speed': speed_bit()}, legacy_start=False)


def make(family: str = 'carpenter_ring', **params) -> World:
    if family != 'carpenter_ring':
        raise ValueError(f'family must be carpenter_ring, got {family!r}')
    return make_carpenter_ring(**params)
