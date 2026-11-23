"""Partitioned fourfold arenas for the latent-dwell test (parent decision, ledger "Hold vs world statistics",
22 Nov 2026). A new module so that layouts.py, and the hashes of the worlds and bridge the cohort uses, stay unchanged.

The Y3 arena (layouts.make('arena', symmetry='s4', ...)) with a plus-shaped wall on its two symmetry axes: rows 9-10
and columns 9-10 of the 18 x 18 floor (1-indexed) are wall, except a doorway in each of the four arms. The north arm's
doorway is rows door_offset .. door_offset + door_width - 1 of columns 9-10; the other three are its images under the
arena's quarter turn (col, row) -> (row, 19 - col), so the floor keeps the fourfold symmetry and quarter_turn (the
quadrant of the pose) changes only through a doorway. door_width = 0 removes nothing (the original Y3 world; the
known-answer test rebuilds its spec_hash exactly).

Everything else is layouts.make's arena path, unchanged: the s4 landmark tiles (on the remaining floor), the tables of
ceiling_exact.build_world over layouts.CellArena, the position and heading latents, the quarter_turn and half_turn
latents of layouts._symmetry_latents (with its twin-map check against the transition tables), the vision and heading
channels, and the Y3 senses of layouts.with_arena_senses.

    make_partition_arena(door_width, door_offset, **arena_params) -> World
The world's params are {'family': 'partition_arena', 'door_width', 'door_offset', **filled arena params}; a training
tree that rebuilds it from a document needs one dispatch line in its copy of training/bridge.world_from_entry
(family 'partition_arena' -> this function); the repository's bridge.py is not changed.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import scipy.sparse as sp

from project7_retention import scenes
from project7_retention.pomdp import layouts as L
from project7_retention.pomdp.model import Latent, World

FAMILY = 'partition_arena'
SIDE = 18
AXIS = (9, 10)


def quarter(cell):
    """The arena's quarter turn on a (row, col) floor cell: (col, row) -> (row, 19 - col)."""
    r, c = cell
    return (SIDE + 1 - c, r)


def partition_cells(door_width: int, door_offset: int):
    """(floor cells, landmark tiles) of the partitioned s4 arena."""
    cells, tiles = L.scaled_arena_cells('s4', 1)
    if door_width == 0:
        return cells, tiles
    if not (door_width >= 1 and 1 <= door_offset and door_offset + door_width - 1 <= AXIS[0] - 1):
        raise ValueError(f'doorway rows {door_offset}..{door_offset + door_width - 1} must lie in 1..{AXIS[0] - 1}')
    wall = {(r, c) for (r, c) in cells if r in AXIS or c in AXIS}
    door = {(r, c) for r in range(door_offset, door_offset + door_width) for c in AXIS}
    doors = set(door)
    for _ in range(3):
        door = {quarter(x) for x in door}
        doors |= door
    floor = (cells - wall) | doors
    if {quarter(x) for x in floor} != floor:
        raise ValueError('the partitioned floor is not invariant under the quarter turn')
    if not L.connected(floor):
        raise ValueError('the partitioned floor is not connected')
    return floor, {k: v for k, v in tiles.items() if k in floor}


def _build(cells, tiles, p: dict, params_out: dict, name: str) -> World:
    """layouts.make's arena path from the table build on, with the floor `cells`."""
    W = L.ce.build_world(L.PixelObsWrapper(L.CellArena(cells, tiles), tile_size=1))
    S, nxt, N = W['states'], W['nxt'], W['N']
    cell, h, rows = np.arange(N) // 4, S[:, 2].copy(), np.arange(N)
    pos_cells = tuple((int(c), int(r)) for c, r in S[::4, :2])
    latents = {'position': Latent('position', pos_cells, cell, h, L.POSE),
               'heading': Latent('heading', ('E', 'S', 'W', 'N'), h, cell, L.POSE)}
    latents.update(L._symmetry_latents('arena', p, W))
    mean = W['obs'] / 255.0
    twins = tuple(k for k in latents if k not in ('position', 'heading') and L.varies(mean, latents[k].base))
    channels = {'vision': L.TableChannel('vision', mean, p['vision_sigma'], ('pose', *twins), True)}
    if p['hd'] != 'absent':
        channels['hd'] = L.hd_channel(h, 'full' if p['hd'] in L.OTHER_HD else p['hd'], p['hd_noise'],
                                      p.get('hd_sigma', 0.0))
    world = World(name=name, params=dict(params_out), actions=L.ACTIONS,
                  transition=[sp.csr_matrix((np.ones(N), (rows, nxt[a])), shape=(N, N)) for a in range(4)],
                  start=np.full(N, 1.0 / N), pose=S.copy(), latents=latents, channels=channels,
                  action_channels={'speed': L.speed_bit()}, legacy_start=True)
    world = scenes.finish(L.with_arena_senses(world, p), 'arena', p)
    return replace(world, params=dict(params_out))


def make_partition_arena(door_width: int, door_offset: int, **params) -> World:
    p = L._fill('arena', dict(params, symmetry='s4'))
    if p.get('tint_pattern') or p['hd'] == 'landmark_corrected' or p.get('walls', 'plain') != 'plain':
        raise ValueError('partition_arena takes the wall, odour, floor and touch senses only')
    L._check_senses('arena', p)
    cells, tiles = partition_cells(int(door_width), int(door_offset))
    if door_width == 0:                                     # the original world, for the known-answer test
        return _build(cells, tiles, p, {'family': 'arena', **p},
                      'arena(' + ', '.join(f'{k}={p[k]}' for k in L._layout_keys('arena') if k in p) + ')')
    out = {'family': FAMILY, 'door_width': int(door_width), 'door_offset': int(door_offset), **p}
    return _build(cells, tiles, p, out, f'{FAMILY}(door_width={door_width}, door_offset={door_offset})')
