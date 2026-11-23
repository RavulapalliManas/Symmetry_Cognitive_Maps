"""Terrain: a floor of parallel ridges that block the view and are felt as slope, and its controls.

    make_ridged(size, period, relief, touch_sigma, hd, vision_sigma, seed) -> World

The arena is an open size x size square with plain floor and no landmark tile, so the walls are
the only visual structure besides the ridges. Every table comes from a real MiniGrid arena
through `ceiling_exact.build_world`, as in layouts.py; no rendering rule is reimplemented.

Rows. Ridges run east-west. Row r (1 = north) has phase (r - 1) % period and lies in period
(r - 1) // period. The profile repeats with the period and the walls cut it where they fall:
    phase 0                  crest, height 1
    phase 1, period - 1      slope rows, height 0.5: the row south and the row north of a crest
    every other phase        valley, height 0
For period 4 the rows read crest, slope, valley, slope. The slope under the agent is the
north-south height gradient of its cell: GRADIENT = 0.5 per cell on a slope row, pointing at the
adjacent crest, and zero on crest and valley rows. For period 4 this is the central difference
(h(r + 1) - h(r - 1)) / 2 of the profile.

relief (the three worlds share states, transitions and registry; they differ in two channels):
  'ridge'    Every crest cell holds a `Crest`: passable, and opaque to MiniGrid's visibility
             pass, so no cell beyond a crest row is seen. A crest renders as plain floor: the
             ridge shows in a view only through what it hides. MiniGrid also tests the agent's
             own cell, so an agent on a crest would see nothing; `RidgeArena.gen_obs_grid` lifts
             the object under the agent for that pass, and the agent on a crest sees both sides.
             Touch carries the egocentric slope (`senses.touch`, two dimensions: along the
             heading and to its right).
  'texture'  The control. Flat floor, no `Crest`, nothing blocks the view. Touch carries one
             texture dimension with the value GRADIENT in the rows that are slope rows in the
             ridge world and 0 elsewhere: the value of |slope| in the same rows, as a scalar that
             does not change with the heading. This removes the geometry (the view blocking, and
             the dependence of the near-field signal on heading) and keeps the stripe positions.
  'flat'     The baseline. No crest, no texture: touch holds the three contact bits only.

Registry: `position` and `heading` as layouts.make declares them, plus two labellings of the rows
that are the same in the three reliefs:
  ridge       the period the agent is in, 0..n-1 (n = ceil(size / period); the last period is cut
              by the south wall when period does not divide size). Twin states share
              base = (phase, column, heading): the same place in another period. The generator
              is `tau`, one period south.
  ridge_side  the side of the nearest crest: 'north', 'south', 'crest', and 'valley' for an even
              period. Twin = `rho`, the reflection across that crest with N and S swapped. On a
              crest cell the state facing N pairs with the same cell facing S and each is
              labelled by the side it faces; the states facing E or W are fixed points, labelled
              'crest' (the convention of layouts._mirror_latent). A state with no image is a
              singleton: a row whose image falls outside the arena, and the valley row of an
              even period, which is at the same distance from two crests and so has no nearest
              one ('valley').
Both are approximate symmetries. `tau` is a translation that the north and south walls break;
`rho` is a different reflection around each crest, so it also breaks where a step leaves one
crest's rows for the valley. `commute_failures` lists the (action, state) pairs, and each
latent's `note` holds the count.

Memory: one env and its tables per layout (N = 4 size^2 = 1,296 states at size 18, N x 147 bytes
of views, < 1 MB); `_tables` keeps the 8 most recent layouts.
"""
from __future__ import annotations

import functools

import numpy as np
import scipy.sparse as sp
from minigrid.core.world_object import Floor

from project5_symmetry.analysis import ceiling_exact as ce
from project5_symmetry.environments.arena import PixelObsWrapper, SymmetryArena
from project7_retention.pomdp import senses
from project7_retention.pomdp.channels import TableChannel, speed_bit
from project7_retention.pomdp.layouts import ACTIONS, HD, POSE, VIEW, hd_channel, varies
from project7_retention.pomdp.model import Latent, World

GRADIENT = 0.5                 # height step per cell on a slope row
RELIEF = ('ridge', 'texture', 'flat')
SIDES = ('north', 'south', 'crest', 'valley')
DEFAULTS = dict(size=18, period=4, relief='ridge', touch_sigma=0.0, hd='full', vision_sigma=0.0,
                seed=0)


class Crest(Floor):
    """Grey floor the agent walks over and cannot see past. It renders as plain floor."""

    def __init__(self):
        super().__init__('grey')

    def see_behind(self):
        return False

    def can_overlap(self):
        return True


class RidgeArena(SymmetryArena):
    """Open size x size arena, plain floor, a full row of `Crest` at every row in `crests`."""

    def __init__(self, size: int, crests: tuple = (), F: int = VIEW):
        self.crests = tuple(crests)
        super().__init__(shape='square', size=size, U=0, F=F, seed=0, use_landmarks=False,
                         symmetry_condition=None)

    def _gen_grid(self, width, height):
        super()._gen_grid(width, height)
        for r in self.crests:
            for c in range(1, self.arena_size + 1):
                self.grid.set(c, r, Crest())

    def gen_obs_grid(self, agent_view_size=None):
        """MiniGrid's visibility pass stops at the agent's own cell when the object there is
        opaque. The object under the agent is lifted for the pass and put back; the view never
        shows it (MiniGrid clears the agent's cell), so a world with no crest is unchanged."""
        c, r = (int(x) for x in self.agent_pos)
        under = self.grid.get(c, r)
        self.grid.set(c, r, None)
        try:
            return super().gen_obs_grid(agent_view_size)
        finally:
            self.grid.set(c, r, under)


def profile(size: int, period: int) -> dict:
    """Per row 1..size (index row - 1): `phase`, `period` index, `height`, and `drow`, the height
    gradient along the row index (positive: uphill is south)."""
    row = np.arange(1, size + 1)
    phase = (row - 1) % period
    north, south = phase == period - 1, phase == 1
    return dict(phase=phase, period=(row - 1) // period,
                height=np.select([phase == 0, north | south], [1.0, 0.5], 0.0),
                drow=np.select([south, north], [-GRADIENT, GRADIENT], 0.0))


@functools.lru_cache(maxsize=8)
def _tables(size: int, crests: tuple):
    return ce.build_world(PixelObsWrapper(RidgeArena(size, crests), tile_size=1))


def _twins(S: np.ndarray, period: int):
    """(tau, rho) of the module docstring as (N,) state indices, -1 where a state has no image.
    A fixed point of rho maps to itself."""
    index = {s: i for i, s in enumerate(map(tuple, S.tolist()))}
    col, row, h = S.T
    phase = (row - 1) % period
    crest = row - phase + np.where(2 * phase < period, 0, period)      # nearest crest row

    def find(c, r, hh):
        return np.array([index.get(x, -1) for x in zip(c.tolist(), r.tolist(), hh.tolist())], np.int64)
    tau = find(col, row + period, h)
    rho = find(col, 2 * crest - row, (4 - h) % 4)                      # h: E and W stay, N and S swap
    rho[2 * phase == period] = -1                                      # two nearest crests: no image
    return tau, rho


def twin_maps(world: World) -> dict:
    """The twin maps of a `make_ridged` world: 'ridge' -> tau, 'ridge_side' -> rho."""
    tau, rho = _twins(world.pose, world.params['period'])
    return {'ridge': tau, 'ridge_side': rho}


def commute_failures(nxt: np.ndarray, g: np.ndarray, reflection: bool = False) -> np.ndarray:
    """(m, 2) int: every (action, state) with g[state] >= 0 where g(T_a s) is not T_a'(g s).
    a' = a for a translation; for a reflection left and right swap, forward and stop stay
    (layouts._check). A step whose end state has no image counts as a failure. nxt is the
    (A, N) table of `World.deterministic_next`."""
    swap = (1, 0, 2, 3) if reflection else (0, 1, 2, 3)
    s = np.flatnonzero(g >= 0)
    out = [(a, int(i)) for a in range(4) for i in s[g[nxt[a][s]] != nxt[swap[a]][g[s]]]]
    return np.array(out, np.int64).reshape(-1, 2)


def make_ridged(size=18, period=4, relief='ridge', touch_sigma=0.0, hd='full', vision_sigma=0.0,
                seed=0) -> World:
    """The ridged world of the module docstring. `hd` is the head-direction signal of
    layouts.make, noise-free. `seed` is recorded so `make_ridged(**world.params)` rebuilds the
    world; it changes no table. Every value is cast to its default's type, and a value the cast
    would change is rejected."""
    given = dict(size=size, period=period, relief=relief, touch_sigma=touch_sigma, hd=hd,
                 vision_sigma=vision_sigma, seed=seed)
    p = {k: type(d)(given[k]) for k, d in DEFAULTS.items()}
    if any(p[k] != given[k] for k in p):
        raise ValueError('every parameter must be of the type of its default')
    if p['relief'] not in RELIEF or p['hd'] not in HD:
        raise ValueError(f'relief must be one of {RELIEF} and hd one of {HD}')
    if p['period'] < 3 or p['size'] < p['period'] or min(p['touch_sigma'], p['vision_sigma']) < 0:
        raise ValueError('period must be >= 3, size >= period, and both sigmas >= 0')
    size, period = p['size'], p['period']
    rows = profile(size, period)
    crests = tuple(int(r) for r in np.flatnonzero(rows['phase'] == 0) + 1)
    W = _tables(size, crests if p['relief'] == 'ridge' else ())
    S, nxt, N = W['states'], W['nxt'], W['N']
    col, row, h = (x.copy() for x in S.T)
    cell, phase, ids = np.arange(N) // 4, rows['phase'][row - 1], np.arange(N)
    cells = tuple((int(c), int(r)) for c, r in S[::4, :2])
    tau, rho = _twins(S, period)
    side = np.select([2 * phase == period, phase == 0, 2 * phase < period],
                     [3, np.array([2, 1, 2, 0])[h], 1], 0)
    latents = {
        'position': Latent('position', cells, cell, h, POSE),
        'heading': Latent('heading', ('E', 'S', 'W', 'N'), h, cell, POSE),
        'ridge': Latent(
            'ridge', tuple(range(-(-size // period))), rows['period'][row - 1],
            (phase * (size + 1) + col) * 4 + h, POSE,
            'twin: the same phase, column and heading in another period; approximate, one period '
            f'south fails to commute at {len(commute_failures(nxt, tau))} (action, state) pairs'),
        'ridge_side': Latent(
            'ridge_side', SIDES if (side == 3).any() else SIDES[:3], side,
            np.where(rho >= 0, np.minimum(ids, rho), ids), POSE,
            'twin: the reflection across the nearest crest, N and S swapped; approximate, fails '
            f'to commute at {len(commute_failures(nxt, rho, True))} (action, state) pairs')}
    mean = W['obs'] / 255.0
    twins = tuple(k for k in ('ridge', 'ridge_side') if varies(mean, latents[k].base))
    world = World(
        name=f'ridged(size={size}, period={period}, relief={p["relief"]})', params=p,
        actions=ACTIONS,
        transition=[sp.csr_matrix((np.ones(N), (ids, nxt[a])), shape=(N, N)) for a in range(4)],
        start=np.full(N, 1.0 / N), pose=S.copy(), latents=latents,
        channels={'vision': TableChannel('vision', mean, p['vision_sigma'], ('pose', *twins), True),
                  'hd': hd_channel(h, p['hd'], 0.0)},
        action_channels={'speed': speed_bit()}, legacy_start=True)
    g = {(c, r): float(rows['drow'][r - 1]) for c, r in cells if rows['drow'][r - 1]}
    kw = dict(texture={k: abs(v) for k, v in g.items()} if p['relief'] == 'texture' else None,
              slope={k: (0.0, v) for k, v in g.items()} if p['relief'] == 'ridge' else None,
              sigma=p['touch_sigma'])
    felt = senses.touch(world, **kw).mean()
    world.channels['touch'] = senses.touch(world, **kw, depends_on=(
        'pose', *(k for k in ('ridge', 'ridge_side') if varies(felt, latents[k].base))))
    return world
