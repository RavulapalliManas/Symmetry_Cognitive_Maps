"""Part 1 worlds (symmetry in its kinds; experiments Y1, Y2, Y4-Y7 of docs/brief_full_paper_20261120.md).

Added 2026-11-20. Each family is a `layouts` option: `layouts.make(family, **params)` dispatches the
names in layouts.PART1_FAMILIES here, so `bridge.world_from_entry` rebuilds them from their params.
No earlier world, name or spec_hash changes.

    hex_arena     Y1. Hexagonal arena of radius R on a hexagonal lattice with 6 headings (60 degrees
                  apart). A square lattice has rotations of order 1, 2 and 4 only (crystallographic
                  restriction), so a C6 or C3 arena needs this lattice. Landmark map with exactly the
                  rotation group C_m (m = 1, 2, 3, 6) and no reflection (tested). Head direction: the
                  harmonic (cos n theta, sin n theta), theta = 60 degrees x heading, or absent.
    graded_lag    Y4. The cue-lag world of lagged.make_lagged (twin rooms, timed cue, payoff L steps
                  later, refractory timer) with the cue rebuilt as +mu (room A) and -mu (room B) plus
                  Gaussian noise sigma0: equal structure on both sides, strength d' = 2 mu / sigma0.
                  mu = 0 is no cue. The likelihood of y = +-mu + sigma0 e is the likelihood of
                  y / mu = +-1 + (sigma0 / mu) e, so the oracle quantities equal those of
                  make_lagged(sigma = sigma0 / mu) (tested); only the network input differs.
    track_linear  Y6. One row of `length` cells, floor tiles drawn from the seed on the left half and
                  reflected. The half turn (c, h) -> (length + 1 - c, h + 2) maps the row to itself and
                  every view to an equal view: outbound at c and inbound at length + 1 - c are twins
                  under the half turn (latent `half_turn`). The left-right reflection (latent `mirror`)
                  pairs N- and S-facing states whose views are mirror images.
    track_loop    Y6. The perimeter ring of a width x height rectangle, tiles drawn from the seed on
                  the left half and reflected; the map has only the left-right symmetry (tested).
                  Clockwise travel at c and counter-clockwise travel at its reflection see mirror-image
                  views (latent `mirror`): a detectable relabelling.

Policies (Markov, so the oracle can read `probs`):
    TurningBias(bias)   Y5. The paper's walk with left 0.15 (1 + bias) and right 0.15 (1 - bias).
                        A reflection swaps left and right, so bias != 0 breaks the mirror equivalence;
                        a rotation keeps left and right, so a rotation equivalence is untouched.
    Shuttle(world, eps) Y6. Forward whenever the cell ahead is free (probability 1 - eps - STOP_P),
                        else a turn, left or right with probability 1/2; eps / 2 for each turn and
                        STOP_P stop on a free cell. On a track it runs end to end.
The trainer samples the paper's random walk only (training/train.py, policy 'random_walk'); entries that
need these policies say so in their training block (`policy`), and the trainer must implement it.

Memory: hex_arena N = 6 x cells (366 at R = 4), views N x D floats (D = 3 x view cells); graded_lag as
lagged.make_lagged (N = 516 at L = 2, 7,492 at L = 16); tracks N <= 4 x 40. All under 50 MB.
"""
from __future__ import annotations

import functools
from dataclasses import replace

import numpy as np
import scipy.sparse as sp

from project5_symmetry.analysis import ceiling_exact as ce
from project5_symmetry.environments.arena import PixelObsWrapper
from project7_retention.pomdp import layouts as lo
from project7_retention.pomdp.channels import TableChannel, speed_bit
from project7_retention.pomdp.model import Latent, World

POSE = lo.POSE
WALK = (0.15, 0.15, 0.6, 0.1)                     # left, right, forward, stop (PAPER_ACTION_PROBS[:4])

# ---------------------------------------------------------------- hexagonal lattice
# Axial coordinates (q, r); cube distance max(|q|, |r|, |q + r|). ROT is a rotation by 60 degrees;
# DIRS[h] = ROT^h((1, 0)), so rotating the world by ROT maps the state (p, h) to (ROT p, h + 1).
HEX_DIRS = ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))
HEX_SYMMETRIES = ('C1', 'C2', 'C3', 'C6')
HEX_HD = ('harmonic1', 'harmonic2', 'harmonic3', 'harmonic4', 'harmonic6', 'absent')
# u8 colours (the view is colour / 255, a whole multiple of 1/255): wall, floor, then the landmarks
HEX_WALL, HEX_FLOOR = (100, 100, 100), (40, 40, 40)
HEX_COLOURS = ((0, 0, 115), (115, 0, 0), (115, 115, 0), (0, 89, 0))
# A chiral motif inside the sector {q >= 1, r >= 0} (between directions 0 and 1; its six rotations tile
# the plane minus the centre): (q, r) -> colour index. hex_tiles checks that the rotated copies do not
# overlap; hex_group (tested) that the union of a C_m orbit has exactly the rotations of C_m and no
# reflection.
HEX_MOTIF = {(2, 0): 0, (3, 0): 0, (3, 1): 0, (1, 2): 1, (1, 1): 2}


def hex_rot(q, r, k: int = 1):
    """(q, r) rotated by k x 60 degrees (arrays or ints)."""
    for _ in range(int(k) % 6):
        q, r = -r, q + r
    return q, r


def hex_reflect(q, r):
    """A reflection of the lattice: cube (x, y, z) -> (x, z, y), axial (q, r) -> (q, -q - r)."""
    return q, -q - r


def hex_dist(q, r):
    return np.maximum(np.maximum(np.abs(q), np.abs(r)), np.abs(np.asarray(q) + np.asarray(r)))


def hex_cells(R: int) -> list:
    return [(q, r) for q in range(-R, R + 1) for r in range(-R, R + 1) if hex_dist(q, r) <= R]


def hex_tiles(symmetry: str, R: int) -> dict:
    """(q, r) -> colour index: the motif and its rotations by multiples of 360 / m degrees."""
    if symmetry not in HEX_SYMMETRIES:
        raise ValueError(f'symmetry must be one of {HEX_SYMMETRIES}')
    m = int(symmetry[1:])
    tiles = {}
    for k in range(0, 6, 6 // m):
        for (q, r), c in HEX_MOTIF.items():
            key = hex_rot(q, r, k)
            if key in tiles:
                raise AssertionError('rotated motif copies overlap')
            tiles[key] = c
    if any(hex_dist(*x) > R for x in tiles):
        raise ValueError(f'R = {R} is too small for the motif (needs 3)')
    return tiles


def hex_group(tiles: dict, R: int) -> dict:
    """The rotations (k: 60 k degrees) and reflections of the hexagon that keep the coloured map."""
    cells = hex_cells(R)

    def same(f):
        return all(tiles.get(f(*x), -1) == tiles.get(x, -1) for x in cells)
    rots = [k for k in range(6) if same(lambda q, r, k=k: hex_rot(q, r, k))]
    refl = [k for k in range(6) if same(lambda q, r, k=k: hex_rot(*hex_reflect(q, r), k))]
    return dict(rotations=rots, reflections=refl)


def hex_view_offsets(V: int) -> list:
    """Agent-frame offsets of the view at heading 0: the own cell, then every cell within distance V
    strictly ahead (Cartesian x = q + r / 2 > 0), ordered by distance, then angle. No occlusion."""
    out = []
    for q in range(-V, V + 1):
        for r in range(-V, V + 1):
            d = int(hex_dist(q, r))
            if 1 <= d <= V and q + r / 2 > 0:
                out.append((d, float(np.arctan2(1.5 * r, np.sqrt(3) * (q + r / 2))), q, r))
    return [(0, 0)] + [(q, r) for _, _, q, r in sorted(out)]


def hex_harmonic(h: np.ndarray, n: int) -> np.ndarray:
    """(len(h), 2): (cos n theta, sin n theta), theta = 60 degrees x h, from an exact table of the six
    multiples of 60 degrees, so equal angles give equal bytes (sin(2 pi) is -2.4e-16 in float64)."""
    k = (int(n) * np.asarray(h)) % 6
    ang = np.pi / 3 * np.arange(6)
    c = np.round(np.cos(ang), 15) + 0.0
    s = np.round(np.sin(ang), 15) + 0.0
    return np.stack([c[k], s[k]], 1)


def _rotation_latent(states: np.ndarray, index: dict, nxt: np.ndarray, step: int, m: int) -> Latent:
    """Orbit of each state under the rotation by `step` x 60 degrees (a group of order m)."""
    g = np.array([index[(*hex_rot(q, r, step), (h + step) % 6)] for q, r, h in states.tolist()], np.int64)
    for a in range(4):
        if not np.array_equal(g[nxt[a]], nxt[a][g]):
            raise AssertionError(f'rotation does not commute with action {lo.ACTIONS[a]}')
    base, t = np.arange(len(g)), g
    for _ in range(5):
        base, t = np.minimum(base, t), g[t]
    label = np.zeros(len(g), np.int64)
    t = np.arange(len(g))
    for j in range(1, m):                          # member j: the representative rotated j times
        t = g[t]
        rep = base == np.arange(len(g))
        label[t[rep]] = j
    return Latent('rotation', tuple(range(m)), label, np.unique(base, return_inverse=True)[1].ravel(),
                  POSE, f'orbit under the rotation by {60 * step} degrees (C_{m})')


@functools.lru_cache(maxsize=16)
def _hex_tables(symmetry: str, R: int, V: int):
    cells = hex_cells(R)
    inside = set(cells)
    tiles = hex_tiles(symmetry, R)
    states = np.array([(q, r, h) for q, r in cells for h in range(6)], np.int64)
    index = {tuple(s): i for i, s in enumerate(states.tolist())}
    N = len(states)
    nxt = np.empty((4, N), np.int64)
    for i, (q, r, h) in enumerate(states.tolist()):
        dq, dr = HEX_DIRS[h]
        nxt[0, i] = index[(q, r, (h - 1) % 6)]
        nxt[1, i] = index[(q, r, (h + 1) % 6)]
        nxt[2, i] = index[(q + dq, r + dr, h)] if (q + dq, r + dr) in inside else i
        nxt[3, i] = i
    offs = hex_view_offsets(V)
    colour = {c: (HEX_COLOURS[tiles[c]] if c in tiles else HEX_FLOOR) for c in cells}
    view = np.empty((N, 3 * len(offs)), np.float64)
    for i, (q, r, h) in enumerate(states.tolist()):
        row = []
        for oq, orr in offs:
            wq, wr = hex_rot(oq, orr, h)
            row += colour.get((q + wq, r + wr), HEX_WALL)
        view[i] = np.array(row, np.float64) / 255.0
    return dict(states=states, index=index, nxt=nxt, view=view, tiles=tiles, offsets=offs, cells=cells)


def make_hex_arena(symmetry: str = 'C6', R: int = 4, view: int = 3, hd: str = 'harmonic1', hd_sigma: float = 0.0,
                   vision_sigma: float = 0.0, seed: int = 0) -> World:
    """The hex_arena of the module docstring. pose = (q + R, r + R, h), all >= 0."""
    if hd not in HEX_HD:
        raise ValueError(f'hd must be one of {HEX_HD}')
    if hd_sigma < 0 or vision_sigma < 0 or (hd == 'absent' and hd_sigma):
        raise ValueError('hd_sigma and vision_sigma >= 0; absent takes no hd_sigma')
    W = _hex_tables(symmetry, int(R), int(view))
    S, nxt, N = W['states'], W['nxt'], len(W['states'])
    cell, h = np.arange(N) // 6, S[:, 2].copy()
    m = int(symmetry[1:])
    latents = {'position': Latent('position', tuple(map(tuple, S[::6, :2].tolist())), cell, h, POSE),
               'heading': Latent('heading', tuple(range(6)), h, cell, POSE)}
    if m > 1:
        latents['rotation'] = _rotation_latent(S, W['index'], nxt, 6 // m, m)
    mean = W['view']
    twins = tuple(k for k in latents if k not in ('position', 'heading') and lo.varies(mean, latents[k].base))
    channels = {'vision': TableChannel('vision', mean, float(vision_sigma), ('pose', *twins), True)}
    if hd != 'absent':
        channels['hd'] = TableChannel('hd', hex_harmonic(h, int(hd[8:])), float(hd_sigma), ('heading',), False)
    params = dict(family='hex_arena', symmetry=symmetry, R=int(R), view=int(view), hd=hd, hd_sigma=float(hd_sigma),
                  vision_sigma=float(vision_sigma), seed=int(seed))
    pose = np.stack([S[:, 0] + R, S[:, 1] + R, S[:, 2]], 1)
    rows = np.arange(N)
    return World(name=f'hex_arena(symmetry={symmetry}, R={R}, hd={hd})', params=params, actions=lo.ACTIONS,
                 transition=[sp.csr_matrix((np.ones(N), (rows, nxt[a])), shape=(N, N)) for a in range(4)],
                 start=np.full(N, 1.0 / N), pose=pose, latents=latents, channels=channels,
                 action_channels={'speed': speed_bit()}, legacy_start=False)


def hex_group_of_hd(hd: str) -> list:
    """Rotation steps k (60 k degrees) that leave the head-direction input unchanged."""
    if hd == 'absent':
        return list(range(6))
    n = int(hd[8:])
    return [k for k in range(6) if (n * k) % 6 == 0]


# ---------------------------------------------------------------- graded cue at two delays (Y4)
def make_graded_lag(L: int = 2, mu: float = 1.0, sigma0: float = 0.5, refractory: bool = True) -> World:
    """The graded_lag world of the module docstring; every other setting is make_lagged's default."""
    from project7_retention.pomdp import lagged
    if mu < 0 or sigma0 <= 0:
        raise ValueError('mu >= 0 and sigma0 > 0')
    w = lagged.make_lagged(int(L), sigma=float(sigma0) / float(mu) if mu > 0 else 1.0, refractory=bool(refractory))
    cue = w.channels['cue']
    mean = cue.mean() * float(mu)
    ch = {**w.channels, 'cue': TableChannel('cue', mean, float(sigma0), cue.depends_on, cue.predicted)}
    params = dict(family='graded_lag', L=int(L), mu=float(mu), sigma0=float(sigma0), refractory=bool(refractory))
    return replace(w, name=f'graded_lag(L={L}, mu={mu})', params=params, channels=ch)


# ---------------------------------------------------------------- tracks (Y6)
TRACK_PATCHES = 3


def _palindrome_tiles(cells_left: list, mirror, seed: int, n_patch: int, accept) -> dict:
    """Up to n_patch runs of 1 to 3 cells of one colour along `cells_left` (ordered), each with its
    mirror image; redrawn from the same stream until accept(tiles)."""
    rng = np.random.default_rng([seed, 0x76])
    for _ in range(200):
        tiles = {}
        for _ in range(n_patch):
            w = int(rng.integers(1, 4))
            i0 = int(rng.integers(0, len(cells_left) - w + 1))
            col = lo.COLOURS[int(rng.integers(len(lo.COLOURS)))]
            for x in cells_left[i0:i0 + w]:
                tiles[x] = tiles[mirror(x)] = col
        if accept(tiles):
            return tiles
    raise ValueError(f'no accepted tile draw (seed {seed})')


def track_linear_cells(length: int, seed: int):
    if length < 8:
        raise ValueError('track_linear: length >= 8')
    cells = {(1, c) for c in range(1, length + 1)}
    left = [(1, c) for c in range(1, length // 2 + 1)]

    def accept(t):          # position must be recoverable up to the reflection: no translation period
        m = lo._tile_map(t, 1, length)[0]
        return all(not np.array_equal(m[:-p], m[p:]) for p in range(1, length // 2 + 1)) and m.any()
    return cells, _palindrome_tiles(left, lambda x: (1, length + 1 - x[1]), seed, TRACK_PATCHES, accept)


def track_loop_cells(width: int, height: int, seed: int):
    if min(width, height) < 4 or width == height:
        raise ValueError('track_loop: width and height >= 4 and unequal')
    cells = {(r, c) for r in range(1, height + 1) for c in range(1, width + 1)
             if r in (1, height) or c in (1, width)}
    left = sorted((r, c) for r, c in cells if c <= width // 2)

    def accept(t):
        m = lo._tile_map(t, height, width)
        return lo.symmetries(m) == {'identity', 'left_right'}
    return cells, _palindrome_tiles(left, lambda x: (x[0], width + 1 - x[1]), seed, TRACK_PATCHES + 1, accept)


@functools.lru_cache(maxsize=8)
def _track_tables(family: str, a: int, b: int, seed: int):
    cells, tiles = (track_linear_cells(a, seed) if family == 'track_linear' else track_loop_cells(a, b, seed))
    return ce.build_world(PixelObsWrapper(lo.CellArena(cells, tiles), tile_size=1)), cells, tiles


def make_track(family: str, length: int = 18, width: int = 12, height: int = 6, hd: str = 'const',
               hd_noise: float = 0.0, vision_sigma: float = 0.0, seed: int = 0) -> World:
    """track_linear (length) or track_loop (width x height); hd one of layouts.HD, harmonic or absent."""
    if family == 'track_linear':
        W, cells, _ = _track_tables(family, int(length), 0, int(seed))
        geo, width_x = dict(length=int(length)), int(length)
    else:
        W, cells, _ = _track_tables(family, int(width), int(height), int(seed))
        geo, width_x = dict(width=int(width), height=int(height)), int(width)
    S, nxt, N = W['states'], W['nxt'], W['N']
    cell, h = np.arange(N) // 4, S[:, 2].copy()
    latents = {'position': Latent('position', tuple((int(c), int(r)) for c, r in S[::4, :2]), cell, h, POSE),
               'heading': Latent('heading', ('E', 'S', 'W', 'N'), h, cell, POSE),
               'mirror': lo._mirror_latent(W, width_x)}
    if family == 'track_linear':
        latents['half_turn'] = lo._half_turn_latent(W, width_x, 1)
    mean = W['obs'] / 255.0
    twins = tuple(k for k in latents if k not in ('position', 'heading') and lo.varies(mean, latents[k].base))
    channels = {'vision': TableChannel('vision', mean, float(vision_sigma), ('pose', *twins), True)}
    if hd != 'absent':
        channels['hd'] = lo.hd_channel(h, hd, float(hd_noise))
    params = dict(family=family, **geo, hd=hd, hd_noise=float(hd_noise), vision_sigma=float(vision_sigma),
                  seed=int(seed))
    rows = np.arange(N)
    return World(name=f'{family}({", ".join(f"{k}={v}" for k, v in geo.items())}, hd={hd})', params=params,
                 actions=lo.ACTIONS,
                 transition=[sp.csr_matrix((np.ones(N), (rows, nxt[a])), shape=(N, N)) for a in range(4)],
                 start=np.full(N, 1.0 / N), pose=S.copy(), latents=latents, channels=channels,
                 action_channels={'speed': speed_bit()}, legacy_start=True)


# ---------------------------------------------------------------- dispatch from layouts.make
def make(family: str, **params) -> World:
    if family == 'hex_arena':
        return make_hex_arena(**params)
    if family == 'graded_lag':
        return make_graded_lag(**params)
    if family in ('track_linear', 'track_loop'):
        return make_track(family, **params)
    raise ValueError(f'not a Part 1 family: {family!r}')


# ---------------------------------------------------------------- policies (Y5, Y6)
class TurningBias:
    """The paper's walk with a turning bias (module docstring). Markov: `probs` is state-independent."""

    def __init__(self, bias: float):
        if not -1 <= bias <= 1:
            raise ValueError('bias in [-1, 1]')
        self.bias = float(bias)
        self.name = f'turning_bias_{bias:g}'
        self.p = np.array([WALK[0] * (1 + bias), WALK[1] * (1 - bias), WALK[2], WALK[3]])

    def probs(self, world) -> np.ndarray:
        return np.broadcast_to(self.p, (world.N, world.A)).copy()

    def begin(self, rng, T):
        self.actions = rng.choice(4, size=T, p=self.p)

    def act(self, t, key, rng):
        return int(self.actions[t])


class Shuttle:
    """Runs along free cells and turns at walls (module docstring). Markov in the world state."""
    STOP_P = 0.05

    def __init__(self, world, eps: float = 0.05):
        nxt = world.deterministic_next()
        if nxt is None:
            raise ValueError('Shuttle needs deterministic transitions')
        free = nxt[2] != np.arange(world.N)
        P = np.zeros((world.N, 4))
        P[free] = (eps / 2, eps / 2, 1.0 - eps - self.STOP_P, self.STOP_P)
        P[~free] = (0.5, 0.5, 0.0, 0.0)
        self.P, self.eps, self.name = P, float(eps), f'shuttle_{eps:g}'
        self._row = {tuple(int(x) for x in p): i for i, p in enumerate(world.pose)}

    def probs(self, world) -> np.ndarray:
        return self.P.copy()

    def begin(self, rng, T):
        pass

    def act(self, t, key, rng):
        return int(rng.choice(4, p=self.P[self._row[tuple(key)]]))
