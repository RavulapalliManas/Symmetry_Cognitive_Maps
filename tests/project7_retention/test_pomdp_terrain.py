"""The ridged floor (pomdp/terrain.py) and the quantities script (analysis/pomdp_quantities.py).

The default world is 18 x 18 with period 4. Rows from the north wall (row 1) to the south wall:

    row     1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18
            C  s  v  n  C  s  v  n  C  s  v  n  C  s  v  n  C  s
    period  0  0  0  0  1  1  1  1  2  2  2  2  3  3  3  3  4  4

    C crest (height 1)    s slope row south of a crest, n slope row north of a crest (height 0.5)
    v valley (height 0)   period 4 is cut by the south wall

Every expected set and value below was written by hand from this drawing, the 7 x 7 view (6 cells
ahead, 3 to each side) and the one-cell reach of the contact bits.
"""
from __future__ import annotations

import csv
import functools
import hashlib
import json
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from minigrid.core.grid import Grid
from minigrid.core.world_object import Floor, Wall

from project5_symmetry.analysis import ceiling_exact as ce
from project5_symmetry.environments.arena import make_symmetry_env
from project7_retention.analysis import pomdp_quantities as pq
from project7_retention.policies import RandomWalk
from project7_retention.pomdp import oracle, terrain

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'project7_retention/analysis/pomdp_quantities.py'
E, S, W, N = 0, 1, 2, 3
DIR = ((1, 0), (0, 1), (-1, 0), (0, -1))          # heading -> (d col, d row)
G = 0.5
CRESTS, VALLEYS = (1, 5, 9, 13, 17), (3, 7, 11, 15)
SOUTH_SLOPE, NORTH_SLOPE = (2, 6, 10, 14, 18), (4, 8, 12, 16)
ALL, SIDE, EDGE = tuple(range(1, 19)), (1, 2, 3, 16, 17, 18), (1, 18)
UNSEEN = Grid.render_tile(None, highlight=False, tile_size=1)[0, 0].astype(int)
FLOOR = Grid.render_tile(Floor('grey'), highlight=True, tile_size=1)[0, 0].astype(int)
WALL = Grid.render_tile(Wall(), highlight=True, tile_size=1)[0, 0].astype(int)


@functools.lru_cache(maxsize=None)
def world(relief='ridge', **kw):
    return terrain.make_ridged(relief=relief, **kw)


def index(w):
    return {tuple(s): i for i, s in enumerate(w.pose.tolist())}


def views(w):
    """(N, 7, 7, 3) int: the vision table in 8-bit units."""
    v = w.channels['vision'].mean() * 255
    assert np.abs(v - np.rint(v)).max() < 1e-9
    return np.rint(v).astype(np.int64).reshape(-1, 7, 7, 3)


def shown(pose, vy, vx):
    """(col, row) of the cell at view pixel (vy, vx): the agent is at (6, 3) and looks up."""
    c, r, h = pose
    ahead, right = 6 - vy, vx - 3
    (fc, fr), (rc, rr) = DIR[h], DIR[(h + 1) % 4]
    return c + ahead * fc + right * rc, r + ahead * fr + right * rr


def keys(w, states):
    return {tuple(x) for x in w.pose[np.asarray(states, int)].tolist()}


def product(cols, pairs):
    return {(c, r, h) for c in cols for r, h in pairs}


def differ(w, g, channel):
    """States with an image under g whose channel mean is not the mean of the image."""
    m, s = w.channels[channel].mean(), np.flatnonzero(g >= 0)
    return keys(w, s[(m[s] != m[g[s]]).any(1)])


# ---------------------------------------------------------------- the floor
def test_the_rows_follow_the_profile():
    p = terrain.profile(18, 4)
    assert p['phase'].tolist() == [0, 1, 2, 3] * 4 + [0, 1]
    assert p['period'].tolist() == [0] * 4 + [1] * 4 + [2] * 4 + [3] * 4 + [4] * 2
    assert p['height'].tolist() == [1, 0.5, 0, 0.5] * 4 + [1, 0.5]
    assert p['drow'].tolist() == [0, -G, 0, G] * 4 + [0, -G]
    h = np.r_[0.5, p['height'], 0.0]              # the periodic profile one row past each wall
    assert np.array_equal(p['drow'], (h[2:] - h[:-2]) / 2)      # the central difference
    p5 = terrain.profile(12, 5)                   # two valley rows: flat, unlike a central difference
    assert p5['height'].tolist() == [1, 0.5, 0, 0, 0.5, 1, 0.5, 0, 0, 0.5, 1, 0.5]
    assert p5['drow'].tolist() == [0, -G, 0, 0, G, 0, -G, 0, 0, G, 0, -G]


def test_a_crest_is_passable_and_opaque_and_sits_on_the_crest_rows():
    crest = terrain.Crest()
    assert crest.can_overlap() and not crest.see_behind() and isinstance(crest, Floor)
    assert np.array_equal(Grid.render_tile(crest, highlight=True, tile_size=1)[0, 0], FLOOR)
    w = world()
    grid = terrain._tables(18, CRESTS)['inner'].grid
    plain = terrain._tables(18, ())['inner'].grid
    for r in ALL:
        for c in ALL:
            assert isinstance(grid.get(c, r), terrain.Crest) == (r in CRESTS)
            assert type(plain.get(c, r)) is Floor
    i, nxt = index(w), w.deterministic_next()
    assert nxt[2][i[(9, 6, N)]] == i[(9, 5, N)] and nxt[2][i[(9, 5, N)]] == i[(9, 4, N)]
    assert nxt[2][i[(9, 5, E)]] == i[(10, 5, E)]
    for relief in ('texture', 'flat'):            # one state space, one set of transitions
        assert np.array_equal(world(relief).deterministic_next(), nxt)
        assert np.array_equal(world(relief).pose, w.pose)


# ---------------------------------------------------------------- 1. view blocking
def test_from_a_valley_the_view_stops_at_the_next_crest():
    V, F = views(world()), views(world('flat'))
    s = index(world())[(9, 7, N)]                 # valley; rows ahead: 6 slope, 5 crest, 4, 3, 2, 1
    assert (V[s, 4] == FLOOR).all()               # the crest row itself is seen
    assert (V[s, :4] == UNSEEN).all()             # rows 4 to 1, beyond the crest
    assert (F[s, :4] == FLOOR).all()              # the same cells with no ridge
    assert np.array_equal(V[s, 4:], F[s, 4:])     # rows 5, 6, 7 are unchanged
    s = index(world())[(9, 7, E)]                 # ridges run along the view: crests 2 to each side
    assert (V[s, :, (1, 5)] == FLOOR).all() and (V[s, :, (0, 6)] == UNSEEN).all()
    assert (F[s, :, (0, 6)] == FLOOR).all()


def test_on_a_crest_both_sides_are_seen():
    V, F = views(world()), views(world('flat'))
    i = index(world())
    s = i[(9, 5, E)]                              # left: rows 4, 3, 2; right: rows 6, 7, 8
    assert (V[s, :, (0, 1, 2, 4, 5, 6)] == FLOOR).all() and np.array_equal(V[s], F[s])
    s = i[(9, 5, N)]                              # ahead: rows 4, 3, 2, crest 1, then the wall
    assert (V[s, 2:6] == FLOOR).all() and (V[s, :2] == UNSEEN).all() and (F[s, 1] == WALL).all()
    s = i[(9, 5, S)]                              # ahead: rows 6, 7, 8, crest 9, then rows 10, 11
    assert (V[s, 2:6] == FLOOR).all() and (V[s, :2] == UNSEEN).all() and (F[s, :2] == FLOOR).all()


def test_every_hidden_pixel_is_accounted_for():
    """Whole table. A pixel of the ridge world differs from the flat world only by being unseen,
    and it is unseen exactly when (a) a crest row lies strictly between the agent's row and the
    cell's row, or (b) the agent stands on a crest and the cell is two or more columns away in a
    row that only crest cells lead to: its own row when it faces N or S, or the north wall next
    to crest row 1. (b) is MiniGrid's rule that sight spreads only through transparent cells.

    Count of (b) among pixels the flat world sees: own row, 10 (crest row, N or S) groups of 66
    = 660 (4 pixels per state, less 6 past the side walls); north wall from row 1: 66 facing N
    and 75 facing E and 75 facing W (5 wall cells ahead, fewer near the far wall). 876."""
    w = world()
    V, F = views(w), views(world('flat'))
    expect, n_b = F.copy(), 0
    for i, (c, r, h) in enumerate(w.pose.tolist()):
        for vy in range(7):
            for vx in range(7):
                cc, cr = shown((c, r, h), vy, vx)
                if any(min(r, cr) < k < max(r, cr) for k in CRESTS):
                    expect[i, vy, vx] = UNSEEN
                elif (r in CRESTS and abs(cc - c) >= 2
                      and ((cr == r and h in (N, S)) or (r == 1 and cr == 0))):
                    expect[i, vy, vx] = UNSEEN
                    n_b += int(F[i, vy, vx].any())
    assert np.array_equal(V, expect)
    assert n_b == 876


@pytest.mark.parametrize('relief', ['texture', 'flat'])
def test_the_controls_block_nothing(relief):
    plain = ce.build_world(make_symmetry_env('square', 18, 0, use_landmarks=False))
    w = world(relief)
    assert np.array_equal(w.pose, plain['states'])
    assert np.array_equal(w.deterministic_next(), plain['nxt'])
    assert np.array_equal(w.channels['vision'].mean(), plain['obs'] / 255.0)
    assert not np.array_equal(world().channels['vision'].mean(), plain['obs'] / 255.0)


# ---------------------------------------------------------------- 2. slope
UP_NORTH = [(0, -G), (-G, 0), (0, G), (G, 0)]     # heading E, S, W, N -> (along, to the right)
UP_SOUTH = [(0, G), (G, 0), (0, -G), (-G, 0)]
LEVEL = [(0, 0)] * 4
SLOPE_EGO = {(7, 6): UP_NORTH, (12, 2): UP_NORTH, (3, 18): UP_NORTH,      # south of crests 5, 1, 17
             (7, 8): UP_SOUTH, (1, 16): UP_SOUTH, (18, 4): UP_SOUTH,      # north of crests 9, 17, 5
             (7, 5): LEVEL, (18, 1): LEVEL, (7, 7): LEVEL, (4, 15): LEVEL}   # crests and valleys


def test_the_slope_is_felt_along_the_heading():
    w = world()
    t, i = w.channels['touch'].mean(), index(w)
    assert t.shape == (w.N, 5)
    for (c, r), ego in SLOPE_EGO.items():
        for h in range(4):
            assert tuple(t[i[(c, r, h)], 3:]) == ego[h], (c, r, h)
    col, row, h = w.pose.T
    along, right = t[:, 3], t[:, 4]
    level = np.isin(row, CRESTS + VALLEYS)
    assert (t[level, 3:] == 0).all()
    south, north = np.isin(row, SOUTH_SLOPE), np.isin(row, NORTH_SLOPE)
    uphill = (south & (h == N)) | (north & (h == S))
    downhill = (south & (h == S)) | (north & (h == N))
    across = (south | north) & np.isin(h, (E, W))
    assert uphill.sum() == downhill.sum() == 9 * 18 and across.sum() == 9 * 18 * 2
    assert (along[uphill] == G).all() and (along[downhill] == -G).all() and (along[across] == 0).all()
    assert (right[uphill | downhill] == 0).all() and (np.abs(right[across]) == G).all()


def test_the_texture_control_keeps_the_stripes_and_drops_the_heading():
    w, x = world(), world('texture')
    t, u = w.channels['touch'].mean(), x.channels['touch'].mean()
    assert u.shape == (x.N, 4) and np.array_equal(u[:, :3], t[:, :3])       # the same contact bits
    assert np.array_equal(u[:, 3], np.abs(t[:, 3:]).sum(1))                 # |slope| at every state
    assert np.array_equal(np.sort(u[:, 3]), np.sort(np.linalg.norm(t[:, 3:], axis=1)))
    per_cell = u[:, 3].reshape(-1, 4)                                       # 4 headings per cell
    assert (per_cell == per_cell[:, :1]).all()                              # no change with heading
    row = x.pose[:, 1]
    assert set(row[u[:, 3] > 0].tolist()) == set(SOUTH_SLOPE + NORTH_SLOPE)
    assert set(np.unique(u[:, 3]).tolist()) == {0.0, G}
    stripes = np.isin(w.pose[:, 1], SOUTH_SLOPE + NORTH_SLOPE)
    assert all(len(np.unique(c, axis=0)) == 4 for c in t[stripes, 3:].reshape(-1, 4, 2))


# ---------------------------------------------------------------- 3. negative control
def twin_pairs(w, name):
    base = w.latents[name].base
    order = np.argsort(base, kind='stable')
    groups = np.split(order, np.flatnonzero(np.diff(base[order])) + 1)
    return np.array([q for g in groups for q in combinations(g, 2)], np.int64).reshape(-1, 2)


def test_flat_touch_has_no_floor_dimension_and_tells_periods_apart_only_at_the_walls():
    """`ridge` twin pairs: 144 classes of 5 rows (phases 0, 1) and 144 of 4 (phases 2, 3):
    144 x 10 + 144 x 6 = 2,304. Touch is the contact bits. A pair differs when one member
    touches the north wall (row 1 facing N, E, W) or the south wall (row 18 facing S, E, W):
    2 x 18 columns x 3 headings x 4 partners = 432. The other 1,872 pairs are identical."""
    f = world('flat')
    t = f.channels['touch'].mean()
    assert t.shape == (f.N, 3) and set(np.unique(t).tolist()) == {0.0, 1.0}
    pairs = twin_pairs(f, 'ridge')
    assert len(pairs) == 2304
    diff = (t[pairs[:, 0]] != t[pairs[:, 1]]).any(1)
    row, h = f.pose[:, 1][pairs], f.pose[:, 2][pairs[:, 0]]
    wall = ((row == 1).any(1) & (h != S)) | ((row == 18).any(1) & (h != N))
    assert np.array_equal(diff, wall) and diff.sum() == 432
    inner = ((row > 1) & (row < 18)).all(1)
    assert inner.sum() == 144 * 6 + 72 * 6 + 72 * 6 and not diff[inner].any()
    for relief, dims in (('ridge', 5), ('texture', 4)):      # the floor signal repeats with the period
        u = world(relief).channels['touch'].mean()
        assert u.shape[1] == dims and np.array_equal(u[:, :3], t)
        assert np.array_equal(u[pairs[:, 0], 3:], u[pairs[:, 1], 3:])


# ---------------------------------------------------------------- registry
def test_the_registry_labels_the_rows():
    w = world()
    col, row, h = w.pose.T
    i = index(w)
    assert all(lat.dynamics == 'function_of_pose' for lat in w.latents.values())
    assert np.array_equal(w.latents['position'].label, np.arange(w.N) // 4)
    assert np.array_equal(w.latents['position'].base, h)
    assert np.array_equal(w.latents['heading'].label, h) and w.latents['heading'].values == ('E', 'S', 'W', 'N')
    ridge = w.latents['ridge']
    assert ridge.values == (0, 1, 2, 3, 4) and np.array_equal(ridge.label, (row - 1) // 4)
    want = np.unique(np.stack([(row - 1) % 4, col, h], 1), axis=0, return_inverse=True)[1].ravel()
    got = np.unique(ridge.base, return_inverse=True)[1].ravel()
    assert len(np.unique(np.stack([want, got], 1), axis=0)) == want.max() + 1 == got.max() + 1 == 288
    side = w.latents['ridge_side']
    assert side.values == ('north', 'south', 'crest', 'valley')
    name = {s: side.values[side.label[i[s]]] for s in i}
    assert [name[(9, r, E)] for r in ALL] == ['crest', 'south', 'valley', 'north'] * 4 + ['crest', 'south']
    assert (name[(9, 5, N)], name[(9, 5, S)], name[(9, 5, W)]) == ('north', 'south', 'crest')
    members = {s: keys(w, np.flatnonzero(side.base == side.base[i[s]])) for s in i}
    assert members[(9, 6, E)] == {(9, 6, E), (9, 4, E)} and members[(9, 6, N)] == {(9, 6, N), (9, 4, S)}
    assert members[(9, 18, S)] == {(9, 18, S), (9, 16, N)} and members[(9, 5, N)] == {(9, 5, N), (9, 5, S)}
    for s in ((9, 5, E), (9, 7, N), (9, 2, N), (9, 2, E)):   # fixed point, valley, image past the wall
        assert members[s] == {s}
    for relief in ('texture', 'flat'):
        for k, lat in w.latents.items():
            other = world(relief).latents[k]
            assert np.array_equal(lat.label, other.label) and np.array_equal(lat.base, other.base)
    assert terrain.make_ridged(period=5).latents['ridge_side'].values == ('north', 'south', 'crest')


# ---------------------------------------------------------------- 4. twin audit
def test_where_the_twin_maps_fail_to_commute():
    """tau (one period south) fails only for a forward step that a wall blocks for one member of
    the pair: the state at the north wall facing it, and the state whose image is at the south
    wall facing it. rho (the reflection across the nearest crest) fails at the arena's ends too,
    and also wherever a forward step leaves the crest's rows for a valley row, which has no
    image: 126 of its 180 failures are not at a wall."""
    w = world()
    nxt, twin = w.deterministic_next(), terrain.twin_maps(w)
    assert len(terrain.commute_failures(nxt, np.arange(w.N))) == 0
    f = terrain.commute_failures(nxt, twin['ridge'])
    assert set(f[:, 0].tolist()) == {2}                      # forward only; turns and stop commute
    assert keys(w, f[:, 1]) == product(ALL, [(1, N), (14, S)]) and len(f) == 36
    f = terrain.commute_failures(nxt, twin['ridge_side'], reflection=True)
    ends = product(ALL, [(1, N), (1, S), (18, S)])           # wall, row 2 has no image, wall
    into_valley = product(ALL, [(4, N), (8, N), (12, N), (16, N), (6, S), (10, S), (14, S)])
    assert set(f[:, 0].tolist()) == {2}
    assert keys(w, f[:, 1]) == ends | into_valley and (len(ends), len(into_valley), len(f)) == (54, 126, 180)
    assert all(w.pose[nxt[2][s], 1] in VALLEYS for s in f[:, 1] if tuple(w.pose[s]) in into_valley)
    assert '36 (action, state)' in w.latents['ridge'].note
    assert '180 (action, state)' in w.latents['ridge_side'].note
    assert (twin['ridge'] >= 0).sum() == 14 * 72 and (twin['ridge_side'] >= 0).sum() == 13 * 72


TAU_TOUCH = product(ALL, [(1, E), (1, N), (1, W), (14, E), (14, S), (14, W)])
TAU_VISION = {      # a wall in view of one member only; a crest hides the wall in the ridge world
    'ridge': product(ALL, [(r, h) for r in (13, 14) for h in (E, S, W)] + [(1, E), (1, N), (1, W)]),
    'flat': product(ALL, [(r, N) for r in range(1, 7)] + [(r, S) for r in range(9, 15)]
                    + [(r, h) for r in (1, 2, 3, 12, 13, 14) for h in (E, W)])}
IMAGE_NS = [(r, h) for r in CRESTS + NORTH_SLOPE + SOUTH_SLOPE[1:] for h in (N, S)]
SLOPE_EW = [(r, h) for r in NORTH_SLOPE + SOUTH_SLOPE[1:] for h in (E, W)]
SOUTH_EW = [(r, h) for r in (16, 18) for h in (E, W)]
WALL_NS = [(1, N), (1, S), (16, N), (18, S)]
RHO_TOUCH = {       # the side walls swap sides at the edge columns; the sideways slope flips
    'ridge': product(ALL, SLOPE_EW + WALL_NS) | product(EDGE, IMAGE_NS),
    'flat': product(ALL, SOUTH_EW + WALL_NS) | product(EDGE, IMAGE_NS)}
RHO_VISION = {      # the image view is the left-right mirror: side walls show within 3 columns
    'ridge': product(ALL, SLOPE_EW + WALL_NS + [(17, N), (17, S)]) | product(SIDE, IMAGE_NS),
    'flat': product(ALL, SOUTH_EW + [(r, h) for r in (1, 4, 5, 6, 13, 16, 17, 18) for h in (N, S)]
                    + [(12, N), (14, S)]) | product(SIDE, IMAGE_NS)}


@pytest.mark.parametrize('relief', terrain.RELIEF)
def test_where_twin_states_differ_in_vision_and_touch(relief):
    w = world(relief)
    twin = terrain.twin_maps(w)
    kind = 'ridge' if relief == 'ridge' else 'flat'
    assert differ(w, twin['ridge'], 'vision') == TAU_VISION[kind]
    assert differ(w, twin['ridge'], 'touch') == TAU_TOUCH
    assert differ(w, twin['ridge_side'], 'vision') == RHO_VISION[kind]
    assert differ(w, twin['ridge_side'], 'touch') == RHO_TOUCH[kind]
    assert w.channels['vision'].depends_on == ('pose', 'ridge', 'ridge_side')
    sizes = [len(differ(w, twin[name], ch)) for name in twin for ch in ('vision', 'touch')]
    assert sizes == ([162, 108, 516, 404] if relief == 'ridge' else [432, 108, 444, 188])


def test_the_reflection_keeps_the_slope_ahead_and_flips_the_slope_to_the_side():
    w = world()
    t, rho = w.channels['touch'].mean(), terrain.twin_maps(w)['ridge_side']
    s = np.flatnonzero(rho >= 0)
    assert np.array_equal(t[s, 3], t[rho[s], 3]) and np.array_equal(t[s, 4], -t[rho[s], 4])
    flipped = keys(w, s[t[s, 4] != 0])
    assert flipped == product(ALL, SLOPE_EW)
    tau = terrain.twin_maps(w)['ridge']
    s = np.flatnonzero(tau >= 0)
    assert np.array_equal(t[s, 3:], t[tau[s], 3:])


# ---------------------------------------------------------------- 5. rebuild determinism
@pytest.mark.parametrize('kw', [
    dict(), dict(relief='texture', touch_sigma=0.25), dict(relief='ridge', touch_sigma=1.0, hd='const'),
    dict(relief='flat', size=12, period=5, vision_sigma=0.1, seed=3)], ids=str)
def test_rebuild_gives_the_same_hash(kw):
    w = terrain.make_ridged(**kw)
    assert set(w.params) == set(terrain.DEFAULTS)
    assert all(w.params[k] == kw.get(k, d) for k, d in terrain.DEFAULTS.items())
    terrain._tables.cache_clear()                 # the rebuild renders again
    assert terrain.make_ridged(**w.params).spec_hash() == w.spec_hash()
    assert terrain.make_ridged(**json.loads(json.dumps(w.params))).spec_hash() == w.spec_hash()


@pytest.mark.parametrize('change', [
    dict(size=16), dict(period=5), dict(relief='texture'), dict(relief='flat'), dict(touch_sigma=0.25),
    dict(hd='const'), dict(vision_sigma=0.1), dict(seed=1)], ids=str)
def test_a_changed_parameter_changes_the_hash(change):
    assert world().spec_hash() != world(**change).spec_hash()


@pytest.mark.parametrize('bad', [
    dict(relief='hill'), dict(hd='north'), dict(period=2), dict(size=3), dict(size=18.5),
    dict(touch_sigma=-1.0), dict(vision_sigma=-0.1)], ids=str)
def test_bad_parameters_are_rejected(bad):
    with pytest.raises(ValueError):
        terrain.make_ridged(**bad)


# ---------------------------------------------------------------- 6. the script
PARAMS = dict(size=8, touch_sigma=0.25)


def call(out, tag, *extra, params=PARAMS):
    cmd = [sys.executable, str(SCRIPT), '--factory', 'project7_retention.pomdp.terrain:make_ridged']
    for k, v in params.items():
        cmd += ['--param', f'{k}={v}']
    cmd += ['--n', '20', '--T', '30', '--seed', '0', '--ks', '1', '5', '--out', str(out), '--tag', tag, *extra]
    return subprocess.run(cmd, capture_output=True, text=True)


def snapshot(folder):
    return {f.name: (hashlib.sha256(f.read_bytes()).hexdigest(), f.stat().st_mtime_ns)
            for f in sorted(folder.iterdir())}


def test_parameters_parse_as_int_then_float_then_string():
    got = [pq.parse_value(x) for x in ('18', '-3', '0.25', '1e-3', '1.0', 'const', 'mirror')]
    assert got == [18, -3, 0.25, 0.001, 1.0, 'const', 'mirror']
    assert [type(x) for x in got] == [int, int, float, float, float, str, str]


def test_the_batch_size_keeps_the_stated_memory():
    """Ridged world, T = 200, ks 1 5 20. Per path: 201 x 8 x (147 + 4 + 5 emission dimensions
    + 336 + 16 + 17 + 16 result columns: each latent holds the KL and the lag of three KL
    thresholds) + 11 x 1,296 x 8 = 983,976 bytes. Once: 20 x 1,296 x 152 x 8 = 31,518,720
    bytes. (2^31 - 31,518,720) // 983,976 = 2,150."""
    w = world()
    assert pq.batch_size(w, 200, (1, 5, 20), 2 * 2 ** 30) == 2150
    assert 2150 * 983_976 + 31_518_720 <= 2 * 2 ** 30 < 2151 * 983_976 + 31_518_720
    assert pq.batch_size(w, 200, (1, 5, 20), 0.0) == 1


def test_the_script_writes_both_files_and_refuses_to_overwrite(tmp_path):
    r = call(tmp_path, 'toy', '--save-record')
    assert r.returncode == 0, r.stderr
    assert sorted(f.name for f in tmp_path.iterdir()) == [
        'toy.csv', 'toy.json', 'toy_record_000.json', 'toy_record_000.npz']
    doc = json.loads((tmp_path / 'toy.json').read_text())
    with open(tmp_path / 'toy.csv', newline='') as f:
        rows = list(csv.DictReader(f))
    w = terrain.make_ridged(**PARAMS)
    assert doc['spec_hash'] == w.spec_hash() and doc['params'] == w.params
    assert terrain.make_ridged(**doc['params']).spec_hash() == doc['spec_hash']
    assert (doc['n'], doc['T'], doc['seed'], doc['ks'], doc['n_batches']) == (20, 30, 0, [1, 5], 1)
    man = doc['manifest']
    for module in ('project7_retention/pomdp/terrain.py', 'project7_retention/pomdp/oracle.py'):
        assert man['modules'][module] == hashlib.sha256((ROOT / module).read_bytes()).hexdigest()
    assert man['args']['tag'] == 'toy' and man['args']['param'] == ['size=8', 'touch_sigma=0.25']
    assert doc['script_sha256'] == hashlib.sha256(SCRIPT.read_bytes()).hexdigest()

    # one row per latent, and n recounted three ways: the CSV, the JSON, the per-step record
    assert [x['latent'] for x in rows] == list(w.latents) == list(doc['latents'])
    record = np.load(tmp_path / 'toy_record_000.npz')
    for x in rows:
        s = doc['latents'][x['latent']]
        bound = record[f'{x["latent"]}.bound']
        assert bound.shape == (20, 31)
        assert int(x['n_paths']) == doc['n_paths'] == len(bound) == 20
        assert int(x['bound_n']) == int(x['maxpost_n']) == s['bound']['n'] == bound.size == 620
        assert float(x['bound_mean']) == s['bound']['mean'] == float(bound.mean())
        assert x['spec_hash'] == doc['spec_hash'] and int(x['N']) == w.N == 256
        if w.latents[x['latent']].K <= 8:
            assert list(s['by_value']) == [str(v) for v in w.latents[x['latent']].values]
            assert sum(v['n'] for v in s['by_value'].values()) == 620
            true = record[f'{x["latent"]}.true']
            for k, v in enumerate(s['by_value'].values()):
                assert v['n'] == int((true == k).sum())
                if v['n']:
                    assert v['bound_mean'] == float(bound[true == k].mean())
        else:
            assert 'by_value' not in s
    assert 'by_value' not in doc['latents']['position'] and 'by_value' in doc['latents']['ridge_side']

    # the same numbers from a direct call of the interface
    policy = RandomWalk()
    states, actions = w.sample_paths(policy, 20, 30, 0)
    res = oracle.run(w, policy.p[:4], states, w.observe(states, actions, 0), ks=(1, 5))
    for name in w.latents:
        want, got = oracle.summary(w, res, name), doc['latents'][name]
        assert got['bound'] == pytest.approx(want['bound'], rel=1e-9)
        assert got['maxpost']['mean'] == pytest.approx(float(res[name]['maxpost'].mean()), rel=1e-9)
        for k in (1, 5):
            assert got['value'][str(k)] == pytest.approx(want['value'][k], rel=1e-9, abs=1e-15)
        for which in ('discriminating', 'moved'):
            assert got['delay'][which] == pytest.approx(want['delay'][which], nan_ok=True)
        for channel, d in want['precision'].items():
            assert got['precision'][channel] == pytest.approx(d, nan_ok=True)

    before = snapshot(tmp_path)
    for extra in ((), ('--save-record',)):
        r = call(tmp_path, 'toy', *extra)
        assert r.returncode != 0 and 'FileExistsError' in r.stderr
        assert snapshot(tmp_path) == before
    (tmp_path / 'toy.json').unlink()              # either file stops the run
    del before['toy.json']
    for f in ('toy_record_000.json', 'toy_record_000.npz'):
        (tmp_path / f).unlink()
        del before[f]
    r = call(tmp_path, 'toy')
    assert r.returncode != 0 and 'FileExistsError' in r.stderr and snapshot(tmp_path) == before


def test_batches_give_the_numbers_of_one_batch():
    """Noise-free world: a batch of one path at a time returns the arrays of a single batch."""
    w = terrain.make_ridged(size=8)
    one, b1, _ = pq.run_batches(w, 12, 30, 0, (1, 5), 2 * 2 ** 30)
    many, bn, _ = pq.run_batches(w, 12, 30, 0, (1, 5), 0.0)
    assert (b1 >= 12, bn) == (True, 1)
    for name in w.latents:
        for k in pq.KEEP:
            assert one[name][k].shape == (12, 31)
            if one[name][k].dtype.kind == 'i':
                assert np.array_equal(one[name][k], many[name][k]), (name, k)
            else:
                assert np.allclose(one[name][k], many[name][k], rtol=1e-12, atol=0), (name, k)
        for k in (1, 5):
            assert np.allclose(one[name]['value'][k], many[name]['value'][k], rtol=1e-9, atol=1e-18)
        for which in ('discriminating', 'moved'):
            a, b = (oracle.delays(x, name, which) for x in (one, many))
            assert np.array_equal(a['delays'], b['delays']) and a['n_onsets'] == b['n_onsets']
