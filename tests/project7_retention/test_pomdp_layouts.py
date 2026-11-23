"""The layout generator: paper tables reproduced exactly, exact rebuilds, and every declared
symmetry and dependency audited against the tables."""
from __future__ import annotations

import functools

import numpy as np
import pytest
import scipy.sparse as sp

from project5_symmetry.analysis import ceiling_exact as ce
from project5_symmetry.environments.arena import PAPER_ACTION_PROBS
from project7_retention import worlds
from project7_retention.policies import RandomWalk
from project7_retention.pomdp import layouts, oracle

CONTRASTS = (5, 10, 20, 40, 80)
ONE_PER_FAMILY = (
    dict(family='arena', symmetry='s4'),
    dict(family='annulus', landmarks='s2'),
    dict(family='rooms', mode='translation', side=9, tint_b=0.02),
    dict(family='rooms_contrast', side=6, contrast=20),
    dict(family='mirror', size=18, seed=3),
    dict(family='rectangle', width=18, height=12),
)
# (world, latent, reflection): every symmetry latent that acts on the whole arena
GLOBAL = (
    (dict(family='arena', symmetry='s2'), 'half_turn', False),
    (dict(family='arena', symmetry='s4'), 'half_turn', False),
    (dict(family='arena', symmetry='s4'), 'quarter_turn', False),
    (dict(family='annulus', landmarks='s2'), 'half_turn', False),
    (dict(family='mirror'), 'mirror', True),
    (dict(family='mirror', size=7, seed=1), 'mirror', True),
    (dict(family='rectangle'), 'half_turn', False),
    (dict(family='rectangle'), 'mirror', True),
    (dict(family='rectangle'), 'reflection_class', True),
    (dict(family='rectangle', width=9, height=7), 'half_turn', False),
    (dict(family='rectangle', width=9, height=7), 'mirror', True),
)
ROOMS = (
    dict(family='rooms', mode='translation', side=6),
    dict(family='rooms', mode='translation', side=9),
    dict(family='rooms', mode='rotation', side=6),
    dict(family='rooms_contrast', side=6, contrast=0),
    dict(family='rooms_contrast', side=6, contrast=20),
)
# the `depends_on` each world must declare for vision
VISION_DEPENDS = (
    (dict(family='arena', symmetry='s1'), ('pose',)),
    (dict(family='arena', symmetry='s2'), ('pose',)),
    (dict(family='arena', symmetry='s4'), ('pose',)),
    (dict(family='annulus', landmarks='s1'), ('pose',)),
    (dict(family='annulus', landmarks='s2'), ('pose',)),
    (dict(family='rooms', mode='translation', side=6), ('pose', 'side')),
    (dict(family='rooms', mode='translation', side=9), ('pose', 'side')),
    (dict(family='rooms', mode='translation', side=6, tint_b=0.02), ('pose', 'room', 'side')),
    (dict(family='rooms', mode='rotation', side=6), ('pose',)),
    (dict(family='rooms_contrast', side=6, contrast=0), ('pose',)),
    (dict(family='rooms_contrast', side=6, contrast=20), ('pose', 'side')),
    (dict(family='mirror'), ('pose', 'mirror')),
    (dict(family='mirror', size=7, seed=1), ('pose', 'mirror')),
    (dict(family='rectangle'), ('pose', 'mirror', 'reflection_class')),
)
DIR = ((1, 0), (0, 1), (-1, 0), (0, -1))          # heading -> (d col, d row)


def ident(x):
    return ' '.join(f'{k}={v}' for k, v in x.items()) if isinstance(x, dict) else str(x)


@functools.lru_cache(maxsize=None)
def _make(items):
    return layouts.make(**dict(items))


def W(**kw):
    return _make(tuple(sorted(kw.items())))


def views(w):
    """(N, 7, 7, 3) int: the vision table in 8-bit units."""
    v = w.channels['vision'].mean() * 255
    assert np.abs(v - np.rint(v)).max() < 1e-9
    return np.rint(v).astype(np.int64).reshape(-1, 7, 7, 3)


def generator(lat):
    """The twin map read from a registry entry: each state goes to the state with the next
    label in its `base` class, cyclically (itself for a singleton)."""
    order = np.lexsort((lat.label, lat.base))
    b, pos = lat.base[order], np.arange(len(order))
    first = np.r_[True, b[1:] != b[:-1]]
    start = np.maximum.accumulate(np.where(first, pos, 0))
    g = np.empty(len(order), np.int64)
    g[order] = order[np.where(np.r_[first[1:], True], start, pos + 1)]
    return g


def commute_failures(w, g, reflection=False):
    """(action, state) where g(T_a s) != T_a'(g s). Rule: a' = a for a rotation or a
    translation; for a reflection left and right swap, forward and stop stay."""
    nxt = w.deterministic_next()
    swap = (1, 0, 2, 3) if reflection else (0, 1, 2, 3)
    return [(a, int(s)) for a in range(4) for s in np.flatnonzero(g[nxt[a]] != nxt[swap[a]][g])]


def class_violations(mean, base, agree=()):
    """States whose mean differs from the first state of their `base` class that agrees with
    them on every label array in `agree`."""
    key = np.stack([base, *agree], 1)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return np.flatnonzero((mean != mean[first[inv.ravel()]]).any(1))


def view_pixel(pose, cell):
    """(row, col) of the view pixel that shows `cell` = (row, col) from `pose`, or None when the
    cell is outside the 7 x 7 view. The agent is at the bottom centre and looks up."""
    c, r, h = pose
    dc, dr = cell[1] - c, cell[0] - r
    fc, fr = DIR[h]
    vy, vx = 6 - (dc * fc + dr * fr), 3 + (dr * fc - dc * fr)
    return (vy, vx) if 0 <= vy < 7 and 0 <= vx < 7 else None


# ---------------------------------------------------------------- 1. the paper's tables
@pytest.mark.parametrize('name', ['s1', 's2', 's4', 'translation', 'rotation'])
def test_existing_worlds_equal_the_paper_tables(name):
    ref = ce.build_world(ce.make_world_env(name))
    w = W(family='arena', symmetry=name) if name.startswith('s') else W(family='rooms', mode=name)
    assert np.array_equal(w.pose, ref['states'])
    assert np.array_equal(w.deterministic_next(), ref['nxt'])
    assert np.array_equal(w.channels['vision'].mean(), ref['obs'] / 255.0)
    assert np.array_equal(w.channels['vision'].mean() * 255, ref['obs'])


@pytest.mark.parametrize('side', [6, 9, 12])
def test_translated_rooms_equal_the_twin_room_tables(side):
    ref = ce.build_world(worlds.make_env(side))
    w = W(family='rooms', mode='translation', side=side)
    assert np.array_equal(w.pose, ref['states'])
    assert np.array_equal(w.deterministic_next(), ref['nxt'])
    assert np.array_equal(w.channels['vision'].mean(), ref['obs'] / 255.0)
    assert np.array_equal(w.channels['vision'].mean() * 255, ref['obs'])


def test_every_world_has_the_common_parts():
    for kw in ONE_PER_FAMILY:
        w = W(**kw)
        assert w.actions == ('left', 'right', 'forward', 'stop') and w.legacy_start
        assert np.array_equal(w.start, np.full(w.N, 1.0 / w.N))
        assert set(w.channels) == {'vision', 'hd'} and set(w.action_channels) == {'speed'}
        assert w.channels['vision'].predicted and w.channels['hd'].depends_on == ('heading',)
        pos, head = w.latents['position'], w.latents['heading']
        assert np.array_equal(pos.label, np.arange(w.N) // 4)
        assert np.array_equal(pos.base, w.pose[:, 2])
        assert np.array_equal(head.label, w.pose[:, 2]) and np.array_equal(head.base, pos.label)
        assert all(tuple(w.pose[4 * i, :2]) == pos.values[i] for i in range(w.N // 4))
        assert all(lat.dynamics == 'function_of_pose' for lat in w.latents.values())


def test_state_counts():
    n = {ident(kw): W(**kw).N for kw in (
        dict(family='arena', symmetry='s2'), dict(family='annulus', landmarks='s2'),
        dict(family='rooms', mode='translation', side=6),
        dict(family='rooms', mode='rotation', side=6),
        dict(family='rooms_contrast', side=6), dict(family='mirror'), dict(family='rectangle'))}
    print('N per world:', n)
    assert list(n.values()) == [1296, 1152, 400, 520, 456, 1296, 864]


# ---------------------------------------------------------------- 2. rebuild determinism
@pytest.mark.parametrize('kw', ONE_PER_FAMILY, ids=ident)
def test_rebuild_gives_the_same_hash(kw):
    w = layouts.make(**kw)
    defaults = layouts.FAMILIES[kw['family']]['defaults']
    assert set(w.params) == {'family', *defaults} and 'seed' in w.params
    assert all(w.params[k] == kw.get(k, d) for k, d in defaults.items())
    layouts._tables.cache_clear()                     # the rebuild renders again
    assert layouts.make(**w.params).spec_hash() == w.spec_hash()


@pytest.mark.parametrize('kw, change', [
    (ONE_PER_FAMILY[0], dict(symmetry='s2')), (ONE_PER_FAMILY[0], dict(hd='axis')),
    (ONE_PER_FAMILY[0], dict(hd_noise=0.1)), (ONE_PER_FAMILY[0], dict(vision_sigma=0.1)),
    (ONE_PER_FAMILY[1], dict(landmarks='s1')),
    (ONE_PER_FAMILY[2], dict(side=6)), (ONE_PER_FAMILY[2], dict(tint_b=0.05)),
    (ONE_PER_FAMILY[2], dict(mode='rotation', side=6)),
    (ONE_PER_FAMILY[3], dict(contrast=40)), (ONE_PER_FAMILY[3], dict(side=9)),
    (ONE_PER_FAMILY[4], dict(seed=4)), (ONE_PER_FAMILY[4], dict(size=16)),
    (ONE_PER_FAMILY[5], dict(height=10)), (ONE_PER_FAMILY[5], dict(hd='full')),
], ids=ident)
def test_a_changed_parameter_changes_the_hash(kw, change):
    assert W(**kw).spec_hash() != W(**{**kw, **change}).spec_hash()


def test_the_mirror_seed_changes_the_tables_not_only_the_parameters():
    maps = [layouts.landmark_map('mirror', seed=s) for s in range(5)]
    assert all(not np.array_equal(maps[i], maps[j]) for i in range(5) for j in range(i))
    assert not np.array_equal(W(family='mirror', seed=0).channels['vision'].mean(),
                              W(family='mirror', seed=1).channels['vision'].mean())


def test_bad_parameters_are_rejected():
    with pytest.raises(ValueError):
        layouts.make('nowhere')
    with pytest.raises(TypeError):
        layouts.make('arena', side=6)
    with pytest.raises(ValueError):
        layouts.make('rooms', mode='rotation', side=9)
    with pytest.raises(ValueError):
        layouts.make('rectangle', width=12, height=12)
    with pytest.raises(ValueError):
        layouts.make('rooms_contrast', contrast=2.5)
    with pytest.raises(ValueError):
        layouts.make('rooms_contrast', contrast=200)      # plain floor + 200 is above 255


# ---------------------------------------------------------------- 3. symmetry audit
@pytest.mark.parametrize('kw, name, reflection', GLOBAL, ids=ident)
def test_global_twin_map_commutes_with_every_action(kw, name, reflection):
    w = W(**kw)
    g = generator(w.latents[name])
    assert commute_failures(w, g, reflection) == []
    if reflection:                                    # the rule is not the plain one
        assert commute_failures(w, g, False) != []
    C = w.action_channels['speed'].C                  # the efference copy of the mapped action
    assert np.array_equal(C[[1, 0, 2, 3] if reflection else [0, 1, 2, 3]], C)


@pytest.mark.parametrize('kw, name, reflection', GLOBAL, ids=ident)
def test_global_twin_views(kw, name, reflection):
    w = W(**kw)
    g, v = generator(w.latents[name]), views(w)
    if reflection:                                    # detectable: twin views are mirror images
        assert np.array_equal(v[g], v[:, :, ::-1])
        differ = (v[g] != v).any((1, 2, 3))
        assert differ.any()
        print(f'{ident(kw)} {name}: {int(differ.sum())} of {w.N} views differ from the twin view')
        width, height = w.pose[:, 0].max(), w.pose[:, 1].max()
        fixed = g == np.arange(w.N)                   # an axis cell facing N or S (odd width only)
        assert fixed.sum() == (2 * height if width % 2 else 0)
        assert (w.latents[name].values == ('left', 'right', 'axis')) == bool(width % 2)
        assert np.array_equal(w.latents[name].label == 2, fixed)
    else:                                             # undetectable by vision
        assert np.array_equal(v[g], v)
        assert not (g == np.arange(w.N)).any()


@pytest.mark.parametrize('hd', layouts.HD)
@pytest.mark.parametrize('noise', [0.0, 0.1])
def test_global_twin_head_direction(hd, noise):
    """Where the head-direction signal can and cannot tell twins apart."""
    for kw, name, reflection in GLOBAL:
        w = W(**{**kw, 'hd': hd, 'hd_noise': noise})
        g, P, h = generator(w.latents[name]), w.channels['hd'].mean(), w.pose[:, 2]
        differ = (P[g] != P).any(1)
        if name == 'half_turn':                       # h -> h + 2
            assert differ.all() if hd in ('full', 'parity') else not differ.any()
        elif name == 'quarter_turn':                  # h -> h + 1 or h - 1
            assert {'full': differ.all(), 'axis': differ.all(), 'const': not differ.any(),
                    'parity': differ.sum() == w.N // 2}[hd]
        else:                                         # E and W swap, N and S stay
            assert np.array_equal(differ, (h % 2 == 0) & (hd in ('full', 'parity')))


@pytest.mark.parametrize('kw', ROOMS, ids=ident)
def test_room_twin_map(kw):
    w = W(**kw)
    lat, nxt, v = w.latents['room'], w.deterministic_next(), views(w)
    g, inroom = generator(lat), lat.label < 2
    assert lat.values == ('A', 'B', 'neither')
    assert np.array_equal(lat.label[g[inroom]], 1 - lat.label[inroom])
    assert np.array_equal(g[~inroom], np.flatnonzero(~inroom))
    assert inroom.sum() == 2 * 4 * w.params['side'] ** 2
    # the twin map is a symmetry of the rooms, not of the corridor: it must fail exactly where a
    # forward step crosses a door, one way or the other, and nowhere else
    fails = commute_failures(w, g)
    print(f'{ident(kw)}: the room twin map fails to commute at {len(fails)} (action, state) pairs')
    assert len(fails) == 4
    assert all(a == 2 and inroom[s] != inroom[nxt[a, s]] for a, s in fails)
    C = w.action_channels['speed'].C
    assert C.shape == (4, 2) and np.array_equal(C[:, 1], [0, 0, 1, 0])
    # vision cannot tell the rooms apart from inside them
    assert np.array_equal(v[g[inroom]], v[inroom])
    assert 'room' not in w.channels['vision'].depends_on          # VISION_DEPENDS pins the tuple
    for hd in layouts.HD:
        P = W(**{**kw, 'hd': hd}).channels['hd'].mean()
        differ = (P[g] != P).any(1)
        assert not differ[~inroom].any()
        if w.params.get('mode') == 'rotation' and hd in ('full', 'parity'):
            assert differ[inroom].all()               # the compass turns with the room
        else:
            assert not differ.any()


def test_room_tint_separates_every_room_twin():
    w0, w = W(family='rooms', side=6), W(family='rooms', side=6, tint_b=0.02)
    lat = w.latents['room']
    g, m0, m = generator(lat), w0.channels['vision'].mean(), w.channels['vision'].mean()
    assert np.array_equal(m[lat.label == 1], m0[lat.label == 1] + 0.02)
    assert np.array_equal(m[lat.label != 1], m0[lat.label != 1])
    assert (m[g] != m).all(1)[lat.label < 2].all()
    assert w.channels['vision'].depends_on == ('pose', 'room', 'side')


def side_cells(kw):
    """(cells of side A, cells of side B, junction column, the two door cells) from the geometry,
    cells as (row, col). A side is a room, its door and its 7-cell arm, the last cell of which is
    the junction cell."""
    s = kw['side']
    if kw['family'] == 'rooms_contrast':
        geo = layouts.contrast_geometry(s)
        ra, rb, da, db, col = (geo['room_a'], geo['room_b'], geo['door_a'], geo['door_b'],
                               geo['junction_a'][1])
    else:
        _, ra, rb, da, db = worlds.cells(s)
        col = worlds.geometry(s)['junction']
    return (ra | {(da[0], c) for c in range(da[1], col + 1)},
            rb | {(db[0], c) for c in range(db[1], col + 1)}, col, {da, db})


# (world, forward steps where the twin map fails to commute, states whose view differs from the twin's)
SIDES = (
    (dict(family='rooms', mode='translation', side=6), 6, 32),
    (dict(family='rooms', mode='translation', side=9), 6, 32),
    (dict(family='rooms', mode='translation', side=6, tint_b=0.02), 6, 320),
    (dict(family='rooms_contrast', side=6, contrast=0), 8, 0),
    (dict(family='rooms_contrast', side=6, contrast=20), 8, 24),
)


@pytest.mark.parametrize('kw, n_fail, n_differ', SIDES, ids=ident)
def test_side_twin_map(kw, n_fail, n_differ):
    w = W(**kw)
    lat, room, nxt = w.latents['side'], w.latents['room'], w.deterministic_next()
    g, dom, s, v = generator(lat), lat.label < 2, w.params['side'], w.channels['vision'].mean()
    cells_a, cells_b, col, doors = side_cells(kw)
    cell = [(int(r), int(c)) for c, r, _ in w.pose]
    shift = worlds.geometry(s)['shift']
    # the registry entry: labels from the geometry, twin = the translate, the link a singleton
    assert (lat.values, lat.dynamics) == (('A', 'B', 'neither'), 'function_of_pose')
    assert lat.label.tolist() == [0 if x in cells_a else 1 if x in cells_b else 2 for x in cell]
    assert dom.sum() == 2 * 4 * (s * s + 1 + worlds.ARM)
    assert np.array_equal(w.pose[g], w.pose + np.outer(np.array([shift, -shift, 0])[lat.label], (0, 1, 0)))
    assert np.array_equal(lat.label[g[dom]], 1 - lat.label[dom])
    inroom = room.label < 2                                      # `room` is the restriction of `side`
    assert np.array_equal(lat.label[inroom], room.label[inroom])
    assert np.array_equal(g[inroom], generator(room)[inroom])
    if kw['family'] == 'rooms_contrast':
        assert np.array_equal(np.where(dom, g, -1), layouts.contrast_twin(w))
    # the twin map is a symmetry of the two sides, not of the link: it fails to commute exactly at
    # a forward step that crosses the boundary with the link, taken by the state or by its twin
    fails = commute_failures(w, g)
    crosses = dom != dom[nxt[2]]
    assert set(fails) == {(2, int(i)) for i in np.flatnonzero(crosses | crosses[g])}
    junction = np.array([x[1] == col and dom[i] for i, x in enumerate(cell)])
    onto = ~dom & junction[nxt[2]]                               # a link state that steps onto a junction cell
    assert set(fails) == {(2, int(i)) for i in np.flatnonzero((junction & (w.pose[:, 2] % 2 == 1)) | onto)}
    assert len(fails) == n_fail and junction.sum() == 8 and onto.sum() == n_fail - 4
    # where twin views differ: inside a room with the tint only, and never on a door cell
    differ = (v[g] != v).any(1)
    where = sorted({(int(c), int(r)) for c, r, _ in w.pose[differ & (lat.label == 0)]})
    print(f'{ident(kw)}: the side twin map fails to commute at {len(fails)} (action, state) pairs, all '
          f'forward: {sorted(tuple(int(x) for x in w.pose[i]) for _, i in fails)}; {int(differ.sum())} of '
          f'{int(dom.sum())} twin states differ in view; side-A cells (col, row) where they do: {where}')
    assert differ.sum() == n_differ and not differ[~dom].any()
    door = np.array([x in doors for x in cell])
    assert door.sum() == 8 and not differ[door].any()
    assert differ[inroom].all() if w.params.get('tint_b') else not differ[inroom].any()
    if kw['family'] == 'rooms':                                  # the link is seen from the arm and the junction
        assert differ[junction].all() and differ[dom & ~inroom].sum() == 32
    else:                                                        # the mark is not seen from its own cell
        assert not differ[junction].any()
    assert ('side' in w.channels['vision'].depends_on) == (n_differ > 0)
    for hd in layouts.HD:                                        # a translation keeps the heading
        P = W(**{**kw, 'hd': hd}).channels['hd'].mean()
        assert not (P[g] != P).any()


def test_rotated_rooms_have_no_side_latent():
    assert 'side' not in W(family='rooms', mode='rotation', side=6).latents


def test_side_latent_pays_where_the_room_latent_cannot():
    """rooms (translation, side 6), 300 random-walk paths of 200 steps, seed 0. The views that
    depend on the room are seen from the arm, where `room` is 'neither': `room` has no payoff
    onset and no precision, `side` has both."""
    w = W(family='rooms', mode='translation', side=6)
    st, ac = w.sample_paths(RandomWalk(), 300, 200, seed=0)
    res = oracle.run(w, PAPER_ACTION_PROBS[:4], st, w.observe(st, ac, seed=0), latents=['side', 'room'])
    side, room = (oracle.summary(w, res, name) for name in ('side', 'room'))
    for name, q in (('side', side), ('room', room)):
        print(f'{name}: bound {q["bound"]}; value {q["value"]}; delay {q["delay"]}; '
              f'vision precision {q["precision"]["vision"]}; hd precision {q["precision"]["hd"]}')
    assert side['bound']['n'] == 300 * 201
    for which in ('discriminating', 'moved'):
        d = side['delay'][which]
        assert d['n_onsets'] > 0 and d['n'] > 0 and np.isfinite(d['median'])
    vis = side['precision']['vision']
    assert vis['n_pairs'] == 176 and vis['frac_positive'] > 0 and vis['max'] > 0
    assert side['precision']['hd']['frac_positive'] == 0
    # `room` as before the `side` latent was added: no payoff, no onset, no precision
    assert res['room']['value'][1].max() < 1e-12
    assert all(room['delay'][which]['n_onsets'] == 0 for which in ('discriminating', 'moved'))
    assert all(c['frac_positive'] == 0 for c in room['precision'].values())


def test_hd_noise_rule():
    """With probability p the heading turns by +90 or -90 degrees, each p / 2, then the class."""
    p = 0.2
    h = W(family='arena').pose[:, 2]
    full = W(family='arena', hd='full', hd_noise=p).channels['hd'].mean()
    want = np.zeros((len(h), 4))
    for turn, wgt in ((0, 1 - p), (1, p / 2), (3, p / 2)):
        want[np.arange(len(h)), (h + turn) % 4] += wgt
    assert np.array_equal(full, want)
    axis = W(family='arena', hd='axis', hd_noise=p).channels['hd'].mean()
    assert axis.shape == (len(h), 2)
    assert np.allclose(axis[np.arange(len(h)), h % 2], 1 - p, atol=1e-15)
    parity = W(family='arena', hd='parity', hd_noise=p).channels['hd'].mean()
    assert np.allclose(parity[np.arange(len(h)), h // 2], 1 - p / 2, atol=1e-15)
    const = W(family='arena', hd='const', hd_noise=p).channels['hd'].mean()
    assert np.array_equal(const, np.ones((len(h), 1)))
    clean = W(family='arena', hd='parity').channels['hd'].mean()
    assert np.array_equal(clean.argmax(1), ce.hd_class('flip', h))
    assert set(np.unique(clean)) == {0.0, 1.0}


# (harmonic signal, the symbol signal with the same information, heading bound in the s4 arena,
#  fraction of same-cell heading pairs the signal separates)
HARMONICS = (('harmonic1', 'full', 1.0, 1.0), ('harmonic2', 'axis', 0.5, 4 / 6), ('harmonic4', 'const', 0.25, 0.0))


def test_harmonic_table_is_exact():
    h = np.arange(4)
    assert layouts.harmonic_table(h, 1).tolist() == [[1, 0], [0, 1], [-1, 0], [0, -1]]
    assert layouts.harmonic_table(h, 2).tolist() == [[1, 0], [-1, 0], [1, 0], [-1, 0]]
    assert layouts.harmonic_table(h, 4).tolist() == [[1, 0]] * 4
    for n in (1, 2, 4):                              # the values of cos and sin, without their rounding
        want = np.stack([np.cos(n * h * np.pi / 2), np.sin(n * h * np.pi / 2)], 1)
        assert np.abs(layouts.harmonic_table(h, n) - want).max() < 1e-15
    assert layouts.HARMONIC == {'harmonic1': 1, 'harmonic2': 2, 'harmonic4': 4}
    assert not set(layouts.HARMONIC) & set(layouts.HD)


@pytest.mark.parametrize('harmonic, symbol, bound, separated', HARMONICS)
def test_harmonic_hd_carries_what_its_symbol_signal_carries(harmonic, symbol, bound, separated):
    """With four headings, n = 1 carries the heading, n = 2 the heading modulo 180 degrees and
    n = 4 nothing. Stated three ways: the signal separates the same pairs of headings as 'full',
    'axis' and 'const'; the d' between two headings at the same cell; and the ideal-observer
    bound on `heading` in the quarter-turn arena, where vision leaves the heading four-fold
    ambiguous (20 random-walk paths of 60 steps, seed 0): 1, 1/2 and 1/4, equal step by step to
    the bound under the symbol signal."""
    kw = dict(family='arena', symmetry='s4')
    a, b = W(**kw, hd=harmonic), W(**kw, hd=symbol)
    ch, h = a.channels['hd'], a.pose[:, 2]
    assert type(ch).__name__ == 'TableChannel' and ch.mean().shape == (a.N, 2) and ch.sigma == 0
    assert ch.depends_on == ('heading',) and not ch.predicted and a.channels['vision'].predicted
    assert np.array_equal(ch.mean(), layouts.harmonic_table(h, layouts.HARMONIC[harmonic]))
    i, j = np.triu_indices(4, 1)                     # the six pairs of headings, states 0..3 of one cell
    same = (ch.mean()[i] == ch.mean()[j]).all(1)
    assert np.array_equal(same, (b.channels['hd'].mean()[i] == b.channels['hd'].mean()[j]).all(1))
    assert np.array_equal(same, (layouts.HARMONIC[harmonic] * (j - i)) % 4 == 0)
    # d' between two headings: |difference of the two unit vectors| / sigma, infinite at sigma 0
    noisy = W(**kw, hd=harmonic, hd_sigma=0.5)
    assert noisy.params['hd_sigma'] == 0.5 and layouts.make(**noisy.params).spec_hash() == noisy.spec_hash()
    assert noisy.spec_hash() != a.spec_hash() and 'hd_sigma' not in a.params
    gap = np.linalg.norm(ch.mean()[i] - ch.mean()[j], axis=1)
    assert set(np.round(gap, 12)) <= {0.0, round(2 ** 0.5, 12), 2.0}
    assert np.allclose(noisy.channels['hd'].dprime(i, j), gap / 0.5, atol=1e-12)
    assert np.array_equal(ch.dprime(i, j), np.where(same, 0.0, np.inf))
    for world, top in ((a, np.inf), (noisy, 4.0)):
        p = oracle.precision(world, 'heading')['hd']
        assert p['n_pairs'] == 6 * a.N // 4 and p['frac_positive'] == pytest.approx(separated)
        assert p['max'] == (top if separated else 0.0)
    # the ideal-observer bound on the heading
    st, ac = a.sample_paths(RandomWalk(), 20, 60, seed=0)
    run = lambda w: oracle.run(w, PAPER_ACTION_PROBS[:4], st, w.observe(st, ac, seed=0),
                               latents=['heading'], ks=(1,))['heading']['bound']
    ra, rb, rn = run(a), run(b), run(noisy)
    assert ra.shape == (20, 61) and np.allclose(ra, rb, atol=1e-12) and np.allclose(ra, bound, atol=1e-9)
    print(f'{harmonic}: heading bound {ra.mean():.6f} (as {symbol}: {rb.mean():.6f}), n = {ra.size} steps; '
          f'with hd_sigma 0.5: {rn.mean():.4f}')
    if separated:                                    # noise costs information, the signal still carries some
        assert 0.25 < rn.mean() < bound
    else:
        assert np.allclose(rn, 0.25, atol=1e-9)
    obs = noisy.observe(st, ac, seed=0)['hd']
    assert obs.shape == (20, 61, 2) and abs((obs - noisy.channels['hd'].mean()[st]).std() - 0.5) < 0.03


def test_bad_hd_parameters_are_rejected():
    for bad in (dict(hd='harmonic3'), dict(hd='full', hd_sigma=0.1), dict(hd='harmonic1', hd_noise=0.1),
                dict(hd='harmonic1', hd_sigma=-0.1)):
        with pytest.raises(ValueError):
            layouts.make('arena', **bad)
    for kw in ONE_PER_FAMILY:                        # optional for every family, absent at its default
        w = layouts.make(**kw, hd_sigma=0.0)
        assert 'hd_sigma' not in w.params and w.spec_hash() == W(**kw).spec_hash()
        assert 'hd_sigma' in layouts.optional(kw['family'])
        assert layouts.make(**kw, hd='harmonic1', hd_sigma=0.25).params['hd_sigma'] == 0.25


@pytest.mark.parametrize('shape', ('linear', 'exponential'))
def test_staged_hd_sigma(shape):
    s0, s1, n = 2.0, 0.125, 1000
    sig = [layouts.staged_hd_sigma(t, s0, s1, n, shape) for t in range(0, 2001, 50)]
    assert sig[0] == s0 and sig[20] == pytest.approx(s1, abs=1e-15) and all(x == sig[20] for x in sig[20:])
    assert all(x > y for x, y in zip(sig[:20], sig[1:21]))                 # falls at every step to n_steps
    assert sig[10] == pytest.approx(dict(linear=(s0 + s1) / 2, exponential=(s0 * s1) ** 0.5)[shape])
    up = [layouts.staged_hd_sigma(t, s1, s0, n, shape) for t in range(0, 1001, 50)]
    assert up[0] == s1 and all(x < y for x, y in zip(up, up[1:]))          # a rising schedule is monotone too
    assert layouts.staged_hd_sigma(0, s0, s0, n, shape) == layouts.staged_hd_sigma(n, s0, s0, n, shape) == s0
    for bad in (dict(step=-1), dict(n_steps=0), dict(sigma0=-1.0), dict(shape='cosine')):
        with pytest.raises(ValueError):
            layouts.staged_hd_sigma(**{**dict(step=5, sigma0=s0, sigma1=s1, n_steps=n, shape=shape), **bad})
    if shape == 'exponential':
        with pytest.raises(ValueError):
            layouts.staged_hd_sigma(5, s0, 0.0, n, shape)
    else:
        assert layouts.staged_hd_sigma(n, s0, 0.0, n, shape) == 0.0
    # a world is built at one sigma, on the n = 1 harmonic
    w = layouts.make('arena', hd='harmonic1', hd_sigma=layouts.staged_hd_sigma(500, s0, s1, n, shape))
    assert w.channels['hd'].sigma == w.params['hd_sigma'] == sig[10]


# ---------------------------------------------------------------- 4. rooms_contrast
@pytest.mark.parametrize('side', [6, 9])
def test_rooms_contrast(side):
    w0 = W(family='rooms_contrast', side=side)
    geo = layouts.contrast_geometry(side)
    tw, v0, nxt = layouts.contrast_twin(w0), views(w0), w0.deterministic_next()
    dom = tw >= 0
    cell = [(int(r), int(c)) for c, r, _ in w0.pose]
    ja = np.array([i for i, x in enumerate(cell) if x == geo['junction_a']])
    jb = np.array([i for i, x in enumerate(cell) if x == geo['junction_b']])
    # the twin map covers every cell but the link and its stubs, and is an involution
    assert (~dom).sum() == 4 * (geo['shift'] - 1 + 2 * layouts.STUB)
    assert np.array_equal(tw[tw[dom]], np.flatnonzero(dom)) and np.array_equal(tw[ja], jb)
    assert dom[[i for i, x in enumerate(cell) if x[1] != geo['junction_a'][1]]].all()
    # contrast 0: equal junction views, no twin differs, and the map commutes with every action
    # that stays off the link
    assert len(ja) == 4 and np.array_equal(v0[ja], v0[jb])
    assert np.array_equal(v0[dom], v0[tw[dom]])
    for a in range(4):
        stay = dom & dom[nxt[a]]
        assert np.array_equal(tw[nxt[a, stay]], nxt[a, tw[stay]])
        assert (~stay[dom]).sum() == (4 if a == 2 else 0)        # forward from a junction, N or S
    # contrast c: a view changes only at the pixel that shows the marked tile, by exactly c
    counts, shows = {}, np.zeros(v0.shape, bool)
    for i, pose in enumerate(w0.pose):
        px = view_pixel(pose, geo['junction_a'])
        if px is not None and cell[i] != geo['junction_a']:
            shows[i, px[0], px[1], :] = True
    for c in CONTRASTS:
        w = W(family='rooms_contrast', side=side, contrast=c)
        v = views(w)
        assert np.array_equal(w.pose, w0.pose) and np.array_equal(w.deterministic_next(), nxt)
        assert np.array_equal(v - v0, c * shows)
        d = v[dom] - v[tw[dom]]
        assert np.array_equal(d, c * (shows[dom].astype(int) - shows[tw[dom]]))
        assert set(np.unique(np.abs(d))) == {0, c}
        differ = np.flatnonzero(dom)[(d != 0).any((1, 2, 3))]
        counts[c] = len(differ)
        assert (w.latents['room'].label[differ] == 2).all()       # none of them is inside a room
        assert not np.isin(differ, np.r_[ja, jb]).any()           # nor on a junction cell
    print(f'side {side}: states whose view differs from the twin view, per contrast: {counts}; '
          f'states that show the marked tile: {int(shows.any((1, 2, 3)).sum())}, '
          f'of which on the link: {int(shows.any((1, 2, 3))[~dom].sum())}')
    assert len(set(counts.values())) == 1 and counts[CONTRASTS[0]] == 24


def structural_horizon(w, max_k=40):
    """The smallest k for which some state on a side cell and its twin, after the same k
    actions, stand on states with different views; None when there is none up to max_k. This is
    read from the transition and view tables alone (no filter): it is the first k at which the
    k-step prediction can depend on `side` in a world with no mark."""
    tw, nxt, v = layouts.contrast_twin(w), w.deterministic_next(), w.channels['vision'].mean()
    a = np.flatnonzero(tw >= 0)
    pairs = np.unique(np.stack([a, tw[a]], 1), axis=0)
    for k in range(max_k + 1):
        if (v[pairs[:, 0]] != v[pairs[:, 1]]).any():
            return k
        pairs = np.unique(np.concatenate([nxt[act][pairs] for act in range(4)]), axis=0)
    return None


# (stub, link; link 0 is the default, side + 7 rows)
GEOMETRIES = ((0, 0), (3, 0), (5, 0), (6, 0), (7, 0), (9, 0), (12, 0), (17, 0), (7, 10), (9, 20), (22, 23))


@pytest.mark.parametrize('stub, link', GEOMETRIES)
def test_rooms_contrast_stub_and_link(stub, link):
    """side 6, contrast 0. `stub` and `link` change the junction column and the distance between
    the two sides, nothing inside a side; the twin map commutes with every action that keeps a
    state and its twin on the side cells; and the first step at which twin predictions differ is
    max(0, min(stub - 5, link - 6)): the dead-end wall is stub + 1 cells from its junction, the
    other junction's arm opening `link` cells, and the view is 6 cells deep."""
    side, rows = 6, link or 6 + worlds.ARM
    kw = {k: x for k, x, d in (('stub', stub, layouts.STUB), ('link', link, 0)) if x != d}
    w = W(family='rooms_contrast', side=side, **kw)
    assert set(w.params) & {'stub', 'link'} == set(kw)
    assert layouts.make(**w.params).spec_hash() == w.spec_hash()
    assert layouts.make('rooms_contrast', side=side, stub=stub, link=link).spec_hash() == w.spec_hash()
    assert (w.spec_hash() == W(family='rooms_contrast', side=side).spec_hash()) == (not kw)
    geo = layouts.contrast_geometry(side, stub, link)
    (ra, col), (rb, _) = geo['junction_a'], geo['junction_b']
    assert rb - ra == rows == geo['shift'] and geo['stub'] == stub
    cells = {(int(r), int(c)) for c, r, _ in w.pose}
    assert cells == geo['passable'] and min(r for r, _ in cells) >= 1
    assert {r for r, c in cells if c == col} == set(range(ra - stub, rb + stub + 1))
    # a side keeps its shape: the cells off the junction column are those of the default world,
    # moved by the junction's displacement
    ref = layouts.contrast_geometry(side)
    for j, jref in ((geo['junction_a'], ref['junction_a']), (geo['junction_b'], ref['junction_b'])):
        near = lambda g, jn: {(r - jn[0], c) for r, c in g['passable'] if c != col and abs(r - jn[0]) <= side}
        assert near(geo, j) == near(ref, jref)
    tw, nxt, v = layouts.contrast_twin(w), w.deterministic_next(), views(w)
    dom = tw >= 0
    assert dom.sum() == 2 * 4 * (side * side + 1 + worlds.ARM) and (~dom).sum() == 4 * (rows - 1 + 2 * stub)
    assert np.array_equal(tw[tw[dom]], np.flatnonzero(dom))
    assert np.array_equal(np.abs(w.pose[tw[dom]] - w.pose[dom]), np.tile((0, rows, 0), (dom.sum(), 1)))
    lat = w.latents['side']
    assert np.array_equal(np.where(lat.label < 2, generator(lat), -1), tw)
    one_sided = 0
    for a in range(4):
        stay = dom & dom[nxt[a]]
        both = stay.copy()
        both[dom] &= stay[tw[dom]]
        assert np.array_equal(tw[nxt[a, both]], nxt[a, tw[both]])
        one_sided += int((stay & ~both).sum())
    # with no stub a junction is a corner: one twin walks into the wall, the other onto the link
    assert one_sided == (2 if stub == 0 else 0)
    differ = (v[dom] != v[tw[dom]]).any((1, 2, 3))
    assert differ.any() == (stub < 6) == ('side' in w.channels['vision'].depends_on)
    assert not layouts.varies(w.channels['vision'].mean(), w.latents['room'].base)
    want = max(0, min(stub - 5, rows - 6))
    assert structural_horizon(w) == want
    print(f'stub {stub}, link {rows}: N = {w.N}, twin predictions first differ at step {want}')


def test_corrected_geometry_has_no_structural_value_within_16_steps():
    assert layouts.CORRECTED == dict(stub=22, link=23)
    w = W(family='rooms_contrast', side=6, **layouts.CORRECTED)
    assert w.N == 616 and structural_horizon(w) == 17
    assert structural_horizon(W(family='rooms_contrast', side=6)) == 2
    for bad in (dict(stub=-1), dict(link=6), dict(stub=1.5), dict(link=-3)):
        with pytest.raises(ValueError):
            layouts.make('rooms_contrast', **bad)
    with pytest.raises(TypeError):
        layouts.make('rooms', stub=3)


@pytest.mark.parametrize('n', (1, 2, 4, 8))
def test_payoff_cells_mark_the_first_n_cells_of_the_order(n):
    """Corrected geometry, contrast 80: every one of the first n cells of PAYOFF_ORDER is seen
    brighter by 80 from some state, and no pixel that shows another cell changes."""
    kw = dict(family='rooms_contrast', side=6, **layouts.CORRECTED)
    w0, w = W(**kw), W(**kw, contrast=80, payoff_cells=n)
    (r, c) = layouts.contrast_geometry(6, **layouts.CORRECTED)['junction_a']
    marks = [(r + dr, c + dc) for dr, dc in layouts.PAYOFF_ORDER[:n]]
    assert marks[:2] == [(r, c - 1), (r, c)][:n] and len(set(marks)) == n
    assert all(abs(dr) == (k + 1) // 2 and dc == 0 for k, (dr, dc) in enumerate(layouts.PAYOFF_ORDER[2:], 1))
    v, v0 = views(w), views(w0)
    allowed = np.zeros(v.shape[:3], bool)
    for m in marks:
        px = [(i, *p) for i, p in enumerate(view_pixel(pose, m) for pose in w0.pose) if p is not None]
        i, y, x = np.array(px).T
        allowed[i, y, x] = True
        assert (v[i, y, x] != v0[i, y, x]).any()
    assert set(np.unique(v - v0)) == {0, 80}
    assert not ((v != v0).any(3) & ~allowed).any()


# ---------------------------------------------------------------- 5. depends_on audit
@pytest.mark.parametrize('kw, declared', VISION_DEPENDS, ids=ident)
def test_vision_depends_on_is_truthful(kw, declared):
    """vision depends on pose; a symmetry latent is named exactly when some twin states differ
    in view, so an unnamed one means the view is constant within every `base` class."""
    w = W(**kw)
    ch = w.channels['vision']
    assert ch.depends_on == declared
    for name, lat in w.latents.items():
        if name in ('position', 'heading'):           # 'pose' stands for both
            continue
        bad = class_violations(ch.mean(), lat.base)
        assert (name in ch.depends_on) == (len(bad) > 0), (name, len(bad))


@pytest.mark.parametrize('hd', layouts.HD)
def test_hd_depends_on_heading_only(hd):
    for kw, _ in VISION_DEPENDS:
        w = W(**{**kw, 'hd': hd, 'hd_noise': 0.1})
        ch, heading = w.channels['hd'], w.latents['heading'].label
        assert ch.depends_on == ('heading',)
        assert len(class_violations(ch.mean(), w.latents['position'].base)) == 0
        for name, lat in w.latents.items():
            if name != 'heading':                     # twins differ in hd only through heading
                assert len(class_violations(ch.mean(), lat.base, agree=[heading])) == 0, name


# ---------------------------------------------------------------- 6. landmark symmetries
def square_group(m):
    return {'identity': m, 'quarter': np.rot90(m), 'half': np.rot90(m, 2),
            'three_quarter': np.rot90(m, 3), 'left_right': np.fliplr(m), 'up_down': np.flipud(m),
            'diagonal': m.T, 'anti_diagonal': np.rot90(m, 2).T}


@pytest.mark.parametrize('size, seed', [(18, s) for s in range(5)] + [(7, 1), (12, 0)])
def test_mirror_landmarks_have_one_reflection_and_no_other_symmetry(size, seed):
    m = layouts.landmark_map('mirror', size=size, seed=seed)
    assert m.shape == (size, size) and m.min() == 0 and (m > 0).sum() >= 8
    kept = {k for k, v in square_group(m).items() if np.array_equal(v, m)}
    assert kept == {'identity', 'left_right'}
    if size % 2:
        assert not m[:, size // 2].any()              # the axis column is plain


@pytest.mark.parametrize('width, height', [(18, 12), (9, 7), (12, 18)])
def test_rectangle_landmarks_have_all_four_symmetries(width, height):
    m = layouts.landmark_map('rectangle', width=width, height=height)
    assert m.shape == (height, width) and m.min() == 0 and len(np.unique(m)) == 3
    for image in (m, np.rot90(m, 2), np.fliplr(m), np.flipud(m)):
        assert np.array_equal(image, m)
    assert layouts.symmetries(m) == {'identity', 'half_turn', 'left_right', 'up_down'}


# ---------------------------------------------------------------- 7. absent and landmark-corrected heading
WALK4 = tuple(PAPER_ACTION_PROBS[:4])                 # left, right, forward, stop


def e_marginal(w, steps):
    """(steps + 1, 4): the distribution of `hd_error` after t steps of the random walk, from the
    world's own chain."""
    P, p, out = w.policy_matrix(np.array(WALK4)).T.tocsr(), w.start.copy(), []
    for _ in range(steps + 1):
        out.append(np.bincount(w.latents['hd_error'].label, weights=p, minlength=4))
        p = P @ p
    return np.array(out)


def test_absent_hd_has_no_channel_and_the_bound_of_const():
    """'absent' drops the channel; the ideal observer then knows what it knows under 'const'
    (0 bits from the signal): equal bounds step by step on 20 paths of 60 steps."""
    kw = dict(family='arena', symmetry='s4')
    a, c = W(**kw, hd='absent'), W(**kw, hd='const')
    assert set(a.channels) == {'vision'} and set(c.channels) == {'vision', 'hd'}
    assert np.array_equal(a.pose, c.pose) and a.spec_hash() != c.spec_hash()
    assert layouts.make(**a.params).spec_hash() == a.spec_hash()
    st, ac = a.sample_paths(RandomWalk(), 20, 60, seed=0)
    run = lambda w: oracle.run(w, WALK4, st, w.observe(st, ac, seed=0), latents=['quarter_turn', 'heading'],
                               ks=(1,))
    ra, rc = run(a), run(c)
    for name in ('quarter_turn', 'heading'):
        assert np.allclose(ra[name]['bound'], rc[name]['bound'], atol=1e-12)
    print(f"absent: quarter_turn bound {ra['quarter_turn']['bound'].mean():.6f}, const "
          f"{rc['quarter_turn']['bound'].mean():.6f}, n = {ra['quarter_turn']['bound'].size} steps")
    assert np.allclose(ra['quarter_turn']['bound'], 0.25, atol=1e-9)
    for bad in (dict(hd='absent', hd_noise=0.1), dict(hd='absent', hd_sigma=0.1)):
        with pytest.raises(ValueError):
            layouts.make('arena', **bad)


@pytest.mark.parametrize('symmetry', ['s1', 's2', 's4'])
def test_landmark_corrected_hd_chain(symmetry):
    """The lifted chain: 4 errors per layout state, the layout's chain when the error is summed
    out, the start at error 0, the reading (h + e) mod 4, and the error moving only on a turn
    or by a correction to a heading the new view allows."""
    drift = 0.1
    base, w = W(family='arena', symmetry=symmetry), W(family='arena', symmetry=symmetry,
                                                       hd='landmark_corrected', hd_drift=drift)
    N = base.N
    assert w.N == 4 * N and not w.legacy_start and w.params['hd_drift'] == drift
    assert layouts.make(**w.params).spec_hash() == w.spec_hash()
    e, h = w.latents['hd_error'].label, w.latents['heading'].label
    s = np.repeat(np.arange(N), 4)
    assert np.array_equal(e, np.tile(np.arange(4), N)) and np.array_equal(w.pose, base.pose[s])
    assert np.array_equal(w.channels['hd'].mean(), np.eye(4)[(h + e) % 4])
    proj = sp.csr_matrix((np.ones(w.N), (np.arange(w.N), s)), shape=(w.N, N))
    for Tb, Tw in zip(base.transition, w.transition):
        assert abs(Tw @ proj - proj @ Tb).max() < 1e-12
    assert np.array_equal(proj.T @ w.start, base.start) and (w.start[e > 0] == 0).all()
    # twins of every lifted latent share the error
    for name in ('position', 'heading', *(k for k in ('half_turn', 'quarter_turn') if k in w.latents)):
        b = w.latents[name].base
        assert len(class_violations(e[:, None].astype(float), b)) == 0
    # where the error can move: a turn, or a correction on arrival at a view that allows fewer headings
    vid = np.unique(base.channels['vision'].mean(), axis=0, return_inverse=True)[1].ravel()
    allowed = np.zeros((vid.max() + 1, 4), bool)
    allowed[vid, base.pose[:, 2]] = True
    n_allowed = allowed.sum(1)[vid]
    for a, name in enumerate(base.actions):
        T = w.transition[a].tocoo()
        moved = e[T.row] != e[T.col]
        if name in ('forward', 'stop'):
            assert (n_allowed[s[T.col[moved]]] < 4).all()
    print(f'{symmetry}: states whose view allows 1, 2, 3, 4 headings: '
          f'{[int((n_allowed == k).sum()) for k in (1, 2, 3, 4)]} of {N}')
    if symmetry == 's4':                     # no view tells a quarter turn apart: no correction
        assert (n_allowed == 4).all()
    if symmetry == 's2':                     # the half-turn twin has the same view
        assert (n_allowed >= 2).all() and (n_allowed == 2).any()
    if symmetry == 's1':
        assert (n_allowed == 1).any()
    for bad in (dict(hd='landmark_corrected'), dict(hd='full', hd_drift=0.1),
                dict(hd='landmark_corrected', hd_drift=1.5), dict(hd='landmark_corrected', hd_drift=0.1, hd_noise=0.1)):
        with pytest.raises(ValueError):
            layouts.make('arena', **bad)
    with pytest.raises(ValueError):
        layouts.make('rooms', hd='landmark_corrected', hd_drift=0.1)


def test_landmark_corrected_error_is_a_random_walk_where_no_view_corrects_it():
    """Ground truth. In the fourfold arena no view corrects the reading, so the error is a walk
    on the four quarter turns with a step of +1 or -1, each with probability q = (p_left +
    p_right) drift / 2 per step: its distribution after t steps is the t-th power of that
    circulant matrix applied to e = 0. In the arena with no symmetry the views correct it, so
    the probability of error 0 stays above the walk's (positive control)."""
    drift, steps = 0.2, 120
    q = (WALK4[0] + WALK4[1]) * drift / 2
    K = np.roll(np.eye(4), 1, 1) * q + np.roll(np.eye(4), -1, 1) * q + np.eye(4) * (1 - 2 * q)
    want = np.array([np.linalg.matrix_power(K, t)[0] for t in range(steps + 1)])
    s4 = e_marginal(W(family='arena', symmetry='s4', hd='landmark_corrected', hd_drift=drift), steps)
    s1 = e_marginal(W(family='arena', symmetry='s1', hd='landmark_corrected', hd_drift=drift), steps)
    assert np.abs(s4 - want).max() < 1e-12
    print(f'P(e = 0) after {steps} steps: walk {want[-1, 0]:.4f}, fourfold arena {s4[-1, 0]:.4f}, '
          f'arena with no symmetry {s1[-1, 0]:.4f}')
    assert (s1[1:, 0] >= want[1:, 0] - 1e-12).all() and s1[-1, 0] > want[-1, 0] + 0.1


def test_the_ideal_observer_undoes_the_drift_of_the_landmark_corrected_heading():
    """Measured, not designed: the views reveal every turn (the reading after a left and a right
    turn differs) and the reading is noise-free, so the change of the reading minus the turn is
    the integration error, and the ideal observer tracks it. The bound on `quarter_turn` stays 1
    at every step in the fourfold arena, as under 'full', and the bound on `hd_error` is 1 in
    both arenas. The drift therefore costs a network something only if it cannot do this
    inference; it costs the oracle nothing. 20 paths of 200 steps, seed 0, drift 0.2."""
    rows = {}
    for sym in ('s4', 's1'):
        w = W(family='arena', symmetry=sym, hd='landmark_corrected', hd_drift=0.2)
        st, ac = w.sample_paths(RandomWalk(), 20, 200, seed=0)
        e = w.latents['hd_error'].label[st]
        lats = ['quarter_turn', 'hd_error'] if sym == 's4' else ['hd_error']
        r = oracle.run(w, WALK4, st, w.observe(st, ac, seed=0), latents=lats, ks=(1,))
        rows.update({(sym, k): r[k]['bound'] for k in lats})
        print(f'{sym}: steps with a nonzero error {int((e > 0).sum())} of {e.size}; bounds ' +
              ', '.join(f'{k} {r[k]["bound"].min():.12f} (min)' for k in lats))
        assert (e > 0).sum() > 0.5 * e.size if sym == 's4' else (e > 0).sum() > 0
    for b in rows.values():
        assert np.allclose(b, 1.0, atol=1e-9)
