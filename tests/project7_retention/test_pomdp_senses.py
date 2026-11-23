"""Senses with known emission models: touch, odour with a trace, noisy self-motion (pomdp/senses.py).

The toy world is a corridor with a room at each end and one alcove (y grows downward, as in MiniGrid):

    col   0 1 2 3 4 5 6
    row 0 A A . . . B B        A, B: rooms (odour 0, odour 1); '.': corridor
    row 1 # # # . # # #        (3, 1): alcove

Every expected touch value below was computed by hand from this drawing.
"""
from __future__ import annotations

import copy

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.stats import binom

from project5_symmetry.analysis import ceiling_exact as ce
from project7_retention import policies, worlds
from project7_retention.pomdp import layouts, oracle, senses
from project7_retention.pomdp.channels import CategoricalChannel, TableChannel, speed_bit
from project7_retention.pomdp.model import Latent, World

LEFT, RIGHT, FORWARD, STOP = 0, 1, 2, 3
CELLS = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (3, 1)]
MARKS = {(0, 0): 0, (1, 0): 0, (5, 0): 1, (6, 0): 1}

OPEN_EW = [(0, 1, 1), (1, 0, 0), (0, 1, 1), (1, 0, 0)]          # walls north and south only
CONTACT = {                                                     # cell -> heading E, S, W, N -> (ahead, left, right)
    (0, 0): [(0, 1, 1), (1, 0, 1), (1, 1, 1), (1, 1, 0)],
    (1, 0): OPEN_EW, (2, 0): OPEN_EW, (4, 0): OPEN_EW, (5, 0): OPEN_EW,
    (3, 0): [(0, 1, 0), (0, 0, 0), (0, 0, 1), (1, 0, 0)],
    (6, 0): [(1, 1, 1), (1, 1, 0), (0, 1, 1), (1, 0, 1)],
    (3, 1): [(1, 0, 1), (1, 1, 1), (1, 1, 0), (0, 1, 1)],
}
TEXTURE = {(3, 0): 0.5, (6, 0): 2.0}
SLOPE = {(2, 0): (1.0, 0.0), (3, 1): (0.5, -2.0), (4, 0): (0.0, -1.0)}   # (dcol, drow), uphill
SLOPE_EGO = {                                                   # cell -> heading E, S, W, N -> (along, to the right)
    (2, 0): [(1.0, 0.0), (0.0, -1.0), (-1.0, 0.0), (0.0, 1.0)],
    (3, 1): [(0.5, -2.0), (-2.0, -0.5), (-0.5, 2.0), (2.0, 0.5)],
    (4, 0): [(0.0, -1.0), (-1.0, 0.0), (0.0, 1.0), (1.0, 0.0)],
}


def grid_world(slip: float = 0.0) -> World:
    """The toy world. slip > 0 makes a forward step fail (the agent stays) with that probability."""
    states = [(c, r, h) for c, r in CELLS for h in range(4)]
    index = {s: i for i, s in enumerate(states)}
    N = len(states)
    nxt = np.empty((4, N), np.int64)
    for i, (c, r, h) in enumerate(states):
        dc, dr = policies.STEP[h]
        nxt[:, i] = (index[(c, r, (h - 1) % 4)], index[(c, r, (h + 1) % 4)],
                     index.get((c + dc, r + dr, h), i), i)
    rows = np.arange(N)
    transition = [sp.csr_matrix((np.ones(N), (rows, nxt[a])), shape=(N, N)) for a in range(4)]
    if slip:
        transition[FORWARD] = ((1 - slip) * transition[FORWARD] + slip * sp.identity(N)).tocsr()
    col = np.array([c for c, _, _ in states])
    row = np.array([r for _, r, _ in states])
    in_a, in_b = (col <= 1) & (row == 0), col >= 5
    room = Latent('room', ('A', 'B', 'corridor'), np.where(in_a, 0, np.where(in_b, 1, 2)),
                  np.array([index[(c - 5, r, h)] if c >= 5 else i for i, (c, r, h) in enumerate(states)]),
                  'changes_at_doorway')                          # twins: room-B cell (c, 0) and room-A cell (c - 5, 0)
    side = Latent('side', ('west', 'east', 'middle'), np.where(col < 3, 0, np.where(col > 3, 1, 2)),
                  np.array([index[(2, r, h)] if c == 4 else i for i, (c, r, h) in enumerate(states)]),
                  'function_of_pose')                            # twins: corridor cells (2, 0) and (4, 0)
    rng = np.random.default_rng(1)
    channels = {'view': TableChannel('view', rng.integers(0, 3, (N, 5)).astype(float), sigma=0.2),
                'bell': CategoricalChannel('bell', rng.dirichlet(np.ones(3), N))}
    return World('toy', dict(family='toy', slip=slip, seed=0), ('left', 'right', 'forward', 'stop'), transition,
                 np.full(N, 1.0 / N), np.array(states), latents={'room': room, 'side': side},
                 channels=channels, action_channels={'speed': speed_bit()})


@pytest.fixture(scope='module')
def toy():
    return grid_world()


@pytest.fixture(scope='module')
def paper():
    """The paper's twin-room world as a World, with the two rooms as odour marks."""
    w = ce.build_world(ce.make_world_env('translation'))
    N, rows = w['N'], np.arange(w['N'])
    world = World('paper', dict(family='translation'), ('left', 'right', 'forward', 'stop'),
                  [sp.csr_matrix((np.ones(N), (rows, w['nxt'][a])), shape=(N, N)) for a in range(4)],
                  np.full(N, 1.0 / N), w['states'], channels={'view': TableChannel('view', w['obs'] / 255.0)},
                  action_channels={'speed': speed_bit()}, legacy_start=True)
    marks = {(int(c), int(r)): int(k) for (c, r, _), k in zip(w['states'], ce.room_label(w)) if k < 2}
    return world, marks, w['nxt']


def state_at(world, pose):
    idx = np.flatnonzero((world.pose == pose).all(1))
    assert len(idx) == 1, pose
    return int(idx[0])


def walk(world, s, actions):
    rng = np.random.default_rng(0)
    out = [s]
    for a in actions:
        out.append(world.step(out[-1], a, rng))
    return np.array(out)


def in_binomial_interval(counts, n, p, level):
    """counts within the central `level` interval of Binomial(n, p); p = 0 or 1 must be exact."""
    with np.errstate(all='ignore'):
        lo, hi = binom.interval(level, n, p)
    lo, hi = (np.where(p == 0, 0, np.where(p == 1, n, x)) for x in (lo, hi))
    return (counts >= lo) & (counts <= hi)


def frequencies_match(channel, n_inputs, n, seed):
    """Per input (state or action), symbol counts over n samples lie in the binomial interval of the
    likelihood table. The level is 99.9% for the whole table: 1 - 0.001 / (number of cells)."""
    n_symbols = channel.mean().shape[1] if hasattr(channel, 'mean') else channel.C.shape[1]
    table = channel.likelihood(np.arange(n_symbols)).T
    assert table.shape == (n_inputs, n_symbols) and np.abs(table.sum(1) - 1).max() < 1e-12
    x = channel.sample(np.repeat(np.arange(n_inputs), n), np.random.default_rng(seed)).reshape(n_inputs, n)
    counts = np.stack([(x == m).sum(1) for m in range(n_symbols)], 1)
    return in_binomial_interval(counts, n, table, 1 - 1e-3 / table.size).all()


def projection(old, new, name='odour'):
    orig = new.latents[f'{name}_trace'].base
    return orig, sp.csr_matrix((np.ones(new.N), (np.arange(new.N), orig)), shape=(new.N, old.N))


# ---------------------------------------------------------------- 1. touch
def test_step_table_is_the_policies_table():
    assert all(senses.STEP[h] == policies.STEP[h] for h in range(4)) and len(senses.STEP) == 4


def test_touch_ground_truth(toy):
    ch = senses.touch(toy, texture=TEXTURE, slope=SLOPE)
    mean = ch.mean()
    assert (ch.name, ch.depends_on, ch.predicted, ch.sigma) == ('touch', ('pose',), True, 0.0)
    assert mean.shape == (toy.N, 6)
    for i, (c, r, h) in enumerate(toy.pose.tolist()):
        assert tuple(mean[i, :3]) == CONTACT[(c, r)][h], (c, r, h)
        assert mean[i, 3] == TEXTURE.get((c, r), 0.0), (c, r, h)
        assert tuple(mean[i, 4:]) == SLOPE_EGO.get((c, r), [(0.0, 0.0)] * 4)[h], (c, r, h)
    along = mean[:, 4].reshape(len(CELLS), 4)                    # the slope changes sign when the heading reverses
    right = mean[:, 5].reshape(len(CELLS), 4)
    assert np.array_equal(along[:, [2, 3]], -along[:, [0, 1]]) and np.array_equal(right[:, [2, 3]], -right[:, [0, 1]])
    assert along[CELLS.index((3, 1)), 0] == 0.5 and along[CELLS.index((3, 1)), 2] == -0.5
    blocked = toy.deterministic_next()[FORWARD] == np.arange(toy.N)
    assert np.array_equal(mean[:, 0] == 1.0, blocked)            # contact ahead is a blocked forward step


def test_touch_without_texture_or_slope_is_three_contact_bits(toy):
    mean = senses.touch(toy).mean()
    assert mean.shape == (toy.N, 3)
    same = [state_at(toy, (c, 0, 0)) for c in (1, 2, 4, 5)]      # four cells with walls north and south only
    for h in range(4):
        rows = mean[np.array(same) + h]
        assert (rows == rows[0]).all()
    assert not np.array_equal(mean[state_at(toy, (3, 0, 0))], mean[same[0]])   # the channel is not constant


def test_touch_reach(toy):
    one, two = senses.touch(toy).mean(), senses.touch(toy, reach=2).mean()
    for pose, ahead1, ahead2 in (((2, 0, 0), 0, 0), ((5, 0, 0), 0, 1), ((3, 0, 1), 0, 1), ((3, 0, 0), 0, 0),
                                 ((6, 0, 0), 1, 1)):
        s = state_at(toy, pose)
        assert (one[s, 0], two[s, 0]) == (ahead1, ahead2), pose
    with pytest.raises(ValueError):
        senses.touch(toy, reach=0)


def test_noise_free_touch_likelihood_is_the_indicator(toy):
    ch = senses.touch(toy, texture=TEXTURE, slope=SLOPE)
    mean = ch.mean()
    assert not (np.signbit(mean) & (mean == 0)).any()            # no -0.0: sigma = 0 matches observations by bytes
    like = ch.likelihood(ch.sample(np.arange(toy.N), np.random.default_rng(0)))
    assert np.array_equal(like, (mean[:, None, :] == mean[None, :, :]).all(-1).astype(float))


def test_touch_depends_on_pose_only(toy):
    new = senses.with_odour(toy, MARKS, trace_steps=3)
    assert new.N > toy.N
    mean = senses.touch(new, texture=TEXTURE, slope=SLOPE).mean()
    _, pose_id = np.unique(new.pose, axis=0, return_inverse=True)
    pose_id = pose_id.ravel()
    first = np.array([np.flatnonzero(pose_id == k)[0] for k in range(pose_id.max() + 1)])
    assert np.array_equal(mean, mean[first[pose_id]])


# ---------------------------------------------------------------- 2. odour trace
@pytest.mark.parametrize('trace', [1, 3, 5])
def test_odour_trace_lasts_exactly_trace_steps(toy, trace):
    new = senses.with_odour(toy, MARKS, trace_steps=trace)
    held, remaining = senses.held_odour(new)
    path = walk(new, state_at(new, (1, 0, 0)), [FORWARD] + [STOP] * (trace + 2))   # 1 step out, then trace + 2 more
    assert (new.pose[path[1:]] == (2, 0, 0)).all()
    assert held[path].tolist() == [0] + [0] * trace + [-1, -1, -1]
    assert remaining[path].tolist() == [0] + list(range(trace, 0, -1)) + [0, 0, 0]
    back = walk(new, path[-1], [LEFT, LEFT, FORWARD, LEFT, LEFT, FORWARD])     # re-enter room A, leave again
    assert tuple(new.pose[back[3]]) == (1, 0, 2) and tuple(new.pose[back[-1]]) == (2, 0, 0)
    assert held[back].tolist() == [-1, -1, -1, 0, 0, 0, 0]
    assert remaining[back].tolist() == [0, 0, 0, 0, 0, 0, trace]


def test_odour_reentry_resets_a_running_trace(toy):
    new = senses.with_odour(toy, MARKS, trace_steps=5)
    held, remaining = senses.held_odour(new)
    path = walk(new, state_at(new, (1, 0, 0)), [FORWARD, LEFT, LEFT, FORWARD, LEFT, LEFT, FORWARD])
    assert held[path].tolist() == [0] * 8
    assert remaining[path].tolist() == [0, 5, 4, 3, 0, 0, 0, 5]


def test_a_different_odour_switches_at_once(toy):
    new = senses.with_odour(toy, MARKS, trace_steps=3)
    held, remaining = senses.held_odour(new)
    path = walk(new, state_at(new, (1, 0, 0)), [FORWARD] * 5)     # A, three corridor cells, B, B
    assert [tuple(p) for p in new.pose[path, 0:1].tolist()] == [(c,) for c in (1, 2, 3, 4, 5, 6)]
    assert held[path].tolist() == [0, 0, 0, 0, 1, 1]
    assert remaining[path].tolist() == [0, 3, 2, 1, 0, 0]
    short = senses.with_odour(toy, MARKS, trace_steps=1)
    held, _ = senses.held_odour(short)
    assert held[walk(short, state_at(short, (1, 0, 0)), [FORWARD] * 4)].tolist() == [0, 0, -1, -1, 1]
    adjacent = senses.with_odour(toy, {(2, 0): 0, (3, 0): 1}, trace_steps=4)
    held, remaining = senses.held_odour(adjacent)
    path = walk(adjacent, state_at(adjacent, (2, 0, 0)), [FORWARD])
    assert held[path].tolist() == [0, 1] and remaining[path].tolist() == [0, 0]


def test_no_trace_keeps_the_state_count(toy):
    new = senses.with_odour(toy, MARKS, trace_steps=0)
    held, remaining = senses.held_odour(new)
    assert new.N == toy.N and not remaining.any()
    assert held[walk(new, state_at(new, (1, 0, 0)), [FORWARD])].tolist() == [0, -1]


def test_only_reachable_sensor_contents_are_kept(toy):
    """trace_steps = 1: the one extra content is 'left the room on this step', which needs the
    heading that leaves the room: (2, 0) facing east from A and (4, 0) facing west from B."""
    new = senses.with_odour(toy, MARKS, trace_steps=1)
    held, remaining = senses.held_odour(new)
    assert new.N == toy.N + 2 == 34
    extra = np.flatnonzero(remaining == 1)
    assert sorted(map(tuple, new.pose[extra].tolist())) == [(2, 0, 0), (4, 0, 2)]
    assert sorted(held[extra].tolist()) == [0, 1]


# ---------------------------------------------------------------- 3. odour statistics
def test_odour_sniff_rate_and_confusion(toy):
    p_sniff, confusion, n = 0.3, 0.1, 200_000
    new = senses.with_odour(toy, MARKS, p_sniff=p_sniff, confusion=confusion)
    ch = new.channels['odour']
    x = ch.sample(np.full(n, state_at(new, (0, 0, 0))), np.random.default_rng(0))   # room A: odour 0, 'none' = 2
    sniffed, wrong = int((x != 2).sum()), int((x == 1).sum())
    assert in_binomial_interval(sniffed, n, p_sniff, 0.999), sniffed / n
    assert in_binomial_interval(wrong, sniffed, confusion, 0.999), wrong / sniffed
    held, _ = senses.held_odour(new)
    nothing = np.flatnonzero(held < 0)
    assert (ch.sample(np.repeat(nothing, 200), np.random.default_rng(1)) == 2).all()


def test_odour_emission_table(toy):
    p, c = 0.4, 0.2
    three = senses.with_odour(toy, {(0, 0): 0, (3, 1): 1, (6, 0): 2}, p_sniff=p, confusion=c, trace_steps=2)
    P = three.channels['odour'].mean()
    held, _ = senses.held_odour(three)
    expect = {-1: [0, 0, 0, 1], 0: [p * (1 - c), p * c / 2, p * c / 2, 1 - p],
              1: [p * c / 2, p * (1 - c), p * c / 2, 1 - p], 2: [p * c / 2, p * c / 2, p * (1 - c), 1 - p]}
    assert sorted(set(held.tolist())) == [-1, 0, 1, 2]
    np.testing.assert_allclose(P, np.array([expect[k] for k in held.tolist()]), rtol=1e-12, atol=0)
    one = senses.with_odour(toy, {(0, 0): 0}, p_sniff=p, confusion=c)
    P, (held, _) = one.channels['odour'].mean(), senses.held_odour(one)
    np.testing.assert_allclose(P[held == 0], np.tile([p * (1 - c), 1 - p + p * c], ((held == 0).sum(), 1)), rtol=1e-12)
    assert np.array_equal(P[held < 0], np.tile([0.0, 1.0], ((held < 0).sum(), 1)))


def test_odour_depends_on_the_sensor_content_only(toy):
    new = senses.with_odour(toy, MARKS, trace_steps=3)
    ch, lat = new.channels['odour'], new.latents['odour_trace']
    assert ch.depends_on == ('odour_trace',) and lat.dynamics == 'sensor_memory'
    first = np.array([np.flatnonzero(lat.label == k)[0] for k in np.unique(lat.label)])
    lookup = np.full(lat.K, -1)
    lookup[np.unique(lat.label)] = first
    assert np.array_equal(ch.mean(), ch.mean()[lookup[lat.label]])
    assert not np.array_equal(ch.mean()[state_at(new, (0, 0, 0))], ch.mean()[state_at(new, (6, 0, 0))])


def test_no_marks_carry_no_information(toy):
    new = senses.with_odour(toy, {})
    ch = new.channels['odour']
    assert new.N == toy.N and ch.mean().shape == (toy.N, 1)
    like = ch.likelihood(ch.sample(np.arange(new.N), np.random.default_rng(0)))
    assert like.shape == (new.N, new.N) and np.ptp(like, axis=1).max() == 0
    assert all(abs(a - b).max() == 0 for a, b in zip(new.transition, toy.transition))
    assert np.array_equal(new.start, toy.start) and np.array_equal(new.pose, toy.pose)


# ---------------------------------------------------------------- 4. the augmentation preserves the process
def check_lift(old, new, marks, trace):
    orig, proj = projection(old, new)
    assert np.array_equal(np.unique(orig), np.arange(old.N))                 # every old state is kept
    assert old.N <= new.N <= old.N * (1 + (max(marks.values()) + 1) * (1 + trace))
    for To, Tn in zip(old.transition, new.transition):
        assert abs(Tn @ proj - proj @ To).max() == 0                         # summed over sensor contents
    assert np.array_equal(proj.T @ new.start, old.start)
    assert (senses.held_odour(new)[1][new.start > 0] == 0).all()             # no start state holds a trace
    assert np.array_equal(new.pose, old.pose[orig])
    assert set(new.channels) == set(old.channels) | {'odour'}
    for name, ch in old.channels.items():
        lifted = new.channels[name]
        assert type(lifted) is type(ch) and (lifted.depends_on, lifted.predicted) == (ch.depends_on, ch.predicted)
        assert np.array_equal(lifted.mean(), ch.mean()[orig])
        assert getattr(lifted, 'sigma', None) == getattr(ch, 'sigma', None)
    assert set(new.latents) == set(old.latents) | {'odour_trace'}
    for name, lat in old.latents.items():
        lifted = new.latents[name]
        assert np.array_equal(lifted.label, lat.label[orig])
        assert (lifted.values, lifted.dynamics) == (lat.values, lat.dynamics)
        pairs = np.unique(np.stack([lifted.base, lat.base[orig]], 1), axis=0)
        assert len(pairs) == len(np.unique(lifted.base))                     # a class never spans two old classes
    assert new.action_channels.keys() == old.action_channels.keys()
    assert new.actions == old.actions and new.name == old.name


@pytest.mark.parametrize('slip', [0.0, 0.2])
@pytest.mark.parametrize('trace', [0, 1, 5])
def test_augmentation_preserves_the_toy_process(slip, trace):
    old = grid_world(slip)
    old.channels['touch'] = senses.touch(old, texture=TEXTURE, slope=SLOPE, sigma=0.3)
    before = old.spec_hash()
    new = senses.with_odour(old, MARKS, trace_steps=trace)
    check_lift(old, new, MARKS, trace)
    assert old.spec_hash() == before and new.spec_hash() != before
    assert (new.deterministic_next() is None) == (slip > 0)
    assert np.array_equal(new.channels['touch'].mean(), senses.touch(new, texture=TEXTURE, slope=SLOPE).mean())
    assert new.params['odour'] == dict(marks=[[0, 0, 0], [1, 0, 0], [5, 0, 1], [6, 0, 1]], p_sniff=0.3,
                                       confusion=0.1, trace_steps=trace)
    assert 'odour' not in old.params and not new.legacy_start


def test_augmentation_preserves_the_paper_process(paper):
    old, marks, nxt = paper
    assert set(marks.values()) == {0, 1}
    new = senses.with_odour(old, marks, trace_steps=5)
    check_lift(old, new, marks, 5)
    assert new.N > old.N and not new.legacy_start
    assert senses.with_odour(old, marks, trace_steps=0).legacy_start      # same states, same order
    assert senses.with_odour(old, {}).legacy_start
    contact = senses.touch(old).mean()
    assert np.array_equal(contact[:, 0] == 1.0, nxt[FORWARD] == np.arange(old.N))


def test_twin_states_stay_twins(toy):
    new = senses.with_odour(toy, MARKS, trace_steps=3)
    held, remaining = senses.held_odour(new)
    room, side = new.latents['room'].base, new.latents['side'].base

    def at(pose, k, r):
        idx = np.flatnonzero((new.pose == pose).all(1) & (held == k) & (remaining == r))
        assert len(idx) == 1, (pose, k, r)
        return int(idx[0])

    for c in (0, 1):                                              # room twins hold different odours: still twins
        for h in range(4):
            assert room[at((c, 0, h), 0, 0)] == room[at((c + 5, 0, h), 1, 0)]
    assert (np.bincount(room) == 2).sum() == 8 and np.bincount(room).max() == 2
    for h in range(4):                                            # corridor twins with nothing held: still twins
        assert side[at((2, 0, h), -1, 0)] == side[at((4, 0, h), -1, 0)]
    # MARKS give `side` an own odour per value (west: 0, east: 1), so a trace maps through the twin
    assert side[at((2, 0, 3), 0, 2)] == side[at((4, 0, 3), 1, 2)]   # each side's own odour: twins
    assert side[at((2, 0, 2), 1, 1)] != side[at((4, 0, 2), 1, 1)]   # east's odour: own on one side only
    lone = at((4, 0, 2), 1, 3)                                    # (2, 0) cannot hold odour 0 facing west with 3 steps left
    assert not ((new.pose == (2, 0, 2)).all(1) & (held == 0) & (remaining == 3)).any()
    assert (side == side[lone]).sum() == 1
    assert side[at((2, 0, 0), 0, 3)] != side[at((4, 0, 0), -1, 0)]  # a trace and no trace do not correspond


def test_a_shared_odour_keeps_the_same_trace_rule(toy):
    """One odour in both rooms: no value of `side` or `room` has an own odour, so a trace is not
    mapped through the twin relation and the same trace on both sides corresponds."""
    same = {cell: 0 for cell in MARKS}
    assert senses._own_odours(toy.latents['side'].label, np.repeat([0, 0, -1, -1, -1, 0, 0, -1], 4), 3) is None
    assert senses._own_odours(toy.latents['side'].label, np.repeat([0, 0, -1, -1, -1, 1, 1, -1], 4), 3).tolist() \
        == [0, 1, -1]
    new = senses.with_odour(toy, same, trace_steps=3)
    held, remaining = senses.held_odour(new)
    side = new.latents['side'].base

    def at(pose, k, r):
        idx = np.flatnonzero((new.pose == pose).all(1) & (held == k) & (remaining == r))
        assert len(idx) == 1, (pose, k, r)
        return int(idx[0])

    assert side[at((2, 0, 2), 0, 1)] == side[at((4, 0, 2), 0, 1)]   # the same trace on both sides: twins
    assert side[at((2, 0, 3), 0, 2)] == side[at((4, 0, 3), 0, 2)]
    lone = at((4, 0, 2), 0, 3)                                    # (2, 0) cannot hold a trace facing west with 3 steps left
    assert not ((new.pose == (2, 0, 2)).all(1) & (remaining == 3)).any()
    assert (side == side[lone]).sum() == 1


@pytest.fixture(scope='module')
def scented():
    """The translated twin rooms (layouts 'rooms', side 6) with odour 0 on room A's cells and
    odour 1 on room B's, trace of 5 steps."""
    old = layouts.make('rooms', side=6)
    room = old.latents['room'].label
    marks = {(int(c), int(r)): int(k) for (c, r, _), k in zip(old.pose, room) if k < 2}
    return old, senses.with_odour(old, marks, trace_steps=5)


def test_a_trace_of_the_own_odour_maps_through_the_side_twin(scented):
    old, new = scented
    held, remaining = senses.held_odour(new)
    side, room = new.latents['side'], new.latents['room']
    shift = worlds.geometry(6)['shift']
    assert set(old.latents['side'].label[old.latents['room'].label == 0]) == {0}   # room A is on side A
    # a class of `side` holds at most two states: one on each side, the same pose up to the
    # translation, the same r, and each its own odour (A: 0, B: 1) or both nothing
    count = np.bincount(side.base)
    assert count.max() == 2
    a, b = np.argsort(side.base, kind='stable')[np.repeat(count == 2, count)].reshape(-1, 2).T
    a, b = np.where(side.label[a] == 0, a, b), np.where(side.label[a] == 0, b, a)
    assert (side.label[a] == 0).all() and (side.label[b] == 1).all()
    assert np.array_equal(new.pose[b], new.pose[a] + (0, shift, 0))
    assert np.array_equal(remaining[a], remaining[b])
    own = (held[a] == 0) & (held[b] == 1)
    assert (own | ((held[a] == -1) & (held[b] == -1))).all()
    assert (own & (remaining[a] > 0)).sum() > 0
    # a trace state of the own odour is paired with the twin pose holding the other own odour at
    # the same r when that state is reachable, and is a singleton when it is not
    key = {(*(int(x) for x in p), int(k), int(r)): i for i, (p, k, r) in enumerate(zip(new.pose, held, remaining))}
    trace = np.flatnonzero((side.label < 2) & (remaining > 0))
    assert np.array_equal(held[trace], side.label[trace])         # no foreign trace reaches a side in 5 steps
    paired = 0
    for i in trace:
        c, r, h = (int(x) for x in new.pose[i])
        j = key.get((c, r + (shift if held[i] == 0 else -shift), h, 1 - int(held[i]), int(remaining[i])))
        assert j is not None and side.base[i] == side.base[j]
        paired += 1
    print(f'side twin classes with two states: {len(a)}, of which traces of the own odour: '
          f'{int((own & (remaining[a] > 0)).sum())}; trace states on a side: {len(trace)}, all paired: {paired}')
    assert (np.bincount(room.base)[room.base[room.label < 2]] == 2).all()       # `room` keeps its pairs


def test_a_reset_of_side_erases_the_trace_of_the_own_odour(scented):
    """Belief on 'arm A, trace of odour A': after a reset of `side` the mass splits with 'arm B,
    trace of odour B'. A reset of `room` leaves it: the arm is outside both rooms."""
    old, new = scented
    held, remaining = senses.held_odour(new)

    def at(pose, k, r):
        idx = np.flatnonzero((new.pose == pose).all(1) & (held == k) & (remaining == r))
        assert len(idx) == 1, (pose, k, r)
        return int(idx[0])

    shift = worlds.geometry(6)['shift']
    for pose, r in (((15, 4, 0), 5), ((16, 4, 0), 4), ((17, 4, 1), 2), ((19, 4, 0), 1)):   # door A, then arm A
        sa, sb = at(pose, 0, r), at((pose[0], pose[1] + shift, pose[2]), 1, r)
        b = np.zeros((1, new.N))
        b[0, sa] = 1.0
        side, room = oracle._tables(new.latents['side']), oracle._tables(new.latents['room'])
        even = oracle._reset(b, side, np.ones(new.N))
        assert even[0, sa] == even[0, sb] == 0.5 and even.sum() == 1.0
        w = np.random.default_rng(0).random(new.N)
        split = oracle._reset(b, side, w)
        np.testing.assert_allclose(split[0, [sa, sb]], w[[sa, sb]] / w[[sa, sb]].sum(), rtol=1e-15)
        assert np.array_equal(oracle._reset(b, room, w), b)


def test_with_odour_rejects_bad_input(toy):
    with pytest.raises(ValueError):
        senses.with_odour(toy, {(9, 9): 0})
    with pytest.raises(ValueError):
        senses.with_odour(toy, MARKS, p_sniff=1.5)
    with pytest.raises(ValueError):
        senses.with_odour(senses.with_odour(toy, MARKS), MARKS)
    with pytest.raises(TypeError):
        senses.lift(speed_bit(), np.arange(4))
    twice = senses.with_odour(senses.with_odour(toy, MARKS, trace_steps=2), {(3, 1): 0}, trace_steps=2, name='musk')
    assert {'odour', 'musk'} <= set(twice.channels) and {'odour_trace', 'musk_trace'} <= set(twice.latents)


# ---------------------------------------------------------------- 5. sample and likelihood agree
def test_categorical_samples_match_the_likelihood(toy):
    new = senses.with_odour(toy, MARKS, p_sniff=0.3, confusion=0.1, trace_steps=3)
    assert frequencies_match(new.channels['odour'], new.N, 20_000, seed=0)
    assert frequencies_match(senses.degraded(new, 'odour', mix=0.3).channels['odour'], new.N, 20_000, seed=1)
    assert frequencies_match(senses.self_motion(eps=0.2), 4, 100_000, seed=2)
    assert frequencies_match(senses.noisy_speed_bit(flip=0.1), 4, 100_000, seed=3)
    assert frequencies_match(senses.self_motion(), 4, 1_000, seed=4)
    assert frequencies_match(senses.noisy_speed_bit(), 4, 1_000, seed=5)


def test_a_wrong_table_fails_the_frequency_check():
    ch = senses.self_motion(eps=0.2)
    wrong = senses.self_motion(eps=0.25)
    wrong.sample = ch.sample
    assert not frequencies_match(wrong, 4, 100_000, seed=2)


def test_touch_likelihood_ratio_is_the_gaussian_ratio(toy):
    sigma = 0.7
    ch = senses.touch(toy, texture=TEXTURE, slope=SLOPE, sigma=sigma)
    mean = ch.mean()
    obs = ch.sample(np.tile(np.arange(toy.N), 4), np.random.default_rng(0))
    assert obs.shape == (4 * toy.N, 6) and not np.array_equal(obs, mean[np.tile(np.arange(toy.N), 4)])
    like = ch.likelihood(obs)
    d2 = ((obs[:, None, :] - mean[None, :, :]) ** 2).sum(-1)
    analytic = np.exp(-(d2[:, :, None] - d2[:, None, :]) / (2 * sigma ** 2))
    assert like.min() > 0
    assert np.abs(like[:, :, None] / like[:, None, :] / analytic - 1).max() < 1e-9


# ---------------------------------------------------------------- 6. self-motion
def test_noise_free_self_motion_is_exact():
    ch = senses.self_motion(eps=0)
    assert ch.name == 'self_motion' and np.array_equal(ch.C, np.eye(4))
    actions = np.random.default_rng(0).integers(0, 4, 500)
    rng = np.random.default_rng(1)
    state = copy.deepcopy(rng.bit_generator.state)
    assert np.array_equal(ch.sample(actions, rng), actions) and rng.bit_generator.state == state
    bit = senses.noisy_speed_bit(flip=0)
    assert bit.name == 'speed' and np.array_equal(bit.C, speed_bit().C)
    assert np.array_equal(bit.sample(actions, rng), (actions == FORWARD).astype(np.int64))


def test_noisy_self_motion_confusion_matrix():
    for A, eps in ((4, 0.3), (3, 0.2), (7, 0.05)):
        C = senses.self_motion(n_actions=A, eps=eps).C
        assert np.abs(C.sum(1) - 1).max() < 1e-12
        np.testing.assert_allclose(C, (1 - eps) * np.eye(A) + eps / (A - 1) * (1 - np.eye(A)), rtol=1e-15, atol=0)
    C = senses.noisy_speed_bit(flip=0.1).C
    np.testing.assert_allclose(C, [[0.9, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.1]], rtol=1e-15, atol=0)
    assert np.abs(C.sum(1) - 1).max() < 1e-12
    assert np.array_equal(senses.noisy_speed_bit(flip=0.25, n_actions=5, forward=1).C[:, 1], [0.25, 0.75, 0.25, 0.25, 0.25])


# ---------------------------------------------------------------- 7. switching and degrading
def test_without_and_degraded_return_new_worlds(toy):
    world = senses.with_odour(toy, MARKS, trace_steps=2)
    before, params = world.spec_hash(), copy.deepcopy(world.params)
    outs = {
        'no view': senses.without(world, 'view'),
        'no odour': senses.without(world, 'odour'),
        'no speed': senses.without(world, 'speed'),
        'view sigma': senses.degraded(world, 'view', sigma=0.5),
        'bell mix': senses.degraded(world, 'bell', mix=0.2),
        'speed mix': senses.degraded(world, 'speed', mix=0.1),
    }
    assert world.spec_hash() == before and world.params == params
    assert set(world.channels) == {'view', 'bell', 'odour'} and set(world.action_channels) == {'speed'}
    assert world.channels['view'].sigma == 0.2
    hashes = [w.spec_hash() for w in outs.values()]
    assert before not in hashes and len(set(hashes)) == len(hashes)

    assert set(outs['no view'].channels) == {'bell', 'odour'} and outs['no view'].params['without'] == ['view']
    assert set(outs['no odour'].channels) == {'view', 'bell'} and outs['no odour'].N == world.N
    assert 'odour_trace' in outs['no odour'].latents               # the sensor state remains, unread
    assert outs['no speed'].action_channels == {} and set(outs['no speed'].channels) == set(world.channels)

    view = outs['view sigma'].channels['view']
    assert view.sigma == 0.5 and np.array_equal(view.mean(), world.channels['view'].mean())
    assert outs['view sigma'].params['degraded'] == [['view', {'sigma': 0.5}]]
    np.testing.assert_allclose(outs['bell mix'].channels['bell'].P, 0.8 * world.channels['bell'].P + 0.2 / 3, rtol=1e-14)
    np.testing.assert_allclose(outs['speed mix'].action_channels['speed'].C, 0.9 * speed_bit().C + 0.05, rtol=1e-14)
    both = senses.degraded(senses.without(outs['view sigma'], 'bell'), 'view', sigma=1.0)
    assert both.params['degraded'] == [['view', {'sigma': 0.5}], ['view', {'sigma': 1.0}]]
    assert both.params['without'] == ['bell'] and both.channels['view'].sigma == 1.0
    silent = senses.degraded(world, 'odour', mix=1.0).channels['odour']
    assert np.ptp(silent.likelihood(np.arange(3)), axis=1).max() < 1e-15   # mix = 1 carries no information

    with pytest.raises(KeyError):
        senses.without(world, 'nope')
    with pytest.raises(KeyError):
        senses.degraded(world, 'nope', sigma=1.0)
    with pytest.raises(TypeError):
        senses.degraded(world, 'view', mix=0.1)
    with pytest.raises(TypeError):
        senses.degraded(world, 'bell', sigma=0.1)
    with pytest.raises(ValueError):
        senses.degraded(world, 'bell', mix=1.5)
