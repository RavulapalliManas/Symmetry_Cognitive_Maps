"""The calibration tool (pomdp/calibrate.py) and the matched-information family (pomdp/matched.py).

1. `calibrate` recovers an analytic knob and refuses a target its bracket does not hold.
2. The worlds: one layout, one route per condition, the randomised destination, the event flags.
3. Controls: no route gives a bound of 0.5, the junction view alone gives 1.0, and a route with
   its one informative channel removed gives 0.5.
4. Matching: each route calibrated to an exit bound of 0.9, and the four quantities per route.

Sizes. The 'link' start, the default, uses 200 random-walk paths of 1,000 steps, seed 0, on the
default geometry, layouts.CORRECTED. The 'uniform' start, kept as a recorded failure, uses
N_PATHS = 400 paths of T_STEPS = 200 steps on the first geometry (stub 7, link 0).
Every printed number states its n.
"""
from __future__ import annotations

import functools

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import binom, norm

from project7_retention.policies import RandomWalk
from project7_retention.pomdp import layouts, matched, oracle, senses
from project7_retention.pomdp.calibrate import ACCEPT, WALK, calibrate, event_mean, exit_bound
from project7_retention.pomdp.channels import CategoricalChannel, TableChannel
from project7_retention.pomdp.model import Latent, World

LEFT, RIGHT, FORWARD, STOP = 0, 1, 2, 3
N_PATHS, T_STEPS = 400, 200
LINK = dict(start='link', n=200, T=1000)
FIRST = {k: layouts.OPTIONAL['rooms_contrast'][k] for k in ('stub', 'link')}   # the first geometry: stub 7, link 0
UNIFORM = dict(start='uniform', n=N_PATHS, T=T_STEPS, **FIRST)
GEO = layouts.contrast_geometry(6, **layouts.CORRECTED)                         # the default geometry of the family
ROUTES = tuple(matched.BRACKET)
LAGS = ('discriminating', 'moved') + tuple(oracle.lag_key(e) for e in oracle.KL_EPS)   # read by key
EXACT = 1e-12


@functools.lru_cache(maxsize=None)
def _make(condition, items):
    return matched.make_matched(condition, **dict(items))


def M(condition, **kw):
    return _make(condition, tuple(sorted(kw.items())))


@functools.lru_cache(maxsize=None)
def run(condition, start='link', n=LINK['n'], T=LINK['T']):
    """(world, states, oracle result for `side`) on n random-walk paths, seed 0. The uniform
    start is the first design: it runs on the first geometry."""
    w = M(condition, start=start, **(FIRST if start == 'uniform' else {}))
    st, ac = w.sample_paths(RandomWalk(), n, T, seed=0)
    return w, st, oracle.run(w, WALK, st, w.observe(st, ac, seed=1), latents=['side'], ks=(1,))['side']


@functools.lru_cache(maxsize=None)
def cal(condition, start='link'):
    return matched.calibrated(condition, target=0.9, **(LINK if start == 'link' else UNIFORM))


def state_at(world, pose, **flags):
    keep = (world.pose == pose).all(1)
    for name in ('entered', 'exited'):
        keep &= world.latents[name].label == flags.get(name, 0)
    idx = np.flatnonzero(keep)
    assert len(idx) == 1, (pose, flags)
    return int(idx[0])


def twin_pairs(lat):
    """(a, b) state indices of every two-member `base` class, a with the smaller label."""
    count = np.bincount(lat.base)
    assert count.max() <= 2
    pairs = np.argsort(lat.base, kind='stable')[np.repeat(count == 2, count)].reshape(-1, 2)
    swap = lat.label[pairs[:, 0]] > lat.label[pairs[:, 1]]
    return np.where(swap, pairs[:, 1], pairs[:, 0]), np.where(swap, pairs[:, 0], pairs[:, 1])


def visits(world, states):
    """One row per exit event: path, exit step, the step on the door cell before the doorway
    step of the visit (-1 when the visit began at t = 0 inside the room), and the last step
    before the doorway step at which the view differed from the view of the `side` twin with
    the agent on that side ever since (-1 when there is none)."""
    room, side = world.latents['room'].label[states], world.latents['side'].label[states]
    a, b = twin_pairs(world.latents['side'])
    v = world.channels['vision'].mean()
    mark = np.zeros(world.N, bool)
    mark[np.r_[a, b]] = np.tile((v[a] != v[b]).any(1), 2)
    saw = mark[states]
    rows = []
    for j, t in zip(*np.nonzero(world.latents['exited'].label[states] == 1)):
        door = t - 1
        while door >= 0 and room[j, door] < 2:
            door -= 1
        u = door
        while u >= 0 and side[j, u] < 2 and not saw[j, u]:
            u -= 1
        rows.append((j, t, door, u if u >= 0 and side[j, u] < 2 else -1))
    return np.array(rows, np.int64).reshape(-1, 4)


# ---------------------------------------------------------------- 1. calibrate
def toy(sigma):
    """One Gaussian observation of a binary latent: mean +1 or -1, noise sigma, prior 1/2."""
    return World('toy', dict(family='toy', sigma=sigma), ('stay',), [sp.identity(2, format='csr')],
                 np.array([0.5, 0.5]), np.zeros((2, 3), np.int64),
                 latents={'x': Latent('x', ('plus', 'minus'), np.array([0, 1]), np.array([0, 0]),
                                      'fixed_per_episode')},
                 channels={'obs': TableChannel('obs', np.array([[1.0], [-1.0]]), sigma)})


def analytic(sigma):
    """Mean posterior on the true value: E over x ~ N(1, sigma^2) of 1 / (1 + exp(-2 x / sigma^2))."""
    return quad(lambda x: norm.pdf(x, 1.0, sigma) * expit(2.0 * x / sigma ** 2), 1 - 12 * sigma,
                1 + 12 * sigma, epsabs=1e-13, epsrel=1e-13)[0]


def test_calibrate_recovers_the_analytic_sigma():
    root = brentq(lambda s: analytic(s) - 0.9, 0.2, 3.0, xtol=1e-13)
    slope = abs(analytic(root + 1e-4) - analytic(root - 1e-4)) / 2e-4
    assert abs(analytic(root) - 0.9) < 1e-11 and slope > 0.1
    # (a) the measure is the integral itself: the knob is off by at most tol / slope
    for tol in (1e-3, 1e-6):
        rec = calibrate(toy, 0.2, 3.0, 0.9, lambda w: analytic(w.channels['obs'].sigma), tol=tol, max_iter=60)
        assert rec['converged'] and abs(rec['achieved'] - 0.9) <= tol
        assert abs(rec['knob'] - root) <= 1.01 * tol / slope
        assert rec['n_calls'] == len(rec['history']) and [h['knob'] for h in rec['history'][:2]] == [0.2, 3.0]
        assert all(h['knob'] == 0.5 * (h['lo'] + h['hi']) for h in rec['history'][2:])
        assert rec['history'][-1]['knob'] == rec['knob'] and rec['history'][-1]['measure'] == rec['achieved']
    print(f'analytic sigma for a mean posterior of 0.9: {root:.6f}; calibrated at tol 1e-6: {rec["knob"]:.6f} '
          f'in {rec["n_calls"]} calls; slope {slope:.4f} per unit sigma')

    # (b) the measure is the oracle's bound on sampled observations (n = 20,000, one step)
    n = 20_000
    states = np.random.default_rng(0).integers(0, 2, (n, 1))

    def sampled(w):
        obs = w.observe(states, np.zeros((n, 0), np.int64), seed=1)
        return oracle.run(w, (1.0,), states, obs, ks=(1,))['x']['bound'].mean()

    tol = 0.005
    rec = calibrate(toy, 0.2, 3.0, 0.9, sampled, tol=tol)
    se = 0.3 / np.sqrt(n)                               # a posterior lies in [0, 1]: sd < 0.5; measured 0.2
    print(f'oracle-measured calibration (n = {n}): sigma {rec["knob"]:.4f}, achieved {rec["achieved"]:.4f}, '
          f'analytic value there {analytic(rec["knob"]):.4f}')
    assert rec['converged'] and abs(rec['achieved'] - 0.9) <= tol
    assert abs(analytic(rec['knob']) - 0.9) <= tol + 4 * se
    assert abs(rec['knob'] - root) <= 1.01 * (tol + 4 * se) / slope


def test_calibrate_refuses_a_target_outside_the_bracket():
    measure = lambda w: analytic(w.channels['obs'].sigma)                    # noqa: E731
    assert analytic(0.5) < 0.99 and analytic(3.0) > 0.55
    for target in (0.99, 0.55):
        with pytest.raises(ValueError, match='not bracketed'):
            calibrate(toy, 0.5, 3.0, target, measure)
    with pytest.raises(ValueError):
        calibrate(toy, 3.0, 0.5, 0.9, measure)
    rec = calibrate(toy, 0.2, 3.0, 0.9, measure, tol=1e-9, max_iter=3)      # too few steps: says so
    assert not rec['converged'] and rec['n_calls'] == 5 and rec['knob'] not in (0.2, 3.0)
    rising = calibrate(lambda x: x, 0.0, 1.0, 0.3, lambda x: x ** 2, tol=1e-6, max_iter=60)   # either direction
    assert rising['converged'] and abs(rising['knob'] - np.sqrt(0.3)) < 1e-5


def test_event_mean_uses_the_path_as_the_replication_unit():
    values = np.array([[0.2, 0.4, 0.9], [1.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    event = np.array([[True, True, False], [True, False, False], [False, False, False]])
    out = event_mean(values, event)
    assert (out['n_events'], out['n_paths']) == (3, 2) and out['path'].tolist() == [0, 0, 1]
    assert out['values'].tolist() == [0.2, 0.4, 1.0] and abs(out['mean'] - 1.6 / 3) < 1e-15
    assert abs(out['mean_over_paths'] - 0.65) < 1e-15                       # paths: 0.3 and 1.0
    assert abs(out['se'] - np.std([0.3, 1.0], ddof=1) / np.sqrt(2)) < 1e-15
    none = event_mean(values, np.zeros_like(event))
    assert none['n_events'] == 0 and np.isnan(none['mean']) and np.isnan(none['se'])


# ---------------------------------------------------------------- 2. the worlds
def test_every_condition_is_the_layout_plus_one_route():
    base = layouts.make('rooms_contrast', side=6, contrast=80, **layouts.CORRECTED)
    routes = matched.ROUTE_CHANNEL
    assert matched.CONDITIONS == ('doorway_cue', 'texture', 'odour', 'path_integration', 'none', 'junction')
    assert set(routes) | {'path_integration'} == set(ROUTES)
    with pytest.raises(ValueError):                      # the exit cue is not a route
        matched.make_matched('exit_cue')
    sizes = {}
    for condition in matched.CONDITIONS:
        w = M(condition)
        assert w.params['matched']['start'] == 'link'     # the default start
        sizes[condition] = w.N
        orig = (w.latents['position'].label * 4 + w.latents['heading'].label)      # the layout state
        assert np.array_equal(w.pose, base.pose[orig])
        assert set(w.channels) == {'vision', 'hd'} | ({routes[condition]} if condition in routes else set())
        assert set(w.action_channels) == {'speed'} and w.actions == base.actions
        for name in ('vision', 'hd'):                    # the layout's senses: full compass, vision sigma 0
            assert np.array_equal(w.channels[name].mean(), base.channels[name].mean()[orig])
        assert w.channels['vision'].sigma == 0 and w.channels['vision'].predicted
        assert np.array_equal(w.channels['hd'].mean(), np.eye(4)[w.pose[:, 2]])
        assert np.array_equal(w.action_channels['speed'].C[:, 1], [0, 0, 1, 0])
        assert {'position', 'heading', 'room', 'side', 'entered', 'exited'} <= set(w.latents)
        assert all(w.latents[k].dynamics == 'changes_at_doorway' for k in ('room', 'side'))
        assert all(w.latents[k].dynamics == 'sensor_memory' for k in ('entered', 'exited'))
        assert not w.legacy_start and w.params['family'] == 'matched'
        for u in (w, M(condition, start='uniform')):
            flagged = (u.latents['entered'].label == 1) | (u.latents['exited'].label == 1)
            trace = senses.held_odour(u)[1] > 0 if condition == 'odour' else np.zeros(u.N, bool)
            on = np.ones(u.N, bool) if u is not w else u.latents['side'].label == 2
            assert np.array_equal(u.start > 0, on & ~flagged & ~trace)   # a start state holds no flag and no trace
            assert len(np.unique(u.start[u.start > 0])) == 1             # uniform over them
        assert matched.make_matched(**w.params['matched']).spec_hash() == w.spec_hash()
        assert {k: w.params['matched'][k] for k in ('stub', 'link')} == layouts.CORRECTED
        # the junction mark is the only view that tells the sides apart: never from a room or a door
        a, b = twin_pairs(w.latents['side'])
        v = w.channels['vision'].mean()
        differ = (v[a] != v[b]).any(1)
        assert differ.sum() > 0 and (w.latents['room'].label[a[differ]] == 2).all()
        assert (w.pose[a[differ], 0] > GEO['door_a'][1]).all()
        assert 'side' in w.channels['vision'].depends_on and 'room' not in w.channels['vision'].depends_on
        if condition in routes:                          # the route is an input, not a target, unless asked
            assert not w.channels[routes[condition]].predicted
            assert M(condition, predict_cues=True).channels[routes[condition]].predicted
            assert M(condition, predict_cues=True).spec_hash() != w.spec_hash()
    print('states per condition:', sizes)
    assert all(n == base.N + 4 for c, n in sizes.items() if c != 'odour') and sizes['odour'] > base.N + 4
    assert len({M(c).spec_hash() for c in matched.CONDITIONS}) == len(matched.CONDITIONS)
    with pytest.raises(ValueError):
        matched.make_matched('nowhere')
    with pytest.raises(TypeError):
        matched.make_matched('none', sigma=1.0)
    with pytest.raises(ValueError):
        matched.make_matched('path_integration', q=0.7)
    with pytest.raises(ValueError):
        matched.make_matched('none', start='room')


def test_the_routes_depend_on_what_they_declare():
    """cue: +1 / -1 on the flagged states, 0 elsewhere. texture: only the fourth dimension tells
    twins apart. odour: the emission of the content only. `depends_on` names `room` or `side`
    exactly when their twin states differ in mean emission."""
    w = M('doorway_cue', sigma=0.7)
    ch, set_ = w.channels['cue'], w.latents['entered'].label == 1
    side = w.latents['side'].label
    assert ch.sigma == 0.7 and ch.mean().shape == (w.N, 1) and set_.sum() == 2
    assert sorted(ch.mean()[set_, 0].tolist()) == [-1.0, 1.0] and not ch.mean()[~set_].any()
    assert (ch.mean()[set_, 0] == np.where(side[set_] == 0, 1.0, -1.0)).all()
    assert (w.latents['room'].label[set_] < 2).all() and ch.depends_on == ('entered', 'room', 'side')
    w = M('texture', sigma=2.0)
    ch, room = w.channels['touch'], w.latents['room'].label
    a, b = twin_pairs(w.latents['side'])
    assert ch.sigma == 2.0 and ch.mean().shape == (w.N, 4) and ch.depends_on == ('pose', 'room', 'side')
    assert np.array_equal(ch.mean()[a, :3], ch.mean()[b, :3])
    assert np.array_equal(ch.mean()[:, 3], np.select([room == 0, room == 1], [1.0, -1.0], 0.0))
    w = M('odour', confusion=0.2)
    ch, code = w.channels['odour'], w.latents['odour_trace'].label
    assert ch.depends_on == ('odour_trace',) and isinstance(ch, CategoricalChannel)
    held = np.where(code > 0, (code - 1) // 6, -1)
    expect = {-1: [0, 0, 1], 0: [0.3 * 0.8, 0.3 * 0.2, 0.7], 1: [0.3 * 0.2, 0.3 * 0.8, 0.7]}
    np.testing.assert_allclose(ch.mean(), np.array([expect[k] for k in held.tolist()]), rtol=1e-12)
    room = w.latents['room'].label
    assert (held[room < 2] == room[room < 2]).all()      # odour 0 in room A, odour 1 in room B
    for name in ('doorway_cue', 'texture'):
        w = M(name)
        ch = w.channels[matched.ROUTE_CHANNEL[name]]
        for k in ('room', 'side'):
            a, b = twin_pairs(w.latents[k])
            assert (k in ch.depends_on) == bool((ch.mean()[a] != ch.mean()[b]).any())


@pytest.mark.parametrize('q', [0.5, 0.2, 0.0])
def test_randomised_destination(q):
    """A forward step from a door into its room lands in the door's own room with probability
    1 - q; nothing else changes, and the chain on the twin classes does not depend on q."""
    w, w0 = M('path_integration', q=q), M('path_integration', q=0.0)
    geo = GEO
    side, n = w.latents['side'].label, 20_000
    rng = np.random.default_rng(int(100 * q))
    for k, (row, col) in enumerate((geo['door_a'], geo['door_b'])):
        door = state_at(w, (col, row, 2))
        own, other = (state_at(w, (col - 1, r, 2), entered=1) for r in ((row, row + geo['shift']) if k == 0
                                                                      else (row, row - geo['shift'])))
        assert (side[own], side[other]) == (k, 1 - k)
        T = w.transition[FORWARD][door].toarray().ravel()
        assert T[own] == 1 - q and T[other] == q and (T != 0).sum() == (1 if q == 0 else 2)
        landed = np.array([w.step(door, FORWARD, rng) for _ in range(n)])
        assert set(landed) <= {own, other}
        in_a = int((side[landed] == 0).sum())
        p = 1 - q if k == 0 else q
        lo, hi = (n * p, n * p) if p in (0, 1) else binom.interval(0.999, n, p)
        print(f'q = {q}, door {"AB"[k]}: {in_a} of {n} doorway steps land in room A (expected {p:g}, '
              f'99.9% interval {lo:g} to {hi:g})')
        assert lo <= in_a <= hi
    # every other transition is the layout's, and leaving a room is deterministic
    assert np.array_equal(w.pose, w0.pose)
    doors = [state_at(w, (c, r, 2)) for r, c in (geo['door_a'], geo['door_b'])]
    for a in range(4):
        d = abs(w.transition[a] - w0.transition[a]).tocsr()
        d.eliminate_zeros()
        assert set(np.unique(d.nonzero()[0])) <= (set(doors) if a == FORWARD and q else set())
    room = w.latents['room'].label
    leave = np.flatnonzero((room < 2) & (room[w0.deterministic_next()[FORWARD]] == 2))
    assert len(leave) == 2 and (np.diff(w.transition[FORWARD].indptr)[leave] == 1).all()
    assert (w.deterministic_next() is None) == (q > 0)
    # the projection onto the local pose within the twin pair: summed over each twin class
    base = w.latents['side'].base
    assert np.array_equal(base, w0.latents['side'].base)
    proj = sp.csr_matrix((np.ones(w.N), (np.arange(w.N), base)), shape=(w.N, base.max() + 1))
    for a in range(4):
        assert abs(w.transition[a] @ proj - w0.transition[a] @ proj).max() <= 1e-15


def test_flags_project_onto_the_layout_chain():
    """Summed over the flag, the lifted chain is the doorway chain on the layout states."""
    base = layouts.make('rooms_contrast', side=6, contrast=80, **layouts.CORRECTED)
    for q in (0.0, 0.5):
        old = matched._randomise_destination(base, q)
        new = matched._with_flags(old)
        orig = new.latents['position'].label * 4 + new.latents['heading'].label
        proj = sp.csr_matrix((np.ones(new.N), (np.arange(new.N), orig)), shape=(new.N, old.N))
        for To, Tn in zip(old.transition, new.transition):
            assert abs(Tn @ proj - proj @ To).max() == 0
        assert np.array_equal(proj.T @ new.start, old.start) and new.N == old.N + 4
        for name in ('entered', 'exited'):
            lat = new.latents[name]
            assert lat.values == ('clear', 'set') and lat.label.sum() == 2
            assert (np.bincount(lat.base)[lat.base[lat.label == 1]] == 2).all()     # (state, set) and (state, clear)


def test_flags_are_set_on_exactly_the_defined_steps():
    geo = GEO
    (row, col) = geo['door_a']
    script = [FORWARD, FORWARD, FORWARD, LEFT, LEFT, FORWARD, FORWARD, FORWARD, LEFT, LEFT, FORWARD,
              STOP, FORWARD, LEFT, LEFT, FORWARD, LEFT, LEFT, FORWARD, FORWARD]
    # step:    0 start on the arm cell next to door A, facing the door
    #          1 door   2 room (entered)   3 room   4, 5 turn   6 room   7 door (exited)   8 arm
    #          9, 10 turn   11 door (from the arm: no flag)   12 stop on the door   13 room (entered)
    #          14, 15 turn   16 door (exited)   17, 18 turn on the door   19 room (entered)   20 room
    entered, exited = {2, 13, 19}, {7, 16}
    cells = ['arm', 'door', 'room', 'room', 'room', 'room', 'room', 'door', 'arm', 'arm', 'arm', 'door',
             'door', 'room', 'room', 'room', 'door', 'door', 'door', 'room', 'room']
    for condition, seed in (('junction', 0), ('none', 0), ('none', 1), ('none', 2), ('odour', 3)):
        w = M(condition, start='uniform')                 # the uniform start marks the state with no flag and no trace
        rng = np.random.default_rng(seed)
        path = [int(np.flatnonzero((w.pose == (col + 1, row, 2)).all(1) & (w.start > 0))[0])]
        for a in script:
            path.append(w.step(path[-1], a, rng))
        path = np.array(path)
        room, on_door = w.latents['room'].label[path], (w.pose[path, 0] == col)
        assert ['room' if r < 2 else 'door' if d else 'arm' for r, d in zip(room, on_door)] == cells
        assert set(np.flatnonzero(w.latents['entered'].label[path] == 1)) == entered
        assert set(np.flatnonzero(w.latents['exited'].label[path] == 1)) == exited
        if condition == 'junction':                       # q = 0: the agent stays on side A
            assert (w.latents['side'].label[path] == 0).all()
    w = M('none')                                         # q = 0.5: the doorway step reaches both rooms
    door = state_at(w, (col, row, 2))
    assert {int(w.latents['side'].label[w.step(door, FORWARD, np.random.default_rng(s))]) for s in range(20)} == {0, 1}


@pytest.mark.parametrize('condition', ['none', 'junction', 'odour'])
def test_flags_on_random_walk_paths_follow_the_definition(condition):
    """entered: the step after a door-to-room step. exited: the step after a room-to-door step.
    Recomputed from the cells of 200 paths of 1,000 steps, and compared at every step."""
    w = M(condition)
    st, _ = w.sample_paths(RandomWalk(), LINK['n'], LINK['T'], seed=0)
    room = w.latents['room'].label[st]
    geo = GEO
    doors = {(geo[k][1], geo[k][0]) for k in ('door_a', 'door_b')}
    on_door = np.array([tuple(x) in doors for x in w.pose[:, :2].tolist()])[st]
    entered, exited = np.zeros(st.shape, bool), np.zeros(st.shape, bool)
    entered[:, 1:] = on_door[:, :-1] & (room[:, 1:] < 2)
    exited[:, 1:] = (room[:, :-1] < 2) & on_door[:, 1:]
    assert np.array_equal(w.latents['entered'].label[st] == 1, entered)
    assert np.array_equal(w.latents['exited'].label[st] == 1, exited)
    print(f'{condition}: {int(entered.sum())} entries and {int(exited.sum())} exits in {st.shape[0]} paths of '
          f'{st.shape[1] - 1} steps; {int(((room[:, 0] < 2)).sum())} paths start inside a room')
    assert entered.sum() > 0 and exited.sum() > 0


# ---------------------------------------------------------------- 3. controls
@pytest.mark.parametrize('start', ['uniform', 'link'])
def test_no_route_gives_a_bound_of_one_half(start):
    """`none`: q = 0.5 and no cue. Rooms A and B are equally likely at every step inside a room;
    the bound is 0.5 at every step of a visit that began with a doorway step and at every exit;
    the exit has no payoff, because the belief is already the reset belief."""
    kw = LINK if start == 'link' else UNIFORM
    w, st, r = run('none', start, kw['n'], kw['T'])
    room = w.latents['room'].label[st]
    exits = w.latents['exited'].label[st] == 1
    after = np.zeros(st.shape, bool)                     # in a room, after the doorway step of the visit
    for j, t in zip(*np.nonzero(w.latents['entered'].label[st] == 1)):
        while t < st.shape[1] and room[j, t] < 2:
            after[j, t] = True
            t += 1
    post = r['post'][room < 2]
    print(f'none, start {start}: {int((room < 2).sum())} steps inside a room, of which {int(after.sum())} after a '
          f'doorway step; {int(exits.sum())} exits; max |P(A) - P(B)| inside a room {np.abs(post[:, 0] - post[:, 1]).max():.1e}; '
          f'max |bound - 0.5| after a doorway step {np.abs(r["bound"][after] - 0.5).max():.1e}, at the exits '
          f'{np.abs(r["bound"][exits] - 0.5).max():.1e}; bound inside a room before any doorway step: '
          f'{np.unique(np.round(r["bound"][(room < 2) & ~after], 6)).tolist()}')
    assert after.sum() > 0 and exits.sum() > 0
    assert np.abs(post[:, 0] - post[:, 1]).max() <= EXACT
    assert np.abs(r['bound'][after] - 0.5).max() <= EXACT
    assert np.abs(r['bound'][exits] - 0.5).max() <= EXACT
    assert r['value'][1][exits].max() <= EXACT


def test_the_junction_view_alone_gives_a_bound_of_one():
    """`junction`: q = 0 and no cue. Rule for the visits the agent entered after it saw the mark:
    the visit began with a doorway step, and at some step before it the agent's view differed
    from the view of its `side` twin (the mark, or its absence, was in view) and the agent has
    been on that side at every step since. For those visits the bound at the exit is 1.0."""
    w, st, r = run('junction', 'uniform', N_PATHS, T_STEPS)
    V = visits(w, st)
    b = r['bound'][V[:, 0], V[:, 1]]
    began, seen = V[:, 2] >= 0, V[:, 3] >= 0
    print(f'junction, start uniform: {len(V)} exits; {int(began.sum())} end a visit that began with a doorway step, '
          f'of which {int(seen.sum())} after the mark was seen; bound at those exits: min {b[seen].min():.12f}; '
          f'at the other exits after a doorway step: {np.round(b[began & ~seen], 6).tolist()}; at exits of '
          f'visits that began at t = 0: {np.unique(np.round(b[~began], 6)).tolist()}')
    assert seen.sum() > 0 and (seen <= began).all()
    assert np.abs(b[seen] - 1.0).max() <= EXACT
    assert np.abs(b[~began] - 0.5).max() <= EXACT          # a visit with no doorway step: nothing to carry in
    # from a link start every visit follows a junction: every exit has a bound of 1.0
    w, st, r = run('junction', 'link', LINK['n'], LINK['T'])
    exits = w.latents['exited'].label[st] == 1
    print(f'junction, start link: {int(exits.sum())} exits in {LINK["n"]} paths of {LINK["T"]} steps, '
          f'min bound {r["bound"][exits].min():.12f}')
    assert exits.sum() > 0 and np.abs(r['bound'][exits] - 1.0).max() <= EXACT


def test_the_uniform_start_leaves_two_routes_unmatched():
    """The design's statistic on 400 paths of 200 steps: most exits end a visit that began at
    t = 0 inside a room. `doorway_cue` at sigma = 0 and `path_integration` at q = 0 give 1.0 or
    0.5 per exit, and their mean stays under 0.9."""
    w, st, r = run('junction', 'uniform', N_PATHS, T_STEPS)
    V = visits(w, st)
    n, began = len(V), int((V[:, 2] >= 0).sum())
    top = {c: exit_bound(M(c, start='uniform', **FIRST, **{knob: lo}), WALK, 'side', N_PATHS, T_STEPS, 0)
           for c, (knob, lo, _) in matched.BRACKET.items() if c in ('doorway_cue', 'path_integration')}
    print(f'{n} exits in {N_PATHS} paths of {T_STEPS} steps, {began} after a doorway step, {n - began} from a visit '
          f'that began at t = 0; largest exit bound: doorway_cue {top["doorway_cue"]["mean"]:.6f}, '
          f'path_integration {top["path_integration"]["mean"]:.6f}')
    assert (n, began) == (114, 23)
    assert all(e['n_events'] == n for e in top.values())
    assert abs(top['doorway_cue']['mean'] - (began + 0.5 * (n - began)) / n) <= EXACT
    assert abs(top['path_integration']['mean'] - r['bound'][V[:, 0], V[:, 1]].mean()) <= EXACT
    assert top['path_integration']['mean'] <= top['doorway_cue']['mean'] < 0.9
    assert (round(top['doorway_cue']['mean'], 3), round(top['path_integration']['mean'], 3)) == (0.601, 0.575)


# ---------------------------------------------------------------- 4. matching
UNMATCHED = dict(
    doorway_cue='not bracketed: the exit bound is 0.601 at sigma = 0 (n = 400, T = 200, 114 exits)',
    path_integration='not bracketed: the exit bound is 0.575 at q = 0 (n = 400, T = 200, 114 exits)')


def check_calibration(c, n, T):
    """The route is inside the owner's bar, |bound - 0.9| <= ACCEPT. The bisection stops at
    0.005. Where it does not, the bound must jump across the target between two knobs closer
    than 1e-8: on a finite set of paths a destination draw changes side at one value of q, and
    the bound of its exits changes with it."""
    b, rec, p = c['bound'], c['calibration'], c['world'].params['matched']
    print(f'{p["condition"]:17s} start {p["start"]:7s} '
          f'{c["knob"]} = {c["value"]:.5f}; exit bound {b["mean"]:.4f}, se over paths {b["se"]:.4f} '
          f'(mean over paths {b["mean_over_paths"]:.4f}), n_events {b["n_events"]} in {b["n_paths"]} of {n} paths '
          f'of {T} steps; {rec["n_calls"]} worlds measured; converged at 0.005: {rec["converged"]}')
    assert abs(b['mean'] - 0.9) <= ACCEPT == 0.02 and b['mean'] == rec['achieved']
    assert rec['converged'] == (abs(b['mean'] - 0.9) <= 0.005)
    if not rec['converged']:
        over = max((h for h in rec['history'] if h['measure'] > 0.9), key=lambda h: h['knob'])
        under = min((h for h in rec['history'] if h['measure'] < 0.9), key=lambda h: h['knob'])
        print(f'  the bound jumps from {over["measure"]:.6f} at {c["knob"]} = {over["knob"]:.12f} to '
              f'{under["measure"]:.6f} at {under["knob"]:.12f}: no knob gives 0.9 within 0.005 on these paths')
        assert 0 < under['knob'] - over['knob'] < 1e-8 and over['measure'] - under['measure'] > 0.01
        assert abs(over['measure'] - 0.9) <= ACCEPT and abs(under['measure'] - 0.9) <= ACCEPT
    assert (b['n'], b['T'], b['seed'], rec['target'], rec['tol']) == (n, T, 0, 0.9, 0.005)
    assert b['n_events'] == len(b['values']) > 0 and 0 < b['se'] < 0.05
    assert p[c['knob']] == c['value'] == rec['knob']
    knob, lo, hi = matched.BRACKET[p['condition']]
    assert knob == c['knob'] and lo < c['value'] < hi           # an interior point, not an end of the bracket


@pytest.mark.parametrize('condition', [
    pytest.param(c, marks=pytest.mark.xfail(strict=True, raises=ValueError, reason=UNMATCHED[c]))
    if c in UNMATCHED else c for c in ROUTES])
def test_the_uniform_start_calibrates_only_two_routes(condition):
    """The first design, kept as a recorded failure: uniform start, 400 paths of 200 steps. The
    doorway cue and path integration cannot reach 0.9 (expected failures)."""
    check_calibration(cal(condition, 'uniform'), N_PATHS, T_STEPS)


@pytest.mark.parametrize('condition', ROUTES)
def test_each_route_is_calibrated_to_an_exit_bound_of_0_9(condition):
    """The link start, the default: 200 paths of 1,000 steps."""
    c = cal(condition)
    assert c['world'].params['matched']['start'] == 'link'
    check_calibration(c, LINK['n'], LINK['T'])


@pytest.mark.parametrize('condition', ROUTES)
def test_a_route_without_its_information_is_at_chance(condition):
    """The calibrated route with its one informative channel removed (`senses.without`): the
    exit bound is 0.5 at every exit. Path integration has no channel: its information is q < 0.5,
    and q = 0.5 removes it."""
    w = cal(condition)['world']
    full = cal(condition)['bound']
    if condition in matched.ROUTE_CHANNEL:
        cut = senses.without(w, matched.ROUTE_CHANNEL[condition])
        assert set(w.channels) - set(cut.channels) == {matched.ROUTE_CHANNEL[condition]}
    else:
        cut = M(condition, q=0.5)
    b = exit_bound(cut, WALK, 'side', LINK['n'], LINK['T'], 0)
    print(f'{condition}: exit bound {full["mean"]:.4f} with the route (n_events {full["n_events"]}), '
          f'{b["mean"]:.12f} without it (n_events {b["n_events"]}, max |bound - 0.5| '
          f'{np.abs(b["values"] - 0.5).max():.1e})')
    assert b['n_events'] > 0 and np.abs(b['values'] - 0.5).max() <= EXACT
    if condition in matched.ROUTE_CHANNEL:               # the same paths: a channel does not move the agent
        assert b['n_events'] == full['n_events'] and np.array_equal(b['path'], full['path'])


def test_the_default_geometry_is_the_corrected_one_and_the_first_one_can_be_built():
    """Default: layouts.CORRECTED (stub 22, link 23). `stub` and `link` reach the layout, and
    stub 7, link 0 builds the first geometry, the layout's own default."""
    assert layouts.CORRECTED == dict(stub=22, link=23) and FIRST == dict(stub=7, link=0)
    w = M('none')
    base = layouts.make('rooms_contrast', side=6, contrast=80, **layouts.CORRECTED)
    assert (w.params['stub'], w.params['link']) == (22, 23) and w.N == base.N + 4
    first = M('none', **FIRST)
    plain = layouts.make('rooms_contrast', side=6, contrast=80)
    assert 'stub' not in first.params and 'link' not in first.params          # the layout's default: not recorded there
    assert first.params['matched']['stub'] == 7 and first.params['matched']['link'] == 0
    assert first.N == plain.N + 4 < w.N
    orig = first.latents['position'].label * 4 + first.latents['heading'].label
    assert np.array_equal(first.pose, plain.pose[orig])
    assert matched.make_matched(**first.params['matched']).spec_hash() == first.spec_hash() != w.spec_hash()
    other = matched.make_matched('none', stub=9, link=15)
    assert (other.params['stub'], other.params['link']) == (9, 15) and first.N < other.N < w.N
    for name, u in (('corrected', w), ('first', first)):
        b = exit_bound(u, WALK, 'side', 100, 1000, 0)
        print(f'none on the {name} geometry: N {u.N}, {b["n_events"]} exits in 100 paths of 1,000 steps, '
              f'max |bound - 0.5| {np.abs(b["values"] - 0.5).max():.1e}')
        assert b['n_events'] > 0 and np.abs(b['values'] - 0.5).max() <= EXACT


def test_calibrated_refuses_a_condition_with_no_knob():
    for condition in ('none', 'junction'):
        with pytest.raises(ValueError, match='no knob'):
            matched.calibrated(condition)


@functools.lru_cache(maxsize=None)
def quant(start):
    """condition -> `quantities` of the calibrated world (the two controls as they are)."""
    kw = dict(n=LINK['n'], T=LINK['T']) if start == 'link' else dict(n=N_PATHS, T=T_STEPS)
    assert matched.quantities.__defaults__[:2] == matched.calibrated.__defaults__[1:3] == (LINK['n'], LINK['T'])
    worlds = {c: cal(c, start)['world'] for c in ROUTES if start == 'link' or c not in UNMATCHED}
    worlds.update({c: M(c, start=start, **(FIRST if start == 'uniform' else {})) for c in ('none', 'junction')})
    return {c: matched.quantities(w, **kw) for c, w in worlds.items()}


@pytest.mark.parametrize('start', ['uniform', 'link'])
def test_the_four_quantities_per_route(start):
    Q = quant(start)
    n, T = (LINK['n'], LINK['T']) if start == 'link' else (N_PATHS, T_STEPS)
    print(f'start {start}, {n} paths of {T} steps, seed 0')
    for c, q in Q.items():
        d, x = q['delay'], q['at_exit']
        print(f'  {c:17s} bound: all steps {q["bound"]["mean"]:.4f} (n {q["bound"]["n"]}), exits '
              f'{q["exit_bound"]["mean"]:.4f} (n {q["exit_bound"]["n_events"]})')
        print('    value, all steps:  ' + ', '.join(f'k={k} {v["mean"]:.3e}' for k, v in q['value'].items())
              + ';  at exits: ' + ', '.join(f'k={k} {v:.3e}' for k, v in x['value'].items()))
        for where, dd in (('all onsets', d), ('exit onsets', x['delay'])):
            print(f'    delay, {where}: ' + '; '.join(
                f'{which} median {dd[which]["median"]} (n {dd[which]["n"]} of {dd[which]["n_onsets"]} onsets, '
                f'{dd[which]["n_no_information"]} with no information)' for which in LAGS))
        assert set(LAGS) <= set(d) and set(LAGS) == set(x['delay']) == set(q['after_exit'])
        print('    precision: ' + '; '.join(
            f'{ch} {p["frac_positive"]:.3f} of {p["n_pairs"]} twin pairs with d\' > 0, median {p["median_positive"]:.3g}'
            for ch, p in q['precision'].items()))
        assert q['bound']['n'] == n * (T + 1) and x['n_events'] == q['exit_bound']['n_events']
        if c in ROUTES:                                  # the same paths and noise as the calibration
            assert q['exit_bound']['mean'] == cal(c, start)['bound']['mean']
    # what must hold by construction
    for which in LAGS:
        assert Q['none']['at_exit']['delay'][which]['n_onsets'] == 0       # no route: no payoff at an exit
    assert Q['none']['at_exit']['value'][1] <= EXACT
    assert Q['none']['exit_bound']['mean'] == 0.5
    tex = Q['texture']['at_exit']['delay']['discriminating']               # the last step inside the room
    assert tex['n'] == tex['n_onsets'] > 0 and tex['median'] == 1.0
    for c, channel in matched.ROUTE_CHANNEL.items():
        if c in Q:
            assert Q[c]['precision'][channel]['frac_positive'] > 0         # the route tells some twins apart
    if start == 'link':
        assert Q['junction']['exit_bound']['mean'] == 1.0
        assert all(q['precision']['vision']['max'] == np.inf for q in Q.values())


def test_the_doorway_cue_pays_after_the_whole_visit():
    """`doorway_cue`, calibrated, link start: at every exit with a payoff, the last observation
    that tells the sides apart is the cue, so the discriminating lag is the length of the visit."""
    w = cal('doorway_cue', 'link')['world']
    st, ac = w.sample_paths(RandomWalk(), LINK['n'], LINK['T'], seed=0)
    r = oracle.run(w, WALK, st, w.observe(st, ac, seed=1), latents=['side'], ks=(1,))['side']
    V = visits(w, st)
    pay = r['next_payoff'][V[:, 0], V[:, 1]] == V[:, 1]
    lag = r['lag_discriminating'][V[:, 0], V[:, 1]]
    assert (V[:, 2] >= 0).all() and pay.sum() > 0
    assert np.array_equal(lag[pay], (V[:, 1] - V[:, 2] - 1)[pay])          # the doorway step is door step + 1
    acted = pay & (V[:, 1] < LINK['T'])                                   # the last step has no action
    assert (ac[V[acted, 0], V[acted, 1]] == FORWARD).all()                 # a payoff needs a forward step
    print(f'doorway_cue: {int(pay.sum())} of {len(V)} exits have a payoff; visit length at those exits: median '
          f'{np.median(lag[pay])}, min {lag[pay].min()}, max {lag[pay].max()}')


def test_after_exit_stops_at_the_next_entry():
    """Hand-built: the first exit pays at step 2 with no entry between; the second pays only at
    step 7, after an entry at step 6, so it has no payoff of its own."""
    T = 9
    nxt = np.full((1, T), -1)
    nxt[0, :3], nxt[0, 3:8] = 2, 7
    r = dict(next_payoff=nxt, lag_discriminating=np.arange(T)[None], lag_moved=np.arange(T)[None],
             lag_moved_eps={0.01: np.arange(T)[None], 0.1: 2 * np.arange(T)[None]})
    exited, entered = np.zeros((1, T), bool), np.zeros((1, T), bool)
    exited[0, [1, 4]], entered[0, 6] = True, True
    out = matched._after_exit(r, exited, entered)
    assert list(out) == ['discriminating', 'moved', 'moved_eps0.01', 'moved_eps0.1']
    assert out['moved'] == out['moved_eps0.01'] == out['discriminating'] and out['moved_eps0.1']['median_delay'] == 4.0
    d = out['discriminating']
    assert (d['n_events'], d['n'], d['n_no_payoff'], d['median_delay'], d['median_wait']) == (2, 1, 1, 2.0, 1.0)
    free = oracle.first_payoff_after({'side': r}, 'side', exited)
    assert free['delays'].tolist() == [2, 7] and free['waits'].tolist() == [1, 3]


def test_per_visit_delay_of_the_texture_is_the_wait_plus_one():
    """The texture is felt on every step in the room and not on the door cell, so at the first
    payoff after an exit the last observation that told the sides apart is one step before the
    exit: delay = wait + 1 for every visit, hence for the medians. The doorway cue is older than
    the texture at every exit."""
    Q = quant('link')
    t, d = (Q[c]['after_exit']['discriminating'] for c in ('texture', 'doorway_cue'))
    assert t['n'] > 0 and t['median_delay'] == t['median_wait'] + 1
    assert d['median_delay'] > t['median_delay']
    for c in ('none', 'junction') + ROUTES:
        a = Q[c]['after_exit']['discriminating']
        print(c, a)
        assert a['n'] + a['n_no_payoff'] + a['n_no_information'] == a['n_events']


def test_the_sweep_script_writes_payoff_views_and_refractory_rows(tmp_path):
    """analysis/pomdp_matched.py: --sweep payoff_views and --refractory with a fixed --sigma write
    one row file per row under their own names, never overwrite, and the table holds the ratio
    to the first row. 20 paths of 300 steps, seed 0."""
    import csv
    import json
    from project7_retention.analysis import pomdp_matched as script
    common = ['--out', str(tmp_path), '--sigma', '0.7', '--n', '20', '--T', '300', '--ks', '1', '5']
    script.main(['--sweep', 'payoff_views', '--lengths', '1', '--views', '1', '4', *common])
    script.main(['--sweep', 'payoff_views', '--lengths', '1', '--views', '1', '4', *common, '--collect'])
    script.main(['--sweep', 'cue_lag', '--lags', '4', '--refractory', *common])
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ['cue_lag_L4_refractory_sigma0.7.json', 'payoff_views_n1_v1_sigma0.7.json',
                     'payoff_views_n1_v4_sigma0.7.json', 'payoff_views_sigma0.7.csv']
    doc = json.loads((tmp_path / 'cue_lag_L4_refractory_sigma0.7.json').read_text())
    assert doc['params']['lagged']['refractory'] is True and doc['calibration'] is None and doc['value'] == 0.7
    rows = list(csv.DictReader(open(tmp_path / 'payoff_views_sigma0.7.csv')))
    assert [r['payoff_views'] for r in rows] == ['1', '4'] and rows[0]['sigma_calibrated'] == 'False'
    assert float(rows[1]['V1_at_prediction_ratio']) == pytest.approx(4 * 148 / 151, rel=1e-9)
    assert rows[0]['cue_bound'] == rows[1]['cue_bound']
    with pytest.raises(FileExistsError):
        script.main(['--sweep', 'payoff_views', '--lengths', '1', '--views', '1', '4', *common, '--collect'])
    with pytest.raises(SystemExit):
        script.main(['--sweep', 'routes', '--refractory', '--out', str(tmp_path)])
