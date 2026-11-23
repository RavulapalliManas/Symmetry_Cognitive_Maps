"""The matched-information family: one hidden variable, the side, reached through four routes
that differ in timing and are calibrated to the same ideal-observer bound.

    make_matched(condition, side, contrast, **knobs) -> World
    calibrated(condition, target)                    the knob set so the exit bound equals target
    quantities(world)                                bound, predictive value, delay, precision

Nothing here has been trained on.

Common to every condition.
  geometry   layouts 'rooms_contrast': translated twin rooms, identical junctions, head direction
             'full', the speed bit as efference copy, vision sigma 0. `stub` and `link` go to
             the layout; their defaults are layouts.CORRECTED (stub 22, link 23). With the
             layout's own defaults (stub 7, link 0) the predictions of twin states differ 2
             steps past a junction with no mark at all, because one twin sees a dead end, so
             `side` has a 5-step predictive value that is not the mark's. CORRECTED moves that
             to 17 steps (layouts.py states and tests both numbers). `stub=7, link=0` builds the
             first geometry.
  payoff     the junction mark (`contrast`). It is the only view that depends on the side, and it
             is seen from the corridor arm on the way out, never from inside a room or its door.
  randomised destination
             A forward step from a door cell into its room lands on the first cell of the door's
             own room with probability 1 - q and on the matching cell of the other room, same
             heading, with probability q. Every other transition is the layout's; leaving a room
             through its door is deterministic. At q = 0.5 the room is independent of everything
             before the door, so the junction view carries no identity into a visit. This is
             equivalent to an experimenter who places the animal in a randomly chosen
             compartment at every entry. `side` and `room` get the dynamics
             'changes_at_doorway'.
  flags      Finite sensor memory, declared in the Markov state as `with_odour` declares the
             trace. A state is (layout state, flag): `entered` is set on the first step in a room
             after a door-to-room step, `exited` on the first step on a door cell after a
             room-to-door step; each is cleared on the next step. The flag is a function of the
             last transition, so the lifted chain projects onto the layout's chain. Two latents,
             `entered` and `exited`, values ('clear', 'set'), dynamics 'sensor_memory'. A flag
             set at a state has one layout state per side; 4 states are added (N = 620 at side 6).

Conditions. Each adds one route for the side; q is 0.5 unless stated.
  doorway_cue       channel `cue`, 1-D: mean +1 (room A) or -1 (room B) on states with `entered`
                    set, 0 elsewhere, Gaussian noise `sigma` (the knob).
  texture           `senses.touch` with texture +1 on every cell of room A and -1 on room B,
                    Gaussian noise `sigma` (the knob) on every dimension. The contact bits are
                    equal for twin states: only the texture dimension tells the sides apart.
  odour             `senses.with_odour`, odour 0 on room A's cells and odour 1 on room B's,
                    `p_sniff` 0.3, `trace_steps` 5; the knob is `confusion`.
  path_integration  no cue channel. The knob is q in [0, 0.5]: the abstraction of self-motion
                    drift across the doorway. The agent knows its side before the door from the
                    junction view.
  none              q = 0.5, no cue. Negative control: the bound inside a room is 0.5.
  junction          q = 0, no cue. The physical world, for reference.
A cue at the exit is not a route: it is in the current input when the mark comes into view and
needs no memory. The delay test is the cue-lag sweep of lagged.py.

Cue channels are inputs only in the primary test: a cue channel has `predicted=False`, so the
payoff is the same event in every condition, the view of the junction mark. The secondary test
sets `predict_cues=True`: the cue enters the loss and adds a payoff at the step the cue arrives.

Matching statistic: `calibrate.exit_bound`, the mean bound on `side` over the steps with `exited`
set. The owner's acceptance bar is |bound - target| <= calibrate.ACCEPT (0.02); the bisection
stops at a tolerance of 0.005 and records `converged`. On a finite set of paths the bound of
`path_integration` is a step function of q (a destination draw changes side at one q), so the
bisection can end on a step wider than 0.005; the tests print the step when it does.

Start. 'link', the default: the start is uniform over the link states (side 'neither'), so every
visit begins with a doorway step taken after the agent passed a junction, and every route spans
a bound of 0.5 to 1. 'uniform' is the layout's start, uniform over its states. It is kept
because it records a failure: it does not match two routes. A visit that begins at t = 0 inside
a room has no doorway step, so the doorway cue and the junction view carry nothing into it and
its exit bound is 0.5 in `doorway_cue` and `path_integration`, whatever the knob. On the first
geometry (stub 7, link 0), 400 random-walk paths of 200 steps (seed 0), 91 of the 114 exit
events end such a visit, and the exit
bound cannot exceed 0.601 (`doorway_cue`, sigma = 0) and 0.575 (`path_integration`, q = 0):
`calibrated` raises for a target of 0.9 (tests/project7_retention/test_pomdp_matched.py prints
and checks these numbers).

Memory: one layout (N = 616 at side 6 on the default geometry, 456 on the first one) plus 4 flag
states; `odour` lifts it to at most N x (1 + 2 x 6) states (700 reachable at side 6, trace 5;
540 on the first geometry). `calibrated` and `quantities` hold what
`calibrate.exit_bound` holds: 235 MB of views at n = 200, T = 1,000; 95 MB at n = 400, T = 200.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import scipy.sparse as sp

from project7_retention.policies import RandomWalk
from project7_retention.pomdp import layouts, oracle, senses
from project7_retention.pomdp.calibrate import WALK, calibrate, event_mean, exit_bound
from project7_retention.pomdp.channels import CategoricalChannel, TableChannel
from project7_retention.pomdp.model import Latent, World

CONDITIONS = ('doorway_cue', 'texture', 'odour', 'path_integration', 'none', 'junction')
# the knobs of each condition and their defaults; q is fixed except in path_integration
KNOBS = dict(doorway_cue=dict(sigma=1.0), texture=dict(sigma=1.0),
             odour=dict(confusion=0.1, p_sniff=0.3, trace_steps=5), path_integration=dict(q=0.1),
             none={}, junction={})
# the calibrated knob and its bracket; the bound falls as the knob rises
BRACKET = dict(doorway_cue=('sigma', 0.0, 8.0), texture=('sigma', 0.0, 64.0),
               odour=('confusion', 0.0, 0.5), path_integration=('q', 0.0, 0.5))
# the channel that carries each route; path_integration has none (its route is q < 0.5)
ROUTE_CHANNEL = dict(doorway_cue='cue', texture='touch', odour='odour')
FORWARD = 2


def door_cells(world: World) -> np.ndarray:
    """(N,) bool: the state is on a door cell, the cell from which a forward step enters a room.
    Read from the transitions, so it holds for the layout and for every world lifted from it."""
    room, cell = world.latents['room'].label, world.latents['position'].label
    U = world.transition[FORWARD].tocoo()
    return np.isin(cell, cell[U.row[(room[U.row] == 2) & (room[U.col] < 2)]])


def link_start(world: World) -> World:
    """The world with its start uniform over the link states (side 'neither')."""
    on = world.latents['side'].label == 2
    return replace(world, start=on / on.sum(), legacy_start=False)


def _randomise_destination(world: World, q: float, q_exit: float = 0.0) -> World:
    """The layout with the randomised destination of the module docstring. A door-to-room step
    is a forward step from a state outside both rooms to a state inside one: it lands in the
    other room with probability q. `q_exit` does the same for a door-to-arm step, a forward step
    from a door cell to the arm: it lands on the other side's arm with probability q_exit
    (lagged.py uses 0.5; the routes of this module leave the exit deterministic)."""
    if not (0 <= q <= 1 and 0 <= q_exit <= 1):
        raise ValueError('q and q_exit must be in [0, 1]')
    N, fwd = world.N, world.deterministic_next()[FORWARD]
    room, twin, on_door = world.latents['room'].label, layouts.contrast_twin(world), door_cells(world)
    entry = np.flatnonzero((room == 2) & (room[fwd] < 2))
    leave = np.flatnonzero(on_door & ~on_door[fwd] & (room[fwd] == 2))
    moved, p = np.r_[entry, leave], np.r_[np.full(len(entry), q), np.full(len(leave), q_exit)]
    data = np.r_[np.ones(N), p]
    data[moved] = 1.0 - p
    T = sp.csr_matrix((data, (np.r_[np.arange(N), moved], np.r_[fwd, twin[fwd[moved]]])), shape=(N, N))
    T.eliminate_zeros()                         # a probability of 0 or 1 stays deterministic: no random number drawn
    transition = list(world.transition)
    transition[FORWARD] = T
    latents = dict(world.latents)
    for name in ('room', 'side'):
        latents[name] = replace(latents[name], dynamics='changes_at_doorway')
    return replace(world, transition=transition, latents=latents)


def _with_flags(world: World) -> World:
    """The world with the `entered` and `exited` flags in the Markov state. New states are
    (old state, flag), flag 0 none, 1 entered, 2 exited, ordered by (old state, flag): every
    (state, 0), and (state, flag) where some transition sets the flag. Channels and latents are
    lifted as `with_odour` lifts them; twin states must hold the same flag."""
    room, N = world.latents['room'].label, world.N

    def flag(s, nxt):
        return np.where((room[s] == 2) & (room[nxt] < 2), 1,
                        np.where((room[s] < 2) & (room[nxt] == 2), 2, 0))

    reach = np.zeros((N, 3), bool)
    reach[:, 0] = True
    U = sum(world.transition).tocoo()
    reach[U.col, flag(U.row, U.col)] = True
    orig, f = np.nonzero(reach)
    n = len(orig)
    pos = np.full((N, 3), -1, np.int64)
    pos[orig, f] = np.arange(n)

    def lift_transition(T):
        R = T[orig].tocoo()
        return sp.csr_matrix((R.data, (R.row, pos[R.col, flag(orig[R.row], R.col)])), shape=(n, n))

    def classes(*keys):
        return np.unique(np.stack(keys, 1), axis=0, return_inverse=True)[1].ravel()

    start = np.zeros(n)
    start[pos[:, 0]] = world.start
    latents = {name: replace(lat, label=lat.label[orig], base=classes(lat.base[orig], f))
               for name, lat in world.latents.items()}
    for k, name in ((1, 'entered'), (2, 'exited')):
        latents[name] = Latent(name, ('clear', 'set'), (f == k).astype(np.int64),
                               classes(orig, (f > 0) & (f != k)), 'sensor_memory',
                               note=f'{name} flag: set by the last transition, cleared on the next step')
    return replace(world, transition=[lift_transition(T) for T in world.transition], start=start,
                   pose=world.pose[orig], latents=latents,
                   channels={name: senses.lift(ch, orig) for name, ch in world.channels.items()},
                   legacy_start=False)


def _depends(world: World, mean: np.ndarray, first: tuple) -> tuple:
    """`first` plus the room and side latents whose twin states differ in `mean`."""
    return (*first, *(k for k in ('room', 'side') if layouts.varies(mean, world.latents[k].base)))


def make_matched(condition, side=6, contrast=80, predict_cues=False, start='link',
                 stub=layouts.CORRECTED['stub'], link=layouts.CORRECTED['link'], **knobs) -> World:
    """The world of one condition (module docstring). `knobs` are the condition's own, with the
    defaults of KNOBS; an unknown knob raises. start: 'link' or 'uniform' (module docstring).
    stub, link: parameters of the layout (module docstring, geometry). `params` holds the
    layout's parameters, the odour record when there is one, and under 'matched' every argument
    of this call: `make_matched(**world.params['matched'])` rebuilds the world."""
    if condition not in CONDITIONS:
        raise ValueError(f'condition must be one of {CONDITIONS}, got {condition!r}')
    extra = sorted(set(knobs) - set(KNOBS[condition]))
    if extra:
        raise TypeError(f'{condition}: unknown knobs {extra}; it takes {sorted(KNOBS[condition])}')
    k = {**KNOBS[condition], **knobs}
    q = float(k['q']) if condition == 'path_integration' else 0.0 if condition == 'junction' else 0.5
    if condition == 'path_integration' and not 0 <= q <= 0.5:
        raise ValueError('path_integration: q must be in [0, 0.5]')
    if start not in ('uniform', 'link'):
        raise ValueError(f"start must be 'uniform' or 'link', got {start!r}")
    geometry = dict(stub=int(stub), link=int(link))
    world = layouts.make('rooms_contrast', side=side, contrast=contrast, **geometry)
    if start == 'link':
        world = link_start(world)
    world = _with_flags(_randomise_destination(world, q))
    label = world.latents['side'].label
    channels = dict(world.channels)
    if condition == 'doorway_cue':
        mean = np.where(world.latents['entered'].label == 1, np.where(label == 0, 1.0, -1.0), 0.0)[:, None]
        channels['cue'] = TableChannel('cue', mean, k['sigma'], _depends(world, mean, ('entered',)), predict_cues)
    elif condition in ('texture', 'odour'):
        room = world.latents['room'].label
        cells = {(int(c), int(r)): int(v) for (c, r, _), v in zip(world.pose, room) if v < 2}
        if condition == 'texture':
            mean = senses.touch(world, texture={cell: 1.0 - 2.0 * v for cell, v in cells.items()}).mean()
            channels['touch'] = TableChannel('touch', mean, k['sigma'], _depends(world, mean, ('pose',)),
                                             predict_cues)
        else:
            world = senses.with_odour(world, cells, k['p_sniff'], k['confusion'], k['trace_steps'])
            ch = world.channels['odour']
            channels = {**world.channels, 'odour': CategoricalChannel('odour', ch.P, ch.depends_on, predict_cues)}
    params = {**world.params, 'family': 'matched',
              'matched': dict(condition=condition, side=int(side), contrast=int(contrast),
                              predict_cues=bool(predict_cues), start=start, **geometry, **k)}
    return replace(world, name=f'matched({condition})', params=params, channels=channels)


def calibrated(condition, target=0.9, n=200, T=1000, seed=0, tol=0.005, max_iter=30, lo=None, hi=None,
               **kw) -> dict:
    """The condition with its knob (BRACKET) set so that the exit bound on `side` equals `target`
    within `tol`, on n random-walk paths of T steps with the given seed. `kw` goes to
    `make_matched`; lo and hi replace the bracket. Raises ValueError (from `calibrate`) when the
    bracket does not hold the target. The default tol is stricter than calibrate.ACCEPT.

    Returns world, knob (name), value, bound (the `exit_bound` dict of the returned world: mean,
    se, n_events, ...) and calibration (the `calibrate` record plus target, tol, n, T, seed)."""
    if condition not in BRACKET:
        raise ValueError(f'{condition!r} has no knob to calibrate; choose one of {tuple(BRACKET)}')
    name, lo0, hi0 = BRACKET[condition]
    measured = {}

    def build(x):
        return make_matched(condition, **{**kw, name: x})

    def measure(world):
        x = world.params['matched'][name]
        measured[x] = exit_bound(world, WALK, 'side', n, T, seed)
        return measured[x]['mean']

    record = calibrate(build, lo0 if lo is None else lo, hi0 if hi is None else hi, target, measure,
                       tol, max_iter)
    return dict(world=build(record['knob']), knob=name, value=record['knob'], bound=measured[record['knob']],
                calibration=dict(record, target=target, tol=tol, n=n, T=T, seed=seed))


def lag_keys(r: dict) -> list:
    """(key, which, lag_eps) for every lag of one latent's `oracle.run` result: 'discriminating',
    'moved' (the primary kl_eps) and oracle.lag_key(e) for every kl_eps e of the run. `which`
    and `lag_eps` are the arguments `oracle.delays` and `oracle.first_payoff_after` take."""
    return ([('discriminating', 'discriminating', None), ('moved', 'moved', None)]
            + [(oracle.lag_key(e), 'moved', e) for e in r['lag_moved_eps']])


def lag_array(r: dict, which: str, lag_eps) -> np.ndarray:
    """The lag array of `lag_keys`' (which, lag_eps), read by key from the result."""
    if which == 'discriminating':
        return r['lag_discriminating']
    return r['lag_moved'] if lag_eps is None else r['lag_moved_eps'][lag_eps]


def _at_exit(r: dict, event: np.ndarray) -> dict:
    """Value and delay of one latent's `oracle.run` result at the exit events: value[k] averaged
    over the events, and every lag of `lag_keys` at the events with a payoff (next_payoff equal
    to the step, as `oracle.delays` counts a payoff). An event with lag -1 has no information
    behind it.

    value[1] uses the action observation of the step, so an exit has a payoff only when the
    next action is forward (the mark comes into view)."""
    pay = event & (r['next_payoff'] == np.arange(event.shape[1]))
    out = dict(n_events=int(event.sum()), value={k: float(v[event].mean()) for k, v in r['value'].items()},
               delay={})
    for key, which, lag_eps in lag_keys(r):
        lag = lag_array(r, which, lag_eps)[pay]
        kept = lag[lag >= 0]
        out['delay'][key] = dict(median=float(np.median(kept)) if kept.size else float('nan'),
                                 n=int(kept.size), n_onsets=int(pay.sum()),
                                 n_no_information=int((lag < 0).sum()))
    return out


def _after_exit(r: dict, exited: np.ndarray, entered: np.ndarray) -> dict:
    """The delay of one visit: for every exit event, the first payoff onset at or after it and
    before the next entry into a room (`oracle.first_payoff_after`), and the lag at that onset,
    for every lag of `lag_keys`. `wait` is the number of steps from the exit to the onset. An
    exit with no such onset needs no memory of the side: the mark came into view while the side
    was still in the current input, or the agent went back into a room first."""
    out = {}
    for key, which, lag_eps in lag_keys(r):
        d = oracle.first_payoff_after({'side': r}, 'side', exited, until=entered, which=which,
                                      lag_eps=lag_eps)
        some = d['delays'].size > 0
        out[key] = dict(median_delay=float(np.median(d['delays'])) if some else float('nan'),
                        median_wait=float(np.median(d['waits'])) if some else float('nan'),
                        n=int(d['delays'].size), n_events=d['n_events'],
                        n_no_payoff=d['n_no_payoff'], n_no_information=d['n_no_information'])
    return out


def quantities(world, n=200, T=1000, seed=0, ks=(1, 5, 20)) -> dict:
    """The four quantities for `side` on n random-walk paths of T steps.

    `oracle.summary` (bound, value per k, delay under every lag of `lag_keys`, precision), over
    every step and every payoff onset of the paths. Most onsets are on the arm, where the mark
    is in view again, and are common to every condition. Two entries restrict to the exit events:
      exit_bound  the matching statistic on the same paths and observations, equal to
                  `calibrate.exit_bound(world, WALK, 'side', n, T, seed)`.
      at_exit     `_at_exit`: value per k and both delays at the exit events.
      after_exit  `_after_exit`: both delays at the first payoff onset after each exit."""
    states, actions = world.sample_paths(RandomWalk(), n, T, seed)
    obs = world.observe(states, actions, seed)
    res = oracle.run(world, WALK, states, obs, latents=['side'], ks=ks)
    del obs
    event = world.latents['exited'].label[states] == 1
    out = oracle.summary(world, res, 'side')
    out['exit_bound'] = dict(event_mean(res['side']['bound'], event), n=n, T=T, seed=seed)
    out['at_exit'] = _at_exit(res['side'], event)
    out['after_exit'] = _after_exit(res['side'], event, world.latents['entered'].label[states] == 1)
    return out
