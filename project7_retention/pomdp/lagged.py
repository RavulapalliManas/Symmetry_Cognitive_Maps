"""The cue-lag family: one cue about one hidden variable, seen exactly L steps before the
observation it predicts and out of view when that observation arrives.

    make_lagged(L, payoff_len, sigma, a, payoff_views=1, refractory=False) -> World
    calibrated(L, payoff_len, target)      sigma set so the bound at the cue step equals target
    quantities(world)                      bound, predictive value and delay per cue event

Nothing here has been trained on.

Why a timer. Under a random walk the number of steps between a cue at a place and a payoff at
another place is random. Here the lag is a timer in the Markov state, as the trace interval of
trace conditioning: the payoff arrives a fixed number of steps after the cue, wherever the
agent is.

World. layouts 'rooms_contrast' at contrast 0 (no junction mark), head direction 'full', the
speed bit, vision sigma 0, start uniform over the link: the `none` route of matched.py, with
four additions. Geometry: the layout's own defaults (stub 7, link 0), not layouts.CORRECTED,
which the routes of matched.py use. CORRECTED removes a predictive value that the dead ends
give to `side`. Here the payoff is not a view and the hidden variable is `last_room`, whose
twins share their layout state, so no view of either geometry tells them apart (tested), and
the small geometry keeps the state count low. `stub` and `link` build another geometry.
  randomised destination
               At the entry, as in matched.py with q = 0.5. At the exit: a forward step from a
               door cell to the arm lands on the first arm cell of side A or of side B with
               probability 1/2 each, same heading, whichever door it left. Each is equivalent to
               an experimenter who places the animal in a randomly chosen compartment.
  visit_ended  One bit of sensor memory: set by a room-to-door step, kept while the agent stays
               on the door cell, cleared by the step that leaves the door cell. It tells an exit
               from a door cell the agent reached from the arm and left again.
  exit step    A door-to-arm step taken with `visit_ended` set. It ends the visit to the room of
               that door. A door-to-arm step with the bit clear ends no visit and starts no timer.
  timer        idle, or (j, room) for j = 0 .. L + n - 1 (n = `payoff_len`). The exit step sets
               (0, room of the visit). Every later step adds 1 to j, a turn or a stop included.
               After j = L + n - 1 the timer is idle. An exit step while the timer runs restarts
               it with the new room, and the payoff of the earlier exit is not delivered. A
               second exit needs 8 steps (turn twice, door, room, turn twice, door, arm), so
               a restart can pre-empt a payoff step only at j >= 8: never for L + n - 1 < 8.
  refractory   False (the default) restarts as above. True: an exit step while the timer runs
               starts no timer and shows no cue; the timer goes on to its payoff and idles
               after j = L + n - 1. No payoff is then pre-empted at any L.
A state is (layout state, visit_ended, timer); only the states reachable from the start are
kept, ordered by (layout state, visit_ended, timer). The lifted chain projects onto the chain of
the layout with both randomised destinations.

Registry.
  last_room    values A, B, none: the room stored in the timer; none when the timer is idle.
               `base` pairs the two states that differ only in the stored room (same layout
               state, same visit_ended, same j); an idle state is a singleton. The arm the agent
               lands on is independent of the room it left, so the pose after the exit carries no
               information about `last_room`, and with contrast 0 no view tells its twins apart.
  timer        values idle, 0 .. L + n - 1. `visit_ended`: clear, set. Both 'sensor_memory'.
Channels.
  cue          input only (`predicted=False` unless `predict_cues`): mean +1 for room A and -1
               for room B at j = 0, 0 at every other state, Gaussian noise `sigma`, the
               calibrated knob.
  payoff       predicted, no noise: mean +a for A and -a for B while L <= j <= L + n - 1, 0
               otherwise. The first payoff observation arrives exactly L steps after the cue.
               `payoff_views` = v columns, each the same +a / -a: v payoff features of amplitude
               a, all shown at the same steps. The predicted dimensions are D = 147 + v, and
               the oracle's value averages over D (oracle.py), so at the prediction step V_k is
               v / (147 + v) times the squared payoff difference summed over steps, and V_1
               there rises with v as well as V_k (tests).
  vision, hd, speed   the layout's, lifted.

Matching statistic: `cue_bound`, the mean oracle bound on `last_room` over the cue steps
(j = 0). The prior at a cue step is 1/2 (the room is randomised at the entry), and the paths and
the cue noise do not depend on L or n, so the calibrated sigma is the same for every L and n.

What the oracle's delay counts. The oracle places a payoff at the step where the prediction is
made: value[1] > 0 at the step with j = L - 1, whose next observation is the first payoff. Its
lag there is L - 1 when the cue was the last lag event. The observation itself arrives one step
later, L steps after the cue.

Peak memory (stated before launch). States: at most poses x (1 + 2 (L + n)), 30,552 at L = 32
with the 456 poses of side 6, plus the door states with `visit_ended` set. Only reachable states
are kept (a small j exists only near a door): N is 516 at L = 2, 648 at L = 4, 1,440 at L = 8,
7,492 at L = 16 and 22,340 at L = 32 (n = 1), and 1,872, 3,100 and 6,564 at L = 8 with n = 2, 4
and 8. The tests assert these numbers. For n = 200 paths of T = 1,000 steps and ks up to 16:
  sampled views             n x (T + 1) x 147 x 8 bytes = 235 MB
  no-observation marginals  (T + 1) x N x 8 bytes: 179 MB at N = 22,340
  beliefs                   chunk x N x 8 bytes per array, about 12 arrays; `chunk_for` sets
                            chunk = BELIEF_BYTES / (8 N), so one array is at most 25 MB and the
                            set 300 MB for every N (chunk = 139 at N = 22,340)
  propagated tables         max(ks) x N x 148 x 8 bytes: 423 MB at N = 22,340 and max(ks) = 16
  lifted tables             N x 147 x 8 bytes, two copies while lifting: 53 MB at N = 22,340
About 1.2 GB at L = 32 by this count. Measured peak resident memory of the sweep rows
(analysis/pomdp_matched.py, /usr/bin/time): 1.53 GB at L = 32, 0.95 GB at L = 16, 0.91 GB for
the payoff-length rows, under the 2 GB ceiling. Time grows with N: one oracle run costs about
N x n x T belief updates, and a calibration takes 10 runs (84 minutes at L = 32, one core).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import scipy.sparse as sp

from project7_retention.policies import RandomWalk
from project7_retention.pomdp import layouts, oracle, senses
from project7_retention.pomdp.calibrate import WALK, calibrate, event_bound, event_mean
from project7_retention.pomdp.channels import CategoricalChannel, TableChannel
from project7_retention.pomdp.matched import _randomise_destination, door_cells, lag_keys, link_start
from project7_retention.pomdp.model import Latent, World

AMPLITUDE = 80 / 255            # the payoff amplitude: the junction mark of the contrast family
LAGS = (2, 4, 8, 16, 32)        # the cue-lag sweep, payoff_len = 1
LENGTHS = (1, 2, 4, 8)          # the payoff-length sweep, L = LENGTH_LAG
LENGTH_LAG = 8
BRACKET = (0.0, 8.0)            # sigma; the bound falls as sigma rises
BELIEF_BYTES = 25e6             # one belief array of the oracle (module docstring)
CUE_SENSES = ('vision', 'touch', 'odour')     # the carriers of the cue (S2, make_lagged)
SENSE_LAGS = (8, 16, 32)                      # S2: the lags that can be scored (EXPERIMENT_LEDGER.md section 28)
SENSE_BRACKET = dict(vision=('sigma', 0.0, 8.0), touch=('sigma', 0.0, 64.0), odour=('confusion', 0.0, 0.5))


def chunk_for(N: int) -> int:
    """Paths the oracle filters at a time so that one belief array holds BELIEF_BYTES."""
    return int(max(1, min(500, BELIEF_BYTES // (8 * N))))


def _with_timer(world: World, L: int, n: int, refractory: bool = False, hold: bool = False) -> World:
    """The world with `visit_ended` and the timer in the Markov state (module docstring). Code of
    a new state: visit_ended x C + timer, C = 1 + 2 (L + n); timer 0 is idle and
    1 + 2 j + r is (j, room r). Channels and latents are lifted as `with_odour` lifts them.
    refractory: an exit step while the timer runs advances the timer instead of restarting it.
    hold (added 2026-11-20, the touch cue of S2): at j = 0 a step that stays on the same cell (a turn or
    a stop) keeps j = 0; the timer runs from the first step onto another cell."""
    room, side, on_door, N = world.latents['room'].label, world.latents['side'].label, door_cells(world), world.N
    cell = world.latents['position'].label
    if (side[on_door] > 1).any():
        raise ValueError('a door cell has no side')
    C = 1 + 2 * (L + n)
    timer = np.arange(C)
    advance = np.where((timer > 0) & (timer + 2 < C), timer + 2, 0)

    def after(code, s, nxt):
        ended, tm = np.divmod(code, C)
        keep = np.where((room[s] < 2) & on_door[nxt], 1, np.where(on_door[s] & on_door[nxt], ended, 0))
        exit_step = on_door[s] & ~on_door[nxt] & (room[nxt] == 2) & (ended == 1)
        if refractory:
            exit_step = exit_step & (tm == 0)
        nxt_tm = advance[tm]
        if hold:
            nxt_tm = np.where(((tm == 1) | (tm == 2)) & (cell[s] == cell[nxt]), tm, nxt_tm)
        return keep * C + np.where(exit_step, 1 + side[s], nxt_tm)

    U = sum(world.transition).tocoo()
    es, en = U.row[U.data > 0], U.col[U.data > 0]
    step = after(np.arange(2 * C)[None, :], es[:, None], en[:, None])        # (edges, codes)
    target = np.broadcast_to(en[:, None], step.shape)
    reach = np.zeros((N, 2 * C), bool)
    reach[world.start > 0, 0] = True
    while True:
        src = reach[es]
        new = reach.copy()
        new[target[src], step[src]] = True
        if new.sum() == reach.sum():
            break
        reach = new
    orig, code = np.nonzero(reach)
    n_new = len(orig)
    pos = np.full((N, 2 * C), -1, np.int64)
    pos[orig, code] = np.arange(n_new)

    def lift_transition(T):
        R = T[orig].tocoo()
        return sp.csr_matrix((R.data, (R.row, pos[R.col, after(code[R.row], orig[R.row], R.col)])),
                             shape=(n_new, n_new))

    def classes(*keys):
        return np.unique(np.stack(keys, 1), axis=0, return_inverse=True)[1].ravel()

    ended, tm = np.divmod(code, C)
    j, r = np.where(tm > 0, (tm - 1) // 2, -1), np.where(tm > 0, (tm - 1) % 2, 2)
    start = np.zeros(n_new)
    live = np.flatnonzero(world.start > 0)
    start[pos[live, 0]] = world.start[live]
    latents = {name: replace(lat, label=lat.label[orig], base=classes(lat.base[orig], code))
               for name, lat in world.latents.items()}
    latents['last_room'] = Latent('last_room', ('A', 'B', 'none'), r, classes(orig, ended, j),
                                  'changes_at_doorway',
                                  note='room of the visit that just ended, held by the timer; twins differ '
                                       'only in the stored room; an idle state is a singleton')
    latents['timer'] = Latent('timer', ('idle', *(str(k) for k in range(L + n))), j + 1,
                              classes(orig, ended, r), 'sensor_memory',
                              note='steps since the exit step; idle after L + n - 1')
    latents['visit_ended'] = Latent('visit_ended', ('clear', 'set'), ended, classes(orig, tm), 'sensor_memory',
                                    note='set by a room-to-door step, cleared by the step that leaves the door cell')
    return replace(world, transition=[lift_transition(T) for T in world.transition], start=start,
                   pose=world.pose[orig], latents=latents,
                   channels={name: senses.lift(ch, orig) for name, ch in world.channels.items()},
                   legacy_start=False)


def make_lagged(L, payoff_len=1, sigma=1.0, a=AMPLITUDE, side=6, predict_cues=False, stub=None,
                link=None, payoff_views=1, refractory=False, cue_sense='vision', confusion=0.0, p_sniff=0.3,
                trace_steps=5, scene=None) -> World:
    """The cue-lag world (module docstring): the cue L steps before a payoff of `payoff_len`
    steps and `payoff_views` features of amplitude `a`, cue noise `sigma`. a = 0 is the value-zero
    control (owner decision 19 November 2026): the same states, poses and cue, a payoff channel of
    zeros, so the cue bound is unchanged and `last_room` has no predictive value. stub, link: parameters
    of the layout, passed on when not None. `params['lagged']` holds every argument of this call
    (stub and link only when given, payoff_views only when not 1, refractory only when True, so a
    world built before these existed keeps its spec_hash): `make_lagged(**world.params['lagged'])`
    rebuilds the world.

    cue_sense (added 2026-11-20, S2; CUE_SENSES): the sense that carries the cue. 'vision' (the
    default) is the channel `cue` above, unchanged. 'touch': channel `touch`, the same Gaussian +1 / -1
    with noise `sigma`, felt on every step the agent stays on the cell where the cue started (the timer
    holds j = 0 there, `_with_timer` hold); the payoff comes L steps after the last touch step, as after
    the one vision step. 'odour': channel `odour`, symbols (odour A, odour B, none): the room odour
    lingers for `trace_steps` = w steps after the exit (j = 0 .. w - 1), sniffed with probability
    `p_sniff` per step; a sniff reports the room's odour with probability 1 - `confusion` and the
    other odour with probability `confusion`; every other step reports none. The payoff comes L steps
    after the last step of the trace (payoff_lag = L + w - 1), so the last sniff is at least L steps
    before it. `sigma` is not used by odour and is stored as 0. Cue channels are inputs unless
    `predict_cues`. params['lagged'] records cue_sense and its knobs only for touch and odour, so the
    earlier worlds keep their spec hashes.

    scene (added 2026-11-20 for N3, scenes workstream): a dict of layouts scene options (scenes.SCENE_DEFAULTS
    keys, for example walls='natural') passed to the rooms_contrast layout. Recorded in params['lagged'] only
    when given, so every earlier world keeps its spec hash."""
    L, n, v = int(L), int(payoff_len), int(payoff_views)
    if L < 1 or n < 1 or v < 1 or sigma < 0 or a < 0:
        raise ValueError('L, payoff_len and payoff_views must be >= 1, sigma >= 0 and a >= 0')
    if cue_sense not in CUE_SENSES:
        raise ValueError(f'cue_sense must be one of {CUE_SENSES}, got {cue_sense!r}')
    odour = cue_sense == 'odour'
    w = int(trace_steps) if odour else 1
    if odour and (w < 1 or not 0 <= confusion <= 1 or not 0 <= p_sniff <= 1):
        raise ValueError('odour: trace_steps >= 1, confusion and p_sniff in [0, 1]')
    if odour:
        sigma = 0.0
    L_pay = L + w - 1
    geometry = {name: int(x) for name, x in (('stub', stub), ('link', link)) if x is not None}
    extra = {**({'payoff_views': v} if v != 1 else {}), **({'refractory': True} if refractory else {}),
             **({'cue_sense': cue_sense} if cue_sense != 'vision' else {}),
             **(dict(confusion=float(confusion), p_sniff=float(p_sniff), trace_steps=w) if odour else {})}
    scene = dict(scene) if scene else {}
    if scene:
        extra['scene'] = scene
    base = link_start(layouts.make('rooms_contrast', side=side, contrast=0, **geometry, **scene))
    world = _with_timer(_randomise_destination(base, 0.5, 0.5), L_pay, n, bool(refractory),
                        hold=cue_sense == 'touch')
    j, room = world.latents['timer'].label - 1, world.latents['last_room'].label
    sign = np.select([room == 0, room == 1], [1.0, -1.0], 0.0)
    if odour:
        P = np.zeros((world.N, 3))
        P[:, 2] = 1.0
        on = (j >= 0) & (j <= w - 1) & (room < 2)
        P[on] = 0.0
        P[on, room[on]] = p_sniff * (1.0 - confusion)
        P[on, 1 - room[on]] = p_sniff * confusion
        P[on, 2] = 1.0 - p_sniff
        cue = {'odour': CategoricalChannel('odour', P, ('timer', 'last_room'), predict_cues)}
    else:
        cue = {('touch' if cue_sense == 'touch' else 'cue'):
               TableChannel('touch' if cue_sense == 'touch' else 'cue', np.where(j == 0, sign, 0.0)[:, None],
                            sigma, ('timer', 'last_room'), predict_cues)}
    channels = {**world.channels, **cue,
                'payoff': TableChannel('payoff', np.repeat(np.where(j >= L_pay, a * sign, 0.0)[:, None], v, 1),
                                       0.0, ('timer', 'last_room'), True)}
    params = {**world.params, 'family': 'lagged',
              'lagged': dict(L=L, payoff_len=n, sigma=float(sigma), a=float(a), side=int(side),
                             predict_cues=bool(predict_cues), **geometry, **extra)}
    name = f'lagged(L={L}, n={n}' + ''.join(f', {k}={x}' for k, x in extra.items()) + ')'
    return replace(world, name=name, params=params, channels=channels)


def cue_bound(world, n=200, T=1000, seed=0) -> dict:
    """The matching statistic: `calibrate.event_bound` on `last_room` at the cue steps (j = 0)."""
    return event_bound(world, WALK, 'last_room', 'timer', 1, n, T, seed, chunk=chunk_for(world.N))


def calibrated(L, payoff_len=1, target=0.9, n=200, T=1000, seed=0, tol=0.005, max_iter=30, lo=None,
               hi=None, **kw) -> dict:
    """The world with sigma set so that `cue_bound` equals `target` within `tol`, on n
    random-walk paths of T steps with the given seed. `kw` goes to `make_lagged`; lo and hi
    replace BRACKET. Raises ValueError (from `calibrate`) when the bracket does not hold the
    target. Returns what `matched.calibrated` returns."""
    measured = {}

    def build(x):
        return make_lagged(L, payoff_len, **{**kw, 'sigma': x})

    def measure(world):
        x = world.params['lagged']['sigma']
        measured[x] = cue_bound(world, n, T, seed)
        return measured[x]['mean']

    record = calibrate(build, BRACKET[0] if lo is None else lo, BRACKET[1] if hi is None else hi, target,
                       measure, tol, max_iter)
    return dict(world=build(record['knob']), knob='sigma', value=record['knob'], bound=measured[record['knob']],
                calibration=dict(record, target=target, tol=tol, n=n, T=T, seed=seed))


def cue_events(world, states) -> dict:
    """One entry per cue step (timer at j = 0) of the paths `states` (n, T + 1).

    cue (n, T + 1) bool, path, step, room (0 = A, 1 = B), and the fate of the event:
      restarted   another cue step lies in (t, t + L]: the timer restarted before the payoff
                  (never in a refractory world)
      truncated   not restarted, and t + L > T: the path ends before the payoff
      delivered   the rest: the first payoff observation is in the path, at t + L"""
    L, T = world.params['lagged']['L'], states.shape[1] - 1
    cue = world.latents['timer'].label[states] == 1
    i, t = np.nonzero(cue)
    count = np.cumsum(cue, axis=1)
    restarted = count[i, np.minimum(t + L, T)] > count[i, t]
    truncated = ~restarted & (t + L > T)
    return dict(cue=cue, path=i, step=t, room=world.latents['last_room'].label[states[i, t]],
                restarted=restarted, truncated=truncated, delivered=~restarted & ~truncated)


def _next_true(x: np.ndarray) -> np.ndarray:
    """(n, T + 1) int: the smallest u >= t with x[:, u], or -1."""
    last = x.shape[1]
    nxt = np.minimum.accumulate(np.where(x, np.arange(last), last)[:, ::-1], axis=1)[:, ::-1]
    return np.where(nxt < last, nxt, -1)


def _spread(x: np.ndarray) -> dict:
    some = x.size > 0
    return dict(median=float(np.median(x)) if some else float('nan'), min=int(x.min()) if some else -1,
                max=int(x.max()) if some else -1, n=int(x.size))


def quantities(world, n=200, T=1000, seed=0, ks=(1, 5)) -> dict:
    """The quantities of `last_room` on n random-walk paths of T steps. Every count is taken
    from the arrays.

      N, events      states of the world; cue steps by fate (`cue_events`).
      cue_bound      `event_mean` of the bound at every cue step: the matching statistic, equal
                     to `cue_bound(world, n, T, seed)`.
      before_payoff  `event_mean` of the bound at the step before the payoff (j = L - 1) of the
                     delivered events, with `at_cue`, the mean bound of the same events at their
                     cue step, and `max_change`, the largest |difference| per event.
      arrival        steps from the cue to the first nonzero payoff observation, over the
                     delivered events: median, min, max, n, n_equal_L, and n_sign_correct (the
                     observation is +a for room A and -a for room B).
      value[k]       V_k: `all_steps` (mean over every step, with n), `at_prediction` (mean over
                     the delivered events at j = L - 1) and `at_cue` (mean over every cue step).
      delay[key]     `oracle.first_payoff_after` from every cue step, stopped by the next cue
                     step, for every lag of `matched.lag_keys`: the lag at the first payoff onset
                     (median, min, max, n, n_equal_L_minus_1), the wait from the cue to the onset,
                     and the counts n_events, n_no_payoff, n_no_information.
      summary        `oracle.summary` over every step and onset.
      per_event      path, step, room, fate, the cue observation, the bound at the cue step and,
                     for delivered events, at j = L - 1 (nan otherwise), and the arrival.

    Peak memory: module docstring."""
    p = world.params['lagged']
    L, a = p['L'], p['a']
    states, actions = world.sample_paths(RandomWalk(), n, T, seed)
    obs = world.observe(states, actions, seed)
    res = oracle.run(world, WALK, states, obs, latents=['last_room'], ks=ks, chunk=chunk_for(world.N))
    cue_obs, payoff = obs['cue'][..., 0], obs['payoff'][..., 0]      # every payoff column is the same
    del obs
    r, ev = res['last_room'], cue_events(world, states)
    i, t, ok = ev['path'], ev['step'], ev['delivered']
    io, to = i[ok], t[ok]
    first = _next_true(payoff != 0)[i, np.minimum(t + 1, T)]
    arrival = np.where((t < T) & (first >= 0), first - t, -1)
    before = np.zeros(states.shape, bool)
    before[io, to + L - 1] = True
    at_cue = r['bound'][i, t]
    at_before = np.full(len(i), np.nan)
    at_before[ok] = r['bound'][io, to + L - 1]
    fate = np.select([ev['restarted'], ev['truncated']], ['restarted', 'truncated'], 'delivered')
    out = dict(N=world.N, n=n, T=T, seed=seed,
               events=dict(n=int(len(i)), delivered=int(ok.sum()), restarted=int(ev['restarted'].sum()),
                           truncated=int(ev['truncated'].sum())),
               cue_bound=dict(event_mean(r['bound'], ev['cue']), n=n, T=T, seed=seed),
               before_payoff=dict(event_mean(r['bound'], before),
                                  at_cue=float(at_cue[ok].mean()) if ok.any() else float('nan'),
                                  max_change=float(np.abs(at_before[ok] - at_cue[ok]).max()) if ok.any()
                                  else float('nan')),
               arrival=dict(_spread(arrival[ok]), n_equal_L=int((arrival[ok] == L).sum()),
                            n_sign_correct=int((payoff[io, to + L] == np.where(ev['room'][ok] == 0, a, -a)).sum())),
               value={k: dict(all_steps=float(v.mean()), n=int(v.size),
                              at_prediction=float(v[io, to + L - 1].mean()), at_cue=float(v[i, t].mean()))
                      for k, v in r['value'].items()},
               delay={})
    for key, which, lag_eps in lag_keys(r):
        d = oracle.first_payoff_after(res, 'last_room', ev['cue'], until=ev['cue'], which=which, lag_eps=lag_eps)
        lag, wait = _spread(d['delays']), _spread(d['waits'])
        out['delay'][key] = dict(lag, n_equal_L_minus_1=int((d['delays'] == L - 1).sum()),
                                 median_wait=wait['median'], min_wait=wait['min'], max_wait=wait['max'],
                                 n_events=d['n_events'], n_no_payoff=d['n_no_payoff'],
                                 n_no_information=d['n_no_information'])
    out['summary'] = oracle.summary(world, res, 'last_room')
    out['per_event'] = dict(path=i, step=t, room=ev['room'], fate=fate, cue_obs=cue_obs[i, t], bound_cue=at_cue,
                            bound_before_payoff=at_before, arrival=arrival)
    return out


# ---------------------------------------------------------------- S2: the cue through each sense
# Added 2026-11-20. make_lagged(cue_sense=...) builds the worlds; the functions below measure them.
def payoff_lag(world) -> int:
    """Steps from the cue onset (j = 0) to the first payoff observation: L, or L + trace_steps - 1 for
    the odour cue (make_lagged)."""
    p = world.params['lagged']
    return int(p['L']) + (int(p['trace_steps']) - 1 if p.get('cue_sense') == 'odour' else 0)


def prediction_bound(world, n=200, T=1000, seed=0) -> dict:
    """The S2 matching statistic: `calibrate.event_bound` on `last_room` at the prediction steps, the
    steps with j = payoff_lag - 1 (timer label payoff_lag), whose next observation is the first payoff.
    It is the same statistic for every sense: the bound after the cue has ended, when the payoff is
    predicted. For the vision cue it equals the bound at the cue step up to observations that move the
    filter later (reported by `sense_quantities` as at_onset)."""
    return event_bound(world, WALK, 'last_room', 'timer', payoff_lag(world), n, T, seed, chunk=chunk_for(world.N))


def calibrated_sense(cue_sense, L, target=0.9, n=200, T=1000, seed=0, tol=0.005, max_iter=30, **kw) -> dict:
    """The S2 world with its cue knob (SENSE_BRACKET) set so that `prediction_bound` equals `target`
    within `tol`. `kw` goes to make_lagged. Returns what `calibrated` returns."""
    name, lo, hi = SENSE_BRACKET[cue_sense]
    measured = {}

    def build(x):
        return make_lagged(L, cue_sense=cue_sense, **{**kw, name: x})

    def measure(world):
        x = world.params['lagged'][name] if name in world.params['lagged'] else world.params['lagged']['sigma']
        measured[x] = prediction_bound(world, n, T, seed)
        return measured[x]['mean']

    record = calibrate(build, lo, hi, target, measure, tol, max_iter)
    return dict(world=build(record['knob']), knob=name, value=record['knob'], bound=measured[record['knob']],
                calibration=dict(record, target=target, tol=tol, n=n, T=T, seed=seed))


def sense_quantities(world, n=200, T=1000, seed=0, ks=(1, 5)) -> dict:
    """Oracle quantities of `last_room` for an S2 world, per cue event. An event starts at a cue onset
    (timer j = 0 at t and not at t - 1); in a refractory world no event restarts.

      prediction_bound  `event_mean` of the bound at the prediction steps (j = payoff_lag - 1).
      at_onset          mean bound at the onsets of the events that reach their prediction step.
      cue_steps         per event, the steps at j = 0 (touch: the contact steps) and, for odour, the
                        sniffs that reported an odour while the trace lasted; median, min, max, n.
      value[k]          V_k at the prediction steps and over all steps.
      delay[key]        `oracle.first_payoff_after` from every onset, stopped by the next onset, for
                        every lag of `matched.lag_keys`: median, min, max, n, a histogram of the lag
                        (values 0..payoff_lag + trace), n_no_payoff, n_no_information.
      precision         oracle.precision of `last_room` (d' per channel, twin pairs).
      summary           oracle.summary over every step and onset (bound, value, delays).
    Peak memory: as `quantities` (module docstring)."""
    L_pay = payoff_lag(world)
    states, actions = world.sample_paths(RandomWalk(), n, T, seed)
    obs = world.observe(states, actions, seed)
    res = oracle.run(world, WALK, states, obs, latents=['last_room'], ks=ks, chunk=chunk_for(world.N))
    sense = world.params['lagged'].get('cue_sense', 'vision')
    sniff = (obs['odour'] < 2) if sense == 'odour' else None
    del obs
    r = res['last_room']
    tl = world.latents['timer'].label[states]
    cue = tl == 1
    onset = cue & ~np.concatenate([np.zeros((n, 1), bool), cue[:, :-1]], 1)
    pred = tl == L_pay
    i, t = np.nonzero(onset)
    nxt = _next_true(pred)[i, t]
    ok = nxt >= 0
    # an onset reaches its prediction step if the first prediction step after it comes before the next onset
    nxt_on = _next_true(np.concatenate([onset[:, 1:], np.zeros((n, 1), bool)], 1))[i, t]
    ok &= (nxt_on < 0) | (nxt <= nxt_on)
    counts = []
    for ii, tt, ee in zip(i[ok], t[ok], nxt[ok]):
        if sense == 'odour':
            seg = (tl[ii, tt:ee + 1] >= 1) & (tl[ii, tt:ee + 1] <= world.params['lagged']['trace_steps'])
            counts.append(int((sniff[ii, tt:ee + 1] & seg).sum()))
        else:
            counts.append(int(cue[ii, tt:ee + 1].sum()))
    counts = np.asarray(counts, np.int64)
    out = dict(N=world.N, n=n, T=T, seed=seed, payoff_lag=L_pay, cue_sense=sense,
               events=dict(n_onsets=int(onset.sum()), n_reach_prediction=int(ok.sum())),
               prediction_bound=dict({k: v for k, v in event_mean(r['bound'], pred).items()
                                      if k not in ('values', 'path')}, n=n, T=T, seed=seed),
               at_onset=float(r['bound'][i[ok], t[ok]].mean()) if ok.any() else float('nan'),
               cue_steps=_spread(counts),
               value={k: dict(at_prediction=float(v[pred].mean()) if pred.any() else float('nan'),
                              all_steps=float(v.mean()), n_prediction=int(pred.sum()), n=int(v.size))
                      for k, v in r['value'].items()},
               delay={})
    for key, which, lag_eps in lag_keys(r):
        d = oracle.first_payoff_after(res, 'last_room', onset, until=onset, which=which, lag_eps=lag_eps)
        lag = d['delays']
        out['delay'][key] = dict(_spread(lag), hist=np.bincount(lag[lag >= 0]).tolist() if lag.size else [],
                                 n_events=d['n_events'], n_no_payoff=d['n_no_payoff'],
                                 n_no_information=d['n_no_information'])
    out['summary'] = oracle.summary(world, res, 'last_room')
    out['precision'] = out['summary']['precision']
    return out
