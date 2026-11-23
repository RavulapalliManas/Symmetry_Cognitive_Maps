"""The cue-lag family (pomdp/lagged.py).

1. The world: states, registry, channels, and the chain it projects onto.
2. The timer on sampled paths, recounted from the cells alone.
3. Ground truth: the posterior at the cue, the bound until the payoff, the arrival of the payoff
   and the predictive value have closed forms, and the oracle returns them.
4. The delay under every lag definition.
5. Calibration: the bound at the cue step, the same sigma for every L and payoff length.

Sizes. 200 random-walk paths of 1,000 steps, seed 0. Every printed number states its n.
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
from project7_retention.pomdp import lagged, layouts, matched, oracle
from project7_retention.pomdp.calibrate import ACCEPT, WALK

FORWARD = 2
N_PATHS, T_STEPS = 200, 1000
SIGMA = 0.7
EXACT = 1e-12
STATES = {(2, 1): 516, (4, 1): 648, (8, 1): 1440, (16, 1): 7492, (32, 1): 22340,
          (8, 2): 1872, (8, 4): 3100, (8, 8): 6564}          # (L, payoff_len) -> N at side 6


@functools.lru_cache(maxsize=None)
def W(L, n=1, sigma=SIGMA, predict_cues=False):
    return lagged.make_lagged(L, n, sigma=sigma, predict_cues=predict_cues)


@functools.lru_cache(maxsize=None)
def paths(L, n=1):
    return W(L, n).sample_paths(RandomWalk(), N_PATHS, T_STEPS, seed=0)


@functools.lru_cache(maxsize=None)
def filt(L, n=1, ks=(1, 5)):
    """(world, states, cue and payoff observations, oracle result for `last_room`), seed 0."""
    w = W(L, n)
    st, ac = paths(L, n)
    obs = w.observe(st, ac, seed=0)
    r = oracle.run(w, WALK, st, obs, latents=['last_room'], ks=ks, chunk=lagged.chunk_for(w.N))['last_room']
    return w, st, obs['cue'][..., 0], obs['payoff'][..., 0], r


def analytic(sigma):
    """Mean posterior on the true value of a binary latent with prior 1/2 after one observation
    of mean +1 or -1 and Gaussian noise sigma."""
    return quad(lambda x: norm.pdf(x, 1.0, sigma) * expit(2.0 * x / sigma ** 2), 1 - 12 * sigma,
                1 + 12 * sigma, epsabs=1e-13, epsrel=1e-13)[0]


# ---------------------------------------------------------------- 1. the world
def test_states_and_memory_arithmetic():
    """The state counts of the module docstring, and the chunk that keeps one belief array at
    BELIEF_BYTES."""
    assert lagged.LAGS == (2, 4, 8, 16, 32) and lagged.LENGTHS == (1, 2, 4, 8) and lagged.LENGTH_LAG == 8
    assert lagged.AMPLITUDE == 80 / 255
    poses = layouts.make('rooms_contrast', side=6, contrast=0).N
    for (L, n), N in STATES.items():
        w = W(L, n)
        chunk = lagged.chunk_for(w.N)
        print(f'L = {L}, payoff_len = {n}: N = {w.N} of at most {poses} x (1 + 2 x {L + n}) + door states; '
              f'chunk {chunk}, one belief array {chunk * w.N * 8 / 1e6:.1f} MB')
        assert w.N == N <= (poses + 8) * (1 + 2 * (L + n))
        assert chunk * w.N * 8 <= lagged.BELIEF_BYTES and 1 <= chunk <= 500
    N = STATES[(32, 1)]
    views, marginals, tables = 200 * 1001 * 147 * 8, 1001 * N * 8, 16 * N * 148 * 8
    total = views + marginals + tables + 12 * lagged.BELIEF_BYTES + 2 * N * 147 * 8
    print(f'L = 32, ks up to 16: views {views / 1e6:.0f} MB, marginals {marginals / 1e6:.0f} MB, propagated '
          f'tables {tables / 1e6:.0f} MB, beliefs {12 * lagged.BELIEF_BYTES / 1e6:.0f} MB, total {total / 1e9:.2f} GB')
    assert total < 2e9


@pytest.mark.parametrize('L,n', [(2, 1), (8, 1), (8, 4)])
def test_registry_and_channels(L, n):
    w, a = W(L, n), lagged.AMPLITUDE
    base = layouts.make('rooms_contrast', side=6, contrast=0)
    orig = w.latents['position'].label * 4 + w.latents['heading'].label
    assert np.array_equal(w.pose, base.pose[orig]) and w.params['family'] == 'lagged' and w.params['contrast'] == 0
    assert lagged.make_lagged(**w.params['lagged']).spec_hash() == w.spec_hash()
    lat, timer, ended = w.latents['last_room'], w.latents['timer'], w.latents['visit_ended']
    assert lat.values == ('A', 'B', 'none') and timer.values == ('idle', *map(str, range(L + n)))
    assert (timer.dynamics, ended.dynamics, lat.dynamics) == ('sensor_memory', 'sensor_memory', 'changes_at_doorway')
    j, room = timer.label - 1, lat.label
    assert np.array_equal(room == 2, j < 0)                          # none exactly when the timer is idle
    # twins: same layout state, same visit_ended, same j, the other room; idle states are singletons
    count = np.bincount(lat.base)
    assert (count[lat.base[room == 2]] == 1).all() and (count[lat.base[room < 2]] == 2).all()
    pairs = np.argsort(lat.base, kind='stable')[np.repeat(count == 2, count)].reshape(-1, 2)
    s0, s1 = pairs.T
    assert np.array_equal(orig[s0], orig[s1]) and np.array_equal(j[s0], j[s1])
    assert np.array_equal(ended.label[s0], ended.label[s1]) and (room[s0] != room[s1]).all()
    # the layout's senses are lifted unchanged, so no view tells the twins of last_room apart
    for name in ('vision', 'hd'):
        assert np.array_equal(w.channels[name].mean(), base.channels[name].mean()[orig])
    prec = oracle.precision(w, 'last_room')
    assert prec['vision']['frac_positive'] == 0 and prec['hd']['frac_positive'] == 0
    assert prec['cue']['frac_positive'] > 0 and prec['payoff']['frac_positive'] > 0
    assert set(w.channels) == {'vision', 'hd', 'cue', 'payoff'} and set(w.action_channels) == {'speed'}
    # cue: +1 / -1 at j = 0 and nothing else; payoff: +a / -a while L <= j <= L + n - 1
    cue, pay = w.channels['cue'], w.channels['payoff']
    sign = np.select([room == 0, room == 1], [1.0, -1.0], 0.0)
    assert np.array_equal(cue.mean()[:, 0], np.where(j == 0, sign, 0.0)) and cue.sigma == SIGMA
    assert np.array_equal(pay.mean()[:, 0], np.where((j >= L) & (j <= L + n - 1), a * sign, 0.0)) and pay.sigma == 0
    assert (j == 0).sum() > 0 and ((j >= L).sum() > 0) and j.max() == L + n - 1
    assert not cue.predicted and pay.predicted and w.channels['vision'].predicted
    assert W(L, n, predict_cues=True).channels['cue'].predicted
    assert W(L, n, predict_cues=True).spec_hash() != w.spec_hash()
    # the start: uniform over the link, timer idle, visit_ended clear
    on = (w.latents['side'].label == 2) & (j < 0) & (ended.label == 0)
    assert np.array_equal(w.start > 0, on) and len(np.unique(w.start[on])) == 1 and not w.legacy_start
    # a cue step is on the first arm cell, facing away from the door: both arms, both rooms
    at = np.flatnonzero(j == 0)
    assert len(at) == 4 and (w.latents['room'].label[at] == 2).all() and (w.pose[at, 2] == 0).all()
    assert sorted(zip(w.latents['side'].label[at].tolist(), room[at].tolist())) == [(0, 0), (0, 1), (1, 0), (1, 1)]


def test_arguments():
    for kw in (dict(L=0), dict(L=4, payoff_len=0), dict(L=4, sigma=-1.0), dict(L=4, a=-0.1)):
        with pytest.raises(ValueError):
            lagged.make_lagged(**kw)
    w = lagged.make_lagged(4, a=0.5)
    assert np.abs(w.channels['payoff'].mean()).max() == 0.5 and w.params['lagged']['a'] == 0.5
    assert 'stub' not in w.params['lagged'] and 'link' not in w.params['lagged']


@pytest.mark.parametrize('L,n', [(2, 1), (8, 2)])
def test_the_lifted_chain_projects_onto_the_layout_with_both_randomised_destinations(L, n):
    """Summed over visit_ended and the timer, the chain is the layout's with the entry and the
    exit randomised: a door-to-room step and a door-to-arm step land on either side with
    probability 1/2, and every other step is the layout's."""
    base = matched.link_start(layouts.make('rooms_contrast', side=6, contrast=0))
    old = matched._randomise_destination(base, 0.5, 0.5)
    new = W(L, n)
    orig = new.latents['position'].label * 4 + new.latents['heading'].label
    proj = sp.csr_matrix((np.ones(new.N), (np.arange(new.N), orig)), shape=(new.N, old.N))
    for To, Tn in zip(old.transition, new.transition):
        assert abs(Tn @ proj - proj @ To).max() == 0
    assert np.array_equal(proj.T @ new.start, old.start)
    room, side, door = base.latents['room'].label, base.latents['side'].label, matched.door_cells(base)
    fwd = base.deterministic_next()
    assert door.sum() == 8 and (side[door] < 2).all()
    for a in range(4):
        split = np.flatnonzero(np.diff(old.transition[a].indptr) == 2)
        d = abs(old.transition[a] - base.transition[a]).tocsr()
        d.eliminate_zeros()
        assert set(np.unique(d.nonzero()[0])) == set(split)
        if a != FORWARD:
            assert len(split) == 0
            continue
        entry = np.flatnonzero((room == 2) & (room[fwd[a]] < 2))
        leave = np.flatnonzero(door & ~door[fwd[a]] & (room[fwd[a]] == 2))
        assert len(entry) == len(leave) == 2 and set(split) == set(entry) | set(leave)
        for s in split:
            row = old.transition[a][s]
            assert row.data.tolist() == [0.5, 0.5] and sorted(side[row.indices].tolist()) == [0, 1]
            assert (base.pose[row.indices, 2] == base.pose[s, 2]).all()                     # same heading
            assert (base.pose[row.indices, 0] == base.pose[fwd[a][s], 0]).all()            # the matching cell


# ---------------------------------------------------------------- 2. the timer on paths
def recount(world, states):
    """(j, room, visit_ended) at every step, from the cells of the path alone: j = -1 and
    room = 2 when the timer is idle. A refractory world starts the timer only when it was idle
    before the step."""
    p = world.params['lagged']
    refractory = p.get('refractory', False)
    last = p['L'] + p['payoff_len'] - 1
    g = layouts.contrast_geometry(p['side'])
    doors = {(g['door_a'][1], g['door_a'][0]): 0, (g['door_b'][1], g['door_b'][0]): 1}       # (col, row) -> room
    in_room = (world.latents['room'].label < 2).tolist()
    door = [doors.get((int(c), int(r)), -1) for c, r in world.pose[:, :2]]
    J, R, E = (np.empty(states.shape, np.int64) for _ in range(3))
    for i, path in enumerate(states.tolist()):
        j, r, ended, prev = -1, 2, 0, None
        for t, s in enumerate(path):
            if prev is not None:
                idle = j < 0
                if j >= 0:
                    j += 1
                    if j > last:
                        j, r = -1, 2
                if door[prev] >= 0 and door[s] < 0 and not in_room[s] and ended and (idle or not refractory):
                    j, r = 0, door[prev]                                                          # the exit step
                ended = 1 if in_room[prev] and door[s] >= 0 else ended if door[prev] >= 0 and door[s] >= 0 else 0
            J[i, t], R[i, t], E[i, t] = j, r, ended
            prev = s
    return J, R, E


@pytest.mark.parametrize('L,n', [(2, 1), (8, 1), (8, 4), (16, 1)])
def test_timer_follows_the_definition_on_random_walk_paths(L, n):
    w = W(L, n)
    st, _ = paths(L, n)
    J, R, E = recount(w, st)
    assert np.array_equal(w.latents['timer'].label[st] - 1, J)
    assert np.array_equal(w.latents['last_room'].label[st], R)
    assert np.array_equal(w.latents['visit_ended'].label[st], E)
    ev = lagged.cue_events(w, st)
    assert np.array_equal(ev['cue'], J == 0) and np.array_equal(ev['room'], R[J == 0])
    assert (ev['restarted'].astype(int) + ev['truncated'] + ev['delivered'] == 1).all()
    # the payoff of a delivered event is on the path at t + L .. and the timer reaches j = L there
    i, t = ev['path'][ev['delivered']], ev['step'][ev['delivered']]
    assert (J[i, t + L] == L).all() and (R[i, t + L] == ev['room'][ev['delivered']]).all()
    assert all((J[i, t + m] == m).all() for m in range(1, L))
    # the arm the agent lands on is independent of the room it left
    arm = w.latents['side'].label[st][J == 0]
    same, k = int((arm == ev['room']).sum()), len(arm)
    lo, hi = binom.interval(0.999, k, 0.5)
    table = [int(((ev['room'] == r) & (arm == s)).sum()) for r in (0, 1) for s in (0, 1)]
    print(f'L = {L}, payoff_len = {n}: {k} cue steps in {N_PATHS} paths of {T_STEPS} steps ({int(ev["delivered"].sum())} '
          f'delivered, {int(ev["restarted"].sum())} restarted, {int(ev["truncated"].sum())} truncated); the arm is the '
          f'room\'s own side at {same} (99.9% interval {lo:g} to {hi:g}); (room, arm) counts AA AB BA BB {table}')
    assert k > 0 and lo <= same <= hi and set(arm.tolist()) == {0, 1}
    # a second exit needs 8 steps: turn twice, door, room, turn twice, door, arm
    gap = np.diff(ev['step'])[np.diff(ev['path']) == 0]
    print(f'  {len(gap)} pairs of successive cue steps on one path, smallest gap {gap.min()} steps')
    assert gap.min() >= 8
    if L < 8:
        assert not ev['restarted'].any()


def test_the_poses_and_the_cue_noise_do_not_depend_on_the_lag():
    """Same seed, every (L, payoff_len): the same poses at every step and the same cue
    observation at every cue step."""
    ref, (st0, ac0) = W(2), paths(2)
    cue0 = ref.observe(st0, ac0, seed=0)['cue'][..., 0]
    at0 = ref.latents['timer'].label[st0] == 1
    for L, n in ((4, 1), (8, 1), (8, 4), (16, 1)):
        w, (st, ac) = W(L, n), paths(L, n)
        assert np.array_equal(w.pose[st], ref.pose[st0]) and np.array_equal(ac, ac0)
        at = w.latents['timer'].label[st] == 1
        assert np.array_equal(at, at0)
        assert np.array_equal(w.observe(st, ac, seed=0)['cue'][..., 0][at], cue0[at0])
    print(f'{int(at0.sum())} cue steps, the same in 5 worlds')


# ---------------------------------------------------------------- 3. ground truth
@pytest.mark.parametrize('L,n', [(2, 1), (4, 2), (6, 2)])
def test_posterior_bound_arrival_and_value_have_closed_forms(L, n):
    """With prior 1/2 at the cue and one Gaussian cue x of mean +1 (A) or -1 (B):
      posterior of A at the cue step        1 / (1 + exp(-2 x / sigma^2))
      bound at j = 1 .. L - 1               the bound at the cue step (nothing arrives in between)
      first payoff observation              at t + L, +a for A and -a for B, 0 before
      V_k at j = L - m (m = 1 .. L - 1)     a^2 (2 p - 1)^2 c / (D k), c = the payoff steps among
                                            the next k observations, D = 148 predicted dimensions
      V_k at the cue step                   0: the cue is the current observation
    A second exit needs 8 steps. For these (L, n) the last payoff step is j = L + n - 1 < 8, so
    the model gives no restart before it and the forms are exact. At L + n - 1 >= 8 a restart
    has positive probability under the model, and the value is below the form where it has."""
    w, st, cue, payoff, r = filt(L, n)
    a, D = lagged.AMPLITUDE, 148
    assert sum(ch.mean().shape[1] for ch in w.channels.values() if ch.predicted) == D and L + n - 1 < 8
    ev = lagged.cue_events(w, st)
    i, t, ok = ev['path'], ev['step'], ev['delivered']
    pA = expit(2.0 * cue[i, t] / SIGMA ** 2)
    assert np.abs(r['post'][i, t, 0] - pA).max() <= 1e-9 and np.abs(r['post'][i, t, 2]).max() <= EXACT
    bound = np.where(ev['room'] == 0, pA, 1 - pA)
    assert np.abs(r['bound'][i, t] - bound).max() <= 1e-9
    i, t, pA, room = i[ok], t[ok], pA[ok], ev['room'][ok]
    drift = max(np.abs(r['bound'][i, t + m] - r['bound'][i, t]).max() for m in range(1, L))
    assert drift <= EXACT
    assert (payoff[i, t + L] == np.where(room == 0, a, -a)).all()
    assert all((payoff[i, t + m] == 0).all() for m in range(1, L))
    worst = 0.0
    for k, v in r['value'].items():
        assert np.abs(v[ev['path'], ev['step']]).max() <= EXACT
        for m in range(1, L):
            c = max(0, min(n, k - m + 1))
            want = a ** 2 * (2 * pA - 1) ** 2 * c / (D * k)
            got = v[i, t + L - m]
            worst = max(worst, np.abs(got - want).max() / (a ** 2 / D))
            assert np.allclose(got, want, rtol=1e-9, atol=1e-18)
    print(f'L = {L}, payoff_len = {n}: {len(ev["path"])} cue steps, {len(i)} delivered; max |posterior - closed form| '
          f'{np.abs(r["post"][ev["path"], ev["step"], 0] - expit(2.0 * cue[ev["path"], ev["step"]] / SIGMA ** 2)).max():.1e}; '
          f'max bound change from the cue to j = L - 1: {drift:.1e}; max |V - closed form| / (a^2 / D) {worst:.1e}')
    assert len(i) > 50


# ---------------------------------------------------------------- 4. the delay
@pytest.mark.parametrize('L', [2, 4, 8])
def test_delay_under_every_lag_definition(L):
    """The oracle places the payoff at the step where the prediction is made, j = L - 1.
    'discriminating': the cue is the last observation that tells the twins apart, so the lag
    there is L - 1 at every event. 'moved' at threshold e: L - 1 exactly when the cue moved the
    filter by more than e nats; otherwise the lag reaches back past the cue or there is none."""
    w, st, cue, payoff, r = filt(L)
    q = lagged.quantities(w, N_PATHS, T_STEPS, 0, ks=(1, 5))
    ev = lagged.cue_events(w, st)
    i, t = ev['path'], ev['step']
    has = t + L - 1 <= T_STEPS                                         # the prediction step is on the path
    assert (r['next_payoff'][i[has], t[has]] == t[has] + L - 1).all() and (r['next_payoff'][i[~has], t[~has]] < 0).all()
    assert set(q['delay']) == {'discriminating', 'moved'} | {oracle.lag_key(e) for e in oracle.KL_EPS}
    d = q['delay']['discriminating']
    assert (d['n_events'], d['n_no_payoff'], d['n_no_information']) == (len(i), int((~has).sum()), 0)
    assert d['min'] == d['max'] == d['median'] == L - 1 == d['min_wait'] == d['max_wait'] and d['n'] == has.sum()
    kl = r['kl'][i[has], t[has]]
    for e in oracle.KL_EPS:
        lag = r['lag_moved_eps'][e][i[has], t[has] + L - 1]
        assert np.array_equal(lag == L - 1, kl > e)
        assert ((lag > L - 1) | (lag < 0))[kl <= e].all()
        m = q['delay'][oracle.lag_key(e)]
        assert m['n_equal_L_minus_1'] == int((kl > e).sum()) and m['n'] + m['n_no_information'] == has.sum()
        assert m['n'] == int((lag >= 0).sum())
        print(f'L = {L}, moved at {e} nats: lag = L - 1 at {m["n_equal_L_minus_1"]} of {int(has.sum())} onsets; '
              f'{int((kl <= e).sum())} cues moved the filter by {e} nats or less ({m["n_no_information"]} of them '
              f'with no earlier event); median {m["median"]}, max {m["max"]}')
    assert q['delay']['moved'] == q['delay'][oracle.lag_key(oracle.KL_EPS[0])]
    # the quantities agree with the arrays
    c = q['cue_bound']
    assert c['n_events'] == len(i) == q['events']['n'] and c['mean'] == r['bound'][i, t].mean()
    assert c['mean'] == lagged.cue_bound(w, N_PATHS, T_STEPS, 0)['mean']
    ok = ev['delivered']
    assert q['arrival']['n'] == q['arrival']['n_equal_L'] == q['arrival']['n_sign_correct'] == ok.sum() == q['events']['delivered']
    assert q['before_payoff']['max_change'] <= EXACT and q['before_payoff']['n_events'] == ok.sum()
    assert q['value'][5]['at_prediction'] == r['value'][5][i[ok], t[ok] + L - 1].mean()
    assert q['value'][1]['all_steps'] == r['value'][1].mean() and q['value'][1]['n'] == N_PATHS * (T_STEPS + 1)
    assert len(q['per_event']['fate']) == len(i) and np.array_equal(q['per_event']['cue_obs'], cue[i, t])
    print(f'L = {L}: discriminating lag {d["median"]} at {d["n"]} onsets of {d["n_events"]} cue steps; the payoff '
          f'observation arrives {q["arrival"]["min"]} to {q["arrival"]["max"]} steps after the cue (n {q["arrival"]["n"]})')


# ---------------------------------------------------------------- 5. calibration
@functools.lru_cache(maxsize=None)
def cal(L, n=1):
    return lagged.calibrated(L, n, target=0.9)


def test_sigma_is_calibrated_to_a_cue_bound_of_0_9_and_is_the_same_for_every_lag():
    root = brentq(lambda s: analytic(s) - 0.9, 0.2, 3.0, xtol=1e-13)
    c = cal(2)
    b, rec = c['bound'], c['calibration']
    se_events = b['values'].std(ddof=1) / np.sqrt(b['n_events'])
    print(f'L = 2: sigma = {c["value"]:.5f}; cue bound {b["mean"]:.4f}, se over paths {b["se"]:.4f}, n_events '
          f'{b["n_events"]} in {b["n_paths"]} of {N_PATHS} paths of {T_STEPS} steps; {rec["n_calls"]} worlds measured; '
          f'closed form at this sigma {analytic(c["value"]):.4f}; sigma of the closed form for 0.9: {root:.5f}')
    assert rec['converged'] and abs(b['mean'] - 0.9) <= rec['tol'] == 0.005 < ACCEPT
    assert c['knob'] == 'sigma' and c['world'].params['lagged']['sigma'] == c['value'] == rec['knob']
    assert lagged.BRACKET[0] < c['value'] < lagged.BRACKET[1] and (b['n'], b['T'], b['seed']) == (N_PATHS, T_STEPS, 0)
    assert abs(analytic(c['value']) - b['mean']) <= 4 * se_events            # the sample agrees with the closed form
    # the same events, the same bound at every event, hence the same bisection, for another L and length
    for L, n in ((4, 1), (8, 2)):
        other = lagged.cue_bound(lagged.make_lagged(L, n, sigma=c['value']), N_PATHS, T_STEPS, 0)
        assert np.array_equal(other['path'], b['path']) and np.abs(other['values'] - b['values']).max() <= EXACT
    c4 = cal(4)
    print(f'L = 4: sigma = {c4["value"]:.5f}; cue bound {c4["bound"]["mean"]:.4f}, n_events {c4["bound"]["n_events"]}')
    assert c4['value'] == c['value'] and abs(c4['bound']['mean'] - b['mean']) <= EXACT
    assert [h['knob'] for h in c4['calibration']['history']] == [h['knob'] for h in rec['history']]


# ---------------------------------------------------------------- 6. payoff views and the refractory timer
@functools.lru_cache(maxsize=None)
def Wx(L, n=1, views=1, refractory=False):
    return lagged.make_lagged(L, n, sigma=SIGMA, payoff_views=views, refractory=refractory)


@functools.lru_cache(maxsize=None)
def filtx(L, n=1, views=1, refractory=False, ks=(1, 5)):
    w = Wx(L, n, views, refractory)
    st, ac = w.sample_paths(RandomWalk(), N_PATHS, T_STEPS, seed=0)
    obs = w.observe(st, ac, seed=0)
    r = oracle.run(w, WALK, st, obs, latents=['last_room'], ks=ks, chunk=lagged.chunk_for(w.N))['last_room']
    return w, st, obs['cue'][..., 0], obs['payoff'], r


def test_new_parameters_keep_the_old_worlds():
    """payoff_views = 1 and refractory = False build the world of the earlier code: neither is
    recorded, the spec_hash is unchanged; any other value is recorded and rebuilds."""
    for L, n in ((2, 1), (8, 4)):
        old, new = W(L, n), Wx(L, n)
        assert new.spec_hash() == old.spec_hash() and new.name == old.name
        assert 'payoff_views' not in new.params['lagged'] and 'refractory' not in new.params['lagged']
    for kw in (dict(views=4), dict(refractory=True), dict(views=2, refractory=True)):
        w = Wx(8, 1, **kw)
        assert w.spec_hash() != W(8).spec_hash() and lagged.make_lagged(**w.params['lagged']).spec_hash() == w.spec_hash()
    v = Wx(8, 2, views=4)
    pay = v.channels['payoff'].mean()
    assert pay.shape == (v.N, 4) and (pay == pay[:, :1]).all() and np.array_equal(pay[:, 0], W(8, 2).channels['payoff'].mean()[:, 0])
    assert v.N == W(8, 2).N and Wx(16, refractory=True).N == W(16).N
    with pytest.raises(ValueError):
        lagged.make_lagged(4, payoff_views=0)


@pytest.mark.parametrize('L,n,views', [(4, 2, 4), (6, 1, 16)])
def test_payoff_views_value_has_a_closed_form(L, n, views):
    """v payoff features of amplitude a: at j = L - m, V_k = v a^2 (2 p - 1)^2 c / (D k) with
    D = 147 + v predicted dimensions and c as in the one-feature form. So V_1 at the prediction
    step rises v / (147 + v) x 148 fold, like V_k: the views raise the one-step value."""
    w, st, cue, payoff, r = filtx(L, n, views)
    a, D = lagged.AMPLITUDE, 147 + views
    assert sum(ch.mean().shape[1] for ch in w.channels.values() if ch.predicted) == D and L + n - 1 < 8
    ev = lagged.cue_events(w, st)
    ok = ev['delivered']
    i, t, room = ev['path'][ok], ev['step'][ok], ev['room'][ok]
    pA = expit(2.0 * cue[i, t] / SIGMA ** 2)
    assert (payoff[i, t + L] == np.where(room == 0, a, -a)[:, None]).all()
    for k, v in r['value'].items():
        for m in range(1, L):
            c = max(0, min(n, k - m + 1))
            assert np.allclose(v[i, t + L - m], views * a ** 2 * (2 * pA - 1) ** 2 * c / (D * k), rtol=1e-9, atol=1e-18)
    one = filtx(L, n)[4]
    ratio = r['value'][1][i, t + L - 1].mean() / one['value'][1][i, t + L - 1].mean()
    print(f'L = {L}, n = {n}, views = {views}: {len(i)} delivered; V1 at the prediction step {ratio:.4f} times '
          f'one view; closed form {views * 148 / D:.4f}')
    assert ratio == pytest.approx(views * 148 / D, rel=1e-9)


def test_refractory_timer_has_no_restart_and_an_exact_value():
    """L = 16: the refractory timer follows its definition on the paths, no cue step falls
    inside a running wait, and the closed form of the value holds at every step of the wait.
    Without the refractory rule a restart is possible from j = 8 on and the value at some
    delivered event falls below the form (known negative)."""
    L = 16
    w, st, cue, payoff, r = filtx(L, refractory=True)
    J, R, E = recount(w, st)
    assert np.array_equal(w.latents['timer'].label[st] - 1, J) and np.array_equal(w.latents['last_room'].label[st], R)
    ev = lagged.cue_events(w, st)
    assert not ev['restarted'].any()
    a, D, worst = lagged.AMPLITUDE, 148, {}
    for name, (world, states, cues, res) in dict(refractory=(w, st, cue, r),
                                                 restarting=(W(L), *filt(L)[1:3], filt(L)[4])).items():
        e = lagged.cue_events(world, states)
        i, t = e['path'][e['delivered']], e['step'][e['delivered']]
        pA = expit(2.0 * cues[i, t] / SIGMA ** 2)
        dev = 0.0
        for k, v in res['value'].items():
            for m in range(1, L):
                c = max(0, min(1, k - m + 1))
                want = a ** 2 * (2 * pA - 1) ** 2 * c / (D * k)
                dev = max(dev, np.abs(v[i, t + L - m] - want).max() / (a ** 2 / D))
        worst[name] = (dev, len(i), int(e['restarted'].sum()), len(e['path']))
    print('max |V - closed form| / (a^2 / D), delivered, restarted, cue steps: ' + str(worst))
    assert worst['refractory'][0] <= 1e-9 and worst['restarting'][0] > 1e-6
    assert worst['refractory'][1] + int(lagged.cue_events(w, st)['truncated'].sum()) == worst['refractory'][3]


@pytest.mark.parametrize('L', [2, 8, 32])
def test_value_zero_world_keeps_everything_but_the_payoff(L):
    """a = 0 (the value-zero control): the same states, transitions, poses, latents and cue channel
    as the a > 0 world with the refractory timer, so the cue bound is the same; the payoff channel
    is all zeros, so the oracle value of `last_room` is 0 at every k. Known positive: the a > 0
    world has a nonzero payoff channel and a positive value."""
    w0 = lagged.make_lagged(L, sigma=SIGMA, a=0.0, refractory=True)
    w1 = lagged.make_lagged(L, sigma=SIGMA, refractory=True)
    assert w0.N == w1.N and w0.params['lagged']['a'] == 0.0 and w0.spec_hash() != w1.spec_hash()
    assert set(w0.latents) == set(w1.latents) and set(w0.channels) == set(w1.channels)
    for name in w1.latents:
        assert np.array_equal(w0.latents[name].label, w1.latents[name].label)
    for name in w1.channels:
        if name != 'payoff':
            assert np.array_equal(w0.channels[name].mean(), w1.channels[name].mean())
    assert w0.channels['payoff'].mean().shape == w1.channels['payoff'].mean().shape
    assert not np.any(w0.channels['payoff'].mean()) and np.any(w1.channels['payoff'].mean())
    for T0, T1 in zip(w0.transition, w1.transition):
        assert (T0 != T1).nnz == 0
    if L == 8:                                   # the oracle: same paths, value 0 against value > 0
        values = {}
        for a, w in (('zero', w0), ('positive', w1)):
            st, ac = w.sample_paths(RandomWalk(), N_PATHS, T_STEPS, seed=0)
            obs = w.observe(st, ac, seed=0)
            r = oracle.run(w, WALK, st, obs, latents=['last_room'], ks=(1, 5), chunk=lagged.chunk_for(w.N))
            values[a] = max(float(np.abs(v).max()) for v in r['last_room']['value'].values())
        print('max oracle value of last_room, a = 0 and a > 0: ' + str(values))
        assert values['zero'] <= EXACT and values['positive'] > 1e-6

