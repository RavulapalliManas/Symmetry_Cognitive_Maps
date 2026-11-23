"""The exact oracle (project7_retention/pomdp/oracle.py).

1. Its posterior equals the validated filter ceiling_exact.run_filter on the paper's worlds.
2. It recounts the stored two-room result (Report/data/ceiling_tworoom_*.csv) from scratch.
3. Its predictive value equals worth_exact.worth on the steps where both reset the room label.
4. On a toy world it equals explicit enumeration of every state and action path.
5. Controls: a latent no channel depends on, a latent every observation reveals, Gaussian noise,
   and an observation that reveals position only (no lag event).
6. `save` refuses to overwrite and its manifest hash matches the arrays.
7. `precision` in chunks equals one pass; `delays`, `delay_table`, `lag_disagreement` and
   `first_payoff_after` on hand-built results.
8. The KL rule of lag_moved against hand computations on a two-state twin world: a known
   likelihood ratio, a zero-noise observation, and a latent that was nearly known.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from project5_symmetry.analysis import ceiling_exact as ce
from project5_symmetry.analysis import worth_exact as we
from project5_symmetry.environments.arena import PAPER_ACTION_PROBS
from project7_retention.policies import RandomWalk
from project7_retention.pomdp import layouts, oracle
from project7_retention.pomdp.channels import (ActionCategorical, CategoricalChannel, TableChannel,
                                               speed_bit)
from project7_retention.pomdp.model import Latent, World

DATA = Path(__file__).resolve().parents[2] / 'project5_symmetry/Report/data'
WALK = (0.15, 0.15, 0.60, 0.10)
ARENA = 18
HALF_TURN = lambda c, r, h: (ARENA + 1 - c, ARENA + 1 - r, (h + 2) % 4)      # noqa: E731
QUARTER_TURN = lambda c, r, h: (r, ARENA + 1 - c, (h + 3) % 4)               # noqa: E731


# ---------------------------------------------------------------- the paper's worlds
@pytest.fixture(scope='module')
def tables():
    cache = {}

    def get(name):
        if name not in cache:
            env = ce.make_world_env(name)
            cache[name] = (env, ce.build_world(env))
        return cache[name]
    return get


@pytest.fixture(scope='module')
def paths(tables):
    """ce.sample_trajectories, cached. S is (n, T) states; speed[:, t] is the action bit at t."""
    cache = {}

    def get(name, n, T, seed=0):
        if (name, n, T, seed) not in cache:
            env, W = tables(name)
            cache[name, n, T, seed] = ce.sample_trajectories(env, W, n, T, seed)
        return cache[name, n, T, seed]
    return get


def paper_world(W, signal, latents):
    N = W['N']
    rows = np.arange(N)
    return World(
        name='paper', params=dict(family='ceiling_exact', signal=signal),
        actions=('left', 'right', 'forward', 'stop'),
        transition=[sp.csr_matrix((np.ones(N), (rows, W['nxt'][a])), shape=(N, N)) for a in range(4)],
        start=np.full(N, 1.0 / N), pose=W['states'], latents={lat.name: lat for lat in latents},
        channels={'vision': TableChannel('vision', W['obs'] / 255.0),
                  'hd': CategoricalChannel('hd', np.eye(4)[ce.hd_class(signal, W['states'][:, 2])])},
        action_channels={'speed': speed_bit()})


def paper_obs(W, signal, S, speed):
    """The stream along S (n, T): T views and heading symbols, and the T-1 speed bits between."""
    return dict(vision=(W['obs'] / 255.0)[S], hd=ce.hd_class(signal, W['states'][:, 2])[S],
                speed=speed[:, :S.shape[1] - 1].astype(np.int64))


def room_latent(W):
    """Room label with worth_exact.real_world's twin map: a room state and its image in the
    other room form one class; every other state is its own class."""
    y = ce.room_label(W)
    tw = np.arange(W['N'])
    for i, (c, r, h) in enumerate(W['states']):
        if y[i] < 2:
            (r2, c2), h2 = W['inner'].group_action((int(r), int(c)), int(h))
            tw[i] = W['index'][(c2, r2, h2)]
    assert np.all(y[tw[y < 2]] == 1 - y[y < 2])
    return Latent('room', ('A', 'B', 'neither'), y, np.minimum(np.arange(W['N']), tw),
                  'function_of_pose'), tw


def orbit_latent(W, name, label, g, order):
    """A phase label whose twin classes are the orbits of the rotation g on (col, row, heading)."""
    img = np.arange(W['N'])
    base = img.copy()
    for _ in range(order - 1):
        img = np.array([W['index'][g(*(int(x) for x in W['states'][i]))] for i in img])
        base = np.minimum(base, img)
    return Latent(name, tuple(range(order)), label, base, 'function_of_pose')


@pytest.mark.parametrize('signal', ('full', 'const'))
@pytest.mark.parametrize('name', ('translation', 'rotation'))
def test_room_posterior_equals_run_filter(tables, paths, name, signal):
    _, W = tables(name)
    S, speed = paths(name, 2000 if name == 'translation' else 300, 200)
    S, speed = S[:300], speed[:300]
    lat, _ = room_latent(W)
    res = oracle.run(paper_world(W, signal, [lat]), WALK, S, paper_obs(W, signal, S, speed),
                     ks=(1,))['room']
    ref, _ = ce.run_filter(W, S, speed, signal, {'room': (lat.label, 3, None)})
    assert res['post'].shape == ref['room_post'].shape == (300, 200, 3)
    assert np.abs(res['post'] - ref['room_post']).max() < 1e-12
    assert np.abs(res['maxpost'] - ref['room']).max() < 1e-12


@pytest.mark.parametrize('signal', ('full', 'const'))
@pytest.mark.parametrize('name', ('s1', 's2', 's4'))
def test_open_arena_posteriors_equal_run_filter(tables, paths, name, signal):
    _, W = tables(name)
    S, speed = paths(name, 60, 100)
    lab = ce.half_four_labels(W, ARENA)
    lats = [orbit_latent(W, 'half', lab['half'][0], HALF_TURN, 2),
            orbit_latent(W, 'four', lab['four'][0], QUARTER_TURN, 4)]
    res = oracle.run(paper_world(W, signal, lats), WALK, S, paper_obs(W, signal, S, speed), ks=(1,))
    ref, _ = ce.run_filter(W, S, speed, signal, {'half': (lab['half'][0], 2, None),
                                                 'four': (lab['four'][0], 4, None)})
    for k in ('half', 'four'):
        assert res[k]['maxpost'].shape == ref[k].shape == (60, 100)
        assert np.abs(res[k]['maxpost'] - ref[k]).max() < 1e-12


def stored(fname, **where):
    with open(DATA / fname) as f:
        return [r for r in csv.DictReader(f) if all(r[k] == v for k, v in where.items())]


def test_recount_of_the_stored_two_room_result(tables, paths):
    _, W = tables('translation')
    S, speed = paths('translation', 2000, 200)
    lat, _ = room_latent(W)
    world = paper_world(W, 'full', [lat])
    B = np.concatenate([
        oracle.run(world, WALK, S[i:i + 250], paper_obs(W, 'full', S[i:i + 250], speed[i:i + 250]),
                   ks=(1,))['room']['maxpost'] for i in range(0, len(S), 250)])
    F = ce.room_features(W, S)
    ir = F['inroom']
    (summ,) = stored('ceiling_tworoom_summary.csv', world='translation', signal='full')
    flag = {r['category']: r for r in stored('ceiling_tworoom_flag.csv', world='translation',
                                             signal='full')}
    got = dict(room_steps=int(ir.sum()), frac_ge_099=float((B[ir] >= 0.99).mean()))
    want = dict(room_steps=int(summ['room_steps']), frac_ge_099=float(summ['frac_room_steps_ge_099']))
    for cat, mask in (('junction not seen (any)', ~F['seen_link']),
                      ('junction seen, no full traversal', F['seen_link'] & ~F['trav'])):
        v = B[ir & mask]
        got[cat] = (int(v.size), float(v.mean()))
        want[cat] = (int(flag[cat]['n_steps']), float(flag[cat]['B_mean']))
    print('recount measured:', got)
    print('recount stored:  ', want)
    assert got['room_steps'] == want['room_steps']
    assert got['frac_ge_099'] == want['frac_ge_099']
    for cat in flag.keys() & got.keys():
        assert got[cat][0] == want[cat][0]
        assert abs(got[cat][1] - want[cat][1]) < 1e-12
    assert len(flag.keys() & got.keys()) == 2


def test_value_against_worth_exact(tables, paths):
    _, W = tables('translation')
    S, speed = paths('translation', 2000, 200)
    n, T, ks = 300, 180, (1, 5, 20)
    S, speed = S[:n], speed[:n]
    lat, tw = room_latent(W)
    ref = we.worth(W, lat.label, tw, S, speed, 'full', T, ks=ks)
    St = S[:, :T + 1]
    res = oracle.run(paper_world(W, 'full', [lat]), WALK, St, paper_obs(W, 'full', St, speed),
                     ks=ks)['room']
    key = W['obs_id'] * 4 + ce.hd_class('full', W['states'][:, 2])
    sil = ((lat.label < 2) & (key == key[tw]))[S[:, :T]]        # worth_exact's `sil`
    assert sil.any() and (~sil).any()
    for k in ks:
        V, Vw = res['value'][k][:, :T], ref[f'Vp{k}']
        extra = ~sil & (V > we.EPS_NZ) & (Vw <= we.EPS_NZ)
        print(f'k={k}: silent steps n={int(sil.sum())}, of them worth > eps: '
              f'{int((Vw[sil] > we.EPS_NZ).sum())}, max worth {Vw[sil].max():.3e}, '
              f'max |oracle - worth| on silent {np.abs(V - Vw)[sil].max():.3e}; '
              f'non-silent steps n={int((~sil).sum())}, oracle > eps and worth = 0 on '
              f'{int(extra.sum())} ({extra.sum() / (~sil).sum():.6f}), '
              f'min(oracle - worth) over all steps {(V - Vw).min():.3e}')
        assert np.abs(V - Vw)[sil].max() < 1e-10
        assert (V - Vw).min() >= -1e-12
        assert np.all(Vw[~sil] == 0)


def test_side_delays_on_translation_rooms():
    """Delay over every payoff onset of `side` on the translation rooms world, both lags."""
    w = layouts.make('rooms', mode='translation', side=6)
    st, ac = w.sample_paths(RandomWalk(), 300, 200, seed=0)
    res = oracle.run(w, PAPER_ACTION_PROBS[:4], st, w.observe(st, ac, seed=0), latents=['side'],
                     ks=(1,))
    r = res['side']
    table = oracle.delay_table(res, 'side')
    assert list(table) == ['discriminating', 'moved', 'moved_eps0.01', 'moved_eps0.001', 'moved_eps0.1']
    assert table['moved'] == table['moved_eps0.01']
    for key, lag_eps in (('discriminating', None), ('moved', None), ('moved_eps0.001', 0.001),
                         ('moved_eps0.1', 0.1)):
        d = oracle.delays(res, 'side', key.split('_')[0], lag_eps=lag_eps)
        assert d['n_onsets'] == len(d['delays']) + d['n_no_information'] > 0
        assert table[key] == dict(median=float(np.median(d['delays'])), mean=float(d['delays'].mean()),
                                  p90=float(np.percentile(d['delays'], 90)), n=len(d['delays']),
                                  n_onsets=d['n_onsets'], n_no_information=d['n_no_information'])
        print(f'side, {key}: {table[key]}')
    # a higher threshold keeps a subset of the events, so the lag never gets shorter
    lo, mid, hi = (r['lag_moved_eps'][e] for e in (0.001, 0.01, 0.1))
    for a, b in ((lo, mid), (mid, hi)):
        assert np.all((b == -1) | ((a >= 0) & (a <= b)))
    print(f'side, steps with the KL in (0.001, 0.01], (0.01, 0.1], above 0.1 nats: '
          f'{[int(((r["kl"] > x) & (r["kl"] <= y)).sum()) for x, y in ((0.001, 0.01), (0.01, 0.1), (0.1, np.inf))]}'
          f' of {r["kl"].size}')
    assert r['lag_moved'] is mid and r['kl_eps'].tolist() == [0.01, 0.001, 0.1]
    for e in (0.001, 0.01, 0.1):                # every lag recounted from the stored KL
        assert np.array_equal(r['lag_moved_eps'][e], np.array([lags(row > e) for row in r['kl']]))
    # the disagreement recounted from the arrays
    pay = r['next_payoff'] == np.arange(201)
    onset = pay & ~np.hstack([np.zeros((300, 1), bool), pay[:, :-1]])
    prim, sec = r['lag_moved'][onset], r['lag_discriminating'][onset]
    both = (prim >= 0) & (sec >= 0)
    dis = oracle.lag_disagreement(res, 'side')
    assert dis == dict(n_onsets=int(onset.sum()), n_both=int(both.sum()),
                       n_differ=int((prim != sec)[both].sum()),
                       frac_differ=float((prim != sec)[both].mean()),
                       median_difference=float(np.median((prim - sec)[both])),
                       n_primary_only=int(((prim >= 0) & (sec < 0)).sum()),
                       n_secondary_only=int(((prim < 0) & (sec >= 0)).sum()),
                       n_neither=int(((prim < 0) & (sec < 0)).sum()))
    assert dis['n_both'] > 0 and dis['n_onsets'] == (dis['n_both'] + dis['n_primary_only']
                                                     + dis['n_secondary_only'] + dis['n_neither'])
    print(f'side, lag_disagreement: {dis}')


# ---------------------------------------------------------------- brute force on a toy world
def sample_paths(world, probs, n, T, seed):
    rng = np.random.default_rng(seed)
    dense = [Ta.toarray() for Ta in world.transition]
    st, ac = np.empty((n, T + 1), np.int64), np.empty((n, T), np.int64)
    for j in range(n):
        s = st[j, 0] = rng.choice(world.N, p=world.start)
        for t in range(T):
            a = ac[j, t] = rng.choice(world.A, p=probs[s])
            s = st[j, t + 1] = rng.choice(world.N, p=dense[a][s] / dense[a][s].sum())
    return st, ac


def toy_world():
    """10 states, 3 actions. States 0..7 are four twin pairs (2x, 2x+1) that differ in the
    latent `ctx`; states 8 and 9 are outside it. The latent `slot` has two classes of five
    states (even and odd). A third of the transitions are stochastic, the policy depends on the
    state, the efference copy is noisy. `smell` emits a blank symbol with the same probability
    in every state (an observation that carries nothing) and is identical for the twins of
    pairs 0 and 1; `tone` is Gaussian."""
    rng = np.random.default_rng(7)
    N, A = 10, 3
    trans = []
    for a in range(A):
        M = np.zeros((N, N))
        for s in range(N):
            if (s + a) % 3 == 0:
                M[s, rng.choice(N, 2, replace=False)] = (0.7, 0.3)
            else:
                M[s, rng.integers(N)] = 1.0
        trans.append(M)
    smell = np.hstack([np.full((N, 1), 0.4), 0.6 * rng.dirichlet(np.ones(2), size=N)])
    smell[1], smell[3] = smell[0], smell[2]
    probs = rng.dirichlet(np.ones(A), size=N)
    world = World(
        name='toy', params=dict(family='toy', seed=7), actions=('a0', 'a1', 'a2'), transition=trans,
        start=rng.dirichlet(np.ones(N)), pose=np.stack([np.arange(N), np.zeros(N, int), np.zeros(N, int)], 1),
        latents={'ctx': Latent('ctx', ('a', 'b', 'none'), np.array([0, 1, 0, 1, 0, 1, 0, 1, 2, 2]),
                               np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 5]), 'fixed_per_episode'),
                 'slot': Latent('slot', tuple(range(5)), np.arange(N) // 2, np.arange(N) % 2,
                                'drifts')},
        channels={'smell': CategoricalChannel('smell', smell, depends_on=('pose', 'ctx'), predicted=True),
                  'tone': TableChannel('tone', rng.normal(size=(N, 2)), sigma=0.8,
                                       depends_on=('pose', 'ctx'))},
        action_channels={'eff': ActionCategorical('eff', np.array([[0.8, 0.2], [0.3, 0.7], [0.5, 0.5]]))})
    return world, probs


def joint(init, steps):
    """Unnormalised probability of every path (s_0, a_0, s_1, ..., a_{m-1}, s_m): one tensor entry
    per state and action path. init (N,) weighs s_0; each step is an (N, A, N) array
    pi(a | s) l(a) T_a(s, s') L(s')."""
    J = init
    for step in steps:
        J = J[..., None, None] * step
    return J


def reset_by_class(b, base, w):
    out = b.copy()
    for c in np.unique(base):
        idx = np.flatnonzero(base == c)
        if len(idx) > 1 and w[idx].sum() > 0:
            out[idx] = b[idx].sum() * w[idx] / w[idx].sum()
    return out


def lags(events):
    out, last = [], -1
    for t, e in enumerate(events):
        last = t if e else last
        out.append(t - last if last >= 0 else -1)
    return out


def twin_information(b, pred, base):
    """Information in nats that the observation gave about which twin state is true: over the
    classes c of `base`, the class mass of b times the KL from the split of pred inside c to the
    split of b inside c. States with b = 0 add nothing."""
    total = 0.0
    for c in np.unique(base):
        idx = np.flatnonzero(base == c)
        mass = b[idx].sum()
        if mass > 0:
            split_b, split_pred = b[idx] / mass, pred[idx] / pred[idx].sum()
            total += mass * sum(x * math.log(x / y) for x, y in zip(split_b, split_pred) if x > 0)
    return total


def brute_force(world, probs, name, obs, j, T, ks, tol, kl_eps):
    """Posterior, the KL, every lag and V_k of path j by enumeration of every state and action
    path."""
    lat = world.latents[name]
    N, A = world.N, world.A
    kern = probs[:, :, None] * np.stack([Ta.toarray() for Ta in world.transition]).transpose(1, 0, 2)
    one_s, one_a = np.ones(N), np.ones(A)

    def lik(chans, t, size):
        out = np.ones(size)
        for c in chans:
            if c.name in obs:
                out = out * c.likelihood(obs[c.name][j, t][None])[0]
        return out

    def step(la, L):
        return kern * la[None, :, None] * L[None, None, :]

    def last(J):
        return J.reshape(-1, N).sum(0)

    def marg(b):
        return np.array([b[lat.label == v].sum() for v in range(lat.K)])

    Ls = [lik(world.channels.values(), t, N) for t in range(T + 1)]
    ls = [lik(world.action_channels.values(), t, A) for t in range(T)]
    O = np.hstack([c.mean() for c in world.channels.values() if c.predicted and c.name in obs])
    post, kl, disc, V = [], [], [], {k: [] for k in ks}
    for t in range(T + 1):
        hist = [step(ls[u], Ls[u + 1]) for u in range(t)]
        b = last(joint(world.start * Ls[0], hist))
        b /= b.sum()
        pred = world.start if t == 0 else last(joint(world.start * Ls[0],
                                                     hist[:-1] + [step(ls[t - 1], one_s)]))
        pred = pred / pred.sum()
        p_t = last(joint(world.start, [step(one_a, one_s)] * t))
        forgot = reset_by_class(pred, lat.base, p_t)
        seen = forgot * Ls[t] / (forgot * Ls[t]).sum()
        post.append(marg(b))
        kl.append(twin_information(b, pred, lat.base))      # was the TV to the reset belief > tol
        disc.append(0.5 * np.abs(seen - reset_by_class(seen, lat.base, p_t)).sum() > tol)
        br = reset_by_class(b, lat.base, p_t * Ls[t])
        sq = []
        for i in range(max(ks)):
            future = [step(ls[t] if t < T else one_a, one_s)] + [step(one_a, one_s)] * i
            m0, m1 = (last(joint(x, future)) for x in (b, br))
            sq.append((((m0 / m0.sum() - m1 / m1.sum()) @ O) ** 2).sum())
        for k in ks:
            V[k].append(sum(sq[:k]) / (O.shape[1] * k))
    kl = np.array(kl)
    return dict(post=np.array(post), kl=kl, lag_moved_eps={e: lags(kl > e) for e in kl_eps},
                lag_discriminating=lags(disc), value={k: np.array(v) for k, v in V.items()})


@pytest.mark.parametrize('on', (('smell', 'eff'), ('smell', 'tone', 'eff')))
def test_toy_world_equals_enumeration(on):
    world, probs = toy_world()
    n, T, ks, tol, eps, kl_eps = 16, 4, (1, 2), 1e-9, 1e-12, (0.01, 0.001, 0.1)
    st, ac = sample_paths(world, probs, n, T, seed=3)
    obs = {k: v for k, v in world.observe(st, ac, seed=3).items() if k in on}
    res = oracle.run(world, probs, st, obs, ks=ks, chunk=5, tol=tol, eps=eps, kl_eps=kl_eps)
    for name, j in ((name, j) for name in ('ctx', 'slot') for j in range(n)):
        r = res[name]
        assert np.array_equal(r['true'], world.latents[name].label[st])
        bf = brute_force(world, probs, name, obs, j, T, ks, tol, kl_eps)
        assert np.abs(r['post'][j] - bf['post']).max() < 1e-12
        assert np.abs(r['bound'][j] - bf['post'][np.arange(T + 1), r['true'][j]]).max() < 1e-12
        assert np.abs(r['maxpost'][j] - bf['post'].max(1)).max() < 1e-12
        # lag_moved is the KL rule now: the KL itself, then the lag at every threshold
        assert np.abs(r['kl'][j] - bf['kl']).max() < 1e-12
        assert np.abs(bf['kl'][:, None] - np.array(kl_eps)).min() > 1e-9    # no KL sits on a threshold
        assert r['lag_moved'][j].tolist() == bf['lag_moved_eps'][kl_eps[0]]
        for e in kl_eps:
            assert r['lag_moved_eps'][e][j].tolist() == bf['lag_moved_eps'][e]
        assert r['lag_discriminating'][j].tolist() == bf['lag_discriminating']
        for k in ks:
            assert np.abs(r['value'][k][j] - bf['value'][k]).max() < 1e-12
        pay = bf['value'][1] > eps
        assert r['next_payoff'][j].tolist() == [
            next((u for u in range(t, T + 1) if pay[u]), -1) for t in range(T + 1)]
    r = res['ctx']
    pay = r['value'][1] > eps
    assert pay.any()
    if 'tone' not in on:        # the blank symbol must produce every case the lags distinguish
        assert (~pay).any()
        assert (r['lag_moved'] == -1).any() and (r['lag_moved'] > 0).any()
        assert (r['lag_discriminating'] == -1).any() and (r['lag_discriminating'] > 0).any()
    # `ctx` has steps with the KL below, between and above the thresholds: three different lags
    bands = np.bincount(np.searchsorted(sorted(kl_eps), r['kl'].ravel()), minlength=4)
    assert bands.min() > 0 and bands.sum() == n * (T + 1)
    low, mid, high = (r['lag_moved_eps'][e] for e in (0.001, 0.01, 0.1))
    assert not np.array_equal(low, mid) and not np.array_equal(mid, high)


def test_delays_count_payoff_onsets():
    """Payoff at steps 1, 2 and 4 of path 0 and at step 0 of path 1: onsets at 1 and 4, and at 0."""
    result = {'x': dict(next_payoff=np.array([[1, 1, 2, 4, 4, -1], [0, -1, -1, -1, -1, -1]]),
                        lag_discriminating=np.array([[-1, -1, 0, 1, 3, 4], [0, 1, 2, 3, 4, 5]]),
                        lag_moved=np.array([[-1, -1, -1, -1, -1, -1], [-1, 0, 1, 2, 3, 4]]))}
    d = oracle.delays(result, 'x')
    assert d['delays'].tolist() == [3, 0] and d['n_onsets'] == 3 and d['n_no_information'] == 1
    d = oracle.delays(result, 'x', 'moved')
    assert d['delays'].tolist() == [] and d['n_onsets'] == 3 and d['n_no_information'] == 3
    # the lag of another computed threshold; a threshold that was not computed is an error
    result['x']['lag_moved_eps'] = {0.01: result['x']['lag_moved'],
                                    0.001: np.array([[-1, 7, 0, 1, 2, 3], [-1, 0, 1, 2, 3, 4]])}
    d = oracle.delays(result, 'x', 'moved', lag_eps=0.001)
    assert d['delays'].tolist() == [7, 2] and d['n_onsets'] == 3 and d['n_no_information'] == 1
    assert oracle.delays(result, 'x', 'moved', lag_eps=0.01)['delays'].tolist() == []
    for bad in (dict(which='moved', lag_eps=0.5), dict(which='discriminating', lag_eps=0.01),
                dict(which='changed')):
        with pytest.raises(ValueError):
            oracle.delays(result, 'x', **bad)


def test_delay_table_and_lag_disagreement_on_a_hand_built_result():
    """Onsets at (0, 1), (0, 4), (1, 0), (2, 3). Secondary lags there: -1, 3, 0, 2. Primary lags
    (0.01 nats): 2, 5, -1, 2. Lags at 0.001 nats: 4, 5, 0, 2."""
    primary = np.array([[-1, 2, -1, -1, 5, -1], [-1, 0, 1, 2, 3, 4], [-1, -1, -1, 2, 3, 4]])
    result = {'x': dict(
        next_payoff=np.array([[1, 1, 2, 4, 4, -1], [0, -1, -1, -1, -1, -1], [3, 3, 3, 3, -1, -1]]),
        lag_discriminating=np.array([[-1, -1, 0, 1, 3, 4], [0, 1, 2, 3, 4, 5], [-1, 0, 1, 2, 3, 4]]),
        lag_moved=primary,
        lag_moved_eps={0.01: primary,
                       0.001: np.array([[-1, 4, 0, 1, 5, 6], [0, 1, 2, 3, 4, 5], [-1, 0, 1, 2, 3, 4]])})}
    table = oracle.delay_table(result, 'x')
    assert list(table) == ['discriminating', 'moved', 'moved_eps0.01', 'moved_eps0.001']
    want = {'discriminating': ([3, 0, 2], 2.0, 5 / 3, 2.8), 'moved': ([2, 5, 2], 2.0, 3.0, 4.4),
            'moved_eps0.001': ([4, 5, 0, 2], 3.0, 2.75, 4.7)}
    for key, (kept, median, mean, p90) in want.items():       # p90: linear interpolation by hand
        got = table[key]
        assert got['median'] == median and got['mean'] == pytest.approx(mean, abs=1e-15)
        assert got['p90'] == pytest.approx(p90, abs=1e-12)
        assert (got['n'], got['n_onsets'], got['n_no_information']) == (len(kept), 4, 4 - len(kept))
    assert table['moved_eps0.01'] == table['moved']
    # both delays exist at (0, 4) and (2, 3): 5 against 3, and 2 against 2
    assert oracle.lag_disagreement(result, 'x') == dict(
        n_onsets=4, n_both=2, n_differ=1, frac_differ=0.5, median_difference=1.0,
        n_primary_only=1, n_secondary_only=1, n_neither=0)
    # at 0.001 nats: 5 against 3, 0 against 0, 2 against 2; (0, 1) has the primary delay only
    assert oracle.lag_disagreement(result, 'x', lag_eps=0.001) == dict(
        n_onsets=4, n_both=3, n_differ=1, frac_differ=1 / 3, median_difference=0.0,
        n_primary_only=1, n_secondary_only=0, n_neither=0)
    none = oracle.lag_disagreement({'x': dict(result['x'], next_payoff=np.full((3, 6), -1))}, 'x')
    assert (none['n_onsets'], none['n_both'], none['n_differ']) == (0, 0, 0)
    assert np.isnan(none['frac_differ']) and np.isnan(none['median_difference'])


def test_first_payoff_after_covers_every_branch():
    """Path 0 pays at steps 2 and 5, path 1 at step 1. Events: (0, 0), (0, 2), (0, 3), (1, 0),
    (1, 3). (1, 3) has no later payoff; (1, 0) pays at a step with lag -1 (discriminating)."""
    result = {'x': dict(next_payoff=np.array([[2, 2, 2, 5, 5, 5], [1, 1, -1, -1, -1, -1]]),
                        lag_discriminating=np.array([[-1, 0, 1, 2, 0, 1], [-1, -1, 0, 1, 2, 3]]),
                        lag_moved=np.array([[-1, -1, -1, 0, 1, 2], [-1, 4, 5, 6, 7, 8]]))}
    events = np.zeros((2, 6), bool)
    events[0, [0, 2, 3]] = events[1, [0, 3]] = True

    def check(d, delays, waits, n_no_payoff, n_no_information, n_events=5):
        assert d['delays'].tolist() == delays and d['waits'].tolist() == waits
        assert (d['n_events'], d['n_no_payoff'], d['n_no_information']) == (
            n_events, n_no_payoff, n_no_information)
        assert n_events == len(delays) + n_no_payoff + n_no_information
    check(oracle.first_payoff_after(result, 'x', events), [1, 1, 1], [2, 0, 2], 1, 1)
    check(oracle.first_payoff_after(result, 'x', events, which='moved'), [2, 4], [2, 1], 1, 2)
    # lag_eps picks the lag of another threshold: here that lag is a copy of the secondary lag
    result['x']['lag_moved_eps'] = {0.01: result['x']['lag_moved'], 0.1: result['x']['lag_discriminating']}
    check(oracle.first_payoff_after(result, 'x', events, which='moved', lag_eps=0.1), [1, 1, 1], [2, 0, 2], 1, 1)
    check(oracle.first_payoff_after(result, 'x', events, which='moved', lag_eps=0.01), [2, 4], [2, 1], 1, 2)
    with pytest.raises(ValueError):
        oracle.first_payoff_after(result, 'x', events, which='moved', lag_eps=0.001)
    until = np.zeros((2, 6), bool)
    until[0, [0, 4]] = True         # step 0 is the event's own step: (0, 2] is clear; 4 is in (3, 5]
    check(oracle.first_payoff_after(result, 'x', events, until), [1, 1], [2, 0], 2, 1)
    until = np.zeros((2, 6), bool)
    until[0, 2] = True              # the payoff step itself: blocks (0, 2], not the empty (2, 2]
    check(oracle.first_payoff_after(result, 'x', events, until), [1, 1], [0, 2], 2, 1)
    check(oracle.first_payoff_after(result, 'x', np.zeros((2, 6), bool)), [], [], 0, 0, n_events=0)


@pytest.mark.parametrize('chunk', (1, 7, 1000))
def test_precision_in_chunks_equals_one_pass(chunk):
    world, _ = toy_world()
    for name, n_pairs in (('slot', 20), ('ctx', 4)):
        base = world.latents[name].base
        pairs = np.array([q for q in combinations(range(world.N), 2) if base[q[0]] == base[q[1]]])
        assert len(pairs) == n_pairs
        got = oracle.precision(world, name, chunk=chunk)
        assert sorted(got) == sorted(world.channels)
        for cname, ch in world.channels.items():
            d = ch.dprime(pairs[:, 0], pairs[:, 1])
            assert got[cname] == dict(n_pairs=n_pairs, frac_positive=float((d > 0).mean()),
                                      median_positive=float(np.median(d[d > 0])), max=float(d.max()))
        assert got == oracle.precision(world, name)
    assert oracle.precision(world, 'ctx')['smell']['frac_positive'] == 0.5


# ---------------------------------------------------------------- controls
def coin_world():
    """A ring of 4 places and a coin drawn once per episode (P = 0.3, 0.7), s = 2 place + coin.
    `place` reads the place through noise and does not depend on the coin; `tell` shows the coin."""
    N = 8
    place, coin = np.arange(N) // 2, np.arange(N) % 2
    index = lambda x, c: 2 * (x % 4) + c                                     # noqa: E731
    trans = [sp.csr_matrix((np.ones(N), (np.arange(N), index(place + d, coin))), shape=(N, N))
             for d in (1, -1, 0)]
    return World(
        name='coin', params=dict(family='coin'), actions=('cw', 'ccw', 'stay'), transition=trans,
        start=np.array([0.3, 0.7])[coin] / 4, pose=np.stack([place, coin * 0, coin * 0], 1),
        latents={'coin': Latent('coin', ('heads', 'tails'), coin, place, 'fixed_per_episode')},
        channels={'place': CategoricalChannel('place', 0.1 + 0.6 * np.eye(4)[place], predicted=True),
                  'tell': CategoricalChannel('tell', np.eye(2)[coin], depends_on=('coin',),
                                             predicted=True)},
        action_channels={'eff': ActionCategorical('eff', np.eye(3))})


def coin_run(with_tell):
    world = coin_world()
    probs = np.array([0.4, 0.4, 0.2])
    st, ac = sample_paths(world, np.broadcast_to(probs, (8, 3)), 50, 30, seed=1)
    obs = world.observe(st, ac, seed=1)
    if not with_tell:
        del obs['tell']
    return world, st, oracle.run(world, probs, st, obs)


def test_latent_no_channel_depends_on():
    world, st, res = coin_run(with_tell=False)
    r = res['coin']
    assert np.abs(r['post'] - np.array([0.3, 0.7])).max() < 1e-12
    assert np.abs(r['bound'] - np.array([0.3, 0.7])[st % 2]).max() < 1e-12
    assert np.all(r['lag_moved'] == -1) and np.all(r['lag_discriminating'] == -1)
    assert np.abs(r['kl']).max() < 1e-12 and all(np.all(v == -1) for v in r['lag_moved_eps'].values())
    for k, v in r['value'].items():
        assert v.max() < 1e-25, k           # zero up to rounding of the 0.3 : 0.7 split
    assert np.all(r['next_payoff'] == -1)
    assert oracle.delays(res, 'coin')['n_onsets'] == 0
    assert oracle.precision(world, 'coin')['place'] == dict(
        n_pairs=4, frac_positive=0.0, median_positive=pytest.approx(np.nan, nan_ok=True), max=0.0)


def test_latent_every_observation_reveals():
    world, st, res = coin_run(with_tell=True)
    r = res['coin']
    steps = np.arange(st.shape[1])
    assert np.abs(r['bound'] - 1).max() < 1e-12
    for k, v in r['value'].items():
        assert np.all(v == 0), k
    assert np.all(r['lag_moved'] == steps)              # the posterior moves once, at t = 0
    # the first view gives -ln 0.3 or -ln 0.7 nats, above every threshold; later views give 0
    assert np.abs(r['kl'][:, 0] - -np.log(np.array([0.3, 0.7])[st[:, 0] % 2])).max() < 1e-12
    assert np.abs(r['kl'][:, 1:]).max() < 1e-12
    assert all(np.all(v == steps) for v in r['lag_moved_eps'].values())
    assert np.all(r['lag_discriminating'] == 0)         # every observation shows the coin
    tell = oracle.precision(world, 'coin')['tell']
    assert tell['n_pairs'] == 4 and tell['frac_positive'] == 1.0 and tell['max'] == np.inf
    s = oracle.summary(world, res, 'coin')
    assert s['bound'] == dict(mean=pytest.approx(1.0, abs=1e-12), n=st.size)
    assert s['value'] == {k: dict(mean=0.0, n=st.size) for k in (1, 5, 20)}
    assert s['kl_eps'] == dict(primary=0.01, all=[0.01, 0.001, 0.1])
    assert list(s['delay']) == ['discriminating', 'moved', 'moved_eps0.01', 'moved_eps0.001', 'moved_eps0.1']
    for d in s['delay'].values():
        assert d['n'] == d['n_onsets'] == d['n_no_information'] == 0
        assert np.isnan(d['median']) and np.isnan(d['mean']) and np.isnan(d['p90'])
    assert s['lag_disagreement']['n_onsets'] == s['lag_disagreement']['n_both'] == 0
    assert s['latent'] == 'coin' and s['precision']['tell'] == tell
    assert not [k for k in s if k.startswith('delay_payoff_k')]
    # an extra payoff horizon adds one table and its disagreement; value[5] is 0 here: no onset
    s5 = oracle.summary(world, res, 'coin', payoff_ks=(5,), lag_from='coin')
    assert list(s5['delay_payoff_k5']) == [*s['delay'], 'lag_disagreement']
    assert s5['delay_payoff_k5']['moved']['n_onsets'] == s5['delay_payoff_k5']['lag_disagreement']['n_onsets'] == 0
    assert {k: v for k, v in s5.items() if k != 'delay_payoff_k5'}.keys() == s.keys()


def position_only_world():
    """A ring of four places. Places 0..2 hold twin states (place, coin); place 3 is one state
    outside the latent, and a step out of it draws the coin (0.3, 0.7). The start gives every
    twin place its own split. `where` shows the place, the same for both twins; `tell` shows
    the coin."""
    place, coin = np.array([0, 0, 1, 1, 2, 2, 3]), np.array([0, 1, 0, 1, 0, 1, 2])

    def move(d):
        M = np.zeros((7, 7))
        for s in range(7):
            q = (place[s] + d) % 4
            if q == 3:
                M[s, 6] = 1.0
            elif coin[s] < 2:
                M[s, 2 * q + coin[s]] = 1.0
            else:
                M[s, [2 * q, 2 * q + 1]] = (0.3, 0.7)
        return M
    return World(
        name='position_only', params=dict(family='position_only'), actions=('cw', 'ccw', 'stay'),
        transition=[move(1), move(-1), move(0)],
        start=np.array([0.05, 0.15, 0.10, 0.10, 0.24, 0.06, 0.30]),
        pose=np.stack([place, place * 0, place * 0], 1),
        latents={'coin': Latent('coin', ('heads', 'tails', 'neither'), coin, place,
                                'changes_at_doorway')},
        channels={'where': CategoricalChannel('where', np.eye(4)[place]),
                  'tell': CategoricalChannel('tell', np.eye(3)[coin], depends_on=('coin',))},
        action_channels={'eff': ActionCategorical('eff', np.eye(3))})


def test_position_information_is_no_lag_event():
    """`where` kills whole classes and is identical inside every class that survives: no event
    under either lag, although the marginal over heads / tails / neither moves at the first view
    (the event of the earlier definition). With `tell` on, the same paths give events."""
    world = position_only_world()
    probs = np.array([0.4, 0.4, 0.2])
    st, ac = sample_paths(world, np.broadcast_to(probs, (7, 3)), 60, 25, seed=2)
    obs = world.observe(st, ac, seed=2)
    r = oracle.run(world, probs, st, {k: obs[k] for k in ('where', 'eff')})['coin']
    prior = np.array([world.start[world.latents['coin'].label == v].sum() for v in range(3)])
    assert (0.5 * np.abs(r['post'][:, 0] - prior).sum(1)).min() > 0.1
    assert np.all(r['lag_moved'] == -1) and np.all(r['lag_discriminating'] == -1)
    # the KL of the marginal over heads / tails / neither is above 0.1 nats at the first view;
    # the KL of the rule, inside the twin classes, is 0: no event at any threshold
    marginal_kl = (r['post'][:, 0] * np.log(np.where(r['post'][:, 0] > 0, r['post'][:, 0] / prior, 1))).sum(1)
    assert marginal_kl.min() > 0.1 and np.abs(r['kl']).max() < 1e-12
    assert all(np.all(v == -1) for v in r['lag_moved_eps'].values())

    r = oracle.run(world, probs, st, obs)['coin']
    twin = st < 6
    assert twin[:, 0].any() and (~twin[:, 0]).any()
    for lag in (r['lag_discriminating'], *r['lag_moved_eps'].values()):
        assert np.array_equal(lag[:, 0], np.where(twin[:, 0], 0, -1))
    assert np.all(r['lag_discriminating'][twin] == 0)
    entered, stayed = twin[:, 1:] & ~twin[:, :-1], twin[:, 1:] & twin[:, :-1]
    assert entered.any() and stayed.any()
    assert np.all(r['lag_moved'][:, 1:][entered] == 0)      # the coin is drawn anew and shown
    assert np.all(r['lag_moved'][:, 1:][stayed] > 0)        # the split was already known


def gauss_run(n=4000, T=6, sigma=1.0):
    world = World(name='two', params=dict(family='two', sigma=sigma), actions=('stay',),
                  transition=[sp.identity(2, format='csr')], start=np.array([0.5, 0.5]),
                  pose=np.array([[0, 0, 0], [1, 0, 0]]),
                  latents={'which': Latent('which', ('0', '1'), np.array([0, 1]), np.array([0, 0]),
                                           'fixed_per_episode')},
                  channels={'x': TableChannel('x', np.array([[0.0], [1.0]]), sigma=sigma)})
    st = np.repeat(np.random.default_rng(0).integers(2, size=n)[:, None], T + 1, axis=1)
    obs = world.observe(st, np.zeros((n, T), np.int64), seed=0)
    return world, st, obs, oracle.run(world, (1.0,), st, obs)


def test_gaussian_channel_matches_direct_computation():
    world, st, obs, res = gauss_run()
    x = obs['x'][..., 0]
    llr = np.cumsum((1.0 - 2.0 * x) / 2.0, axis=1)       # log N(x; 0, 1) - log N(x; 1, 1), summed
    post0 = 1.0 / (1.0 + np.exp(-llr))
    r = res['which']
    assert np.abs(r['post'][..., 0] - post0).max() < 1e-12
    assert np.abs(r['bound'] - np.where(st == 0, post0, 1 - post0)).max() < 1e-12
    mean = r['bound'].mean(0)
    print('mean bound by number of observations (n = %d paths):' % len(st), mean)
    assert np.all(np.diff(mean) > 0)
    assert oracle.precision(world, 'which')['x'] == dict(n_pairs=1, frac_positive=1.0,
                                                         median_positive=1.0, max=1.0)


# ---------------------------------------------------------------- the KL rule of lag_moved, by hand
def twin_world(P, start=(0.5, 0.5)):
    """Two twin states A and B that never change, and one symbol channel with P[state, symbol]."""
    return World(name='twin', params=dict(family='twin'), actions=('stay',),
                 transition=[sp.identity(2, format='csr')], start=np.array(start, float),
                 pose=np.array([[0, 0, 0], [0, 0, 0]]),
                 latents={'which': Latent('which', ('A', 'B'), np.array([0, 1]), np.array([0, 0]),
                                          'fixed_per_episode')},
                 channels={'c': CategoricalChannel('c', np.array(P, float), depends_on=('which',))})


def twin_run(P, symbols, start=(0.5, 0.5), true=0):
    """The result for one path that stays in state `true` and sees `symbols`."""
    st = np.full((1, len(symbols)), true, np.int64)
    return oracle.run(twin_world(P, start), (1.0,), st, {'c': np.array([symbols])}, ks=(1,))['which']


def kl2(x, y):
    """KL in nats between the splits (x, 1 - x) and (y, 1 - y), 0 < x < 1."""
    return x * math.log(x / y) + (1 - x) * math.log((1 - x) / (1 - y))


def test_kl_of_one_observation_with_a_known_likelihood_ratio():
    """Prior 0.5, P(o | A) = 0.6, P(o | B) = 0.4: the posterior of A is 0.6 and the KL is
    0.6 ln 1.2 + 0.4 ln 0.8 = 0.0201 nats: an event at 0.01 and 0.001 nats, none at 0.1."""
    r = twin_run([[0.6, 0.4], [0.4, 0.6]], [0])
    by_hand = 0.6 * math.log(1.2) + 0.4 * math.log(0.8)
    assert abs(by_hand - 0.0201) < 5e-5
    assert abs(r['post'][0, 0, 0] - 0.6) < 1e-15 and abs(r['kl'][0, 0] - by_hand) < 1e-15
    assert {e: v[0, 0] for e, v in r['lag_moved_eps'].items()} == {0.01: 0, 0.001: 0, 0.1: -1}
    assert r['lag_moved'][0, 0] == 0 and r['lag_discriminating'][0, 0] == 0
    # the reverse KL, 0.5 ln (0.5 / 0.6) + 0.5 ln (0.5 / 0.4) = 0.0204, is a different number
    assert abs(r['kl'][0, 0] - kl2(0.5, 0.6)) > 2e-4


def test_kl_lags_on_a_hand_built_sequence():
    """Symbols 0 and 1 have likelihood ratio 3 : 2 and 2 : 3 (A : B), symbols 2 and 3 have
    11 : 9 and 9 : 11, symbols 4 and 5 are equal in A and B. The path sees 4, 2, 4, 0, 4, 1.
    The split of A goes 0.5, 0.55, 0.55, 11/17, 11/17, 0.55."""
    r = twin_run([[0.24, 0.16, 0.22, 0.18, 0.1, 0.1], [0.16, 0.24, 0.18, 0.22, 0.1, 0.1]],
                 [4, 2, 4, 0, 4, 1])
    split = [0.5, 0.55, 0.55, 11 / 17, 11 / 17, 0.55]
    assert np.abs(r['post'][0, :, 0] - split).max() < 1e-15
    kl = [0.0, kl2(0.55, 0.5), 0.0, kl2(11 / 17, 0.55), 0.0, kl2(0.55, 11 / 17)]
    assert 0.001 < kl[1] < 0.01 < kl[3] < kl[5] < 0.1          # 0.00501, 0.01941, 0.01994 nats
    assert np.abs(r['kl'][0] - kl).max() < 1e-15
    assert r['lag_moved_eps'][0.001][0].tolist() == [-1, 0, 1, 0, 1, 0]
    assert r['lag_moved_eps'][0.01][0].tolist() == r['lag_moved'][0].tolist() == [-1, -1, -1, 0, 1, 0]
    assert r['lag_moved_eps'][0.1][0].tolist() == [-1] * 6
    assert r['lag_discriminating'][0].tolist() == [-1, 0, 1, 0, 1, 0]   # the secondary lag: any ratio != 1


@pytest.mark.parametrize('true', (0, 1))
def test_a_zero_noise_observation_that_settles_the_latent_is_an_event_at_every_threshold(true):
    """Prior 0.5 and a symbol that names the state: ln 2 = 0.693 nats at the first view, and 0
    at the later views, where the latent is already known."""
    r = twin_run(np.eye(2), [true, true, true], true=true)
    assert abs(r['kl'][0, 0] - math.log(2)) < 1e-15 and np.all(r['kl'][0, 1:] == 0)
    for e in (0.01, 0.001, 0.1):
        assert r['lag_moved_eps'][e][0].tolist() == [0, 1, 2]
    assert r['lag_discriminating'][0].tolist() == [0, 0, 0]
    assert r['bound'][0].tolist() == [1.0, 1.0, 1.0]


def test_the_kl_measures_the_information_gained_not_whether_the_latent_is_settled():
    """Prior 0.995 on A and a symbol that names the state. Naming A gives -ln 0.995 = 0.00501
    nats (an event at 0.001 only); naming B gives -ln 0.005 = 5.30 nats (an event at every
    threshold). The reverse KL has no finite value here."""
    a = twin_run(np.eye(2), [0], start=(0.995, 0.005), true=0)
    b = twin_run(np.eye(2), [1], start=(0.995, 0.005), true=1)
    assert abs(a['kl'][0, 0] - -math.log(0.995)) < 1e-15 and abs(b['kl'][0, 0] - -math.log(0.005)) < 1e-12
    assert {e: v[0, 0] for e, v in a['lag_moved_eps'].items()} == {0.01: -1, 0.001: 0, 0.1: -1}
    assert {e: v[0, 0] for e, v in b['lag_moved_eps'].items()} == {0.01: 0, 0.001: 0, 0.1: 0}
    assert a['lag_discriminating'][0, 0] == b['lag_discriminating'][0, 0] == 0


def test_a_latent_known_from_position_alone_has_no_kl_event():
    """Twin states A and B at one place, and a door outside the latent that leads to A. `where`
    shows door or place. A path from the door knows it is in A (bound 1) from the class masses
    alone: the KL is 0 and lag_moved stays -1 at every threshold."""
    world = World(name='door', params=dict(family='door'), actions=('go',),
                  transition=[sp.csr_matrix(np.array([[1.0, 0, 0], [0, 1.0, 0], [1.0, 0, 0]]))],
                  start=np.array([0.25, 0.25, 0.5]), pose=np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0]]),
                  latents={'which': Latent('which', ('A', 'B', 'neither'), np.array([0, 1, 2]),
                                           np.array([0, 0, 1]), 'changes_at_doorway')},
                  channels={'where': CategoricalChannel('where', np.array([[1.0, 0], [1.0, 0], [0, 1.0]]))})
    st = np.array([[2, 0, 0], [0, 0, 0]])
    r = oracle.run(world, (1.0,), st, {'where': np.array([[1, 0, 0], [0, 0, 0]])}, ks=(1,))['which']
    assert r['bound'].tolist() == [[1.0, 1.0, 1.0], [0.5, 0.5, 0.5]]
    assert np.all(r['kl'] == 0) and all(np.all(v == -1) for v in r['lag_moved_eps'].values())


def test_kl_eps_selects_the_primary_threshold_and_bad_values_are_refused():
    P, symbols = [[0.6, 0.4], [0.4, 0.6]], [0, 0]
    st = np.zeros((1, 2), np.int64)
    run = lambda kl_eps: oracle.run(twin_world(P), (1.0,), st, {'c': np.array([symbols])}, ks=(1,),   # noqa: E731
                                    kl_eps=kl_eps)['which']
    r = run((0.1, 0.01))
    assert list(r['lag_moved_eps']) == [0.1, 0.01] and r['kl_eps'].tolist() == [0.1, 0.01]
    assert r['lag_moved'] is r['lag_moved_eps'][0.1] and r['lag_moved'][0].tolist() == [-1, -1]
    assert r['lag_moved_eps'][0.01][0].tolist() == [0, 0]
    assert list(run(0.05)['lag_moved_eps']) == [0.05]
    for bad in ((), (0.01, 0.0), (0.01, 0.01), (-1.0,)):
        with pytest.raises(ValueError, match='kl_eps'):
            run(bad)


# ---------------------------------------------------------------- save
def test_save_refuses_to_overwrite_and_hash_matches(tmp_path):
    world, _, _, res = gauss_run(n=20, T=3)
    path = tmp_path / 'run' / 'oracle'
    oracle.save(path, res, world, dict(note='test', n=20))
    npz, manifest = Path(f'{path}.npz'), Path(f'{path}.json')
    meta = json.loads(manifest.read_text())
    assert meta['spec_hash'] == world.spec_hash()
    assert meta['params'] == world.params and meta['meta'] == dict(note='test', n=20)
    d = np.load(npz)
    h = hashlib.sha256()
    for key in sorted(d.files):
        h.update(key.encode()); h.update(d[key].dtype.str.encode())
        h.update(str(d[key].shape).encode()); h.update(d[key].tobytes())
    assert h.hexdigest() == meta['sha256']
    assert sorted(d.files) == meta['arrays'] == sorted(
        [f'which.{f}' for f in ('true', 'post', 'bound', 'maxpost', 'kl', 'kl_eps', 'lag_moved',
                                'lag_discriminating', 'next_payoff')]
        + [f'which.lag_moved_eps.{e}' for e in ('0.01', '0.001', '0.1')]     # the KL rule adds these
        + [f'which.value.{k}' for k in (1, 5, 20)])
    assert d['which.kl_eps'].tolist() == [0.01, 0.001, 0.1]
    assert np.array_equal(d['which.lag_moved'], d['which.lag_moved_eps.0.01'])
    assert np.array_equal(d['which.lag_moved_eps.0.1'], res['which']['lag_moved_eps'][0.1])
    assert np.array_equal(d['which.kl'], res['which']['kl'])
    assert np.array_equal(d['which.post'], res['which']['post'])
    assert np.array_equal(d['which.value.5'], res['which']['value'][5])
    before = (npz.read_bytes(), manifest.read_bytes())
    with pytest.raises(FileExistsError):
        oracle.save(path, res, world, dict(note='second'))
    assert (npz.read_bytes(), manifest.read_bytes()) == before
    npz.unlink()                                        # the manifest alone also blocks a write
    with pytest.raises(FileExistsError):
        oracle.save(path, res, world, dict(note='third'))
    assert not npz.exists() and manifest.read_bytes() == before[1]
