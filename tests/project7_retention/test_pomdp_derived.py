"""Derived relevant distinctions (project7_retention/pomdp/derived.py).

Synthetic ground truth first:
1. A chain with a known bisimulation quotient (positive), a chain whose states are all distinct
   (negative), and pairs that first differ exactly h steps ahead.
2. Bisimulation is finer than equality of per-step distributions: a pair with h = -1 that the
   bisimulation splits is counted, never treated as relevant.
3. Window aliasing: m = 4 splits states whose current view agrees and whose past differs, and
   keeps states whose past agrees.
4. The latent built from a partition: local labels, twin classes, K.
5. The filter of `trace`: bound equal to oracle.run, retrospective lags and the information
   field on a chain with a cue D steps before a payoff (known answer), policy leakage 0 for a
   state-independent policy and > 0 for a leaky one.
Then the paper's worlds:
6. Exact symmetry: on the s2 and s4 arenas with the uninformative head-direction signal every
   symmetry twin pair is aliased and predictively equivalent; with full head direction the twins
   are not aliased, the predicted-channel bisimulation still merges them (head direction is an
   input-only channel), and the variant that labels states with the input channels splits them.
7. m = 4 alias groups refine m = 1 groups.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.sparse as sp

from project7_retention.pomdp import derived, oracle
from project7_retention.pomdp.channels import TableChannel
from project7_retention.pomdp.model import Latent, World

WALK = (0.15, 0.15, 0.60, 0.10)


def _world(nxt_rows, vision_codes, start=None, extra_channels=None, latents=None, actions=('go',)):
    """A toy world. nxt_rows[a]: list of {next: prob} per state; vision: one-hot codes."""
    N = len(vision_codes)
    trans = []
    for rows in nxt_rows:
        i, j, v = zip(*[(s, t, p) for s, row in enumerate(rows) for t, p in row.items()])
        trans.append(sp.csr_matrix((v, (i, j)), shape=(N, N)))
    codes = np.asarray(vision_codes)
    ch = {'vision': TableChannel('vision', np.eye(codes.max() + 1)[codes])}
    ch.update(extra_channels or {})
    start = np.full(N, 1.0 / N) if start is None else start
    pose = np.stack([np.arange(N), np.zeros(N, int), np.zeros(N, int)], 1)
    return World(name='toy', params=dict(family='toy'), actions=actions, transition=trans, start=start,
                 pose=pose, latents=latents or {}, channels=ch)


def _cycle(labels):
    N = len(labels)
    return _world([[{(s + 1) % N: 1.0} for s in range(N)]], labels)


# ---------------------------------------------------------------- 1, 2: bisimulation and h
def test_known_quotient_positive():
    w = _cycle([0, 1, 2, 0, 1, 2])
    b = derived.bisimulation(w, (1.0,), derived.emission_code(w, ['vision']))
    cls = b['rounds'][-1]
    assert b['converged'] and b['n_blocks'][-1] == 3
    assert cls[0] == cls[3] and cls[1] == cls[4] and cls[2] == cls[5]
    d = derived.derive(w, (1.0,), T=60, m=1, named=False)
    assert d.pairs['n_aliased'] == 3 and d.pairs['n_equivalent'] == 3 and d.pairs['n_relevant'] == 0
    assert not d.relevant.any()


def test_all_distinct_negative():
    w = _cycle([0, 1, 2, 0, 1, 3])
    b = derived.bisimulation(w, (1.0,), derived.emission_code(w, ['vision']))
    assert b['n_blocks'][-1] == 6
    z = derived.step_projections(w, (1.0,), derived.emission_code(w, ['vision']))
    h = derived.first_difference(z, np.array([0, 1]), np.array([3, 4]))
    assert h.tolist() == [2, 1]          # 0 -> 2 vs 3 -> 5 after two steps; 1 -> 2 vs 4 -> 5 after one
    assert derived.split_round(b['rounds'], np.array([0, 1]), np.array([3, 4])).tolist() == [2, 1]
    d = derived.derive(w, (1.0,), T=60, m=1, named=False)
    assert d.pairs['n_relevant'] == 2 and d.pairs['n_equivalent'] == 0
    assert d.relevant[[0, 1, 3, 4]].all() and not d.relevant[[2, 5]].any()


@pytest.mark.parametrize('h', [1, 3, 5, 9])
def test_first_difference_exactly_h(h):
    # two corridors of h states with equal labels; the states after them differ; both then loop
    N = 2 * (h + 1)
    labels = list(range(h)) + [h] + list(range(h)) + [h + 1]
    rows = [{s + 1: 1.0} for s in range(h)] + [{h: 1.0}] + [{h + 2 + s: 1.0} for s in range(h)] + [{N - 1: 1.0}]
    w = _world([rows], labels)
    code = derived.emission_code(w, ['vision'])
    z = derived.step_projections(w, (1.0,), code)
    assert derived.first_difference(z, np.array([0]), np.array([h + 1]))[0] == h
    b = derived.bisimulation(w, (1.0,), code)
    assert derived.split_round(b['rounds'], np.array([0]), np.array([h + 1]))[0] == h


def test_bisimulation_finer_than_per_step_distributions():
    # s -> x or y (1/2 each), x and y share s's successor label but lead to b or c; t -> z, z -> b or c.
    # Observation distributions of s and t agree at every step; the bisimulation splits them.
    #   0 s, 1 x, 2 y, 3 b, 4 c, 5 t, 6 z ; labels: s,t = 0; x,y,z = 1; b = 2; c = 3
    rows = [{1: .5, 2: .5}, {3: 1.0}, {4: 1.0}, {3: 1.0}, {4: 1.0}, {6: 1.0}, {3: .5, 4: .5}]
    w = _world([rows], [0, 1, 1, 2, 3, 0, 1])
    d = derived.derive(w, (1.0,), T=40, m=1, named=False)
    code = derived.emission_code(w, ['vision'])
    z = derived.step_projections(w, (1.0,), code)
    assert derived.first_difference(z, np.array([0]), np.array([5]))[0] == -1
    assert derived.split_round(d.bisim['rounds'], np.array([0]), np.array([5]))[0] >= 1
    assert d.pairs['n_equivalent_bisim_split'] >= 1
    assert not d.relevant[[0, 5]].any()


def test_tolerance_merges_differences_below_eps():
    # two states whose successors differ in probability by 1e-12 are one block and h = -1
    rows = [{1: .5, 2: .5}, {1: 1.0}, {2: 1.0}, {1: .5 + 1e-12, 2: .5 - 1e-12}]
    w = _world([rows], [0, 1, 2, 0])
    d = derived.derive(w, (1.0,), T=40, m=1, named=False)
    assert d.cls[0] == d.cls[3] and d.pairs['n_relevant'] == 0


# ---------------------------------------------------------------- 3: window aliasing
def test_window_aliasing_uses_the_past():
    # two branches from a root: a -> p -> q, b -> p' -> q'. p, p' share a view; q, q' share one.
    # a and b differ. At m = 1, (p, p') and (q, q') are aliased; at m = 4 neither is (the window
    # reaches a or b). Twins c, c' reached from identical pasts stay aliased at m = 4.
    #   0 root, 1 a, 2 p, 3 q, 4 b, 5 p', 6 q'
    rows = [{1: .5, 4: .5}, {2: 1.0}, {3: 1.0}, {0: 1.0}, {5: 1.0}, {6: 1.0}, {0: 1.0}]
    w = _world([rows], [0, 1, 2, 3, 4, 2, 3])
    pbar, prev = derived.marginals(w, (1.0,), 200)
    code = derived.emission_code(w, ['vision'])
    a1 = derived.window_code(w, (1.0,), code, 1, prev)
    a4 = derived.window_code(w, (1.0,), code, 4, prev)
    assert a1[2] == a1[5] and a1[3] == a1[6]
    assert a4[2] != a4[5] and a4[3] != a4[6]
    rows2 = [{1: .5, 2: .5}, {3: 1.0}, {4: 1.0}, {0: 1.0}, {0: 1.0}]      # root -> c or c' -> (d | e) -> root
    w2 = _world([rows2], [0, 1, 1, 2, 3])
    pbar, prev = derived.marginals(w2, (1.0,), 200)
    a4 = derived.window_code(w2, (1.0,), derived.emission_code(w2, ['vision']), 4, prev)
    assert a4[1] == a4[2]
    d = derived.derive(w2, (1.0,), T=200, m=4, named=False)
    assert d.pairs['n_relevant'] == 1        # (c, c') aliased at m = 4 and distinct one step ahead


# ---------------------------------------------------------------- 4: the latent
def test_partition_latent():
    w = _cycle([0, 1, 2, 0, 1, 3, 0])
    d = derived.derive(w, (1.0,), T=70, m=1, named=False)
    lat = derived.derived_latent(d)
    key = np.stack([lat.base, lat.label], 1)
    # equal (base, label) <=> equal (base, class)
    for i in range(w.N):
        for j in range(w.N):
            assert (tuple(key[i]) == tuple(key[j])) == (lat.base[i] == lat.base[j] and d.cls[i] == d.cls[j])
    per = [len(np.unique(d.cls[lat.base == g])) for g in np.unique(lat.base)]
    assert lat.K == max(per)


# ---------------------------------------------------------------- 5: the filter
def cue_chain(D=6, a=1.0):
    """r -> (cue state of class y, prob 1/2) -> D aliased states -> payoff of class y -> r.
    State r = 0; class y, step j (0 = cue, 1..D aliased, D + 1 payoff): 1 + y (D + 2) + j."""
    N = 1 + 2 * (D + 2)
    idx = lambda y, j: 1 + y * (D + 2) + j     # noqa: E731
    rows = [None] * N
    rows[0] = {idx(0, 0): .5, idx(1, 0): .5}
    vision = np.zeros(N, int)
    cue = np.zeros(N)
    label, base = np.full(N, 2), np.zeros(N, int)
    for y in (0, 1):
        for j in range(D + 2):
            s = idx(y, j)
            rows[s] = {idx(y, j + 1): 1.0} if j <= D else {0: 1.0}
            vision[s] = 1 + j if j <= D else D + 2 + y
            label[s], base[s] = y, 1 + j
        cue[idx(y, 0)] = 1.0 if y == 0 else -1.0
    lat = Latent('y', ('0', '1', 'none'), label, base, 'fixed_per_episode')
    start = np.zeros(N); start[0] = 1.0
    w = _world([rows], vision, start=start, latents={'y': lat},
               extra_channels={'cue': TableChannel('cue', cue[:, None], 0.0, ('y',), predicted=False)})
    return w, idx


def _run_toy(w, n=12, T=60):
    class Go:
        name = 'go'

        def begin(self, rng, T):
            pass

        def act(self, t, key, rng):
            return 0
    states, actions = w.sample_paths(Go(), n, T, 0)
    obs = w.observe(states, actions, 0)
    return states, obs


def test_trace_retrospective_lags_and_fields_on_the_cue_chain():
    D = 6
    w, idx = cue_chain(D)
    d = derived.derive(w, (1.0,), T=60, m=1)
    assert d.pairs['n_relevant'] == D                      # (c_0j, c_1j), j = 1..D
    lat = derived.derived_latent(d, 'derived')
    W = derived.with_latents(w, {'derived': lat})
    states, obs = _run_toy(W)
    res = oracle.run(W, (1.0,), states, obs, ks=(1, 2))
    onsets = {'derived': oracle._onsets(res['derived'], 1, 1e-12)}
    specs = {'y': derived.spec_of(W, 'y', retro=True), 'derived': derived.spec_of(W, 'derived', retro=True, field='retro')}
    tr = derived.trace(W, (1.0,), states, obs, specs, onsets)
    t_y, t_d = tr['latents']['y'], tr['latents']['derived']
    np.testing.assert_allclose(t_y['bound'], res['y']['bound'], atol=1e-12)
    step = {idx(y, j): j for y in (0, 1) for j in range(D + 2)}
    for i in range(states.shape[0]):
        for t, s in enumerate(states[i]):
            j = step.get(int(s))
            seen_cue = t >= j if j is not None else False
            if j is None or not seen_cue or j == D + 1:
                continue
            if 1 <= j <= D:
                assert t_d['lag_primary'][i, t] == j and t_d['lag_secondary'][i, t] == j
                assert res['derived']['lag_moved'][i, t] == -1          # forward lags never fire inside an alias group
            assert t_y['lag_primary'][i, t] == j == res['y']['lag_moved'][i, t]
    # forward field of the named latent: log 2 from the cue at the cue step, 0 from vision
    cue_steps = np.isin(states, [idx(0, 0), idx(1, 0)])
    np.testing.assert_allclose(t_y['iota']['cue'][cue_steps], math.log(2), atol=1e-12)
    np.testing.assert_allclose(t_y['iota']['vision'][cue_steps], 0, atol=1e-12)
    # retrospective field of the derived latent: log 2 at the cue steps followed by an onset, 0 elsewhere
    on = onsets['derived']
    assert on.sum() > 0 and np.isin(states[on], [idx(0, D), idx(1, D)]).all()
    for i in range(states.shape[0]):
        for t in np.flatnonzero(on[i]):
            c = t - D
            assert t_d['iota']['cue'][i, c] == pytest.approx(math.log(2), abs=1e-12)
            assert t_d['iota_all'][i, c] == pytest.approx(math.log(2), abs=1e-12)
            assert np.allclose(t_d['iota']['vision'][i, c - 1:t + 1], 0, atol=1e-12)
    others = np.ones(states.shape, bool)
    for i in range(states.shape[0]):
        for t in np.flatnonzero(on[i]):
            others[i, t - D] = False
    assert np.allclose(t_d['iota_all'][others], 0, atol=1e-12)
    # psi = value[1] at the step before the payoff: predictive means differ by e_P0 - e_P1 halves
    dims = W.channels['vision'].mean().shape[1]
    np.testing.assert_allclose(res['derived']['value'][1][on], 0.5 / dims, rtol=1e-12)
    assert np.all(tr['leakage'] == 0)


def test_predict_rows_equals_the_oracle():
    from project7_retention.pomdp import layouts
    w = layouts.make('rooms', mode='translation', side=6)
    rng = np.random.default_rng(1)
    F = rng.random((7, w.N)); F /= F.sum(1, keepdims=True)
    la = rng.random((7, w.A))
    TT = [Ta.T.tocsr() for Ta in w.transition]
    PT = w.policy_matrix(WALK).T.tocsr()
    probs = np.broadcast_to(np.asarray(WALK), (w.N, w.A))
    for l in (la, None):
        np.testing.assert_allclose(derived._predict_rows(TT, probs, F, l), oracle._predict(TT, PT, probs, F, l),
                                   atol=1e-15)


def test_policy_leakage_is_positive_for_a_leaky_policy():
    # two states, two actions; the policy picks the action by the hidden state; views are equal
    rows = [[{0: .5, 1: .5}, {0: .5, 1: .5}], [{0: .5, 1: .5}, {0: .5, 1: .5}]]
    w = _world(rows, [0, 0], actions=('a', 'b'))
    probs = np.array([[0.9, 0.1], [0.1, 0.9]])
    states = np.random.default_rng(0).integers(0, 2, (5, 11))
    obs = w.observe(states, np.zeros((5, 10), np.int8), 0)
    spec = dict(label=np.array([0, 1]), base=np.array([0, 0]), glabel=np.array([0, 1]))
    tr = derived.trace(w, probs, states, obs, {'s': spec})
    p = np.array([0.5, 0.5])
    expect = sum(p[s] * sum(probs[s, a] * math.log(probs[s, a] / 0.5) for a in range(2)) for s in range(2))
    np.testing.assert_allclose(tr['leakage'], expect, rtol=1e-9)
    tr0 = derived.trace(w, np.array([0.5, 0.5]), states, obs, {'s': spec})
    assert np.all(tr0['leakage'] == 0)


# ---------------------------------------------------------------- 6, 7: the paper's worlds
@pytest.mark.parametrize('symmetry,twins', [('s2', ['half_turn']), ('s4', ['half_turn', 'quarter_turn'])])
def test_quotient_on_exact_symmetry(symmetry, twins):
    from project7_retention.pomdp import layouts
    for hd in ('const', 'full'):
        w = layouts.make('arena', symmetry=symmetry, hd=hd)
        d = derived.derive(w, WALK, 200, 1)
        inputs = derived.bisimulation(w, WALK, derived.emission_code(w, derived.channel_names(w, True)))
        check = derived.twin_pair_check(w, d, inputs['rounds'][-1])
        for name in twins:
            c = check[name]
            assert c['n_twin_pairs'] > 0
            assert c['frac_same_block'] == 1.0                      # predictively equivalent under vision
            assert d.named[name]['twin_pairs']['n_relevant'] == 0   # never a relevant distinction
            if hd == 'const':
                assert c['frac_aliased'] == 1.0 and c['frac_same_block_inputs'] == 1.0
                assert d.named[name]['twin_pairs']['n_equivalent'] == c['n_twin_pairs']
            else:
                assert c['frac_aliased'] == 0.0 and c['frac_same_block_inputs'] == 0.0


def test_m4_groups_refine_m1_groups():
    from project7_retention.pomdp import layouts
    w = layouts.make('rooms', mode='translation', side=6)
    d1 = derived.derive(w, WALK, 200, 1, named=False)
    d4 = derived.derive(w, WALK, 200, 4, alias1=d1.alias, named=False)
    for g in np.unique(d4.alias[d4.alias >= 0]):
        assert len(np.unique(d1.alias[d4.alias == g])) == 1
    assert d4.pairs['n_aliased'] + d4.pairs['n_resolved_by_window'] == d1.pairs['n_aliased']


# ---------------------------------------------------------------- 8: lag_secondary_steps
def test_lag_secondary_steps_known_answer_and_censoring():
    """Cue chain: at the j-th aliased step after the cue the secondary lag is j, and -1 before the
    first cue. With d_max = 3 the forgot pair from the cue is dropped unconverged at j = 3, so the
    later aliased steps are censored (-2). Both cases equal trace."""
    D = 6
    w, idx = cue_chain(D)
    d = derived.derive(w, (1.0,), T=60, m=1, named=False)
    lat = derived.derived_latent(d, 'derived')
    W = derived.with_latents(w, {'derived': lat})
    states, obs = _run_toy(W)
    step = {idx(y, j): j for y in (0, 1) for j in range(1, D + 1)}
    for d_max, censor_from in ((derived.D_MAX, None), (3, 4)):
        got = derived.lag_secondary_steps(W, 'derived', states, obs, (1.0,), d_max=d_max)
        tr = derived.trace(W, (1.0,), states, obs, {'derived': derived.spec_of(W, 'derived', retro=True, field='none')},
                           d_max=d_max)
        np.testing.assert_array_equal(got, tr['latents']['derived']['lag_secondary'])
        for i in range(states.shape[0]):
            first_cue = np.flatnonzero(np.isin(states[i], [idx(0, 0), idx(1, 0)]))[0]
            assert (got[i, :first_cue] == -1).all()
            for t, s in enumerate(states[i]):
                j = step.get(int(s))
                if j is None:
                    continue
                expect = -2 if censor_from is not None and j >= censor_from else j
                assert got[i, t] == expect, (d_max, i, t, j, got[i, t])


def _sheet_paths(world, n, T, k, single_batch):
    """The first k paths of a sheet built on n paths of T steps, seed 0, with the sheet's
    observation batches (one batch for the timed worlds, the default batch for the rooms)."""
    from project7_retention.policies import RandomWalk
    states, actions = world.sample_paths(RandomWalk(), n, T, 0)
    if single_batch:
        obs = world.observe(states, actions, 0)
        return states[:k], {c: a[:k] for c, a in obs.items()}
    return states[:k], world.observe(states[:k], actions[:k], 0)


@pytest.mark.parametrize('which', ['rooms', 'lagged8'])
def test_lag_secondary_steps_equals_trace_on_sheet_paths(which):
    from project7_retention.pomdp import lagged, layouts
    if which == 'rooms':
        w, n, T, k, single, named = layouts.make('rooms', mode='translation', side=6), 500, 200, 12, False, 'side'
    else:
        w, n, T, k, single, named = lagged.make_lagged(8, sigma=0.65625, refractory=True), 200, 1000, 3, True, 'last_room'
    d1 = derived.derive(w, WALK, T, 1, named=False)
    d4 = derived.derive(w, WALK, T, 4, alias1=d1.alias, named=False)
    W = derived.with_latents(w, {'derived_m4': derived.derived_latent(d4, 'derived_m4')})
    states, obs = _sheet_paths(W, n, T, k, single)
    specs = {nm: derived.spec_of(W, nm, retro=True, field='none') for nm in ('derived_m4', named)}
    tr = derived.trace(W, WALK, states, obs, specs)
    for nm in specs:
        for chunk in (None, 1):
            got = derived.lag_secondary_steps(W, nm, states, obs, WALK, chunk=chunk)
            np.testing.assert_array_equal(got, tr['latents'][nm]['lag_secondary'])
    assert (tr['latents']['derived_m4']['lag_secondary'] >= 0).any()
