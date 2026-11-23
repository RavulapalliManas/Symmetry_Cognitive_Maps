"""Known-answer tests of the rodent policy (project7_retention/rodent.py), the foraging world
(project7_retention/forage.py) and their measures (analysis/forage_part4.py)."""
import numpy as np
import pytest
from scipy.stats import norm

from project7_retention import forage, rodent
from project7_retention.pomdp import layouts


@pytest.fixture(scope='module')
def arena():
    return layouts.make('arena', symmetry='s4')


@pytest.fixture(scope='module')
def rooms():
    return layouts.make('rooms', mode='translation')


@pytest.fixture(scope='module')
def fw():
    return forage.ForageWorld(dict(predator=True, water_mode='shift', water_mean=400.0))


# ---------------------------------------------------------------- rodent
def test_ratinabox_defaults():
    P = rodent.RodentParams()
    R = rodent.RATINABOX
    assert (P.speed_mean, P.speed_coherence_time, P.rot_coherence_time, P.rot_std_deg, P.thigmotaxis,
            P.wall_repel_distance, P.wall_repel_strength) == (
        R['speed_mean'], R['speed_coherence_time'], R['rotational_velocity_coherence_time'],
        R['rotational_velocity_std'], R['thigmotaxis'], R['wall_repel_distance'], R['wall_repel_strength'])
    assert rodent.DT == R['dt'] and rodent.STEP_S == 0.5 and rodent.CELL == 0.1


def test_ratinabox_source_values():
    ratinabox = pytest.importorskip('ratinabox')
    from ratinabox.Agent import Agent
    d = Agent.default_params
    R = rodent.RATINABOX
    for k in ('speed_mean', 'speed_coherence_time', 'rotational_velocity_coherence_time', 'thigmotaxis',
              'wall_repel_distance', 'wall_repel_strength', 'dt'):
        assert d[k] == pytest.approx(R[k]), k
    assert np.rad2deg(d['rotational_velocity_std']) == pytest.approx(R['rotational_velocity_std'])


def test_ndtri_matches_scipy():
    p = np.concatenate([np.linspace(1e-6, 1 - 1e-6, 2001), [0.01, 0.02425, 0.5, 0.97575, 0.99]])
    got = np.array([rodent._ndtri(x) for x in p])
    assert np.abs(got - norm.ppf(p)).max() < 1e-9
    z = np.linspace(-5, 5, 101)
    assert np.abs(np.array([rodent._ndtr(x) for x in z]) - norm.cdf(z)).max() < 1e-12


def test_step_dir_negative_projection(fw):
    """Regression (2026-11-20): the only shortest direction had projection -1 and was missed."""
    g = fw.geo
    c = int(g.cell_id[2, 4])
    tgt = int(fw.spout_cells[1])
    d = rodent._step_dir(c, tgt, 0, 5.0, -1.0, g.nb, g.dist)
    assert d >= 0 and g.dist[tgt, g.nb[c, d]] == g.dist[tgt, c] - 1
    # every (cell, target) pair: a shortest first step exists and is returned
    rng = np.random.default_rng(0)
    for _ in range(2000):
        a, b = rng.integers(g.n, size=2)
        if a == b:
            continue
        dx, dy = rng.normal(0, 3, 2)
        d = rodent._step_dir(a, b, int(rng.integers(4)), dx, dy, g.nb, g.dist)
        assert d >= 0 and g.dist[b, g.nb[a, d]] == g.dist[b, a] - 1


def test_paths_consistent_and_reproducible(arena, rooms):
    for w in (arena, rooms):
        for pol in rodent.VARIANTS:
            o = rodent.paths_full(w, 20, 150, (1, 2), pol)      # pose consistency is asserted inside
            st, ac = rodent.paths(w, 20, 150, (1, 2), pol)
            assert np.array_equal(st, o['states']) and np.array_equal(ac, o['actions'])
            assert set(np.unique(ac)) <= {0, 1, 2, 3}
            st2, _ = rodent.paths(w, 5, 150, (1, 2), pol, start=3)
            assert np.array_equal(st2[0], st[3])                # path j depends on (key, j) only


def test_python_and_numba_kernels_agree(rooms):
    geo = rodent.geometry(rooms)
    P = rodent.VARIANTS['rodent']
    rng = np.random.default_rng(4)
    draws = rodent._draws(rng, 120, P)
    a = rodent._run(geo, 10, 1, 10, draws, P)
    kern = rodent._kernel
    try:
        rodent._kernel = kern.py_func
        b = rodent._run(geo, 10, 1, 10, draws, P)
    finally:
        rodent._kernel = kern
    for x, y in zip(a, b):
        assert np.allclose(x, y, atol=1e-9)


def test_policy_interface(arena):
    pol = rodent.Rodent(arena, 'rodent')
    st, ac = arena.sample_path(pol, 100, np.random.default_rng(0))
    assert len(st) == 101 and set(np.unique(ac)) <= {0, 1, 2, 3}


def test_random_walk_dispatch_unchanged(arena):
    from project7_retention.training.bridge import paths as rw
    a = rodent.policy_paths(arena, 7, 50, (3,), 'random_walk')
    b = rw(arena, 7, 50, (3,))
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_home_base_mechanics(arena):
    o = rodent.paths_full(arena, 300, 200, (5,), 'rodent')
    m = o['mode']
    # RETURN ends in HOME at the home cell; HOME is spent at the home cell
    geo = rodent.geometry(arena)
    cell = geo.cell_of[o['states'][:, :-1]]
    assert (cell[m == rodent.HOME] == np.broadcast_to(o['home'][:, None], m.shape)[m == rodent.HOME]).mean() > 0.95
    nh = rodent.paths_full(arena, 100, 200, (5,), 'rodent_no_home')['mode']
    assert (nh == rodent.TOUR).all()


def test_thigmotaxis_raises_time_near_walls(arena):
    """Known direction: thigmotaxis 0.5 against 0 (no home, so the home dwell does not dilute)."""
    from dataclasses import replace
    a = rodent.movement_stats(arena, rodent.paths_full(arena, 300, 200, (6,), 'rodent_no_home'))
    b = rodent.movement_stats(arena, rodent.paths_full(
        arena, 300, 200, (6,), replace(rodent.VARIANTS['rodent_no_home'], thigmotaxis=0.0)))
    assert a['near_wall_fraction'] > b['near_wall_fraction'] + 0.03


def test_movement_stats_random_walk(arena):
    o = rodent.random_walk_full(arena, 400, 200, (7,))
    s = rodent.movement_stats(arena, o)
    assert abs(s['action_fraction']['forward'] - 0.6) < 0.01
    assert 0 < s['coverage'][-1] <= 1 and np.all(np.diff(s['coverage']) >= 0)


def test_twin_test_negative_and_positive():
    arena = layouts.make('arena', symmetry='s4', hd='const')     # with the compass, twins differ at once
    neg = rodent.twin_test(arena, 'quarter_turn', n_pairs=30, T=150, policy='rodent')
    assert neg['pairs'] == 30 and neg['pairs_with_leak'] == 0 and neg['steps_compared'] > 0
    corner = tuple(int(v) for v in rodent.geometry(arena).cells[0])
    pos = rodent.twin_test(arena, 'quarter_turn', n_pairs=30, T=150, policy='rodent', home=corner)
    assert pos['pairs_with_leak'] > 0


def test_conditional_mi_known_answers():
    rng = np.random.default_rng(0)
    shape = (100, 200)
    post = rng.choice([0.2, 0.5, 0.8], shape)
    z = (rng.random(shape) < post).astype(int)
    post2 = np.stack([1 - post, post], -1)
    a_free = rng.integers(4, size=shape)                    # independent of z: no leak
    a_leak = np.where(rng.random(shape) < 0.7, z, rng.integers(4, size=shape))   # reads z
    a_post = (post * 3).astype(int)                         # reads only the posterior: no leak
    for null in ('iid', 'paths'):
        r0 = rodent.conditional_mi(a_free, z, post2, n_perm=50, null=null)
        assert r0['p'] > 0.01 and abs(r0['excess_bits']) < 0.002
        r1 = rodent.conditional_mi(a_leak, z, post2, n_perm=50, null=null)
        assert r1['p'] < 0.05 and r1['excess_bits'] > 0.2
        r2 = rodent.conditional_mi(a_post, z, post2, n_perm=50, null=null)
        assert abs(r2['excess_bits']) < 0.002


def test_conditional_mi_autocorrelated_null():
    """Known answer: a and z independent, both in long bouts. The iid null is anti-conservative;
    the path-permutation null is not. Calibration over 20 such datasets (2026-11-20, n = 300 paths x
    200 steps each): false-positive rate at p < 0.05 of 1.00 (iid), 0.30 (shift), 0.05 (paths)."""
    rng = np.random.default_rng(1)
    n, T = 300, 200

    def bouts(K, mean):
        out = np.empty((n, T), int)
        for i in range(n):
            t, v = 0, rng.integers(K)
            while t < T:
                L = rng.geometric(1 / mean)
                out[i, t:t + L] = v
                t, v = t + L, rng.integers(K)
        return out
    a, z = bouts(4, 40), bouts(4, 60)
    post = np.full((n, T, 4), 0.25)
    iid = rodent.conditional_mi(a, z, post, n_perm=100, null='iid')
    pa = rodent.conditional_mi(a, z, post, n_perm=100, null='paths')
    assert iid['p'] < 0.05                  # the iid null calls an independent pair a leak
    assert pa['p'] > 0.05


def test_oracle_leak_control(arena):
    corner = tuple(int(v) for v in rodent.geometry(arena).cells[0])
    w = layouts.make('arena', symmetry='s4', hd='const')
    o = rodent.paths_full(w, 60, 120, (8,), 'rodent', home=corner)
    pos = rodent.oracle_leak(w, 'quarter_turn', o['states'], o['actions'], n_perm=50)
    o = rodent.paths_full(w, 60, 120, (8,), 'rodent')
    neg = rodent.oracle_leak(w, 'quarter_turn', o['states'], o['actions'], n_perm=50)
    assert pos['excess_bits'] > neg['excess_bits'] + 0.01


# ---------------------------------------------------------------- forage
def test_forage_tables(fw):
    assert fw.vis.shape == (fw.N, fw.n_patch + fw.n_spout + fw.n_pred, 49)
    # a dynamic cell is never drawn in the view of a state standing on it (MiniGrid draws the agent)
    for k, c in enumerate([*fw.patch_cells, *fw.spout_cells, *fw.pred_cells]):
        on = fw.geo.cell_of == c
        assert not fw.vis[on, k].any()
        assert fw.vis[:, k].any()
    # the two alcoves look the same from their back rows facing north: the spouts' rows
    g = fw.geo
    for dr in (1, 2):
        a = g.state_of[g.cell_id[1 + dr, fw.geo.cells[fw.spout_cells[0], 0]], 3]
        b = g.state_of[g.cell_id[1 + dr, fw.geo.cells[fw.spout_cells[1], 0]], 3]
        assert np.array_equal(fw.views[a], fw.views[b])


def test_forage_views_code_content(fw):
    rec = forage.simulate(fw, 300, [1])
    v0 = forage.views(fw, rec)
    k = 0
    seen = np.flatnonzero(fw.vis[rec['s'].astype(int), k].any(-1))
    assert len(seen)
    r2 = rec.copy()
    r2['levels'][:, k] = (r2['levels'][:, k] + 1) % 4
    v1 = forage.views(fw, r2)
    diff = np.flatnonzero((v0 != v1).any(-1))
    assert np.array_equal(diff, seen)                       # the views change exactly where the patch is seen
    inv = forage.ForageWorld(fw.params, invisible=True)
    assert np.array_equal(forage.views(inv, rec), fw.views[rec['s'].astype(int)])


def test_forage_simulate_reproducible_and_bounded(fw):
    a = forage.simulate(fw, 400, [2])
    b = forage.simulate(fw, 400, [2])
    assert a.tobytes() == b.tobytes()
    assert (a['needs'] >= 0).all() and (a['needs'] <= 1).all()
    assert set(np.unique(a['a'][:-1])) <= {0, 1, 2, 3}
    s = a['s'].astype(int)
    assert np.array_equal(s[1:], fw.nxt[a['a'][:-1].astype(int), s[:-1]])


def test_forage_leak_negative_and_positive(fw):
    neg = forage.leak_test(fw, n=8, T=1500)
    assert all(v['episodes_with_leak'] == 0 for v in neg.values())
    assert neg['water']['episodes'] >= 4 and neg['water']['steps_compared'] > 0
    cheat = forage.ForageWorld(dict(fw.params, cheat_water=True))
    pos = forage.leak_test(cheat, n=8, T=1500)
    assert pos['water']['episodes'] >= 4 and pos['water']['episodes_with_leak'] >= pos['water']['episodes'] // 2


def test_water_ceiling_known_answers(fw):
    fixed = forage.ForageWorld(dict(fw.params, water_mode='fixed'))
    rec = forage.simulate(fixed, 300, [3])
    assert (forage.water_ceiling(fixed, rec[None]) == 0).all()      # alcove 0, known
    rec = forage.simulate(fw, 2000, [4])
    post = forage.water_ceiling(fw, rec[None])[0]
    seen = fw.vis[rec['s'].astype(int), fw.n_patch:fw.n_patch + fw.n_spout].any(-1).any(-1)
    truth = rec['water'].astype(float)
    assert np.array_equal(post[seen], truth[seen])                    # exact where a spout is seen
    assert ((post > 0) & (post < 1)).any()                            # uncertain elsewhere


def test_evidence_payoff_synthetic(fw):
    rec = forage.simulate(fw, 1500, [5])
    ep = forage.evidence_payoff(fw, rec[None])
    seen = fw.vis[rec['s'].astype(int), fw.n_patch:fw.n_patch + fw.n_spout].any(-1).any(-1)
    on = np.flatnonzero(seen & ~np.concatenate([[False], seen[:-1]]))
    # recompute by hand: the delay at each onset is steps since the previous seen step
    want = []
    for t in on:
        prev = np.flatnonzero(seen[:t])
        if len(prev):
            want.append(t - prev[-1])
    assert ep['n_onsets'] == len(on) and np.array_equal(np.sort(ep['delays']), np.sort(want))


def test_forage_encode_and_store(fw, tmp_path):
    lay = forage.layout(fw)
    forage.generate_store(fw, tmp_path, 3, 900, store_seed=0)
    out = forage.online_batch(fw, str(tmp_path), 4, 200, net_seed=1, b=7, burn_in=500)
    assert out['u8'].shape == (4, 201, 147) and out['act'].shape == (4, 200, lay.act_dim)
    assert out['extra'].shape == (4, 201, lay.obs_dim - 147)
    again = forage.online_batch(fw, str(tmp_path), 4, 200, net_seed=1, b=7, burn_in=500)
    assert all(np.array_equal(out[k], again[k]) for k in ('u8', 'extra', 'act'))
    yoked = forage.ForageWorld(fw.params, channels=('vision', 'touch', 'odour'))
    y = forage.online_batch(yoked, str(tmp_path), 4, 200, net_seed=1, b=7, burn_in=500)
    assert np.array_equal(y['u8'], out['u8'])             # same windows, the intero channel dropped
    assert y['extra'].shape[-1] == out['extra'].shape[-1] - 3
    with pytest.raises(FileExistsError):
        forage.generate_store(fw, tmp_path, 3, 900, store_seed=0)


def test_forage_document_roundtrip_and_pickle(fw):
    import pickle
    doc = forage.entry_document('t', dict(fw.params), 'storeA', channels=('vision', 'touch'), invisible=True)
    w, d = forage.from_document(doc['params'], '/x')
    assert w.spec_hash() == doc['spec_hash'] and d == '/x/storeA' and w.invisible and w.channels == ('vision', 'touch')
    w2 = pickle.loads(pickle.dumps(w))
    assert w2.spec_hash() == w.spec_hash()


def test_visit_delays_known_answer():
    seen = np.zeros(100, bool)
    seen[[5, 6, 10, 40, 41, 90]] = True        # visits {5..10}, {40, 41}, {90} with gap 20
    r = forage._visit_delays(seen, 20)
    assert r['n_visits'] == 3 and r['delays'].tolist() == [30, 49]
    assert r['since_visit'][0, 7] == 0 and r['since_visit'][0, 11] == 1 and r['since_visit'][0, 39] == 29
    assert r['since_visit'][0, 4] == -1


# ---------------------------------------------------------------- measures (known answers)
from project7_retention.analysis import forage_part4 as F4


def test_probe_and_half_life_known_answer():
    rng = np.random.default_rng(0)
    n, T, U, tau = 200, 120, 30, 12.0
    lag = np.tile(np.arange(T) % 60, (n, 1))                # evidence every 60 steps
    y = rng.integers(2, size=(n, 1)).repeat(T, 1)
    w = rng.normal(size=U)
    sig = np.exp(-lag / tau)[..., None] * (2 * y[..., None] - 1) * w * 1.5
    H = sig + rng.normal(size=(n, T, U))
    g = np.repeat(np.arange(n)[:, None], T, 1)
    p = F4.probe_true_prob(H, y, g)
    hl = F4.half_life(lag, p, 0.5, max_lag=40)
    assert hl['n_bins'] >= 10 and 0.5 * tau < hl['tau'] < 2.0 * tau
    Hn = rng.normal(size=(n, T, U))                          # no information: chance
    assert abs(np.nanmean(F4.probe_true_prob(Hn, y, g)) - 0.5) < 0.02


def test_decode_r2_known_answer():
    rng = np.random.default_rng(1)
    n, T, U = 100, 50, 20
    y = rng.random((n, T))
    H = rng.normal(size=(n, T, U))
    g = np.repeat(np.arange(n)[:, None], T, 1)
    assert F4.decode_r2(H, y, g) < 0.02                      # no information
    H[..., 0] += 5 * y                                       # analytic R^2 = (25 / 12) / (25 / 12 + 1) = 0.676
    assert abs(F4.decode_r2(H, y, g) - (25 / 12) / (25 / 12 + 1)) < 0.03


def test_field_density_known_answer():
    rng = np.random.default_rng(2)
    n_cells, U = 100, 2000
    occ = rng.integers(50, 500, n_cells).astype(float)
    p = occ / occ.sum()
    hot = np.arange(10)                                      # resource cells
    # fields in proportion to occupancy: rho_tilde about 1 at the resource cells
    centres = rng.choice(n_cells, U, p=p)
    maps = rng.normal(0, 0.1, (U, n_cells)); maps[np.arange(U), centres] += 3
    fd = F4.field_density(maps, occ)
    assert fd['n_fields'] == U and abs(F4.region_density(fd, hot) - 1) < 0.25
    # twice as many fields at the resource cells as occupancy predicts
    q = p.copy(); q[hot] *= 2; q /= q.sum()
    centres = rng.choice(n_cells, U, p=q)
    maps = rng.normal(0, 0.1, (U, n_cells)); maps[np.arange(U), centres] += 3
    r = F4.region_density(F4.field_density(maps, occ), hot)
    assert 1.6 < r < 2.4


def test_remap_index_known_answer():
    rng = np.random.default_rng(3)
    n_cells, U, N = 20, 40, 20000
    cell = rng.integers(n_cells, size=N)
    cond = rng.random(N) < 0.3
    base = rng.normal(size=(n_cells, U))
    alt = base.copy(); alt[:5] = rng.normal(size=(5, U))    # cells 0-4 remap under cond
    X = np.where(cond[:, None], alt[cell], base[cell]) + rng.normal(0, 0.5, (N, U))
    r = F4.remap_index(X[None], cell, cond, n_cells)['remap']
    assert r[:5].min() > 0.5 and np.abs(r[5:]).max() < 0.1


def test_predator_value_known_answer(fw):
    rec = forage.simulate(fw, 3000, [6])
    seen = forage.predator_in_view(fw, rec)
    # by hand, for one cell with predator-present steps
    cell = fw.geo.cell_of[rec['s'].astype(int)]
    pres = rec['pred'] >= 0
    v = forage.predator_value(fw, rec[None], k=5)
    for x in np.unique(cell[pres])[:10]:
        ts = np.flatnonzero(pres & (cell == x))
        want = np.mean([seen[t + 1:t + 6].any() for t in ts])
        assert v['n'][x] == len(ts) and np.isclose(v['value'][x], want)
    # no predator: no counted steps
    v0 = forage.predator_value(forage.ForageWorld(dict(fw.params, predator=False)), forage.simulate(
        forage.ForageWorld(dict(fw.params, predator=False)), 500, [6])[None])
    assert v0['n'].sum() == 0


def test_views_fast_equals_reference(fw):
    rec = forage.simulate(fw, 3000, [7])
    assert (rec['pred'] >= 0).any()
    assert np.array_equal(forage.views(fw, rec), forage.views_reference(fw, rec))
    r2 = np.stack([rec[:1000], rec[1000:2000]])
    assert np.array_equal(forage.views(fw, r2), forage.views_reference(fw, r2))


def test_stay_walk_known_answers(arena):
    from project7_retention.training.bridge import paths as rw
    a = rodent.policy_paths(arena, 6, 80, (4,), 'random_walk_stay0.000')
    b = rw(arena, 6, 80, (4,))
    assert all(np.array_equal(x, y) for x, y in zip(a, b))          # p = 0 is the paper walk exactly
    geo = rodent.geometry(arena)
    mps = lambda st: (np.diff(geo.cell_of[st], axis=1) != 0).mean()
    m0 = mps(rodent.policy_paths(arena, 400, 200, (5,), 'random_walk')[0])
    m4 = mps(rodent.policy_paths(arena, 400, 200, (5,), 'random_walk_stay0.400')[0])
    assert abs(m4 / m0 - 0.6) < 0.03                                   # moves per step scale by 1 - p


def test_home_corner():
    w = layouts.make('arena', symmetry='s4', hd='const')
    geo = rodent.geometry(w)
    c = rodent.corner_cell(geo)
    assert tuple(geo.cells[c]) == (1, 1)
    o = rodent.paths_full(w, 50, 200, (2,), 'rodent_home_corner')
    assert (o['home'] == c).all() and len(np.unique(o['states'][:, 0])) > 10   # fixed home, uniform start
    leak = rodent.twin_test(w, 'quarter_turn', n_pairs=30, T=150, policy='rodent_home_corner')
    assert leak['pairs_with_leak'] > 0                                # by design: the Y5 manipulation


def test_thig08_wall_running(arena):
    """N2c: the non-default thigmotaxis produces wall running outside home dwell; the default does not."""
    s8 = rodent.movement_stats(arena, rodent.paths_full(arena, 400, 200, (11,), 'rodent_thig08'))
    s5 = rodent.movement_stats(arena, rodent.paths_full(arena, 400, 200, (11,), 'rodent'))
    rnd = s8['near_wall_fraction_cells']
    assert s8['near_wall_outside_home'] > rnd + 0.04
    assert abs(s5['near_wall_outside_home'] - rnd) < 0.03
    assert 'wall running' in rodent.THIG08_LABEL
