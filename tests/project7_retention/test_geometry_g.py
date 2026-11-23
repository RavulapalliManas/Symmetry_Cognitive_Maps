"""G1, G4, G5 worlds and the G3 measures (project7_retention/pomdp/layouts.py geometry group,
project7_retention/analysis/geometry_g3.py). Known answers only; no network.

Run with -s to print the measured values (lines start GEOM)."""
from __future__ import annotations

import numpy as np
import pytest

from project5_symmetry.analysis import ceiling_exact as ce
from project5_symmetry.environments.arena import PixelObsWrapper
from project7_retention.analysis import geometry_g3 as g3
from project7_retention.pomdp import layouts


def _report(name, **v):
    print('GEOM', name, ' '.join(f'{k}={x:.4f}' if isinstance(x, float) else f'{k}={x}' for k, x in v.items()))


# ---------------------------------------------------------------- worlds
def test_cell_arena_renders_the_existing_s1_arena():
    a = ce.build_world(ce.make_world_env('s1'))
    b = ce.build_world(PixelObsWrapper(layouts.CellArena(*layouts.scaled_arena_cells('s1', 1)), 1))
    assert np.array_equal(a['states'], b['states'])
    assert np.array_equal(a['obs'], b['obs']) and np.array_equal(a['nxt'], b['nxt'])


def test_scale_one_keeps_the_arena_hash_and_name():
    w = layouts.make('arena', symmetry='s2')
    w1 = layouts.make('arena', symmetry='s2', scale=1)
    assert 'scale' not in w1.params and w1.spec_hash() == w.spec_hash() and w1.name == w.name


@pytest.mark.parametrize('sym', ['s1', 's2'])
def test_scaled_arena_is_the_arena_with_every_tile_a_block(sym):
    base = layouts.landmark_map('arena', symmetry=sym)
    big = layouts.landmark_map('arena', symmetry=sym, scale=2)
    assert np.array_equal(big, np.kron(base, np.ones((2, 2), np.int64)))
    w = layouts.make('arena', symmetry=sym, scale=2)          # s2: the half-turn twin map is checked on build
    assert w.N == 36 * 36 * 4 and w.params['scale'] == 2
    assert layouts.make(**w.params).spec_hash() == w.spec_hash()


def test_box_stretches_its_patches_and_the_barrier_removes_cells():
    m1 = layouts.landmark_map('box', width=12, height=12)
    m4 = layouts.landmark_map('box', width=12, height=48)
    assert layouts.symmetries(m1) == {'identity'}
    for colour in range(1, 5):
        r1, r4 = np.flatnonzero((m1 == colour).any(1)), np.flatnonzero((m4 == colour).any(1))
        assert len(r4) >= 3 * len(r1)                      # rows of each patch grow with the stretch
        assert np.array_equal(np.flatnonzero((m1 == colour).any(0)), np.flatnonzero((m4 == colour).any(0)))
    w0, wb = layouts.make('box', width=18, height=18), layouts.make('box', width=18, height=18, barrier=8)
    assert w0.N - wb.N == 8 * 4
    mb = layouts.landmark_map('box', width=18, height=18, barrier=8)
    assert (mb[8] == -1).sum() == 8 and mb[8, 0] == 0 and mb[8, -1] == 0
    with pytest.raises(ValueError):
        layouts.make('box', width=18, height=18, barrier=17)


@pytest.mark.parametrize('cells', [4, 6])
def test_maze_tree_is_a_tree_and_loops_adds_exactly_its_loops(cells):
    w = layouts.make('maze_tree', cells=cells, seed=3)
    d = g3.descriptors(w)
    assert d['floor_cells'] == 2 * cells * cells - 1 and d['loop_count'] == 0 and d['components'] == 1
    assert d['dead_ends'] >= 2
    for loops in (1, 3):
        dl = g3.descriptors(layouts.make('maze_loops', cells=cells, loops=loops, seed=3))
        _report('maze', cells=cells, loops=loops, measured=dl['loop_count'], dead_ends=dl['dead_ends'])
        assert dl['loop_count'] == loops and dl['floor_cells'] == d['floor_cells'] + loops
    tree, loop = (layouts.landmark_map(f, cells=cells, seed=3, **kw)
                  for f, kw in (('maze_tree', {}), ('maze_loops', dict(loops=1))))
    assert np.array_equal(np.where(tree > 0, tree, 0), np.where(loop > 0, loop, 0))   # same patches


def test_irregular_is_connected_and_seeded():
    a, b = layouts.make('irregular', notches=8, seed=0), layouts.make('irregular', notches=8, seed=1)
    da = g3.descriptors(a)
    assert da['components'] == 1 and da['floor_cells'] >= 18 * 18 // 2
    assert a.spec_hash() != b.spec_hash()
    assert layouts.make('irregular', notches=8, seed=0).spec_hash() == a.spec_hash()


# ---------------------------------------------------------------- descriptors on known floors
def test_descriptors_of_the_open_arena_and_the_annulus():
    o = g3.descriptors(layouts.make('arena', symmetry='s1'))
    r = g3.descriptors(layouts.make('annulus', landmarks='s1'))
    _report('open', **{k: o[k] for k in ('loop_count', 'isovist_fraction', 'visual_clustering', 'visual_mean_depth')})
    _report('annulus', **{k: r[k] for k in ('loop_count', 'isovist_fraction', 'visual_clustering', 'visual_mean_depth')})
    assert o['loop_count'] == 0 and o['isovist_fraction'] == 1.0 and o['visual_mean_depth'] == 1.0
    assert o['corridor_fraction'] == 4 / 324 and o['dead_ends'] == 0
    assert r['loop_count'] == 1 and r['isovist_fraction'] < 1.0 and r['visual_mean_depth'] > 1.0


def test_visibility_on_an_l_shaped_floor():
    cells = np.array([(c, r) for c in range(1, 6) for r in range(1, 6) if c <= 2 or r <= 2])
    V = g3.visible(cells)
    idx = {tuple(x): i for i, x in enumerate(cells.tolist())}
    assert V[idx[(1, 5)], idx[(1, 1)]] and V[idx[(5, 1)], idx[(1, 1)]]
    assert not V[idx[(1, 5)], idx[(5, 1)]]                   # the two arm ends cannot see round the corner
    assert np.array_equal(V, V.T)


def test_cell_geodesic_equals_the_geodesic_srsa_matrix():
    from project5_symmetry.analysis.run_tda import geodesic_matrix
    cells, D = geodesic_matrix('figure8')                     # (row, col)
    assert np.array_equal(g3.cell_geodesic(cells[:, ::-1]), D)


# ---------------------------------------------------------------- predictive distance
@pytest.fixture(scope='module')
def s2_const():
    w = layouts.make('arena', symmetry='s2', hd='const')
    return w, g3.world_distances(w, g3.random_walk_probs(w))


def test_twins_of_an_exact_symmetry_are_predictively_equal(s2_const):
    w, dist = s2_const
    lat = w.latents['half_turn']
    pairs = [np.flatnonzero(lat.base == b) for b in np.unique(lat.base)]
    pairs = np.array([p for p in pairs if len(p) == 2])
    i, j = pairs[:, 0], pairs[:, 1]
    N = w.N
    flat = lambda a, b: N * a - a * (a + 1) // 2 + b - a - 1          # noqa: E731  condensed index, a < b
    a, b = np.minimum(i, j), np.maximum(i, j)
    for name in ('pred_k0', 'pred_k1', 'pred_k5', 'tv_k5'):
        assert dist[name][flat(a, b)].max() < 1e-12, name
    assert dist['euclid'][flat(a, b)].min() > 0 and dist['graph'][flat(a, b)].min() > 0
    full = layouts.make('arena', symmetry='s2', hd='full')
    df = g3.world_distances(full, g3.random_walk_probs(full))
    assert df['pred_k0'][flat(a, b)].min() > 1.0            # the compass tells the twins apart
    assert df['pred_k5'][flat(a, b)].min() > 1e-6


def test_synthetic_codes_recover_the_known_answer(s2_const):
    w, dist = s2_const
    table = g3.rank_table(dist, w.N, np.arange(w.N))
    codes = g3.synthetic_codes(w, g3.random_walk_probs(w))
    r = {k: g3.score_code(M, table, metrics=('euclidean',)) for k, M in codes.items()}
    _report('syn_s2_const', predictive=r['predictive']['euclidean:pred_k5'], shuffled=r['shuffled']['euclidean:pred_k5'],
            place_euclid=r['place']['euclidean:euclid'], place_pred=r['place']['euclidean:pred_k5'],
            tanh=r['predictive_tanh']['euclidean:pred_k5'])
    assert r['predictive']['euclidean:pred_k5'] > 0.95
    assert abs(r['shuffled']['euclidean:pred_k5']) < 0.05
    assert r['place']['euclidean:euclid'] > r['place']['euclidean:pred_k5']        # the test can lose
    assert r['predictive']['euclidean:pred_k5'] > r['predictive']['euclidean:euclid']


def test_rank_table_drops_unreachable_pairs():
    d = {'x': np.array([1.0, np.inf, 2.0]), 'y': np.array([1.0, 3.0, 2.0])}
    t = g3.rank_table(d, 3, np.arange(3))
    assert t['x'][0].tolist() == [True, False, True] and len(t['x'][1]) == 2
    r = g3.score_code(np.array([[0.0], [1.0], [3.0]]), t, metrics=('euclidean',))
    assert r['euclidean:x'] == pytest.approx(1.0) and r['euclidean:y'] == pytest.approx(1.0)


# ---------------------------------------------------------------- the registered verdict rules
def test_condition_verdict_rules():
    assert g3.condition_verdict([0.1] * 5)['verdict'] == 'predictive'            # 5 of 5, p = 0.031
    assert g3.condition_verdict([0.1] * 4 + [-0.1])['verdict'] == 'mixed'        # 80%, but p = 0.19
    assert g3.condition_verdict([-0.1] * 9 + [0.1])['verdict'] == 'baseline'     # 90%, p = 0.011
    small = g3.condition_verdict([0.1, 0.2, 0.3])
    assert small['verdict'] == 'predictive' and small['label'] == 'n < 5, no test'
    assert g3.condition_verdict([0.1, -0.2, 0.3])['verdict'] == 'mixed'


def test_program_verdict_rules():
    c = lambda v, m: dict(verdict=v, median=m)                                    # noqa: E731
    assert g3.program_verdict({i: c('predictive', 0.1) for i in range(4)})['verdict'] == 'supported'
    assert g3.program_verdict({0: c('predictive', 0.1), 1: c('predictive', 0.1), 2: c('predictive', 0.1),
                               3: c('baseline', -0.1)})['verdict'] == 'mixed'
    assert g3.program_verdict({0: c('baseline', -0.1), 1: c('mixed', 0.1)})['verdict'] == 'not supported'
    assert g3.program_verdict({0: c('mixed', -0.1), 1: c('mixed', -0.2), 2: c('predictive', 0.3)})['verdict'] == 'not supported'


def test_network_measures_take_the_best_baseline():
    rho = {f'euclidean:{k}': v for k, v in dict(pred_k0=0.2, pred_k1=0.3, pred_k5=0.5, euclid=0.4, geodesic=0.1,
                                                 graph=0.45, sr=0.3).items()}
    m = g3.network_measures(dict(rho=rho))
    assert m['delta'] == pytest.approx(0.05) and m['best_baseline'] == 'graph'
    assert m['delta_k1'] == pytest.approx(-0.15) and m['delta_obs'] == pytest.approx(0.3)


# ---------------------------------------------------------------- G2: Lee et al. 2025 shapes
def test_lee_shapes_match_the_published_matrices_and_rooms_do_not_see_each_other():
    allw = layouts.make('lee_shapes')
    lat = allw.latents['shape']
    assert lat.values == tuple(layouts.LEE_SHAPES) and len(layouts.LEE_SHAPES) == 10
    for i, name in enumerate(layouts.LEE_SHAPES):
        open_parts = int(np.sum(layouts.LEE_SHAPES[name]))
        assert (lat.label == i).sum() == 4 * 36 * open_parts, name
        one = layouts.make('lee_shapes', shape=name)
        assert one.N == 4 * 36 * open_parts
        dr, dc = layouts._lee_offset(i)
        index = {tuple(x): j for j, x in enumerate(allw.pose.tolist())}
        rows = [index[(c + dc, r + dr, h)] for c, r, h in one.pose.tolist()]
        assert np.array_equal(allw.channels['vision'].mean()[rows], one.channels['vision'].mean()), name
    assert layouts.LEE_SHAPES['o'][1][1] == 0 and layouts.LEE_SHAPES['glenn'] == ((1, 1, 0), (1, 1, 1), (0, 1, 1))


def test_predictive_distance_vanishes_at_long_horizons_at_the_rate_of_the_second_eigenvalue():
    w = layouts.make('maze_tree', cells=4, seed=0)
    P = w.policy_matrix(g3.random_walk_probs(w)).toarray()
    O = g3.channel_stack(w, sorted(w.channels))
    lam = np.sort(np.abs(np.linalg.eigvals(P)))[::-1]
    from scipy.spatial.distance import pdist
    Q, d = O.copy(), {}
    for k in range(401):
        if k in (1, 200, 400):
            d[k] = pdist(Q).max()
        Q = P @ Q
    rate = (d[400] / d[200]) ** (1 / 200)
    _report('long_horizon', d1=d[1], d200=d[200], d400=d[400], rate=rate, lambda2=lam[1])
    assert d[400] < d[200] < d[1]                  # decays; how far by k = 400 depends on the mixing time
    assert abs(rate - lam[1]) < 0.01               # at the rate of the second eigenvalue modulus


def test_partial_spearman_removes_a_shared_cause():
    rng = np.random.default_rng(0)
    z = rng.normal(size=5000)
    target = z + 0.1 * rng.normal(size=5000)
    net_follows_control = z + 0.1 * rng.normal(size=5000)            # follows the control only
    unique = rng.normal(size=5000)
    target2 = z + unique
    net2 = unique + 0.1 * rng.normal(size=5000)
    p0 = g3.partial_spearman(net_follows_control, target, z[:, None])
    p2 = g3.partial_spearman(net2, target2, z[:, None])
    _report('partial', shared_only=p0, unique_part=p2)
    assert abs(p0) < 0.1 and p2 > 0.8


def test_wall_distances_and_bvc_code_in_an_open_box():
    w = layouts.make('box', width=12, height=12)
    cells = np.unique(w.pose[:, :2], axis=0)
    R = g3.wall_distances(cells, rays=4)                       # east, south, west, north in (col, row)
    idx = {tuple(c): k for k, c in enumerate(cells.tolist())}
    i = idx[(3, 5)]
    # walls are the cells col 13 / row 13 and col 0 / row 0; the ray leaves the floor at the cell edge
    assert np.allclose(R[i], [12 - 3 + 0.5, 12 - 5 + 0.5, 3 - 0.5, 5 - 0.5], atol=0.06)
    F = g3.bvc_code(w, n=50)
    assert F.shape == (w.N, 50) and np.allclose(F[0::4], F[1::4])        # heading-independent


def test_vif_and_t_interval_known_answers():
    rng = np.random.default_rng(0)
    x, z = rng.normal(size=20000), rng.normal(size=20000)
    assert g3.vif(x, [z]) == pytest.approx(1.0, abs=0.01)                  # independent: VIF 1
    y = x + 0.1 * rng.normal(size=20000)
    assert g3.vif(y, [x]) > 50                                               # rho about 0.995: VIF about 100
    ti = g3.t_interval([1.0, 2.0, 3.0])
    assert ti['mean'] == 2.0 and ti['lo'] == pytest.approx(2 - 4.302653 * 1 / np.sqrt(3), abs=1e-5)


# ---------------------------------------------------------------- figure 5 (cohortA_fig5.json)
def test_subset_distances_equal_the_full_distances():
    w = layouts.make('maze_tree', cells=4, seed=0)
    probs = g3.random_walk_probs(w)
    full = g3.world_distances(w, probs)
    idx = np.sort(np.random.default_rng(3).choice(w.N, 50, replace=False))
    sub = g3.world_distances_subset(w, probs, idx)
    from scipy.spatial.distance import squareform
    for k, v in sub.items():
        ref = squareform(squareform(full[k], checks=False)[np.ix_(idx, idx)], checks=False)
        assert np.allclose(v, ref, rtol=1e-9, atol=1e-9), k


def _bump(R, C, r0, c0, sr, sc):
    rr, cc = np.mgrid[0:R, 0:C]
    return np.exp(-(rr - r0) ** 2 / (2 * sr ** 2) - (cc - c0) ** 2 / (2 * sc ** 2))


def test_field_measures_recover_planted_elongation_and_second_fields():
    occ = np.ones((48, 12))
    maps = np.stack([_bump(48, 12, 24, 6, 6.0, 1.5), _bump(48, 12, 24, 6, 1.5, 1.5)])
    fm_long = g3.field_measures(maps[:1], occ)
    fm_round = g3.field_measures(maps[1:], occ)
    _report('fields', long=fm_long['median_elongation'], round=fm_round['median_elongation'])
    assert fm_long['median_elongation'] > 2.5 and 0.7 < fm_round['median_elongation'] < 1.4
    occ = np.ones((18, 18))
    occ[8, 5:13] = 0                                     # the barrier of g1_barrier_18
    two = _bump(18, 18, 4, 9, 1.2, 1.2) + _bump(18, 18, 13, 9, 1.2, 1.2)
    one = _bump(18, 18, 4, 9, 1.2, 1.2)
    side = _bump(18, 18, 4, 9, 1.2, 1.2) + _bump(18, 18, 13, 1, 1.2, 1.2)     # second field outside the barrier columns
    fm = g3.field_measures(np.stack([two, one, side]), occ, 8, (5, 12))
    assert fm['n_tuned'] == 3 and fm['frac_second_field_across_barrier'] == pytest.approx(1 / 3)


def test_collect_trained_matches_symmetry_part1_collect(tmp_path):
    import json as _json
    import torch
    from project7_retention.analysis import symmetry_part1 as sp1
    from project7_retention.training import bridge, train
    w = layouts.make('box', width=12, height=12)
    lay = bridge.layout(w)
    net = train.build_net(lay.obs_dim, lay.act_dim, 5, 16, 0)
    core = net.core if hasattr(net, 'core') else net
    torch.save({'model': core.state_dict()}, tmp_path / 'ckpt_final.pt')
    cfg = dict(layout=dict(obs=[dict(width=c.width) for c in lay.obs], act=[dict(width=c.width) for c in lay.act]),
               k=5, hidden=16, spec_hash=w.spec_hash(), policy='random_walk', seed=99)
    (tmp_path / 'config.json').write_text(_json.dumps(cfg))
    sums, counts, info = g3.collect_trained(tmp_path, w, n_paths=30)
    ref = sp1.collect(tmp_path, w, n_paths=30)
    rs, rc = sp1.state_means(ref['states'], ref['hidden'], w.N)
    assert info['heldout_policy'] == 'random_walk'
    assert np.array_equal(counts, rc) and np.allclose(sums, rs, atol=1e-4)
    del cfg['policy']
    (tmp_path / 'config.json').write_text(_json.dumps(cfg))
    with pytest.raises(ValueError):
        g3.collect_trained(tmp_path, w, n_paths=5)


def test_fig5_scores_every_matched_run_including_a_timescaled_twin(tmp_path):
    """End to end on two untrained networks in one world under a base tag and a _timescaled tag (same spec_hash):
    both are matched, scored and summarised. Guards the two bugs of the first fig5 version (21 November 2026)."""
    import json as _json
    import torch
    from project7_retention.training import bridge, train
    w = layouts.make('box', width=12, height=12)
    lay = bridge.layout(w)
    doc = dict(params=w.params, spec_hash=w.spec_hash(), tag='g1_box_a1')
    pred = tmp_path / 'G1.json'
    pred.write_text(_json.dumps(dict(entries={t: dict(document=dict(doc, tag=t)) for t in ('g1_box_a1', 'g1_box_a1_timescaled')})))
    for t, n in (('g1_box_a1', 80000), ('g1_box_a1_timescaled', 320000)):
        rd = tmp_path / 'runs' / 'G1' / t / 'seed_20'
        rd.mkdir(parents=True)
        net = train.build_net(lay.obs_dim, lay.act_dim, 5, 16, 0)
        torch.save({'model': (net.core if hasattr(net, 'core') else net).state_dict()}, rd / 'ckpt_final.pt')
        (rd / 'config.json').write_text(_json.dumps(dict(
            layout=dict(obs=[dict(width=c.width) for c in lay.obs], act=[dict(width=c.width) for c in lay.act]),
            k=5, hidden=16, spec_hash=w.spec_hash(), policy='random_walk', seed=20, world=t, n_steps=n)))
    assert len(g3.match_runs(str(tmp_path / 'runs' / '*'), [pred], {20})) == 2
    assert len(g3.match_runs(str(tmp_path / 'runs' / '*'), [pred], {25})) == 0
    out = tmp_path / 'out'
    args = ['--runs', str(tmp_path / 'runs' / '*'), '--predictions', str(pred), '--seeds', '20', '--out', str(out)]
    with pytest.raises(SystemExit):                         # the world step must run first (21 November 2026)
        g3.main(['fig5'] + args)
    g3.main(['fig5_worlds'] + args)
    assert len(list((out / 'worlds').glob('*.npz'))) == 1 and (out / 'DONE_fig5_worlds').exists()
    g3.main(['fig5'] + args)
    parts = sorted((out / 'parts').glob('*.json'))
    assert len(parts) == 2
    row = _json.loads(parts[0].read_text())
    assert row['heldout_policy'] == 'random_walk' and row['n_steps'] in (80000, 320000)
    assert {'g3', 'collinearity', 'fields'} <= set(row) and row['scored_states'] > 0
    g3.main(['fig5_summary', '--out', str(out)])
    assert (out / 'fig5_summary.json').exists()
