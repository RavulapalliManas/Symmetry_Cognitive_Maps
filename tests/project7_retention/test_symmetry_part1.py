"""Known answers for Part 1: the worlds of pomdp/symmetry_worlds.py, the theory checks of theory/symmetry and
the measures of analysis/symmetry_part1.py. Each metric gets a planted positive and a planted negative case."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from project7_retention.analysis import symmetry_part1 as sp1
from project7_retention.pomdp import layouts as lo
from project7_retention.pomdp import symmetry_worlds as sw
from theory.symmetry import harmonic as hm
from theory.symmetry import rd_boundary as rd

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- worlds
@pytest.mark.parametrize('sym', sw.HEX_SYMMETRIES)
def test_hex_map_has_exactly_its_rotation_group_and_no_reflection(sym):
    m = int(sym[1:])
    g = sw.hex_group(sw.hex_tiles(sym, 4), 4)
    assert g['rotations'] == list(range(0, 6, 6 // m))
    assert g['reflections'] == []


def test_hex_rotation_twins_have_equal_views_and_the_hd_input_follows_n():
    w = lo.make('hex_arena', symmetry='C6', hd='harmonic2')
    assert 'rotation' not in w.channels['vision'].depends_on       # rotation twins see equal views
    gr = hm.groups(w)
    assert gr['arena'] == [0, 1, 2, 3, 4, 5] and gr['hd'] == [0, 3] and gr['quotient'] == [0, 3]


def test_square_harmonic6_equals_harmonic2():
    """n = 6 on four headings is n = 2: (6 h) mod 4 = (2 h) mod 4."""
    h = np.arange(4)
    assert np.array_equal(lo.harmonic_table(h, 6), lo.harmonic_table(h, 2))


def test_graded_lag_has_the_oracle_of_make_lagged_at_sigma0_over_mu():
    """y = +-mu + sigma0 e carries the information of y / mu = +-1 + (sigma0 / mu) e: equal bounds on equal paths."""
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import lagged, oracle
    g = lo.make('graded_lag', L=2, mu=0.25, sigma0=0.5)
    ref = lagged.make_lagged(2, sigma=2.0, refractory=True)
    st, ac = g.sample_paths(RandomWalk(), 30, 300, 0)
    og, orf = g.observe(st, ac, 0), ref.observe(st, ac, 0)
    assert np.allclose(og['cue'], 0.25 * orf['cue'])
    bg = oracle.run(g, sw.WALK, st, og, latents=['last_room'], ks=(1,))['last_room']['bound']
    br = oracle.run(ref, sw.WALK, st, orf, latents=['last_room'], ks=(1,))['last_room']['bound']
    assert np.allclose(bg, br, atol=1e-10)


def test_graded_lag_mu_zero_carries_no_cue():
    g = lo.make('graded_lag', L=2, mu=0.0)
    assert np.all(g.channels['cue'].mean() == 0)


def test_linear_track_half_turn_twins_see_equal_views_and_mirror_twins_do_not():
    w = lo.make('track_linear', hd='const')
    assert 'half_turn' not in w.channels['vision'].depends_on
    assert 'mirror' in w.channels['vision'].depends_on


def test_loop_map_has_only_the_left_right_symmetry():
    cells, tiles = sw.track_loop_cells(12, 6, 0)
    assert lo.symmetries(lo._tile_map(tiles, 6, 12)) == {'identity', 'left_right'}


def test_part1_worlds_rebuild_from_params():
    for fam, kw in (('hex_arena', dict(symmetry='C3', hd='harmonic3')), ('graded_lag', dict(L=2, mu=0.5)),
                    ('track_linear', dict(hd='full')), ('track_loop', dict(hd='const'))):
        w = lo.make(fam, **kw)
        p = dict(w.params)
        assert lo.make(p.pop('family'), **p).spec_hash() == w.spec_hash()


def test_policies_are_distributions_and_the_bias_swaps_under_reflection():
    w = lo.make('track_linear', hd='const')
    for pol in (sw.TurningBias(0.5), sw.Shuttle(w)):
        P = pol.probs(w)
        assert P.shape == (w.N, 4) and np.allclose(P.sum(1), 1) and P.min() >= 0
    p = sw.TurningBias(0.5).p
    assert p[0] == pytest.approx(0.225) and p[1] == pytest.approx(0.075)


# ---------------------------------------------------------------- theory
@pytest.mark.parametrize('fam, kw, order', [('arena', dict(symmetry='s4', hd='harmonic2'), 2),
                                             ('arena', dict(symmetry='s2', hd='full'), 1),
                                             ('hex_arena', dict(symmetry='C2', hd='harmonic3'), 1),
                                             ('hex_arena', dict(symmetry='C6', hd='harmonic3'), 3)])
def test_equivalence_classes_are_the_orbits_of_the_intersection(fam, kw, order):
    c = hm.check(lo.make(fam, **kw))
    assert c['holds'] and c['order_quotient'] == order and c['extra_merges'] == 0 and c['orbit_pairs_split'] == 0


def test_check_detects_a_wrong_group():
    """Negative case: the orbits of the arena's full group are not the equivalence classes under full heading."""
    w = lo.make('arena', symmetry='s4', hd='full')
    orb = hm.orbits(w, [0, 1, 2, 3])
    c = hm.check(w)
    assert c['n_blocks'] == w.N != int(orb.max()) + 1 and not c['extra_merges']


def test_critical_tau_of_two_points_is_twice_the_squared_half_distance():
    for a in (0.3, 1.0, 2.5):
        x = np.array([-a, a])
        assert rd.critical_tau(x, [1, 1]) == pytest.approx(2 * a * a)
        assert rd.anneal_critical(np.stack([x, [0.7, 0.7]], 1), np.ones(2)) == pytest.approx(2 * a * a, rel=1e-3)
        assert rd.split_amplitude(x, [1, 1], 2 * a * a * 1.05) == 0.0
        y = rd.split_amplitude(x, [1, 1], 2 * a * a / 2)       # kappa = 2: m = tanh(2 m), m = 0.9575
        assert y / a == pytest.approx(0.957504, abs=1e-4)


# ---------------------------------------------------------------- metrics
def _hex_codes(fold_steps, noise=0.05, units=60, visits=8, seed=0):
    """Samples (cell labels, codes): the code of a cell is a random vector of its orbit under `fold_steps`."""
    w = lo.make('hex_arena', symmetry='C6', hd='absent')
    perms = {k: sp1.cell_perm(w, k) for k in range(6)}
    n = len(perms[0])
    base = np.arange(n)
    for k in fold_steps:
        base = np.minimum(base, base[perms[k]])
    for k in fold_steps:
        base = np.minimum(base, base[perms[k]])
    rng = np.random.default_rng(seed)
    proto = rng.standard_normal((n, units))[base]
    y = np.repeat(np.arange(n), visits)
    return w, perms, y, proto[y] + noise * rng.standard_normal((len(y), units)), proto


@pytest.mark.parametrize('fold, expect', [([0, 2, 4], {0, 2, 4}), ([0], {0})])
def test_fold_profile_puts_equal_mass_on_the_folding_group_only(fold, expect):
    w, perms, y, X, _ = _hex_codes(fold)
    half = np.arange(len(y)) % 2 == 0
    pred = sp1.centroid_decoder(X[half], y[half], X[~half], len(perms[0]))
    fp = sp1.fold_profile(y[~half], pred, perms, {'C3': [0, 2, 4], 'C1': [0], 'C6': list(range(6))})
    for k, v in fp['per_rotation'].items():
        if k in expect:
            assert v > 0.8 / len(expect) - 0.05
        else:
            assert v < 0.03
    assert fp['modulo']['C3'] > 0.95


def test_invariant_fraction_is_one_for_an_invariant_code_and_near_zero_for_a_random_one():
    w, perms, y, X, proto = _hex_codes([0, 1, 2, 3, 4, 5], noise=0.0)
    g = [perms[k] for k in range(6)]
    assert sp1.invariant_fraction(proto, g)['normalised'] > 0.99
    rng = np.random.default_rng(1)
    assert abs(sp1.invariant_fraction(rng.standard_normal(proto.shape), g)['normalised']) < 0.1


def test_partner_map_separates_equivariance_invariance_and_no_relation():
    rng = np.random.default_rng(0)
    n, u = 200, 40
    pairs = np.stack([np.arange(0, n, 2), np.arange(1, n, 2)], 1)
    A = rng.standard_normal((n // 2, u))
    Q = np.diag(np.r_[np.ones(u // 2), -np.ones(u // 2)])
    O = np.linalg.qr(rng.standard_normal((u, u)))[0]
    R = O @ Q @ O.T                                                  # an involution with eigenvalues +1 and -1
    for kind in ('equivariant', 'invariant', 'unrelated'):
        M = np.empty((n, u))
        M[0::2] = A
        M[1::2] = A @ R.T if kind == 'equivariant' else (A if kind == 'invariant' else rng.standard_normal((n // 2, u)))
        r = sp1.partner_map(M + 0.01 * rng.standard_normal(M.shape), pairs, d=20)
        if kind == 'equivariant':
            assert r['r2'] > 0.95 and r['r2_identity'] < 0.2 and r['n_near_minus1'] >= 5 and r['r2_random'] < 0.2
        elif kind == 'invariant':
            assert r['r2'] > 0.95 and r['r2_identity'] > 0.95 and r['n_near_plus1'] >= 18
        else:
            assert r['r2'] < 0.2


def test_separation_recovers_a_planted_dprime_and_zero():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 4000)
    for d in (0.0, 2.0):
        H = rng.standard_normal((4000, 20))
        H[:, 0] += d * y
        r = sp1.separation(H, y)
        assert abs(r['dprime'] - d) < 0.2


def test_direction_stats_tell_a_reflected_code_from_a_directional_one():
    rng = np.random.default_rng(0)
    n, u = 18, 50
    reflect = np.arange(n)[::-1]
    out = rng.standard_normal((n, u))
    folded = np.stack([out, out[reflect]])                 # inbound at x = outbound at its reflection
    directional = np.stack([out, rng.standard_normal((n, u))])
    valid = np.ones((2, n), bool)
    ydir = np.repeat([0, 1], 200)
    pos = rng.integers(0, n, 400)
    for M, refl_hi in ((folded, True), (directional, False)):
        H = M[ydir, pos] + 0.05 * rng.standard_normal((400, u))
        r = sp1.direction_stats(M, valid, reflect, H, ydir, pos)
        assert (r['r_reflected'] > 0.95) == refl_hi
        # pooled over positions, a folded code holds the same set of codes in both directions: chance
        if refl_hi:
            assert abs(r['direction_acc'] - 0.5) < 0.1
        else:
            assert r['direction_acc'] > 0.9


def test_srsa_and_time_to_threshold():
    cells = np.stack(np.meshgrid(np.arange(10), np.arange(10)), -1).reshape(-1, 2)
    assert sp1.srsa(cells.astype(float) * 3.0, cells) > 0.99
    null = [sp1.srsa(np.random.default_rng(s).standard_normal((100, 30)), cells) for s in range(10)]
    assert abs(np.mean(null)) < 0.05 and max(abs(x) for x in null) < 0.2   # pairs share points: one draw spreads
    assert sp1.time_to_threshold([0, 10, 20], [0.0, 0.5, 1.0], 0.75) == pytest.approx(15.0)
    assert np.isnan(sp1.time_to_threshold([0, 10], [0.0, 0.1], 0.5))


# ---------------------------------------------------------------- prediction files
PRED = ROOT / 'project7_retention' / 'predictions'


@pytest.mark.parametrize('name', ['Y1', 'Y2', 'Y4', 'Y5', 'Y5b', 'Y6', 'Y7'])
def test_prediction_file_entries_rebuild(name):
    from project7_retention.training import bridge
    f = PRED / f'{name}.json'
    if not f.exists():
        pytest.skip(f'{f.name} not written yet')
    doc = json.load(open(f))
    for k in ('direction', 'primary_measure', 'seeds'):
        assert k in doc
    for tag, e in doc['entries'].items():
        w = bridge.world_from_entry(e['document'])
        bridge.layout(w)


# ---------------------------------------------------------------- per-network measures on planted codes
def _orbit_code(world, steps, units=40, noise=0.02, seed=0):
    """A code that is a random vector of each state's orbit under the rotations `steps`."""
    base = hm.orbits(world, steps)
    rng = np.random.default_rng(seed)
    return rng.standard_normal((base.max() + 1, units))[base], rng


@pytest.mark.parametrize('kw, fold_steps, Fq_high', [(dict(symmetry='C6', hd='harmonic3'), [0, 2, 4], True),
                                                      (dict(symmetry='C2', hd='harmonic3'), [0], False)])
def test_measure_fold_recovers_the_planted_quotient(kw, fold_steps, Fq_high):
    from project7_retention.policies import RandomWalk
    w = lo.make('hex_arena', **kw)
    st, _ = w.sample_paths(RandomWalk(), 60, 120, 0)
    proto, rng = _orbit_code(w, fold_steps)
    H = proto[st] + 0.02 * rng.standard_normal(st.shape + (proto.shape[1],))
    r = sp1.measure_fold(w, st, H)
    assert r['off_quotient'] < 0.1
    if Fq_high:
        assert r['F_q'] > 0.8
        assert r['invariant_fraction']['C3']['normalised'] > 0.9
    else:
        assert r['groups']['quotient'] == [0] and r['fold']['per_rotation'][3] < 0.05


def test_measure_track_reads_a_half_turn_fold_on_the_linear_track():
    w = lo.make('track_linear', hd='const')
    st, _ = w.sample_paths(sw.Shuttle(w), 40, 150, 0)
    for steps, folded in (([0, 2], True), ([0], False)):
        base = np.arange(w.N)
        if folded:
            g = w.latents['half_turn'].base
            base = np.unique(g, return_inverse=True)[1].ravel()
        rng = np.random.default_rng(1)
        proto = rng.standard_normal((base.max() + 1, 30))[base]
        H = proto[st] + 0.02 * rng.standard_normal(st.shape + (30,))
        r = sp1.measure_track(w, st, H)
        assert (r['r_reflected'] > 0.9) == folded
        assert (abs(r['direction_acc'] - 0.5) < 0.15) == folded


def test_measure_graded_reads_planted_separation():
    from project7_retention.policies import RandomWalk
    w = lo.make('graded_lag', L=2, mu=1.0)
    st, _ = w.sample_paths(RandomWalk(), 400, 1500, 0)
    room = w.latents['last_room'].label
    rng = np.random.default_rng(0)
    H = rng.standard_normal(st.shape + (10,))
    H[..., 0] += 3.0 * (room[st] == 0)
    r = sp1.measure_graded(w, st, H)
    assert r['n_prediction_steps'] > 150 and abs(r['separation']['dprime'] - 3.0) < 0.5
    H[..., 0] -= 3.0 * (room[st] == 0)
    assert abs(sp1.measure_graded(w, st, H)['separation']['dprime']) < 0.5


def test_collect_loads_a_train_py_network(tmp_path):
    import torch
    from project7_retention.training import bridge, train
    w = lo.make('hex_arena', symmetry='C3', hd='harmonic3')
    lay = bridge.layout(w)
    net = train.build_net(lay.obs_dim, lay.act_dim, 5, 16, 0)
    torch.save({'step': 'final', 'model': net.core.state_dict()}, tmp_path / 'ckpt_final.pt')
    cfg = dict(world='t', spec_hash=w.spec_hash(), k=5, hidden=16, seed=0,
               layout=dict(obs=[dict(width=c.width) for c in lay.obs], act=[dict(width=c.width) for c in lay.act]))
    json.dump(cfg, open(tmp_path / 'config.json', 'w'))
    col = sp1.collect(tmp_path, w, n_paths=4, T=50, batch=2)
    assert col['hidden'].shape == (4, 45, 16) and col['states'].shape == (4, 45)
    assert np.isfinite(col['hidden']).all()
    part = sp1.collect(tmp_path, w, n_paths=4, T=50, batch=2, keep=lambda s: s % 2 == 0)
    sel = col['states'] % 2 == 0
    assert np.allclose(part['hidden'], col['hidden'][sel]) and np.array_equal(part['states'], col['states'][sel])


def test_merge_indices_and_effects_on_planted_rows():
    """Forbidden index 1 at step 0 and 0 when trained gives delta -1 with a zero-width interval; the required
    index stays 1."""
    groups = dict(H=6, arena=[0, 2, 4], hd=[0], quotient=[0])
    def row(step, run, c2):
        return dict(tag='t', seed=run, step=step, run=str(run), final=step == 80_000,
                    **sp1.merge_indices(dict(groups=groups, fold=dict(per_rotation={'0': 0.4, '2': c2, '4': c2}))))
    rows = [row(0, s, 0.4) for s in range(5)] + [row(80_000, s, 0.0) for s in range(5)]
    e = sp1.figure1_effects(rows)[0]
    assert e['forbidden_zero'] == pytest.approx(1.0) and e['forbidden_final'] == pytest.approx(0.0)
    assert e['forbidden_delta'] == pytest.approx(-1.0) and e['n'] == 5
    assert np.isnan(e['required_zero'])
    m, lo, hi, n = sp1.t_interval([1.0, 2.0, 3.0, 4.0, 5.0])
    assert m == 3.0 and n == 5 and hi - m == pytest.approx(2.7764 * np.sqrt(2.5) / np.sqrt(5), rel=1e-3)


# ---------------------------------------------------------------- frozen cohort analysis (cohortA_fig1)
def test_sham_targets_lie_outside_the_orbit_at_matched_distance():
    w = lo.make('hex_arena', symmetry='C6', hd='absent')
    perms = {k: sp1.cell_perm(w, k) for k in range(6)}
    xy = sp1.cell_xy(w)
    sh = sp1.sham_perms(w, perms)
    n = len(xy)
    orbit = {x: {perms[k][x] for k in range(6)} for x in range(n)}
    for k, sg in sh.items():
        assert all(sg[x] not in orbit[x] for x in range(n))
        gap = np.abs(np.linalg.norm(xy[sg] - xy, axis=1) - np.linalg.norm(xy[perms[k]] - xy, axis=1))
        assert np.median(gap) < 0.6                 # one lattice step or less in the median


@pytest.mark.parametrize('fold_steps, folded', [([0, 1, 2, 3, 4, 5], True), ([0], False)])
def test_sham_separates_a_symmetric_merge_from_generic_confusion(fold_steps, folded):
    from project7_retention.policies import RandomWalk
    w = lo.make('hex_arena', symmetry='C6', hd='harmonic1')     # G_q trivial: every rotation is forbidden
    st, _ = w.sample_paths(RandomWalk(), 60, 120, 0)
    proto, rng = _orbit_code(w, fold_steps)
    H = proto[st] + 0.3 * rng.standard_normal(st.shape + (proto.shape[1],))
    r = sp1.measure_fold(w, st, H)
    m = sp1.merge_indices(r)
    if folded:
        assert m['forbidden'] > 0.8 and m['forbidden_sham'] < 0.1
    else:
        assert m['forbidden'] < 0.1 and m['forbidden_sham'] < 0.1


def test_y2_rule_and_effects_on_planted_rows(tmp_path):
    def pm(r2, idn, rnd, nm1):
        return dict(r2=r2, r2_identity=idn, r2_random=rnd, n_near_minus1=nm1)
    assert sp1.y2_pass('equivariant', pm(0.9, 0.3, 0.0, 3)) and not sp1.y2_pass('equivariant', pm(0.9, 0.8, 0.0, 3))
    assert sp1.y2_pass('invariant', pm(0.95, 0.9, 0.1, 0)) and not sp1.y2_pass('invariant', pm(0.95, 0.5, 0.1, 0))
    for step, gap in (('0', 0.0), ('final', 0.6)):
        with open(tmp_path / f'Y2_{step}.jsonl', 'w') as f:
            for s in range(5):
                f.write(json.dumps(dict(tag='Y2_mirror_const', run=str(s), seed=s,
                                        mirror=pm(0.3 + gap + 0.01 * s, 0.3, 0.0, 2))) + '\n')
    e = sp1.y2_effects(tmp_path)[0]
    assert e['n'] == 5 and e['passing'] == 5 and e['gap_change'] == pytest.approx(0.6)


def test_cohort_outcomes_on_planted_rows(tmp_path):
    """Forbidden 0.6 -> 0.02 in a decisive cell, required 1 throughout, sham 0.1 at step 0, a rise at step 26."""
    def row(step, seed, forb, req=None):
        arena = [0, 2, 4] if req is None else [0, 1, 2, 3, 4, 5]
        q = [0] if req is None else [0, 3]
        pr = {'0': 0.4}
        for k in arena[1:]:
            pr[str(k)] = 0.4 * (req if (req is not None and k in q) else forb)
        sham = {str(k): 0.04 for k in arena[1:]}
        return dict(tag='Y1_hexC2_harmonic3' if req is None else 'Y1_hexC6_harmonic2', seed=seed, run=f'{req}{seed}',
                    groups=dict(H=6, arena=arena, hd=q, quotient=q),
                    fold=dict(per_rotation=pr, per_rotation_sham=sham), off_quotient=forb * (len(arena) - len(q)),
                    F_q=float('nan') if req is None else req)
    plan = {0: (0.6, 1.0), 26: (0.7, 1.0), 'final': (0.02, 1.0)}
    for step, (forb, req) in plan.items():
        with open(tmp_path / f'Y1_{step}.jsonl', 'w') as f:
            for s in range(5):
                jit = 0.01 * s
                f.write(json.dumps(row(step, s, forb + jit)) + '\n')
                f.write(json.dumps(row(step, s, forb + jit, req + jit)) + '\n')
    rules = dict(peak_steps={'Y1_hexC2_harmonic3': dict(step=26)}, rise_min_conditions=1)
    out = sp1.cohort_outcomes(tmp_path, rules)
    assert out['O1_forbidden_split']['passed'] is False      # the second decisive cell is absent: not passed
    assert out['O1_forbidden_split']['per_condition']['Y1_hexC2_harmonic3']['passed']
    assert out['O2_within_network_control']['passed']
    assert out['O4_full_merge_at_step0']['passed'] and out['O5_partial_merge_at_step0']['passed']
    assert out['O6_transient_rise']['per_condition']['Y1_hexC2_harmonic3']['passed']


def test_run_measure_scores_only_the_requested_seeds(tmp_path):
    import torch
    from project7_retention.training import bridge, train
    w = lo.make('hex_arena', symmetry='C3', hd='harmonic3')
    lay = bridge.layout(w)
    pred = tmp_path / 'pred.json'
    json.dump(dict(entries={'Y1_hexC3_harmonic3': dict(document=dict(params=dict(w.params), spec_hash=w.spec_hash()))}),
              open(pred, 'w'))
    for seed in (20, 25):
        d = tmp_path / 'runs' / 'h' / f'seed_{seed}'
        d.mkdir(parents=True)
        net = train.build_net(lay.obs_dim, lay.act_dim, 5, 16, seed)
        torch.save({'step': 'final', 'model': net.core.state_dict()}, d / 'ckpt_final.pt')
        json.dump(dict(world='Y1_hexC3_harmonic3', spec_hash=w.spec_hash(), k=5, hidden=16, seed=seed,
                       layout=dict(obs=[dict(width=c.width) for c in lay.obs], act=[dict(width=c.width) for c in lay.act])),
                  open(d / 'config.json', 'w'))
    out = tmp_path / 'out'
    sp1.run_measure('Y1', tmp_path / 'runs', pred, out, 'final', seeds={25, 26, 27, 28, 29})
    rows = [json.loads(l) for l in open(out / 'Y1_final.jsonl')]
    assert [r['seed'] for r in rows] == [25]
