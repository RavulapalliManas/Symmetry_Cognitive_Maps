"""Known-answer tests of analysis/causal_geometry.py.

Synthetic network: a linear RNN whose state holds a planted position code E_c (orthogonal to the side
direction u) plus (2s - 1) a u, with identity dynamics and a linear readout W. The world's future views
are W_world (E_c + (2s - 1) a u). Expected:
  used network (W = W_world)               side ablation R = 1, random about 0, patch F = 1
  decodable but unused (W u = 0)           side ablation R about 0, patch F about 0
  cell-specific code (one direction per cell group)   R(side1) < R(sidek), R(sidek) about 1
  value-zero cells (no side code, no side effect)     side Z about 0, position Z > 0
"""
import numpy as np
import pytest
import torch

from project7_retention.analysis import causal_geometry as cg

H, D, C, A_SIDE, NOISE = 200, 12, 10, 1.0, 0.05


def _world(rng, cell_specific=False):
    u = np.zeros(H); u[0] = 1.0
    dirs = np.eye(H)[:4] if cell_specific else np.tile(u, (4, 1))
    E = rng.normal(0, 1 / np.sqrt(H), (C, H))
    E[:, :4] = 0.0                                   # position code orthogonal to every side direction
    v = np.array([dirs[c % 4] for c in range(C)])   # side direction of each cell
    W_world = rng.normal(0, 1, (D, H))
    return E, v, W_world


def _states(rng, E, v, cells, sides, amp):
    return E[cells] + ((2 * sides - 1) * amp[cells])[:, None] * v[cells] + rng.normal(0, NOISE, (len(cells), H))


def _fit(rng, E, v, amp, n=4000):
    cells, sides = rng.integers(0, C, n), rng.integers(0, 2, n)
    h = _states(rng, E, v, cells, sides, amp)
    sums, counts = np.zeros((C, 2, H)), np.zeros((C, 2))
    np.add.at(sums, (cells, sides), h)
    np.add.at(counts, (cells, sides), 1)
    return cg.fit_subspaces(sums, counts, h.T @ h, n)


def _rollout_fns(W):
    Wt = torch.tensor(W, dtype=torch.float64)
    return (lambda x, h: h), (lambda h: h @ Wt.T)


def _roll(W, h):
    step, readout = _rollout_fns(W)
    act = torch.zeros(len(h), cg.K + 1, 3, dtype=torch.float64)
    return cg.rollout(step, readout, torch.tensor(h), act, D).numpy()


def _case(used=True, cell_specific=False, value_cells=C, seed=0, n=3000):
    rng = np.random.default_rng(seed)
    E, v, W_world = _world(rng, cell_specific)
    amp = np.where(np.arange(C) < value_cells, A_SIDE, 0.0)
    W = W_world if used else W_world - (W_world @ v.T @ np.linalg.pinv(v.T))   # W v_c = 0 for every cell
    sub = _fit(rng, E, v, np.full(C, A_SIDE))
    cells, sides = rng.integers(0, C, n), rng.integers(0, 2, n)
    h = _states(rng, E, v, cells, sides, amp)
    y = np.repeat((W_world @ (E[cells] + ((2 * sides - 1) * amp[cells])[:, None] * v[cells]).T).T[:, None], cg.K, 1)
    q_reset = np.repeat((W_world @ E[cells].T).T[:, None], cg.K, 1)
    q_twin = np.repeat((W_world @ (E[cells] - ((2 * sides - 1) * amp[cells])[:, None] * v[cells]).T).T[:, None], cg.K, 1)
    V = ((y - q_reset) ** 2).mean((1, 2))
    dq = q_twin - y
    E_none = ((_roll(W, h) - y) ** 2).mean((1, 2))
    p_none = _roll(W, h)
    out = dict(sub=sub, V=V)
    Qs = dict(side1=sub['side1'], sidek=sub['sidek'], pos1=sub['pos1'],
              rand=cg.random_subspaces(rng, H, 1, cg.N_RANDOM))
    for nm in ('side1', 'sidek', 'pos1'):
        E_c = ((_roll(W, cg.ablate(h, Qs[nm], sub['mu'])) - y) ** 2).mean((1, 2))
        out[f'R_{nm}'] = cg.excess_ratio(E_c, E_none, V)
        out[f'excess_{nm}'] = float((E_c - E_none).mean())
    out['R_rand'] = np.mean([cg.excess_ratio(((_roll(W, cg.ablate(h, Q, sub['mu'])) - y) ** 2).mean((1, 2)), E_none, V)
                             for Q in Qs['rand']])
    out['excess_rand'] = np.mean([float((((_roll(W, cg.ablate(h, Q, sub['mu'])) - y) ** 2).mean((1, 2)) - E_none).mean())
                                  for Q in Qs['rand']])
    donor_twin = _states(rng, E, v, cells, 1 - sides, amp)
    donor_same = _states(rng, E, v, cells, sides, amp)
    for nm, hd, Q in (('side1', donor_twin, Qs['side1']), ('sidek', donor_twin, Qs['sidek']),
                      ('same', donor_same, Qs['side1']), ('full', donor_twin, None)):
        h2 = hd if Q is None else cg.patch(h, hd, Q)
        out[f'F_{nm}'] = cg.patch_fraction(_roll(W, h2) - p_none, dq)
    out['F_rand'] = np.mean([cg.patch_fraction(_roll(W, cg.patch(h, donor_twin, Q)) - p_none, dq) for Q in Qs['rand']])
    return out


def test_planted_direction_is_recovered():
    sub = _case()['sub']
    assert abs(sub['side1'][0, 0]) > 0.99
    assert sub['k'] == 1
    assert sub['cos_side1_pos1'] < 0.05


def test_used_side_code_ablation_costs_the_full_value():
    r = _case(used=True)
    assert r['R_side1'] == pytest.approx(1.0, abs=0.05)
    assert abs(r['R_rand']) < 0.05
    assert r['F_side1'] == pytest.approx(1.0, abs=0.05)
    assert r['F_full'] == pytest.approx(1.0, abs=0.05)
    assert abs(r['F_rand']) < 0.05
    assert abs(r['F_same']) < 0.05


def test_decodable_but_unused_code_costs_nothing():
    r = _case(used=False)
    assert abs(r['sub']['side1'][0, 0]) > 0.99          # still decodable along u
    assert abs(r['R_side1']) < 0.05
    assert abs(r['F_side1']) < 0.05


def test_cell_specific_code_needs_the_k_subspace():
    r = _case(cell_specific=True)
    assert r['sub']['k'] == 4
    assert r['R_side1'] < 0.5
    assert r['R_sidek'] == pytest.approx(1.0, abs=0.05)
    assert r['F_sidek'] == pytest.approx(1.0, abs=0.05)


def test_value_zero_steps_cost_nothing_but_position_ablation_does():
    """No cell holds a side code and the world's future does not depend on side (V = 0)."""
    full = _case(value_cells=C)
    zr = _case(value_cells=0)
    assert abs(zr['excess_side1']) < 0.02 * full['V'].mean()
    assert abs(zr['excess_rand']) < 0.02 * full['V'].mean()
    assert zr['excess_pos1'] > 0.1 * full['V'].mean()


def test_ablate_and_patch_algebra():
    rng = np.random.default_rng(1)
    Q = cg.orthonormal(rng.normal(size=(30, 3)))
    h, hd, mu = rng.normal(size=(5, 30)), rng.normal(size=(5, 30)), rng.normal(size=30)
    a = cg.ablate(h, Q, mu)
    assert np.allclose(a @ Q, np.broadcast_to(mu @ Q, (5, 3)))
    assert np.allclose(a - a @ Q @ Q.T, h - h @ Q @ Q.T)
    p = cg.patch(h, hd, Q)
    assert np.allclose(p @ Q, hd @ Q)
    assert np.allclose(p - p @ Q @ Q.T, h - h @ Q @ Q.T)


def test_half_life_and_verdicts():
    x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 18, 25.5])
    d = 0.6 * np.exp(-np.log(2) * (x - 1) / 8.0)
    assert cg.half_life_rel(x, d) == pytest.approx(9.0, abs=0.3)
    assert np.isinf(cg.half_life_rel(x, np.full(len(x), 0.4)))
    assert np.isnan(cg.half_life_rel(x, -d))
    assert cg.verdict_present(0.01, 0.3) == 'present'
    assert cg.verdict_present(-0.05, 0.05) == 'no useful effect'
    assert cg.verdict_present(-0.2, 0.3) == 'inconclusive'


def test_clock_verdict_counts_censored_networks():
    d = np.full(8, 16.0)
    assert cg.clock_verdict(np.full(8, 17.0) + np.linspace(-1, 1, 8), np.full(8, 30.0), d)['verdict'] == 'same clock'
    long_ = cg.clock_verdict(np.full(8, np.inf), np.full(8, 30.0), d)
    assert long_['verdict'] == 'different clock: causal longer' and long_['n_censored'] == 8
    assert cg.clock_verdict(np.full(8, 6.0), np.full(8, 30.0), d)['verdict'] == 'different clock: causal shorter'
    assert cg.clock_verdict(np.full(8, np.inf), np.full(8, 20.0), d)['verdict'] == 'inconclusive'
    assert cg.clock_verdict(np.r_[np.full(3, np.nan), np.full(5, 16.0)], np.full(8, 30.0), d)['verdict'] == 'not computable'


def test_take_quota_fills_bins_in_order():
    lag = np.array([1, 1, 1, 2, 2, 12, 13])
    filled = np.zeros(len(cg.bins()), int)
    keep = cg.take_quota(np.ones(7, bool), lag, filled, 2)
    assert keep.tolist() == [0, 1, 3, 4, 5, 6]


# ---------------------------------------------------------------- the oracle on the real world
@pytest.fixture(scope='module')
def oracle_case():
    from project7_retention.analysis import side_retention as sr
    from project7_retention.policies import RandomWalk
    from project7_retention.training import bridge
    world = sr.make_world()
    perm, tab = cg.twin_perm(world)
    st, obs, views, act = cg.heldout_inputs(world, bridge.layout(world), 0, 3)
    S = st[:, :cg.T1].astype(np.int64)
    probs = RandomWalk().p[:world.A]
    return world, perm, tab, S, obs, probs, cg.oracle_predictions(world, probs, S, obs, perm)


def test_oracle_reproduces_rollout_errors(oracle_case):
    from project7_retention.analysis import retention_l4 as r4
    world, perm, tab, S, obs, probs, (q, q_reset, q_twin, y, post) = oracle_case
    E_io, E_mem, _, side_post = r4.rollout_errors(world, probs, S, obs, ['side'])
    assert np.abs(((q - y) ** 2).mean((2, 3)) - E_io).max() < 1e-12
    assert np.abs(((q_reset - y) ** 2).mean((2, 3)) - E_mem['side']).max() < 1e-12
    assert np.abs(post - side_post).max() < 1e-12


def test_twin_swap(oracle_case):
    world, perm, tab, S, obs, probs, (q, q_reset, q_twin, y, post) = oracle_case
    assert np.array_equal(perm[perm], np.arange(world.N))
    on = tab['label'] >= 0
    assert np.array_equal(tab['label'][perm[on]], 1 - tab['label'][on])
    none = post[:, :cg.T_READ, :2].sum(-1) == 0
    assert none.any()
    assert np.abs((q_twin - q)[none]).max() == 0.0
    V = ((q - q_reset) ** 2).mean((2, 3))
    assert (V >= 0).all() and (V > cg.VALUE_EPS).any()


def test_switch_rate_counts_moves_past_half():
    dqq = np.array([4.0, 4.0, 4.0, 4.0, 0.0])
    proj = np.array([4.0, 2.1, 1.9, -1.0, 5.0])      # fractions 1, 0.525, 0.475, -0.25; the last has no dq
    rate, n = cg.switch_rate(proj, dqq, np.ones(5, bool))
    assert n == 4 and rate == pytest.approx(0.5)


def test_confirm_rules_pass_and_fail():
    rng = np.random.default_rng(3)
    good = [{k: (0.0 + rng.normal(0, 0.005) if rule == 'band' else 0.4 + rng.normal(0, 0.05))
             for k, (rule, _) in cg.CONFIRM_RULES.items()} for _ in range(5)]
    r = cg.confirm_outcomes(good, 4)
    assert r['figure_claim_confirmed'] is True and r['late_lag_confirmed'] is True
    bad = [dict(n, abl_side1_minus_rand1=rng.normal(0, 0.05), late_patch_minus_decode=rng.normal(0, 0.05)) for n in good]
    r = cg.confirm_outcomes(bad, 4)
    assert r['figure_claim_confirmed'] is False and r['late_lag_confirmed'] is False
    wide = [dict(n, nov_side1_minus_rand1=0.3 + rng.normal(0, 0.01)) for n in good]     # costly on no-value steps
    assert cg.confirm_outcomes(wide, 4)['outcomes']['nov_side1_minus_rand1']['passed'] is False
    few = [dict(n, late_patch_minus_decode=np.nan) for n in good[:2]] + good[2:]
    assert cg.confirm_outcomes(few, 4)['late_lag_confirmed'] is None


def test_config_mismatches_ignores_only_the_seed():
    ref = dict(seed=20, hidden=500, source='online', lr=[1, 2])
    assert cg.config_mismatches(dict(ref, seed=27), ref) == []
    assert cg.config_mismatches(dict(ref, seed=27, source='store'), ref) == ['source']
    assert cg.config_mismatches(dict(ref, extra=1), ref) == ['extra']


def test_config_mismatches_allow_patterns():
    ref = dict(seed=20, hidden=500, source='online', config_hash='a', data_stream=1)
    store = dict(ref, seed=28, source='store', config_hash='b', store_path='x')
    assert cg.config_mismatches(store, ref) == ['config_hash', 'source', 'store_path']
    assert cg.config_mismatches(store, ref, allow=('source', 'config_hash', '*store*')) == []
    assert cg.config_mismatches(dict(store, hidden=250), ref, allow=('source', 'config_hash', '*store*')) == ['hidden']
