"""Ground truth for analysis/retention_l4.py, run before any real use. Each statistic gets a known
positive and a known negative; the tolerances are stated here before the first run.

1. rho_at_lag and drho4: the count rule; drho4 = 0 when the control equals the network.
2. A1 value_test: a slope with effect 0.3 over the range gives 'rise'; a flat slope gives 'no useful
   effect'; noise of SD 0.3 per point gives 'inconclusive'. Both fits are always reported.
3. A4 plateau_test: slope 0.5 per decade gives 'still growing'; slope 0 with noise SD 0.02 gives
   'plateaued'; 30% censored values give 'inconclusive'.
4. A5: split_time on hand cases; tau_b equals scipy's tau-b; the predicted order gives 'match'; the
   reversed order, independent random orders and an all-censored sweep give 'no match'.
5. readout_f: the ideal observer gives 0, the forgetter 1, the midpoint 0.5, per class as well.
6. A6 on synthetic worlds. Registered rule (value_tol=None): a derived partition identical to position
   (relabelled) or to heading is excluded; a finer or a coarser partition is kept; the larger V5 wins;
   within 10% both are targets. partition_identical against a contingency table built by hand.
   Amended rule (predictions/L4_amendment1.json): a latent whose V5 equals V5(position), or lies
   within 5% of it, is excluded; one at 6% or at 1e-3 of it is kept; when both are excluded, the
   world has no target and is dropped.
7. The real rooms_translation world: neither candidate's partition of the 400 states is identical to
   position or heading, so the registered A6 selects derived_m1 (larger V5) and the amended A6, which
   excludes derived_m1 by value, selects derived_m4. The two candidates have the same global
   classes. Inside alias groups both agree with position, and derived_m4 agrees with side.
8. rollout_errors against oracle.run on sampled paths: the posterior on side and V5 agree to 1e-12;
   E_io is 0 wherever the filter is certain of the state (deterministic views, known speed and
   heading inputs) and above 0 somewhere else; E_mem >= E_io summed over the payoff steps.
9. The estimator wrapper (state_labels + estimate): with the side tables it returns the rows of
   side_retention.side_retention exactly; on derived_m4 steps a code that carries the label with
   probability exp(-lag / 20) gives a half-life of 20 ln 2 = 13.86 steps (tolerance 2.5 steps) and a
   curve within 0.10 of exp(-lag / 20) on bins with >= 1,000 scored states; a code with a random sign
   gives |rho| < 0.10 on those bins and a NaN half-life. Tolerances as test_side_retention.py.
   Amended after the first run: the first version used tau = 5. On derived_m4 steps no bin below lag 4
   holds 50 scored states (window-4 aliasing), so the first scored bin (lag 5, expected rho 0.37) is
   below 0.5 and the half-life is NaN by definition. That is the estimator's correct output for that
   code, not a recovery test, so the test moved to tau = 20, as test_side_retention.py uses.
10. groupwise_retention (one decoder per alias group, K classes) on derived_m1 steps: a code that
   carries the class as a one-hot with probability exp(-lag / 20) gives rho = exp(-lag / 20) whatever
   the number of classes in a group (R = p + (1 - p) / K, F = 1 / K, B = 1), so the same tolerances
   apply; a one-hot of a shuffled class gives |rho| < 0.10 and a NaN half-life. balanced_k equals
   stage2_retention.balanced, draw for draw, on two classes.
11. The amendment-2 primary lag (predictions/L4_amendment2.json). Pure rule: an observation that
   moves the class belief is an event (lag 0); a transition that moves it, followed by an observation
   that leaves it unchanged, is not; a KL at or below epsilon is not; the lag is -1 before the first
   event and counts steps after it. Filter: on sampled rooms_translation paths, filter_class_lags gives
   oracle.run's posterior on side to 1e-12 and derived.trace's within-group bound of derived_m4 to 1e-9.
   (Superseded by amendment 3; kept as the test of the amendment-2 function.)
   Hand check, cue-lag world L = 8 (1,000 held-out paths): every cue step (timer at 0) moves the class
   belief of derived_m4 (KL > 1e-12), and every cue step whose sample |x| >= 0.1 is an event at epsilon
   0.01. Amended after the first run: the first version required every cue step to be an event. It
   failed on 2 of 38 cue steps, with samples 0.031 and -0.061 (true sign +1, sigma 0.65625). With a
   uniform prior on A and B the cue alone gives KL(posterior || prior) > 0.01 nats only for
   |x| > 0.061 (posterior 1 / (1 + exp(-2 x / sigma^2))), so those two steps are correct non-events.
12. The amendment-3 primary lag (predictions/L4_amendment3.json). Synthetic chain rule on two groups of
   two classes: an observation that only reveals the group gives a within-group term of 0 (no event)
   and a group term of ln 2; one that splits the twins in both groups gives ln 2 (event); an
   uninformative observation after a transition gives 0 for every term (no event); on random
   beliefs the group and within terms sum to the joint KL (1e-12). Filter: filter_a3 gives oracle.run's
   posterior on side and V1 of derived_m4 to 1e-12 on sampled rooms_translation paths. Property of the
   definition: members of one alias group share the distribution of the current observation, so on
   real paths the within-group term of derived_m4 stays at rounding level (below 1e-12) and never
   fires at 0.001 (rooms_translation and the cue-lag L8 world).
13. The amendment-3 secondary lag as this module calls it (derived.lag_secondary_steps on derived_m4,
   derive at windows 1 and 4 with the sheet's T): on the sheet's own paths of rooms_translation (500
   paths, T = 200, seed 0) the payoff-onset delays equal the sheet's: 70 of 70 onsets at k = 1, median
   18; 555 of 555 at k = 5, median 29; no censored step. Skipped when the sheet is not on this machine.
14. Amendment-4 scorability (BinCounts) on a synthetic latent of 2 alias groups of 2 classes: states
   placed in chosen lag bins give the balanced counts by hand (2 x the smaller class count per group);
   4 bins at >= 200 inside 1..32 is scorable; 3 such bins plus one at lag 40 (outside the range) is not;
   the per-bin quota caps a bin before balancing.
15. Amendment-5 exploratory target (last_room summed over side). Synthetic 4-class alias group
   (side x last_room): last_room known and side unknown gives a marginal bound of 1 (eligible) while
   the joint within-group bound is 0.5; side known and last_room unknown gives 0.5 (not eligible).
   BinCounts on the value label balances A and B per group. Real check, cue lag L = 8 (1,000 held-out
   paths): on value-pair steps the marginal equals oracle.run's posterior on last_room to 1e-6.
16. L5_combination pooled split order: determined pairs by hand on four worlds; tau on determined pairs is
   +1 when every dominating world splits earlier, -1 when every one splits later; the test gives 'match'
   for the predicted order, 'no match' for the reversed order and for independent random orders;
   censored split times are tied last. h_fit recovers h(lag) = 0, 1, 2 (to 1e-6) from noise-free split
   times built from log T = 3 - 0.5 (log V - h(lag)), and refuses a single lag level.
17. Heartbeat writes the time, the pid and the message; stage_alive marks a fresh live heartbeat 'ok' and a
   heartbeat whose pid is gone 'STALE'.
18. stage_analyze on score files with no usable outcome (short lag-4 bins, too few bins) writes
   analysis.json, with every test reported as not computable and the gates of amendment 7 false.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import kendalltau

from project5_symmetry.analysis import stage2_retention as s2
from project7_retention.analysis import retention_l4 as L
from project7_retention.analysis import side_retention as sr
from project7_retention.policies import RandomWalk
from project7_retention.pomdp import derived, oracle


# ---------------------------------------------------------------- 1. rho at lag 4 and drho4
def _curve(rho4, n4=500):
    return [dict(lo=lo, hi=hi, n_scored=n4 if lo == 4 else 900, rho=rho4 if lo == 4 else 0.3) for lo, hi in s2.BINS]


def test_rho_at_lag_and_drho4():
    assert L.rho_at_lag(_curve(0.7)) == 0.7
    assert np.isnan(L.rho_at_lag(_curve(0.7, n4=199)))           # count rule
    d = L.drho4(_curve(0.7), _curve(0.7))
    assert d['drho4'] == 0.0 and d['rho4'] == 0.7                 # negative: no difference from the control
    assert L.drho4(_curve(0.7), _curve(0.4))['drho4'] == pytest.approx(0.3)


# ---------------------------------------------------------------- 2. A1
def _value_frame(effect, noise, seed=0, slope_sd=0.0):
    rng = np.random.default_rng(seed)
    x = np.log(np.geomspace(1e-6, 1.45e-5, 5))                      # five conditions, 14.5-fold
    rows = []
    for s in range(20, 25):
        b = effect / (x.max() - x.min()) + rng.normal(0, slope_sd)
        a = rng.normal(0.2, 0.05)
        for xi in x:
            rows.append(dict(seed=s, x=xi, drho4=a + b * (xi - x.min()) + rng.normal(0, noise)))
    return pd.DataFrame(rows)


def test_value_test_positive_negative_inconclusive():
    pos = L.value_test(_value_frame(0.3, 0.02, slope_sd=0.005))
    assert pos['verdict'] == 'rise' and pos['n_positive'] == 5 and pos['effect'] == pytest.approx(0.3, abs=0.05)
    assert set(pos['fits']) == {'random_slope', 'random_intercept'}
    neg = L.value_test(_value_frame(0.0, 0.01, seed=1))
    assert neg['verdict'] == 'no useful effect'
    assert -0.1 < neg['effect_lo'] < neg['effect_hi'] < 0.1
    assert L.value_test(_value_frame(0.0, 0.3, seed=2))['verdict'] == 'inconclusive'


def test_value_test_needs_four_positive_seeds():
    d = _value_frame(0.3, 0.001, seed=3)
    d.loc[d['seed'].isin([20, 21]), 'drho4'] = 0.2 - 0.05 * (d['x'] - d['x'].min())   # two seeds fall
    out = L.value_test(d)
    assert out['n_positive'] == 3 and out['verdict'] != 'rise'


# ---------------------------------------------------------------- 3. A4
def _plateau_frame(slope, noise, seed=0, censor=0.0):
    rng = np.random.default_rng(seed)
    steps = np.array([16_000, 32_000, 64_000, 128_000, 192_000, 256_000, 320_000])
    rows = []
    for s in range(20, 25):
        a = rng.normal(np.log(15), 0.1)
        for st in steps:
            hl = math.exp(a + slope * (math.log10(st) - 5) + rng.normal(0, noise))
            rows.append(dict(seed=s, step=st, half_life=np.inf if rng.random() < censor else hl))
    return pd.DataFrame(rows)


def test_plateau_positive_negative_censored():
    grow = L.plateau_test(_plateau_frame(0.5, 0.02), n_boot=2000)
    assert grow['verdict'] == 'still growing' and grow['slope'] == pytest.approx(0.5, abs=0.05)
    assert grow['n'] == 30                                           # the 16,000-update checkpoint is outside the window
    flat = L.plateau_test(_plateau_frame(0.0, 0.02, seed=1), n_boot=2000)
    assert flat['verdict'] == 'plateaued' and -L.BAND < flat['lo'] < flat['hi'] < L.BAND
    cens = L.plateau_test(_plateau_frame(0.0, 0.02, seed=2, censor=0.3), n_boot=2000)
    assert cens['frac_censored'] > 0.2 and cens['verdict'] == 'inconclusive'


# ---------------------------------------------------------------- 4. A5
def test_split_time_cases():
    st = [32_000, 64_000, 128_000, 320_000]
    assert L.split_time(st, [0.0, 0.2, 0.3, 0.2]) == 64_000
    assert L.split_time(st, [0.2, 0.0, 0.3, 0.2]) == 128_000         # must hold at every later checkpoint
    assert L.split_time(st, [0.2, 0.3, 0.3, 0.05]) == np.inf          # falls at the end: never split
    assert L.split_time(st, [0.0, 0.1, np.nan, 0.2]) == 320_000


def test_tau_b_matches_scipy():
    rng = np.random.default_rng(0)
    for _ in range(50):
        x, y = rng.integers(0, 4, 6), rng.integers(0, 3, 6)
        ref = kendalltau(x, y, variant='b').statistic
        got = L.tau_b(x, y)[0]
        assert (np.isnan(ref) and np.isnan(got)) or got == pytest.approx(ref)


def _split_frame(order, seed=0, censor_last=False):
    """5 seeds x 5 conditions x 6 checkpoints; condition c splits at checkpoint order[c] (index)."""
    rng = np.random.default_rng(seed)
    steps = [32_000, 64_000, 96_000, 128_000, 192_000, 320_000]
    rows = []
    for s in range(20, 25):
        o = order(rng) if callable(order) else order
        for c in range(5):
            for i, st in enumerate(steps):
                split = o[c] < 99 and i >= o[c] and not (censor_last and c == 4)
                rows.append(dict(seed=s, condition=f'c{c}', predicted_rank=c + 1, step=st,
                                 drho4=0.3 if split else 0.02))
    return pd.DataFrame(rows)


def test_split_order_positive_and_negatives():
    pos = L.split_order_test(_split_frame([0, 1, 2, 3, 4]), n_perm=2000)
    assert pos['verdict'] == 'match' and pos['mean_tau'] == pytest.approx(1.0) and pos['p'] < 0.05
    rev = L.split_order_test(_split_frame([4, 3, 2, 1, 0]), n_perm=2000)
    assert rev['verdict'] == 'no match' and rev['mean_tau'] == pytest.approx(-1.0)
    rnd = L.split_order_test(_split_frame(lambda r: r.permutation(5), seed=7), n_perm=2000)
    assert rnd['verdict'] == 'no match'
    none = L.split_order_test(_split_frame([99] * 5), n_perm=500)
    assert none['verdict'] == 'no match' and none['mean_tau'] == 0.0
    cens = L.split_order_test(_split_frame([0, 1, 2, 3, 4], censor_last=True), n_perm=2000)
    assert cens['verdict'] == 'match'                                 # censored placed last: still the predicted order


def test_predicted_rank():
    assert list(L.predicted_rank([1e-6, 4e-6, 2e-6], 'payoff_views')) == [3, 1, 2]
    assert list(L.predicted_rank([2, 32, 8], 'cue_lag')) == [1, 3, 2]
    with pytest.raises(ValueError):
        L.predicted_rank([1, 2], 'other')


# ---------------------------------------------------------------- 5. readout f
def test_readout_f():
    rng = np.random.default_rng(0)
    E_io = rng.random(1000) * 1e-3
    E_mem = E_io + rng.random(1000) * 1e-3
    mask = rng.random(1000) < 0.5
    cls = rng.integers(0, 2, 1000)
    assert L.readout_f(E_io, E_io, E_mem, mask)['f'] == 0.0           # ideal observer
    assert L.readout_f(E_mem, E_io, E_mem, mask)['f'] == pytest.approx(1.0)   # forgetter
    half = L.readout_f(0.5 * (E_io + E_mem), E_io, E_mem, mask, cls)
    assert half['f'] == pytest.approx(0.5)
    assert all(v['f'] == pytest.approx(0.5) for v in half['by_class'].values())
    assert np.isnan(L.readout_f(E_io, E_io, E_io, mask)['f'])         # no value: no f


# ---------------------------------------------------------------- 6. A6
def _sheet(v1, v4, vpos=1.0):
    q = {n: {'value': {'5': {'mean': v}}} for n, v in (('derived_m1', v1), ('derived_m4', v4), ('position', vpos),
                                                       ('side', 0.1))}
    return dict(spec_hash='x', tag='t', quantities=q)


def test_partition_identical():
    rng = np.random.default_rng(0)
    for _ in range(30):
        a = rng.integers(0, 5, 40)
        b = rng.permutation(10)[a] + 100                    # a relabelling: identical
        assert L.partition_identical(a, b)
        c = b.copy(); c[np.flatnonzero(a == a[0])[0]] = 999  # one state moved to a new class: not identical
        tab = pd.crosstab(a, c).to_numpy()
        hand = ((tab > 0).sum(1) == 1).all() and ((tab > 0).sum(0) == 1).all()
        assert L.partition_identical(a, c) == hand
    assert not L.partition_identical([0, 0, 1, 1], [0, 1, 2, 3])   # finer
    assert not L.partition_identical([0, 1, 2, 3], [0, 0, 1, 1])   # coarser


def test_a6_selection():
    pos = np.array([0, 0, 1, 1, 2, 2])                      # synthetic world: 3 cells x 2 headings
    hd = np.array([0, 1, 0, 1, 0, 1])
    named = dict(position=pos, heading=hd)
    eq_pos = np.array([7, 7, 3, 3, 5, 5])                   # identical to position: excluded
    eq_hd = np.array([4, 9, 4, 9, 4, 9])                    # identical to heading: excluded
    finer = np.arange(6)                                    # separates headings too: kept
    coarser = np.array([0, 0, 0, 0, 1, 1])                  # merges cells 0 and 1: kept
    r = L.a6_target(_sheet(1.0, 0.5), dict(derived_m1=eq_pos, derived_m4=finer), named, value_tol=None)
    assert r['targets'] == ['derived_m4'] and r['excluded'] == dict(derived_m1=['position'], derived_m4=[])
    r = L.a6_target(_sheet(0.5, 1.0), dict(derived_m1=finer, derived_m4=eq_hd), named, value_tol=None)
    assert r['targets'] == ['derived_m1'] and r['excluded']['derived_m4'] == ['heading']
    r = L.a6_target(_sheet(1.0, 0.5), dict(derived_m1=finer, derived_m4=coarser), named, value_tol=None)
    assert r['targets'] == ['derived_m1']                    # both kept: the larger V5
    r = L.a6_target(_sheet(1.0, 0.95), dict(derived_m1=finer, derived_m4=coarser), named, value_tol=None)
    assert r['targets'] == ['derived_m1', 'derived_m4']      # within 10%
    r = L.a6_target(_sheet(1.0, 0.5), dict(derived_m1=eq_pos, derived_m4=eq_hd), named, value_tol=None)
    assert r['targets'] == [] and 'side' in r['reported']


# ---------------------------------------------------------------- 7. the real world
@pytest.fixture(scope='module')
def world():
    return sr.make_world()


@pytest.fixture(scope='module')
def parts(world):
    return L.sheet_partitions(world, dict(spec_hash=world.spec_hash(), T=200))


def test_rooms_translation_partitions(world, parts):
    p, named, lats = parts
    for c in L.CANDIDATES:
        assert not L.partition_identical(p[c], named['position'])
        assert not L.partition_identical(p[c], named['heading'])
        assert L.partition_equals(lats[c].base, lats[c].label, named['position'])   # inside alias groups only
    assert L.partition_identical(p['derived_m1'], p['derived_m4'])
    assert L.partition_equals(lats['derived_m4'].base, lats['derived_m4'].label, world.latents['side'].label)
    assert not L.partition_equals(lats['derived_m1'].base, lats['derived_m1'].label, world.latents['side'].label)
    sheet = _sheet(1.986e-4, 2.817e-6, vpos=1.986e-4)
    r = L.a6_target(sheet, p, named, value_tol=None)
    assert r['targets'] == ['derived_m1'] and r['excluded'] == dict(derived_m1=[], derived_m4=[])
    r = L.a6_target(sheet, p, named)
    assert r['targets'] == ['derived_m4'] and r['excluded'] == dict(derived_m1=['value of position'], derived_m4=[])


# ---------------------------------------------------------------- 8. rollout errors
def test_rollout_errors_against_oracle(world, parts):
    _, _, lats = parts
    W = derived.with_latents(world, lats)
    policy = RandomWalk()
    probs = policy.p[:world.A]
    S, A = world.sample_paths(policy, 40, 80, 11)
    obs = W.observe(S, A, 11)
    res = oracle.run(W, probs, S, obs, latents=['side', 'derived_m4'], ks=(1, 5))
    E_io, E_mem, v5, post = L.rollout_errors(W, probs, S, obs, ['side', 'derived_m4'], n_anchor=75)
    assert np.abs(post - res['side']['post']).max() < 1e-12
    for nm in ('side', 'derived_m4'):
        assert np.abs(v5[nm] - res[nm]['value'][5][:, :75]).max() < 1e-12
        m = res[nm]['value'][5][:, :75] > L.VALUE_EPS
        assert m.any() and (E_mem[nm][m] - E_io[m]).sum() > 0
    # certainty in a deterministic world with known speed and heading inputs: no error
    b_true = oracle.run(world, probs, S, obs, latents=['position'], ks=(1,))['position']['bound'][:, :75]
    certain = b_true > 1 - 1e-12
    assert certain.any() and np.abs(E_io[certain]).max() < 1e-20
    assert (E_io[~certain] > 0).any()


# ---------------------------------------------------------------- 9. the estimator wrapper
N_PATHS, T, SEED, QUOTA = 3000, 200, 20261119, 3000
TOL_CURVE, TOL_HALF20 = 0.10, 2.5


@pytest.fixture(scope='module')
def record(world):
    policy = RandomWalk()
    S, A = world.sample_paths(policy, N_PATHS, T, SEED)
    keep = {}
    for b, lo in enumerate(range(0, N_PATHS, 500)):
        sl = slice(lo, lo + 500)
        r = oracle.run(world, policy.p[:world.A], S[sl], world.observe(S[sl], A[sl], SEED, batch=b),
                       latents=['side'], ks=(1,))['side']
        for k, v in dict(bound=r['bound'], post_ab=r['post'][..., :2], lag=r['lag_discriminating']).items():
            keep.setdefault(k, []).append(v)
    return S, A, {k: np.concatenate(v) for k, v in keep.items()}


def _set(world, tab, record, mask_fn):
    S, A, rec = record
    view = world.channels['vision'].mean().astype(np.float32)
    filled, parts_ = np.zeros(len(s2.BINS), int), {}
    for j in range(len(S)):
        s = S[j, :L.T_READ]
        lag = rec['lag'][j, :L.T_READ].astype(int)
        bound, B = rec['bound'][j, :L.T_READ], sr.ceiling(rec['post_ab'][j, :L.T_READ])
        keep = sr.take(mask_fn(s, bound, lag), lag, filled, QUOTA)
        act = np.concatenate([(A[j, :L.T_READ] == 2)[:, None], np.eye(4)[world.pose[s, 2]]], 1).astype(np.float32)
        f = sr.path_fields(tab, s, world.pose, bound, B, lag, keep, j)
        f['state'] = s[keep]
        f['x'] = np.concatenate([view[s[keep]], act[keep]], 1)
        for k, v in f.items():
            parts_.setdefault(k, []).append(v)
    return {k: np.concatenate(v, 0) for k, v in parts_.items()}


def _carry(label, p, rng, informative=True):
    sign = (2 * label - 1).astype(np.float32) if informative else rng.choice([-1.0, 1.0], len(label)).astype(np.float32)
    on = rng.random(len(label)) < p
    return (sign * on + rng.normal(0, 0.05, len(label))).astype(np.float32)[:, None]


def test_wrapper_equals_side_retention(world, record):
    tab = sr.side_tables(world)
    e = _set(world, tab, record, lambda s, b, lag: sr.eligible(tab, s, b, lag, 'all'))
    lab = tab['cell_label'][e['pos'][:, 0], e['pos'][:, 1]]
    e['H'] = _carry(lab, np.exp(-e['lag'] / 10.0), np.random.default_rng(1))
    rows_ref, summ_ref = sr.side_retention(e, tab, SEED, {'net_logit': (e['H'], s2.logit)})
    cell = np.where(tab['label'] >= 0, tab['loc'][:, 0] * sr.WIDTH + tab['loc'][:, 1], -1)
    e2 = dict(e, pos=np.stack([e['state'], np.zeros(len(e['state']), int)], 1))
    rows, summ = L.estimate(e2, tab['label'], cell, SEED, None)
    for a, b in zip(rows_ref, rows):
        assert a['n_scored'] == b['n_scored']
        assert (np.isnan(a['rho_net_logit']) and np.isnan(b['rho_net_logit'])) or a['rho_net_logit'] == b['rho_net_logit']
    assert summ['half_lag_net_logit'] == summ_ref['half_lag_net_logit']


def test_wrapper_on_derived_m4_ground_truth(world, parts, record):
    _, _, lats = parts
    tab = sr.side_tables(world)
    m4 = lats['derived_m4']
    multi = derived._multi_label(m4.base, m4.label)
    lab4 = np.where(multi, world.latents['side'].label, -1)
    cell4 = np.where(multi, m4.base, -1)
    e = _set(world, tab, record, lambda s, b, lag: multi[s] & (b >= sr.BOUND_MIN) & (lag >= 0))
    e['pos'] = np.stack([e['state'], np.zeros(len(e['state']), int)], 1)
    lab = lab4[e['state']]
    assert (lab >= 0).all()
    tau = 20.0
    e['H'] = _carry(lab, np.exp(-e['lag'] / tau), np.random.default_rng(2))
    rows, summ = L.estimate(e, lab4, cell4, SEED, None)
    assert summ['half_lag_net_logit'] == pytest.approx(tau * math.log(2), abs=TOL_HALF20)
    big = [r for r in rows if r['n_scored'] >= 1000]
    assert big
    for r in big:
        assert abs(r['rho_net_logit'] - math.exp(-r['lag_mean'] / tau)) < TOL_CURVE
    e['H'] = _carry(lab, np.ones(len(lab)), np.random.default_rng(3), informative=False)
    rows0, summ0 = L.estimate(e, lab4, cell4, SEED, None)
    for r in rows0:
        if r['n_scored'] >= 1000:
            assert abs(r['rho_net_logit']) < TOL_CURVE
    assert np.isnan(summ0['half_lag_net_logit'])


# ---------------------------------------------------------------- 10. the per-group estimator
def test_balanced_k_equals_stage2_on_two_classes():
    rng = np.random.default_rng(0)
    lab, cells = rng.integers(0, 2, 500), rng.integers(0, 20, 500)
    a = s2.balanced(lab, cells, np.random.default_rng(5))
    b = L.balanced_k(lab, cells, np.random.default_rng(5), np.arange(500))
    assert np.array_equal(a, b)


def _onehot_carry(lab, p, rng, K=8):
    on = rng.random(len(lab)) < p
    return (np.eye(K)[lab] * on[:, None] + rng.normal(0, 0.05, (len(lab), K))).astype(np.float32)


def test_groupwise_on_derived_m1_ground_truth(world, parts, record):
    _, _, lats = parts
    tab = sr.side_tables(world)
    m1 = lats['derived_m1']
    multi = derived._multi_label(m1.base, m1.label)
    lab1 = np.where(multi, m1.label, -1)
    assert lab1.max() >= 2                                  # groups with more than two classes exist
    e = _set(world, tab, record, lambda s, b, lag: multi[s] & (b >= sr.BOUND_MIN) & (lag >= 0))
    e['pos'] = np.stack([e['state'], np.zeros(len(e['state']), int)], 1)
    lab = lab1[e['state']]
    e['B'] = np.ones(len(lab))      # the synthetic code's ceiling; side's B is NaN on derived_m1 states off the side cells
    tau = 20.0
    e['H'] = _onehot_carry(lab, np.exp(-e['lag'] / tau), np.random.default_rng(4))
    rows, summ = L.groupwise_retention(e, lab1, m1.base, SEED)
    assert summ['half_lag_net_logit'] == pytest.approx(tau * math.log(2), abs=TOL_HALF20)
    big = [r for r in rows if r['n_scored'] >= 1000]
    assert big
    for r in big:
        assert abs(r['rho_net_logit'] - math.exp(-r['lag_mean'] / tau)) < TOL_CURVE
    e['H'] = _onehot_carry(np.random.default_rng(6).permutation(lab), np.ones(len(lab)), np.random.default_rng(7))
    rows0, summ0 = L.groupwise_retention(e, lab1, m1.base, SEED)
    for r in rows0:
        if r['n_scored'] >= 1000:
            assert abs(r['rho_net_logit']) < TOL_CURVE
    assert np.isnan(summ0['half_lag_net_logit'])


def test_a6_amended_value_rule():
    pos = np.array([0, 0, 1, 1, 2, 2])
    named = dict(position=pos, heading=np.array([0, 1, 0, 1, 0, 1]))
    finer, coarser = np.arange(6), np.array([0, 0, 0, 0, 1, 1])    # neither identical to a named partition
    parts = dict(derived_m1=finer, derived_m4=coarser)
    r = L.a6_target(_sheet(2.0e-4, 3.0e-6, vpos=2.0e-4), parts, named)   # m1 equals position's V5
    assert r['excluded']['derived_m1'] == ['value of position'] and r['targets'] == ['derived_m4'] and not r['dropped']
    r = L.a6_target(_sheet(2.098e-4, 3.0e-6, vpos=2.0e-4), parts, named)  # 4.9% above: excluded
    assert r['targets'] == ['derived_m4']
    r = L.a6_target(_sheet(2.12e-4, 3.0e-6, vpos=2.0e-4), parts, named)   # 6% above: kept, and larger
    assert r['excluded']['derived_m1'] == [] and r['targets'] == ['derived_m1']
    r = L.a6_target(_sheet(2.0e-4, 2.0e-4 * 1.03, vpos=2.0e-4), parts, named)   # both within 5%: dropped
    assert r['targets'] == [] and r['dropped']
    assert r['excluded'] == dict(derived_m1=['value of position'], derived_m4=['value of position'])
    eq_pos = np.array([7, 7, 3, 3, 5, 5])
    r = L.a6_target(_sheet(2.0e-4, 1e-30, vpos=2.0e-4), dict(derived_m1=finer, derived_m4=eq_pos), named)
    assert r['targets'] == [] and r['dropped']                     # value rule and identity rule together
    assert r['excluded'] == dict(derived_m1=['value of position'], derived_m4=['position'])


# ---------------------------------------------------------------- 11. amendment-2 lags
def test_class_event_rule():
    prev_post = np.array([[0.5, 0.5]])
    pred_moved = np.array([[0.8, 0.2]])                     # a transition moved the class belief
    post_same = pred_moved.copy()                           # the observation left it unchanged
    assert L.class_kl(pred_moved, post_same)[0] == 0.0      # no event: transitions never count
    assert L.class_kl(prev_post, pred_moved)[0] > 0.01      # (the KL of the transition, ignored by the rule)
    post_moved = np.array([[0.99, 0.01]])                   # the observation moved it
    kl = L.class_kl(pred_moved, post_moved)[0]
    assert kl > 0.01
    last = np.array([-1])
    last, lag = L.update_lag(last, np.array([0.0]), 0.01, 0)
    assert lag[0] == -1                                     # before the first event
    last, lag = L.update_lag(last, np.array([kl]), 0.01, 1)
    assert lag[0] == 0                                      # event at t = 1
    last, lag = L.update_lag(last, np.array([0.0]), 0.01, 2)
    last, lag = L.update_lag(last, np.array([0.01]), 0.01, 3)   # at epsilon: not an event
    assert lag[0] == 2
    small = np.array([[0.8, 0.2]]); after = np.array([[0.801, 0.199]])
    assert 0 < L.class_kl(small, after)[0] < 0.001          # a tiny move is below every epsilon


def test_filter_class_lags_against_oracle_and_trace(world, parts):
    _, _, lats = parts
    W = derived.with_latents(world, lats)
    policy = RandomWalk()
    S, A = world.sample_paths(policy, 30, 120, 5)
    obs = W.observe(S, A, 5)
    res, side_post = L.filter_class_lags(W, {'derived_m4': lats['derived_m4']}, S, obs)
    ref = oracle.run(W, policy.p[:world.A], S, obs, latents=['side'], ks=(1,))['side']['post']
    assert np.abs(side_post - ref).max() < 1e-12
    tr = derived.trace(W, policy.p[:world.A], S, obs, {'derived_m4': derived.spec_of(W, 'derived_m4')})
    assert np.abs(res['derived_m4']['within'] - tr['latents']['derived_m4']['within_bound']).max() < 1e-6
    lag = res['derived_m4']['lag_eps0.01']
    assert (lag >= 0).mean() > 0.5 and (lag[:, 0] <= 0).all()   # the counter fires; t = 0 is event or before-first
    n_ev = [(res['derived_m4'][f'lag_eps{e:g}'] == 0).sum() for e in (0.001, 0.01, 0.1)]
    assert n_ev[0] >= n_ev[1] >= n_ev[2]                          # a larger epsilon never fires more often


def test_cue_step_is_an_event_in_cue_lag_L8():
    from project7_retention.analysis import pomdp_derived as pdr
    from project7_retention.training import bridge
    w = pdr.build(pdr.registry()['l4_cue_lag_refractory_L8'])
    lat = L.derived_of(w, 1000)['derived_m4']
    st, ac = bridge.paths(w, 1000, 200, (bridge.HELDOUT_STREAM,))
    obs = w.observe(st, ac, bridge.HELDOUT_STREAM)
    res, _ = L.filter_class_lags(w, {'derived_m4': lat}, st, obs, eps=(0.01, 1e-12))
    cue = w.latents['timer'].label[st] == 1                 # timer at 0: the cue is shown at this step
    assert cue.sum() >= 20
    assert (res['derived_m4']['lag_eps1e-12'][cue] == 0).all()          # the cue always moves the class belief
    strong = cue & (np.abs(obs['cue'][..., 0]) >= 0.1)
    assert strong.sum() >= 20 and (res['derived_m4']['lag_eps0.01'][strong] == 0).all()


# ---------------------------------------------------------------- 12. amendment-3 lags
def test_within_group_chain_rule():
    grp = np.array([0, 0, 1, 1])
    Q = np.full((1, 4), 0.25)
    j, g, w = L.within_group_kl(np.array([[0.5, 0.5, 0.0, 0.0]]), Q, grp)      # reveals the group only
    assert w[0] == pytest.approx(0.0, abs=1e-15) and g[0] == pytest.approx(math.log(2))
    j, g, w = L.within_group_kl(np.array([[0.5, 0.0, 0.5, 0.0]]), Q, grp)      # splits the twins
    assert w[0] == pytest.approx(math.log(2)) and g[0] == pytest.approx(0.0, abs=1e-15)
    Qt = np.array([[0.7, 0.1, 0.1, 0.1]])                                       # after a transition
    j, g, w = L.within_group_kl(Qt.copy(), Qt, grp)                             # the observation adds nothing
    assert j[0] == g[0] == w[0] == 0.0
    rng = np.random.default_rng(0)
    for _ in range(50):
        Qr = rng.dirichlet(np.ones(4), 3); Lk = rng.random((3, 4)); P = Qr * Lk; P /= P.sum(1, keepdims=True)
        j, g, w = L.within_group_kl(P, Qr, grp)
        assert np.allclose(j, g + w, atol=1e-12) and (w >= -1e-15).all()


def test_filter_a3_against_oracle(world, parts):
    _, _, lats = parts
    W = derived.with_latents(world, lats)
    policy = RandomWalk()
    S, A = world.sample_paths(policy, 30, 120, 9)
    obs = W.observe(S, A, 9)
    r, side_post = L.filter_a3(W, lats['derived_m4'], S, obs)
    ref = oracle.run(W, policy.p[:world.A], S, obs, latents=['side', 'derived_m4'], ks=(1,))
    assert np.abs(side_post - ref['side']['post']).max() < 1e-12
    assert np.abs(r['v1'] - ref['derived_m4']['value'][1]).max() < 1e-12
    assert (ref['derived_m4']['value'][1] > 1e-12).any()


def test_within_group_term_is_rounding_level_on_real_paths(world, parts):
    from project7_retention.analysis import pomdp_derived as pdr
    from project7_retention.training import bridge
    _, _, lats = parts
    st, ac = bridge.paths(world, 200, 200, (bridge.HELDOUT_STREAM,))
    r, _ = L.filter_a3(world, lats['derived_m4'], st, world.observe(st, ac, bridge.HELDOUT_STREAM), value=False)
    assert r['wkl'].max() < 1e-12 and (r['lag_eps0.001'] == -1).all()
    w8 = pdr.build(pdr.registry()['l4_cue_lag_refractory_L8'])
    lat8 = L.derived_of(w8, 1000)['derived_m4']
    st, ac = bridge.paths(w8, 300, 200, (bridge.HELDOUT_STREAM,))
    r, _ = L.filter_a3(w8, lat8, st, w8.observe(st, ac, bridge.HELDOUT_STREAM), value=False)
    assert r['wkl'].max() < 1e-12 and (r['lag_eps0.001'] == -1).all()


# ---------------------------------------------------------------- 13. the sheet's onset delays
def test_secondary_lag_reproduces_the_sheet(world):
    import json
    sheet_file = L.SHEET / f'{world.spec_hash()}.json'
    if not sheet_file.exists():
        pytest.skip('the rooms_translation sheet is not on this machine')
    sheet = json.loads(sheet_file.read_text())
    pol = RandomWalk()
    probs = pol.p[:world.A]
    n, T, seed = sheet['n'], sheet['T'], sheet['seed']
    d1 = derived.derive(world, probs, T, 1, named=False)
    d4 = derived.derive(world, probs, T, 4, alias1=d1.alias, named=False)
    W = derived.with_latents(world, {'derived_m4': derived.derived_latent(d4, 'derived_m4')})
    S, A = world.sample_paths(pol, n, T, seed)
    got = {1: [], 5: []}
    n_on = {1: 0, 5: 0}
    for lo in range(0, n, 100):
        sl = slice(lo, lo + 100)
        obs = W.observe(S[sl], A[sl], seed, batch=0)
        r = oracle.run(W, probs, S[sl], obs, latents=['derived_m4'], ks=(1, 5))['derived_m4']
        lag = derived.lag_secondary_steps(W, 'derived_m4', S[sl], obs, probs)
        assert (lag != -2).all()
        for k in (1, 5):
            on = oracle._onsets(r, k, 1e-12)
            n_on[k] += int(on.sum())
            got[k] += lag[on].tolist()
    for k in (1, 5):
        ref = sheet['quantities']['derived_m4']['delay_retrospective'][f'payoff_k{k}']['discriminating']
        v = np.array(got[k])
        assert n_on[k] == ref['n_onsets'] and int((v >= 0).sum()) == ref['n']
        assert float(np.median(v[v >= 0])) == ref['median']


# ---------------------------------------------------------------- 14. amendment-4 scorability
class _Lat:
    def __init__(self):
        self.base = np.array([0, 0, 1, 1, 2])            # groups 0 and 1 hold two classes; state 4 alone
        self.label = np.array([0, 1, 0, 1, 0])


def _fill(bc, lag, n0, n1, m0=0, m1=0):
    S = np.array([[0] * n0 + [1] * n1 + [2] * m0 + [3] * m1])
    bc.add(S, np.ones(S.shape), np.full(S.shape, lag))


def test_bincounts_scorability():
    bc = L.BinCounts(_Lat(), quota=3000)
    for lag in (1, 2, 3, 4):
        _fill(bc, lag, 120, 100, 150, 300)                 # balanced: 2 x 100 + 2 x 150 = 500
    _fill(bc, 5, 90, 90)                                    # 180: below 200
    sm = bc.summary()
    assert [r['balanced'] for r in sm['bins'][1:6]] == [500, 500, 500, 500, 180]
    assert sm['n_qualifying'] == 4 and sm['scorable'] and sm['lag4_rho_allowed']
    bc = L.BinCounts(_Lat(), quota=3000)
    for lag in (1, 2, 3):
        _fill(bc, lag, 150, 150)
    _fill(bc, 40, 500, 500)                                 # the 31-50 bin lies outside 1..32
    sm = bc.summary()
    assert sm['n_qualifying'] == 3 and not sm['scorable'] and not sm['lag4_rho_allowed']
    bc = L.BinCounts(_Lat(), quota=250)
    _fill(bc, 2, 300, 300)                                  # quota keeps the first 250 (all class 0)
    assert bc.summary()['bins'][2]['balanced'] == 0 and bc.summary()['bins'][2]['eligible'] == 600


# ---------------------------------------------------------------- 15. amendment-5 exploratory target
def test_marginal_lastroom_synthetic():
    base = np.array([0, 0, 0, 0, 1])
    vlab = np.array([0, 1, 0, 1, 2])                   # last_room A, B, A, B; the fifth state idle
    cls = np.array([0, 1, 2, 3, 0])                    # derived classes: side x last_room
    from project7_retention.pomdp import derived as d
    tb = dict(members=d._members(base), K=4, label=cls)
    known_room = np.array([[0.5, 0.0, 0.5, 0.0, 0.0]])     # last_room A known, side unknown
    assert L.marginal_within(known_room, base, vlab, np.array([0]))[0] == pytest.approx(1.0)
    assert d._local_post(known_room, tb, base[[0]])[0, 0] == pytest.approx(0.5)     # joint: not eligible
    known_side = np.array([[0.5, 0.5, 0.0, 0.0, 0.0]])     # side known, last_room unknown
    assert L.marginal_within(known_side, base, vlab, np.array([0]))[0] == pytest.approx(0.5)
    bc = L.BinCounts(L._ValueLatent(type('X', (), dict(base=base))(), vlab), 3000, vlab < 2)
    S = np.array([[0] * 300 + [1] * 250 + [2] * 10 + [3] * 400])
    bc.add(S, np.ones(S.shape), np.full(S.shape, 6))
    assert bc.summary()['bins'][6]['balanced'] == 2 * 310    # A = 310 (states 0, 2), B = 650 (states 1, 3)


def test_marginal_lastroom_matches_oracle_in_L8():
    from project7_retention.analysis import pomdp_derived as pdr
    from project7_retention.training import bridge
    w = pdr.build(pdr.registry()['l4_cue_lag_refractory_L8'])
    probs = RandomWalk().p[:w.A]
    d1 = derived.derive(w, probs, 1000, 1, named=False)
    lat = derived.derived_latent(derived.derive(w, probs, 1000, 4, alias1=d1.alias, named=False), 'derived_m4')
    vlab, vp = L.lastroom_target(w, lat)
    st, ac = bridge.paths(w, 1000, 200, (bridge.HELDOUT_STREAM,))
    o = w.observe(st, ac, bridge.HELDOUT_STREAM)
    o = {k: (v[:, :195] if k in w.channels else v[:, :194]) for k, v in o.items()}
    S = st[:, :195].astype(np.int64)
    rows = np.flatnonzero(vp[S].any(1))
    S, o = S[rows], {k: v[rows] for k, v in o.items()}
    r, _ = L.filter_a3(w, lat, S, o, value=False, marg=vlab)
    ref = oracle.run(w, probs, S, o, latents=['last_room'], ks=(1,))['last_room']['bound']
    m = vp[S]
    assert m.sum() > 50 and np.abs(r['marg_within'][m] - ref[m]).max() < 1e-6


# ---------------------------------------------------------------- 16. L5 pooled split order and h(lag)
def test_determined_pairs_and_pooled_tau():
    V, lag = [4.0, 2.0, 2.0, 1.0], [8, 8, 16, 16]
    i, j = L.determined_pairs(V, lag)
    pairs = set(zip(i.tolist(), j.tolist()))
    assert pairs == {(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)}     # world 0 dominates all; 1 and 2 differ in lag only
    assert L.pooled_tau([1, 2, 3, 4], i, j)[0] == pytest.approx(1.0)
    assert L.pooled_tau([4, 3, 2, 1], i, j)[0] == pytest.approx(-1.0)
    V2, lag2 = [4.0, 2.0], [16, 8]                                       # higher V but longer lag: undetermined
    assert len(L.determined_pairs(V2, lag2)[0]) == 0


def _pool_frame(order, seed=0, censor=None):
    rng = np.random.default_rng(seed)
    steps = [32_000, 64_000, 96_000, 128_000, 192_000, 320_000]
    rows = []
    for s_ in range(20, 25):
        o = order(rng) if callable(order) else order
        for c in range(4):
            for k, st in enumerate(steps):
                split = (censor is None or c != censor) and k >= o[c]
                rows.append(dict(seed=s_, condition=f'w{c}', step=st, drho4=0.3 if split else 0.0))
    return pd.DataFrame(rows)


def test_pooled_split_test():
    V = dict(w0=4.0, w1=2.0, w2=2.0, w3=1.0); lag = dict(w0=8, w1=8, w2=16, w3=16)
    pos = L.pooled_split_test(_pool_frame([0, 1, 2, 3]), V, lag, n_perm=2000)
    assert pos['verdict'] == 'match' and pos['mean_tau'] == pytest.approx(1.0) and pos['n_determined_pairs'] == 6
    rev = L.pooled_split_test(_pool_frame([3, 2, 1, 0]), V, lag, n_perm=2000)
    assert rev['verdict'] == 'no match' and rev['mean_tau'] == pytest.approx(-1.0)
    rnd = L.pooled_split_test(_pool_frame(lambda r: r.permutation(4), seed=3), V, lag, n_perm=2000)
    assert rnd['verdict'] == 'no match'
    cen = L.pooled_split_test(_pool_frame([0, 1, 2, 9], censor=3), V, lag, n_perm=2000)
    assert all(np.isinf(v['split_times']['w3']) for v in cen['per_seed'].values()) and cen['mean_tau'] > 0.9


def test_h_fit_recovers_known_offsets():
    V = {f'w{k}': v for k, v in enumerate([1.0, 2.0, 4.0, 1.0, 2.0, 4.0, 1.0, 2.0, 4.0])}
    lag = {f'w{k}': (8, 16, 32)[k // 3] for k in range(9)}
    h = {8: 0.0, 16: 1.0, 32: 2.0}
    rows = [dict(condition=w, T=float(np.exp(3 - 0.5 * (np.log(V[w]) - h[lag[w]])))) for w in V]
    r = L.h_fit(rows, V, lag)
    assert r['b'] == pytest.approx(0.5) and r['h']['16'] == pytest.approx(1.0, abs=1e-6) and r['h']['32'] == pytest.approx(2.0, abs=1e-6)
    assert L.h_fit([dict(condition='w0', T=1.0)] * 5, V, {k: 8 for k in V})['status'] == 'not computable'


# ---------------------------------------------------------------- 17. heartbeat
def test_heartbeat_and_alive(tmp_path, capsys):
    hb = L.Heartbeat(tmp_path / 'heartbeat_x.txt')
    hb.beat('half way', force=True)
    assert 'half way' in (tmp_path / 'heartbeat_x.txt').read_text()
    (tmp_path / 'heartbeat_gone.txt').write_text('2026-01-01T00:00:00Z pid 999999999 running\n')
    with pytest.raises(SystemExit) as e:
        L.stage_alive(type('A', (), dict(out=str(tmp_path)))())
    out = capsys.readouterr().out
    assert e.value.code == 1 and 'STALE' in out and 'ok   ' in out


# ---------------------------------------------------------------- 18. analyze without usable data
def test_analyze_without_usable_outcomes(tmp_path):
    import json
    for w, k in (('contrast_corrected_c5', 'derived_m4'), ('l4_cue_lag_refractory_L8', 'last_room:lag_moved')):
        doc = dict(world=w, seed=25, step=320000, sets={k: dict(rho4=None, n4=12, half_life=None, n_qualifying=1,
                                                                rho_payoff=None, n_payoff=0)})
        (tmp_path / f'score_{w}_s25_320000.json').write_text(json.dumps(doc))
    a = type('A', (), dict(out=str(tmp_path), n_perm=50, n_boot=50))()
    L.stage_analyze(a)
    rep = json.loads((tmp_path / 'analysis.json').read_text())
    assert rep['1_contrast_A1']['test']['status'] == 'not computable'
    assert rep['3_value_claim']['status'] == 'not computable'
    assert not any(g['single_ok'] or g['half_ok'] for g in rep['outcome_gates'])
    assert rep['9_EXPLORATORY_h_fit']['lag_moved']['status'] == 'not computable'
    assert rep['8_pooled_split_order']['lag_moved']['verdict'] == 'not computable'


def test_l4x_worlds_are_built_as_the_l4_cue_lag_worlds():
    """The extended-sweep builder reproduces the registered L = 8 and L = 32 worlds and their value-zero
    controls bit for bit (stored spec hashes), so the six lags share one construction."""
    import json
    from pathlib import Path
    entries = json.loads((Path(__file__).resolve().parents[2] / 'project7_retention/predictions/L4.json').read_text())['entries']
    for lag in (8, 32):
        for kind, tag in (('cue_lag_refractory', f'l4_cue_lag_refractory_L{lag}'), ('value_zero', f'l4_value_zero_L{lag}')):
            w = L.l4x_world(f'l4x_{kind}_L{lag}')
            assert w.spec_hash() == entries[tag]['document']['spec_hash']
            doc = L.l4x_document(f'l4x_{kind}_L{lag}')
            assert doc['params'] == entries[tag]['document']['params']       # the L4.json document form
    from project7_retention.training import bridge
    for lag in L.L4X_LAGS:                                                    # the new documents rebuild
        for kind in ('cue_lag_refractory', 'value_zero'):
            doc = L.l4x_document(f'l4x_{kind}_L{lag}')
            assert bridge.world_from_entry(doc).spec_hash() == doc['spec_hash']


def test_driver_extensions_leave_L4_unchanged_and_score_L4x_and_N3(tmp_path):
    """Section 10 (L4x six lags, pooled with L4's L8, L16, L32) and section 11 (another cue-lag set, here a
    synthetic n3_ prefix without controls) on synthetic score files whose split times rise with L: both give
    a positive tau in every seed. L4's own sections read only L4 tags: section 4 holds L8, L16, L32 alone.
    The l4x tags resolve to their worlds and controls; --step picks the nearest checkpoint."""
    import json
    steps = [32000, 96000, 160000, 224000, 288000, 320000]
    lags = {**{f'l4_cue_lag_refractory_L{x}': x for x in (8, 16, 32)}, **{f'l4x_cue_lag_refractory_L{x}': x for x in (6, 12, 24)},
            **{f'n3_l4_cue_lag_refractory_L{x}': x for x in (8, 16, 32)}}
    ctrl = [f'l4_value_zero_L{x}' for x in (8, 16, 32)] + [f'l4x_value_zero_L{x}' for x in (6, 12, 24)]
    for seed in (20, 21, 22):
        for w in list(lags) + ctrl:
            for st in steps:
                split = 40000 + 9000 * lags.get(w, 0)                     # later split for longer lags
                rho = 0.0 if w in ctrl else (0.6 if st >= split else 0.0)
                sets = {f'last_room:{c}': dict(rho4=rho, n4=300, half_life=10.0, n_qualifying=5, rho_payoff=None, n_payoff=0)
                        for c in L.NAMED_CLOCKS}
                (tmp_path / f'score_{w}_s{seed}_{st}.json').write_text(json.dumps(dict(world=w, seed=seed, step=st, sets=sets)))
    L.stage_analyze(type('A', (), dict(out=str(tmp_path), n_perm=200, n_boot=50))())
    rep = json.loads((tmp_path / 'analysis.json').read_text())
    for clk in L.NAMED_CLOCKS:
        r10 = rep['10_L4x_six_lag_A5'][clk]
        assert r10['worlds'] == ['l4x_cue_lag_refractory_L6', 'l4_cue_lag_refractory_L8', 'l4x_cue_lag_refractory_L12',
                                 'l4_cue_lag_refractory_L16', 'l4x_cue_lag_refractory_L24', 'l4_cue_lag_refractory_L32']
        assert all(v['tau'] > 0.9 for v in r10['per_seed'].values())
        r11 = rep['11_other_cue_lag_A5']['n3_l4_'][clk]
        assert r11['outcome'].startswith('raw rho') and all(v['tau'] > 0.9 for v in r11['per_seed'].values())
        r4 = rep['4_cue_lag_A5'][clk]
        assert set(next(iter(r4['per_seed'].values()))['split_times']) == {f'l4_cue_lag_refractory_L{x}' for x in (8, 16, 32)}
    assert L.value_zero_of('l4x_cue_lag_refractory_L12') == 'l4x_value_zero_L12'
    assert L.value_zero_of('l4_cue_lag_refractory_L8') == 'l4_value_zero_L8'
    assert L.cue_lag_of('n3_l4_cue_lag_refractory_L16') == 16
    hashes = L.world_tags_by_hash()
    for t in ('l4x_cue_lag_refractory_L6', 'l4x_value_zero_L24'):
        w, _ = L.heldout_world(t)
        assert hashes[w.spec_hash()] == t
    assert hashes['e1e34676ff5efa505f5146fe336b05e90bee948923cd5afb8a375e26e607761c'] == 'l4_cue_lag_refractory_L8'


def test_prefix_check_detects_a_difference():
    """l4_prefix_check.compare: a larger cache whose first paths hold the smaller cache's kept steps passes;
    one changed oracle lag or bound in that prefix fails."""
    from project7_retention.analysis import l4_prefix_check as P
    rng = np.random.default_rng(0)
    big = {'s__tid': np.sort(rng.integers(0, 200, 50)), 's__step': rng.integers(0, 195, 50), 's__state': rng.integers(0, 99, 50),
           's__lag': rng.integers(0, 30, 50), 's__B': rng.random(50).astype(np.float32)}
    small = {k: v[big['s__tid'] < 100] for k, v in big.items()}
    assert P.compare(small, big, 100)[2] == []
    bad = dict(big); bad['s__lag'] = big['s__lag'].copy(); bad['s__lag'][0] += 1
    assert P.compare(small, bad, 100)[2] == ['s:lag']


def test_amendment8_each_outcome_reads_its_table_count(tmp_path):
    """Option A (L4_amendment8): with a count table, analyze takes rho at lag 4 from the score file at the
    world's single-lag count, the half-life from the half-life count and the payoff retention from the payoff
    count; a structural outcome falls back to 10,000. Score files at three counts carry different values, so a
    wrong pick shows. Without a count table the old single-count path is unchanged."""
    import json
    import pandas as pd
    table = tmp_path / 'count_table.csv'
    pd.DataFrame([dict(world='contrast_corrected_c5', set='derived_m4', clock='secondary', status='counted',
                       n_single=30000, n_half=10000, n_payoff=None),
                  dict(world='l4_cue_lag_refractory_L32', set='last_room:lag_moved', clock='lag_moved', status='counted',
                       n_single=20000, n_half=20000, n_payoff=30000),
                  dict(world='l4_cue_lag_refractory_L8', set='last_room:lag_moved', clock='lag_moved', status='counted',
                       n_single=20000, n_half=20000, n_payoff='structural: no eligible state in its bins')]).to_csv(table, index=False)
    plan = L.count_plan(table)
    assert L.counts_for_world(plan, 'contrast_corrected_c5') == [10000, 30000]
    assert L.counts_for_world(plan, 'l4_cue_lag_refractory_L8') == [10000, 20000]
    for n in (10000, 20000, 30000):
        (tmp_path / f'n{n}').mkdir()
        for w, k in (('contrast_corrected_c5', 'derived_m4'), ('l4_cue_lag_refractory_L32', 'last_room:lag_moved'),
                     ('l4_cue_lag_refractory_L8', 'last_room:lag_moved')):
            v = dict(rho4=n / 1e5, n4=300, half_life=n / 1e3, n_qualifying=5, rho_payoff=n / 1e6, n_payoff=300)
            doc = dict(world=w, seed=20, step=320000, n_paths=n, sets={k: v})
            (tmp_path / f'n{n}' / f'score_{w}_s20_320000.json').write_text(json.dumps(doc))
    a = type('A', (), dict(out=str(tmp_path), n_perm=20, n_boot=20, count_table=str(table)))()
    L.stage_analyze(a)
    rep = json.loads((tmp_path / 'analysis.json').read_text())
    assert rep['count_table']['sha256'] == L._sha(table)
    pay = {(r['world'], r['set']): r for r in rep['payoff_step_retention']}
    c5 = next(r for r in rep['5_contrast_raw'] if r['world'] == 'contrast_corrected_c5')
    assert c5['rho4'] == 30000 / 1e5 and c5['half_life'] == 10000 / 1e3          # single 30k, half-life 10k
    assert pay[('l4_cue_lag_refractory_L32', 'last_room:lag_moved')]['rho_payoff'] == 30000 / 1e6
    assert pay[('l4_cue_lag_refractory_L8', 'last_room:lag_moved')]['rho_payoff'] == 10000 / 1e6   # structural: 10k


def test_registered_count_table_is_enforced(tmp_path):
    """The driver refuses a count table whose sha256 is not the one in L4_amendment8.json."""
    from pathlib import Path
    am = Path(__file__).resolve().parents[2] / 'project7_retention/predictions/L4_amendment8.json'
    if not am.exists():
        pytest.skip('L4_amendment8.json not written yet')
    t = tmp_path / 'count_table.csv'
    t.write_text('world,set\nx,y\n')
    with pytest.raises(SystemExit):
        L.verify_count_table(t)


def test_amendment8_score_jobs_at_exactly_the_table_counts(tmp_path):
    """count_score_jobs: every world gets one score job per distinct count in its table row (structural or
    inapplicable outcomes at 10,000), each reading the cache at that count and writing into n<N>/; a missing
    cache stops the driver; an existing score file is skipped."""
    import pandas as pd
    table = tmp_path / 'count_table.csv'
    pd.DataFrame([dict(world='contrast_corrected_c5', set='derived_m4', n_single=30000, n_half=10000, n_payoff=None),
                  dict(world='contrast_corrected_c0', set='derived_m4', n_single=20000, n_half=20000, n_payoff=None),
                  dict(world='l4_cue_lag_refractory_L32', set='last_room:lag_moved', n_single=20000, n_half=20000, n_payoff=30000),
                  dict(world='l4_cue_lag_refractory_L32', set='last_room:lag_discriminating', n_single=20000, n_half=20000,
                       n_payoff=30000)]).to_csv(table, index=False)
    plan = L.count_plan(table)
    root, out = tmp_path / 'caches', tmp_path / 'out'
    for n in (10000, 20000, 30000):
        (root / f'n{n}').mkdir(parents=True)
        for w in ('contrast_corrected_c5', 'contrast_corrected_c0', 'l4_cue_lag_refractory_L32'):
            (root / f'n{n}' / f'cache_{w}.json').write_text('{}')
    runs = [('contrast_corrected_c5', 320000, tmp_path / 'r1/seed_25/ckpt_final.pt'),
            ('contrast_corrected_c0', 320000, tmp_path / 'r2/seed_25/ckpt_final.pt'),
            ('l4_cue_lag_refractory_L32', 320000, tmp_path / 'r3/seed_25/ckpt_final.pt')]
    jobs = L.count_score_jobs(runs, plan, root, out, ['py'], 4)
    got = {}
    for name, cmd in jobs:
        w = next(r[0] for r in runs if f'score_{r[0]}_' in name)
        n = int(cmd[cmd.index('--cache-dir') + 1].rsplit('/n', 1)[1])
        assert cmd[cmd.index('--out') + 1] == str(out / f'n{n}')
        got.setdefault(w, []).append(n)
    assert {w: sorted(v) for w, v in got.items()} == {'contrast_corrected_c5': [10000, 30000],
                                                     'contrast_corrected_c0': [10000, 20000],
                                                     'l4_cue_lag_refractory_L32': [20000, 30000]}
    (out / 'n30000' / 'score_contrast_corrected_c5_s25_320000.json').write_text('{}')
    assert len(L.count_score_jobs(runs, plan, root, out, ['py'], 4)) == len(jobs) - 1
    (root / 'n30000' / 'cache_contrast_corrected_c5.json').unlink()
    with pytest.raises(SystemExit):
        L.count_score_jobs(runs, plan, root, out, ['py'], 4)


def test_cohort_stage_selects_by_config(tmp_path):
    """cohort_stage.select: seeds 25-29 of the set's worlds, online, report weight 0, 320,000 updates, with a
    checkpoint; not the A7 pilot (seed 25) nor seeds 20-24 nor L4d-style runs; a duplicate (world, seed) stops it."""
    import json
    from project7_retention.analysis import cohort_stage as C
    hashes = C.world_hashes('fig3_L4x')
    h8 = next(h for h, t in hashes.items() if t == 'l4_cue_lag_refractory_L8')
    h6 = next(h for h, t in hashes.items() if t == 'l4x_cue_lag_refractory_L6')
    base = dict(n_steps=320000, source='online', room_weight=0.0)

    def run(mirror, exp, ch, seed, **kw):
        d = tmp_path / mirror / 'runs' / exp / ch / f'seed_{seed:02d}'
        d.mkdir(parents=True)
        (d / 'config.json').write_text(json.dumps(base | dict(seed=seed, config_hash=ch) | kw))
        (d / 'ckpt_final.pt').write_bytes(b'')
    run('gpu_mirror_1', 'L4', 'a', 25, spec_hash=h8)                       # selected
    run('gpu_mirror_2', 'L4', 'b', 26, spec_hash=h6)                       # selected (L4x world)
    run('gpu_mirror_1', 'L4', 'c', 22, spec_hash=h8)                       # original seed: no
    run('gpu_mirror_1', 'L4_pilot', 'd', 25, spec_hash=h8)                 # A7 pilot: no
    run('gpu_mirror_3', 'L4d', 'e', 27, spec_hash=h8, source='fixed')      # finite data: no
    run('gpu_mirror_3', 'L4d', 'f', 28, spec_hash=h8, room_weight=1.0)     # report loss: no
    run('gpu_mirror_3', 'Y1', 'g', 25, spec_hash='0' * 64)                 # another world: no
    got = [(t, s) for t, s, _, _ in C.select(tmp_path, hashes)]
    assert got == [('l4_cue_lag_refractory_L8', 25), ('l4x_cue_lag_refractory_L6', 26)]
    assert [(t, s) for t, s, _, _ in C.select(tmp_path, hashes, (20, 21, 22, 23, 24))] == [('l4_cue_lag_refractory_L8', 22)]   # the original seed
    run('gpu_mirror_4', 'L4', 'h', 25, spec_hash=h8)                       # a second L8 seed-25 run
    with pytest.raises(SystemExit):
        C.select(tmp_path, hashes)


def test_cohort_stage_shared_hash_and_original_seeds(tmp_path):
    """Two registered worlds with one spec hash (harmonic1 and the staged arena) are kept apart by their config
    world names; --seeds 20-24 selects the original seeds only."""
    import json
    from project7_retention.analysis import cohort_stage as C
    hashes = C.world_hashes('fig3_L4')
    hh = next(h for h, t in hashes.items() if t in ('arena_s4_hd_harmonic1', 'l4_arena_s4_hd_staged'))

    def run(ch, seed, world):
        d = tmp_path / 'gpu_mirror_1' / 'runs' / 'L4' / ch / f'seed_{seed:02d}'
        d.mkdir(parents=True)
        (d / 'config.json').write_text(json.dumps(dict(seed=seed, config_hash=ch, spec_hash=hh, world=world, n_steps=320000,
                                                       source='online', room_weight=0.0)))
        (d / 'ckpt_final.pt').write_bytes(b'')
    run('a', 25, 'arena_s4_hd_harmonic1')
    run('b', 25, 'l4_arena_s4_hd_staged')
    run('c', 21, 'arena_s4_hd_harmonic1')
    assert sorted((t, s) for t, s, _, _ in C.select(tmp_path, hashes)) == [('arena_s4_hd_harmonic1', 25), ('l4_arena_s4_hd_staged', 25)]
    assert [(t, s) for t, s, _, _ in C.select(tmp_path, hashes, (20, 21, 22, 23, 24))] == [('arena_s4_hd_harmonic1', 21)]


def test_cohort_stage_finds_the_nested_cohort_layout(tmp_path):
    """Cohort A writes runs/cohortA/<experiment>/<config_hash>/seed_NN, one level deeper than the originals; the
    selection finds both layouts and still separates them by seed."""
    import json
    from project7_retention.analysis import cohort_stage as C
    hashes = C.world_hashes('fig3_L4x')
    h8 = next(h for h, t in hashes.items() if t == 'l4_cue_lag_refractory_L8')
    for rel, seed in (('runs/L4/a', 22), ('runs/cohortA/L4_v1/L4/a', 27)):     # the trainer's layout: cohortA/<group>/<experiment>
        d = tmp_path / 'gpu_mirror_9' / rel / f'seed_{seed:02d}'
        d.mkdir(parents=True)
        (d / 'config.json').write_text(json.dumps(dict(seed=seed, config_hash='a', spec_hash=h8, world='l4_cue_lag_refractory_L8',
                                                       n_steps=320000, source='online', room_weight=0.0)))
        (d / 'ckpt_final.pt').write_bytes(b'')
    assert [(t, s) for t, s, _, _ in C.select(tmp_path, hashes)] == [('l4_cue_lag_refractory_L8', 27)]
    assert [(t, s) for t, s, _, _ in C.select(tmp_path, hashes, (20, 21, 22, 23, 24))] == [('l4_cue_lag_refractory_L8', 22)]


def test_cohort_seed_rule_contrast_family(tmp_path):
    """Cohort A seed rule: a contrast world's seed 25 is rejected (it would duplicate the A7 pilot) and its seed 30
    accepted; a cue-lag world's seed 25 is accepted and its seed 30 rejected; --seeds 20-24 applies to every world."""
    import json
    from project7_retention.analysis import cohort_stage as C
    hashes = C.world_hashes('fig3_L4')
    hc = next(h for h, t in hashes.items() if t == 'contrast_corrected_c5')
    h8 = next(h for h, t in hashes.items() if t == 'l4_cue_lag_refractory_L8')
    for world, h, seed in (('contrast_corrected_c5', hc, 25), ('contrast_corrected_c5', hc, 30), ('contrast_corrected_c5', hc, 21),
                           ('l4_cue_lag_refractory_L8', h8, 25), ('l4_cue_lag_refractory_L8', h8, 30)):
        d = tmp_path / 'gpu_mirror_1' / 'runs' / 'cohortA' / ('L4_contrast' if world.startswith('contrast') else 'L4_v1') / 'L4' / h[:8] / f'seed_{seed:02d}'
        d.mkdir(parents=True)
        (d / 'config.json').write_text(json.dumps(dict(seed=seed, config_hash=h[:8], spec_hash=h, world=world, n_steps=320000,
                                                       source='online', room_weight=0.0)))
        (d / 'ckpt_final.pt').write_bytes(b'')
    assert sorted((t, s) for t, s, _, _ in C.select(tmp_path, hashes)) == [('contrast_corrected_c5', 30), ('l4_cue_lag_refractory_L8', 25)]
    assert [(t, s) for t, s, _, _ in C.select(tmp_path, hashes, (20, 21, 22, 23, 24))] == [('contrast_corrected_c5', 21)]
    assert C.seeds_for('contrast_corrected_c144', 'cohortA') == (26, 27, 28, 29, 30)
    assert C.seeds_for('rooms_translation', 'cohortA') == (25, 26, 27, 28, 29)


def test_section8_pooled_seeds_complete_replicates_only(tmp_path):
    """cohortA_fig3_amendment2: with --pooled-seeds 26-29, section 8's verdict uses those four seeds (the bar 4 of
    4), and seed 25 (timed worlds only) and seed 30 (contrast worlds only) are reported per seed as descriptive, with
    no verdict. Without the option the section is unchanged."""
    import json
    steps = [32000, 96000, 160000, 224000, 288000, 320000]
    timed = {'l4_cue_lag_refractory_L8': 8, 'l4_cue_lag_refractory_L16': 16, 'l4_cue_lag_refractory_L32': 32}
    ctrl = {f'l4_value_zero_L{x}' for x in (8, 16, 32)}
    contrast = ['contrast_corrected_c5', 'contrast_corrected_c144']
    def write(w, seed, rho_at):
        for st in steps:
            sets = ({f'last_room:{c}': dict(rho4=rho_at(st), n4=300, half_life=10.0, n_qualifying=5, rho_payoff=None, n_payoff=0)
                     for c in L.NAMED_CLOCKS} if not w.startswith('contrast') else
                    {'derived_m4': dict(rho4=rho_at(st), n4=300, half_life=10.0, n_qualifying=5, rho_payoff=None, n_payoff=0)})
            (tmp_path / f'score_{w}_s{seed}_{st}.json').write_text(json.dumps(dict(world=w, seed=seed, step=st, sets=sets)))
    for seed in (25, 26, 27, 28, 29):
        for w, x in timed.items():
            write(w, seed, lambda st, x=x: 0.6 if st >= 40000 + 9000 * x else 0.0)
        for w in ctrl:
            write(w, seed, lambda st: 0.0)
    for seed in (26, 27, 28, 29, 30):
        for w in contrast:
            write(w, seed, lambda st: 0.6 if st >= 100000 else 0.0)
    a = type('A', (), dict(out=str(tmp_path), n_perm=50, n_boot=20, pooled_seeds=[26, 27, 28, 29]))()
    L.stage_analyze(a)
    rep = json.loads((tmp_path / 'analysis.json').read_text())
    for clk in L.NAMED_CLOCKS:
        r = rep['8_pooled_split_order'][clk]
        assert r['seeds_used'] == [26, 27, 28, 29] and r['n_seeds'] == 4
        assert sorted(map(int, r['per_seed'])) == [26, 27, 28, 29]
        assert sorted(map(int, r['DESCRIPTIVE_other_seeds'])) == [25, 30]


def test_a1_payoff_rows_with_both_drho4_and_y(tmp_path):
    """Regression (code correction, 21 November 2026): the payoff A1 rows hold drho4 (from the value-zero control)
    and y; analyze used to pass both as drho4 and value_test failed with a TypeError. With drho4 rising in log V5,
    section 2 must now be computed and read 'rise'; with a flat drho4 it must not."""
    import json
    steps = [32000, 320000]
    worlds = L.SWEEPS['payoff_views']
    xs = {w: np.log(L._sheet_v5(w, 'last_room')) for w in worlds}
    lo, hi = min(xs.values()), max(xs.values())
    for rising, d in ((True, tmp_path / 'rise'), (False, tmp_path / 'flat')):
        d.mkdir()
        rng = np.random.default_rng(0)
        for seed in (20, 21, 22, 23, 24):
            for w in worlds + ['l4_value_zero_L8']:
                for st in steps:
                    if w == 'l4_value_zero_L8':
                        rho = 0.1
                    else:
                        rho = 0.1 + (0.4 * (xs[w] - lo) / (hi - lo) if rising else 0.0) + rng.normal(0, 0.01)
                    sets = {f'last_room:{c}': dict(rho4=rho, n4=300, half_life=10.0, n_qualifying=5, rho_payoff=None, n_payoff=0)
                            for c in L.NAMED_CLOCKS}
                    (d / f'score_{w}_s{seed}_{st}.json').write_text(json.dumps(dict(world=w, seed=seed, step=st, sets=sets)))
        L.stage_analyze(type('A', (), dict(out=str(d), n_perm=20, n_boot=20))())
        rep = json.loads((d / 'analysis.json').read_text())
        for clk in L.NAMED_CLOCKS:
            t = rep['2_payoff_A1'][clk]['test']
            assert t['status'] == 'computed', t
            assert len(rep['2_payoff_A1'][clk]['rows']) == 25
            assert (t['verdict'] == 'rise') is rising


def test_runs_sharing_a_spec_hash_get_separate_tags(tmp_path):
    """Code correction (21 November 2026): arena_s4_hd_harmonic1 and l4_arena_s4_hd_staged share a spec hash and
    differ only in hd_sigma_schedule. Each run gets its own world as its tag, its own score path, and both are
    scheduled for scoring; a run whose world's registered hash differs from its config is refused; an unregistered
    world name still falls back to the hash."""
    import json
    hashes = L.tag_hashes()
    hh = hashes['arena_s4_hd_harmonic1']
    assert hashes['l4_arena_s4_hd_staged'] == hh
    runs_dir = tmp_path / 'runs'
    for ch, world, sched in (('41f7c5cf7b7e9728', 'arena_s4_hd_harmonic1', None),
                             ('9fc43209266f5506', 'l4_arena_s4_hd_staged', dict(n_steps=80000, shape='linear', sigma0=64.0, sigma1=0.0))):
        d = runs_dir / ch / 'seed_20'
        d.mkdir(parents=True)
        (d / 'config.json').write_text(json.dumps(dict(world=world, spec_hash=hh, seed=20, n_steps=320000, hd_sigma_schedule=sched)))
        (d / 'ckpt_final.pt').write_bytes(b'')
    runs = L.drive_runs(runs_dir)
    assert sorted(t for t, _, _ in runs) == ['arena_s4_hd_harmonic1', 'l4_arena_s4_hd_staged']
    plan = {}
    root, out = tmp_path / 'caches', tmp_path / 'out'
    (root / 'n10000').mkdir(parents=True)
    for w in ('arena_s4_hd_harmonic1', 'l4_arena_s4_hd_staged'):
        (root / 'n10000' / f'cache_{w}.json').write_text('{}')
    jobs = L.count_score_jobs(runs, plan, root, out, ['py'], 4)
    assert len(jobs) == 2 and len({j[0] for j in jobs}) == 2
    assert L.run_tag(dict(world='not_a_registered_world', spec_hash=hh)) == L.world_tags_by_hash()[hh]
    with pytest.raises(SystemExit):
        L.run_tag(dict(world='arena_s4_hd_harmonic1', spec_hash=hashes['arena_s4_hd_full']))
