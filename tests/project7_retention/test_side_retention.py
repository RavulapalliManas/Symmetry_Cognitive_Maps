"""Ground truth for analysis/side_retention.py, run before the networks are read.

1. The `side` tables: label, twin, cell types, and the silent rule against stage2's informative table.
2. Eligibility and the quota on a hand-made path.
3. The estimator on synthetic hidden states, built on oracle paths of the same world and passed
   through the same eligibility, quota and `side_retention` call as the networks, on each lag clock.
   A code carries the label with probability p(lag) and nothing otherwise (stage2's selftest
   construction), so R = 0.5 + 0.5 p and rho = p:
     decay, tau = 5    p = exp(-lag / 5):  half-life 5 ln 2 = 3.47 steps, tolerance 0.75 steps
     decay, tau = 20   p = exp(-lag / 20): half-life 20 ln 2 = 13.86 steps, tolerance 2.5 steps
     plateau           p = 0.7 at every lag: rho never falls below 0.5, so the half-life is inf
     none              p = 0: rho near 0 and the half-life NaN (no finite value is claimed)
   Tolerances, stated before the first run. A bin of n scored states gives rho a standard error of
   1 / sqrt(n), 0.032 at n = 1,000. The curve tolerance of 0.10 is 3 standard errors at n = 1,000 and
   is applied to bins with at least 1,000 scored states. The half-life is read where the curve
   crosses 0.5, with slope 0.5 / tau per step: 0.10 per step at tau = 5 (0.75 steps is about
   2 standard errors of a 500-state bin) and 0.025 per step at tau = 20, where the crossing is
   interpolated between the bins 11-15 and 16-20 (2.5 steps is about 3 standard errors of the
   interpolation at n = 1,000, plus the 0.1-step bias of a linear interpolation of a convex curve).
4. `predictions_trained_on` with every state allowed equals stage2_retention.path_predictions.
5. The cell-type split recovers a retention that differs by cell type (room tau = 20, door and arm
   tau = 5), under both decoders when room and arm share the code, and returns no retention for
   the room-trained decoder on arm steps when the arm uses its own code. Same tolerances as 3.
6. The two-clock split returns 'refresh effect' for a code that decays with `lag_discriminating`
   and 'not a refresh effect' for a code that decays with `lag_moved` (tau = 15 for both), and its
   later-view curve follows the true retention within the curve tolerance. The half-life of the
   first code against `lag_discriminating` is 15 ln 2 = 10.40 steps, tolerance 2.0 steps (slope
   0.033 per step). The no-later-view subset is one tenth of the set; here it is checked for its
   counts only, with the same `split_curve` that 5 and the later-view curve validate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from project5_symmetry.analysis import stage2_retention as s2
from project7_retention.analysis import side_retention as sr
from project7_retention.policies import RandomWalk
from project7_retention.pomdp import oracle

N_PATHS, T, SEED, QUOTA = 4000, 200, 20261118, 3000
TOL_CURVE, TOL_HALF = 0.10, {5.0: 0.75, 15.0: 2.0, 20.0: 2.5}


@pytest.fixture(scope='module')
def world():
    return sr.make_world()


@pytest.fixture(scope='module')
def tab(world):
    return sr.side_tables(world)


@pytest.fixture(scope='module')
def record(world):
    """Oracle record of N_PATHS random-walk paths, filtered 500 at a time (views of one batch:
    500 x 201 x 147 x 8 B = 118 MB)."""
    policy = RandomWalk()
    S, A = world.sample_paths(policy, N_PATHS, T, SEED)
    keep = {}
    for b, lo in enumerate(range(0, N_PATHS, 500)):
        sl = slice(lo, lo + 500)
        r = oracle.run(world, policy.p[:world.A], S[sl], world.observe(S[sl], A[sl], SEED, batch=b),
                       latents=['side'], ks=(1,))['side']
        part = dict(bound=r['bound'], post_ab=r['post'][..., :2], lag_discriminating=r['lag_discriminating'])
        if 'lag_moved_eps' in r:
            part['lag_moved'] = r['lag_moved']
        for k, v in part.items():
            keep.setdefault(k, []).append(v)
    return S, A, {k: np.concatenate(v) for k, v in keep.items()}


@pytest.fixture(scope='module')
def sets(world, tab, record):
    """clock -> the eligible set of side_retention.collect_side, without hidden states: same mask,
    same quota in path order, same fields, every clock's lag. x is the current input: the view,
    the speed bit of the action at the step and the heading one-hot. Built once per clock."""
    S, A, rec = record
    view = world.channels['vision'].mean().astype(np.float32)
    built = {}

    def get(clock):
        if clock not in rec:
            pytest.skip(f'the oracle result holds no {clock} (lag_moved needs lag_moved_eps)')
        if clock not in built:
            filled, parts = np.zeros(len(s2.BINS), int), {}
            for j in range(len(S)):
                s = S[j, :T]
                lags = {c: rec[c][j, :T].astype(int) for c in sr.CLOCKS if c in rec}
                bound, B = rec['bound'][j, :T], sr.ceiling(rec['post_ab'][j, :T])
                keep = sr.take(sr.eligible(tab, s, bound, lags[clock]), lags[clock], filled, QUOTA)
                f = sr.path_fields(tab, s, world.pose, bound, B, lags[clock], keep, j, lags)
                act = np.concatenate([(A[j] == 2)[:, None], np.eye(4)[world.pose[s, 2]]], 1).astype(np.float32)
                f['x'] = np.concatenate([view[s[keep]], act[keep]], 1)
                for k, v in f.items():
                    parts.setdefault(k, []).append(v)
            built[clock] = {k: np.concatenate(v, 0) for k, v in parts.items()}
        return built[clock]
    return get


def carrier(e, label, rng):
    """carry(p): one column that holds the label (as -1 or 1) with probability p and nothing
    otherwise, plus N(0, 0.05); stage2_retention.selftest's construction. sign = None: a random
    sign in place of the label (the same distribution, no information)."""
    def carry(p, sign=(2 * label - 1).astype(np.float32)):
        if sign is None:
            sign = rng.choice([-1.0, 1.0], len(label)).astype(np.float32)
        on = rng.random(len(label)) < p
        return (sign * on + rng.normal(0, 0.05, len(label))).astype(np.float32)[:, None]
    return carry


# ---------------------------------------------------------------- 1. tables
def test_side_tables_match_the_registry_and_stage2(world, tab):
    on = tab['label'] >= 0
    lat = world.latents['side']
    assert np.array_equal(tab['label'][on], lat.label[on]) and (lat.label[~on] == 2).all()
    # per copy: 36 room cells, 1 door, 6 arm cells, 1 junction cell, 4 headings each
    assert [int((tab['ctype'] == k).sum()) for k in range(4)] == [288, 8, 48, 8]
    assert (tab['ctype'][world.latents['room'].label < 2] == 0).all()
    cells = tab['loc'][on, 0] * sr.WIDTH + tab['loc'][on, 1]
    assert len(np.unique(cells)) == 44                        # one local cell per twin pair of cells
    assert np.array_equal(tab['loc'][on], tab['loc'][tab['twin'][on]])
    _, informative = s2.render_table('translation', 0.0)
    old = np.array([informative[(int(r), int(c), int(h))] for c, r, h in world.pose])
    assert np.array_equal(old[on], ~tab['silent'][on])        # the paper's silent rule on these cells
    assert 0 < tab['silent'].sum() < on.sum()
    label, loc = sr.label_fn(tab)(world.pose[:, :2])
    assert np.array_equal(label, tab['label']) and np.array_equal(loc, tab['loc'])


# ---------------------------------------------------------------- 2. eligibility and quota
def test_eligible_and_take(tab):
    room_a = np.flatnonzero((tab['ctype'] == 0) & (tab['label'] == 0) & tab['silent'])[0]
    arm_silent = np.flatnonzero((tab['ctype'] == 2) & tab['silent'])[0]
    loud = np.flatnonzero((tab['label'] >= 0) & ~tab['silent'])[0]
    link = np.flatnonzero(tab['label'] < 0)[0]
    S = np.array([room_a, room_a, arm_silent, loud, link, room_a, room_a, room_a])
    bound = np.array([1.0, 0.98, 0.99, 1.0, 1.0, 1.0, 1.0, 1.0])
    lag = np.array([3, 3, 3, 3, 3, -1, 3, 3])
    m = sr.eligible(tab, S, bound, lag)
    assert list(m) == [True, False, True, False, False, False, True, True]
    assert list(sr.eligible(tab, S, bound, lag, 'room')) == [True, False, False, False, False, False, True, True]
    filled = np.zeros(len(s2.BINS), int)
    assert list(sr.take(m, lag, filled, 3)) == [0, 2, 6]      # step order, the bin of lag 3 holds 3
    assert filled[3] == 3 and filled.sum() == 3
    lag2 = np.array([3, 3, 12, 3, 3, -1, 15, 400])
    assert list(sr.take(sr.eligible(tab, S, bound, lag2), lag2, filled, 3)) == [2, 6, 7]
    assert filled[11] == 2 and filled[16] == 1


# ---------------------------------------------------------------- 3. the estimator
@pytest.mark.parametrize('clock', sr.CLOCKS)
def test_known_decay_plateau_and_no_information(tab, sets, clock, tmp_path):
    e = sets(clock)
    label = tab['cell_label'][e['pos'][:, 0], e['pos'][:, 1]]
    assert set(np.unique(label)) == {0, 1} and e['lag'].min() >= 0 and e['bound'].min() >= sr.BOUND_MIN
    assert np.array_equal(e['lag'], e[clock])
    carry = carrier(e, label, np.random.default_rng(1))
    lag = e['lag'].astype(float)
    p_true = {'decay5': np.exp(-lag / 5.0), 'decay20': np.exp(-lag / 20.0), 'plateau': np.full(len(lag), 0.7),
              'none': np.zeros(len(lag))}
    codes = {name: (np.concatenate([e['x'], carry(p)], 1), s2.logit) for name, p in p_true.items()}
    rows, summ = sr.side_retention(e, tab, 0, codes, str(tmp_path / clock))
    print({k: summ[k] for k in summ if k.startswith(('half_lag', 'rho_tail', 'n_'))})
    for r in rows:
        print(r['lo'], r['hi'], r['n_scored'], {n: round(r[f'rho_{n}'], 3) for n in codes})

    assert s2.TAIL == 20 and s2.SIZE == 6                     # the patch is undone
    assert abs(summ['half_lag_decay5'] - 5 * np.log(2)) <= TOL_HALF[5.0]
    assert abs(summ['half_lag_decay20'] - 20 * np.log(2)) <= TOL_HALF[20.0]
    assert np.isinf(summ['half_lag_plateau'])
    assert np.isnan(summ['half_lag_none'])
    assert abs(summ['rho_tail_none']) <= 0.05 and abs(summ['rho_tail31_none']) <= 0.05
    big = [r for r in rows if r['n_scored'] >= 1000]
    assert len(big) >= 6
    for r in big:
        sel = (e['lag'] >= r['lo']) & (e['lag'] <= r['hi'])
        assert r['n_elig'] == sel.sum() == sum(r[f'n_elig_{c}'] for c in sr.CELL_TYPES)
        for name, p in p_true.items():
            assert abs(r[f'rho_{name}'] - p[sel].mean()) <= TOL_CURVE, (name, r['lo'], r[f'rho_{name}'], p[sel].mean())


# ---------------------------------------------------------------- 4. the restricted training
def test_predictions_trained_on_everything_equal_stage2():
    rng = np.random.default_rng(0)
    n = 900
    room, cells, tid = rng.integers(0, 2, n), rng.integers(0, 5, n), rng.integers(0, 40, n)
    X = (rng.normal(size=(n, 4)) + room[:, None] * np.array([1.0, 0.3, 0.0, 0.0])).astype(np.float32)
    codes = {'a': (X, s2.logit), 'b': (X[:, 2:], s2.logit)}
    eligible = rng.random(n) < 0.9
    ours = sr.predictions_trained_on(codes, room, cells, tid, eligible, np.ones(n, bool), 3)
    theirs = s2.path_predictions(codes, room, cells, tid, eligible, 3)
    assert all(np.array_equal(ours[k], theirs[k]) for k in codes)
    half = sr.predictions_trained_on(codes, room, cells, tid, eligible, cells < 2, 3)
    assert (half['a'][eligible] >= 0).all() and (half['a'][~eligible] == -1).all()
    assert not np.array_equal(half['a'], ours['a'])


def test_compare_records_treats_nan_as_equal_and_finds_a_change(tmp_path):
    a = dict(room_B=np.array([[0.5, np.nan], [1.0, np.nan]]), lag_moved=np.array([[1, -1], [3, 4]], np.int16))
    np.savez(tmp_path / 'a.npz', **a)
    np.savez(tmp_path / 'same.npz', **a)
    np.savez(tmp_path / 'lag.npz', **(a | dict(lag_moved=np.array([[1, -1], [3, 5]], np.int16))))
    np.savez(tmp_path / 'nan.npz', **(a | dict(room_B=np.array([[0.5, np.nan], [np.nan, np.nan]]))))
    np.savez(tmp_path / 'missing.npz', room_B=a['room_B'])
    assert sr.compare_records(tmp_path / 'a.npz', tmp_path / 'same.npz')['identical']
    assert sr.compare_records(tmp_path / 'a.npz', tmp_path / 'lag.npz')['differing'] == ['lag_moved']
    assert sr.compare_records(tmp_path / 'a.npz', tmp_path / 'nan.npz')['differing'] == ['room_B']
    assert sr.compare_records(tmp_path / 'a.npz', tmp_path / 'missing.npz')['differing'] == ['lag_moved']


# ---------------------------------------------------------------- 5. the cell-type split
def test_celltype_split_recovers_retention_by_cell_type(tab, sets, tmp_path):
    e = sets('lag_discriminating')
    label = tab['cell_label'][e['pos'][:, 0], e['pos'][:, 1]]
    carry = carrier(e, label, np.random.default_rng(2))
    lag, room = e['lag'].astype(float), e['ctype'] == 0
    p = np.where(room, np.exp(-lag / 20.0), np.exp(-lag / 5.0))
    shared = np.concatenate([e['x'], carry(p)], 1)
    # a code of its own on the door and arm: each column holds the label on its cells and a random
    # sign of the same distribution on the others. Only decoder 'room' has a known answer here:
    # it learns the room column, which holds nothing on the arm. Decoder 'all' is one linear
    # readout of both columns and is degraded by the random signs, so it is not asserted.
    col_room = np.where(room[:, None], carry(p), carry(p, None))
    col_arm = np.where(room[:, None], carry(p, None), carry(p))
    own = np.concatenate([e['x'], col_room, col_arm], 1)
    half = {}
    for name, X in (('shared', shared), ('own', own)):
        rows, (pred, lab, cells) = sr.celltype_split(e, tab, 0, X, str(tmp_path / 'ct'))
        assert np.array_equal(lab, label)
        for r in rows:
            sel = (e['ctype'] == sr.CELL_TYPES.index(r['ctype'])) & (e['lag'] >= r['lo']) & (e['lag'] <= r['hi'])
            assert r['n_elig'] == sel.sum() and r['reported'] == (r['n_scored'] >= sr.MIN_SPLIT)
            assert r['reported'] or np.isnan(r['rho'])            # the count rule
            known = name == 'shared' or (r['decoder'] == 'room' and r['ctype'] == 'room')
            if r['n_scored'] >= 1000 and known:
                assert abs(r['rho'] - p[sel].mean()) <= TOL_CURVE, (name, r)
        for decoder in ('all', 'room'):
            for ct in ('room', 'door', 'arm'):
                sub = [r for r in rows if r['decoder'] == decoder and r['ctype'] == ct]
                half[name, decoder, ct], last = sr.split_half(sub)
                print(name, decoder, ct, 'half', half[name, decoder, ct], 'last reported lag', last,
                      [(r['lo'], r['n_scored'], None if np.isnan(r['rho']) else round(r['rho'], 2)) for r in sub])
    for decoder in ('all', 'room'):
        assert abs(half['shared', decoder, 'room'] - 20 * np.log(2)) <= TOL_HALF[20.0], decoder
        assert abs(half['shared', decoder, 'arm'] - 5 * np.log(2)) <= TOL_HALF[5.0], decoder
    assert abs(half['own', 'room', 'room'] - 20 * np.log(2)) <= TOL_HALF[20.0]
    assert np.isnan(half['own', 'room', 'arm'])               # the room decoder reads nothing on the arm
    arm = [r for r in rows if r['decoder'] == 'room' and r['ctype'] == 'arm' and r['n_scored'] >= 1000]
    assert len(arm) >= 3 and all(abs(r['rho']) <= TOL_CURVE for r in arm)


# ---------------------------------------------------------------- 6. the two-clock split
def test_twoclock_split_tells_the_two_clocks_apart(tab, sets, tmp_path):
    e = sets('lag_moved')
    label = tab['cell_label'][e['pos'][:, 0], e['pos'][:, 1]]
    lm, ld = e['lag_moved'], e['lag_discriminating']
    assert (ld >= 1).all() and (ld <= lm).all() and 0 < (ld == lm).mean() < 1
    carry = carrier(e, label, np.random.default_rng(3))
    truth = {'discriminating': np.exp(-ld / 15.0), 'moved': np.exp(-lm / 15.0)}
    out = {}
    for name, p in truth.items():
        rows, _ = sr.twoclock_split(e, tab, 0, np.concatenate([e['x'], carry(p)], 1), str(tmp_path / 'tc'))
        t = pd.DataFrame(rows)
        table = t[t.kind == 'table']
        assert table.n_elig.sum() == len(lm) and len(table) == len(sr.TWO_BINS) ** 2
        assert (table.n_elig[table.lo > table.lm_hi] == 0).all()          # lag_discriminating <= lag_moved
        assert t.n_elig[t.kind == 'no_later_view'].sum() == (ld == lm).sum()
        assert t.n_elig[t.kind == 'later_view'].sum() == (ld != lm).sum()
        assert (t.reported == (t.n_scored >= sr.MIN_SPLIT)).all() and t.rho[~t.reported].isna().all()
        v = sr.clock_verdict(table.assign(seed=0), min_networks=1)
        print(name, v['verdict'], 'row', round(v['median_row_effect'], 3), 'column', round(v['median_column_effect'], 3))
        print(v['median'].round(2).to_string())
        later = [r for r in rows if r['kind'] == 'later_view']
        for r in later:
            sel = (ld != lm) & (ld >= r['lo']) & (ld <= r['hi'])
            if r['n_scored'] >= 1000:
                assert abs(r['rho'] - p[sel].mean()) <= TOL_CURVE, (name, r)
        out[name] = v['verdict'], sr.split_half(later)[0]
    assert out['discriminating'][0].startswith('refresh effect')
    assert out['moved'][0].startswith('not a refresh effect')
    assert abs(out['discriminating'][1] - 15 * np.log(2)) <= TOL_HALF[15.0]
    # against the wrong clock the curve falls sooner, or is below 0.5 from its first bin (NaN)
    assert np.isnan(out['moved'][1]) or out['moved'][1] < 15 * np.log(2) - 1.0
