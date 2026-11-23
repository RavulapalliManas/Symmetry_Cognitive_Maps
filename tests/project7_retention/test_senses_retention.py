"""Known-answer tests for the figure-4 estimator and statistics (project7_retention/analysis/senses_retention.py),
written before any Y3, Y3b, S2 or M6 network existed.

Estimator: a code that carries the class gives q near 1; a folded code (the alias group only) gives q near 0;
a code that carries the class on a fraction p of the steps gives q near p. Statistics: a known negative slope
is recovered with an interval below 0, a null gives an interval that holds 0, the pair concordance is +1 and -1
on ordered and reversed data, and the sense terms add nothing when the data depend on delay alone.
Plumbing: one real Y3 world end to end with an untrained network (the input check against the oracle runs).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from project7_retention.analysis import senses_retention as sr


def _codes(p, n_paths=400, steps=50, groups=40, K=4, noise=0.3, seed=0):
    """States drawn uniformly from (group, class); the code holds the group (a one-hot) on every step and the
    class (a one-hot of K units) on a fraction p of the steps. A first version spread the class over one unit per
    (group, class) state: a linear readout of the class then pools the noise of 40 units (SD 1.9 against a signal
    of 1) and recovered q = 0.17 at p = 1; it tested the noise, not the estimator."""
    rng = np.random.default_rng(seed)
    n = n_paths * steps
    group, label = rng.integers(groups, size=n), rng.integers(K, size=n)
    tid = np.repeat(np.arange(n_paths), steps)
    carry = rng.random(n) < p
    H = np.zeros((n, K + groups), np.float32)
    H[np.arange(n)[carry], label[carry]] = 1.0
    H[np.arange(n), K + group] = 1.0
    H += noise * rng.standard_normal(H.shape).astype(np.float32)
    X = np.zeros((n, groups), np.float32)                       # memoryless input: the group only
    X[np.arange(n), group] = 1.0
    X += noise * rng.standard_normal(X.shape).astype(np.float32)
    train = rng.random(n) < 0.5
    scored = ~train & (rng.random(n) < 0.6)
    return H, X, label, group, tid, train, scored


@pytest.mark.parametrize('p,lo,hi', [(1.0, 0.9, 1.05), (0.0, -0.06, 0.06), (0.5, 0.4, 0.6)])
def test_q_recovers_the_carried_fraction(p, lo, hi):
    H, X, label, group, tid, train, scored = _codes(p)
    pn = sr.heldout_predictions(H, label, group, tid, train, scored, 0)
    pm = sr.heldout_predictions(X, label, group, tid, train, scored, 0)
    s = sr.score(pn, pm, label, group, tid, scored, np.ones(len(label)), 0)
    assert s['n_scored'] >= sr.MIN_SCORED and abs(s['c'] - 0.25) < 1e-9 and s['B'] == 1.0
    assert lo <= s['q'] <= hi, s
    assert abs(s['F'] - 0.25) < 0.05                            # the folded input carries no class
    assert abs(s['rho'] - s['q']) < 0.05


def test_count_rule_and_gap():
    H, X, label, group, tid, train, scored = _codes(1.0, n_paths=40, steps=20)
    pn = sr.heldout_predictions(H, label, group, tid, train, scored, 0)
    s = sr.score(pn, pn, label, group, tid, scored, np.ones(len(label)), 0, min_scored=10 ** 6)
    assert np.isnan(s['q']) and np.isnan(s['rho'])
    s = sr.score(pn, pn, label, group, tid, scored, np.full(len(label), 0.255), 0)
    assert np.isnan(s['q'])                                     # B - c below MIN_GAP


def _df(slope, seeds=5, sd=0.03, seed=0, senses=('a', 'b', 'c', 'd')):
    rng = np.random.default_rng(seed)
    delays = np.array([0, 1, 3, 7, 15, 31, 2, 12])
    rows = []
    for s in range(seeds):
        for w, d in enumerate(delays):
            rows.append(dict(world=f'w{w}', sense=senses[w % len(senses)], seed=s, logd=np.log2(1 + d),
                             bound=rng.uniform(0.4, 0.9), q=0.9 + slope * np.log2(1 + d) + sd * rng.standard_normal()))
    return pd.DataFrame(rows)


def test_slope_effect_known_positive_and_null():
    e = sr.slope_effect(_df(-0.15))
    assert e['ci95'][1] < 0 and abs(e['slope'] + 0.15) < 0.02 and e['n_negative'] == 5
    n = sr.slope_effect(_df(0.0))
    assert n['ci95'][0] < 0 < n['ci95'][1]


def test_pair_tau_ordered_and_reversed():
    df = pd.DataFrame([dict(world=w, seed=s, q=v) for s in range(5) for w, v in (('a', 0.9), ('b', 0.5), ('c', 0.1))])
    pairs = (('a', 'b'), ('a', 'c'), ('b', 'c'))
    assert sr.pair_tau(df, pairs)['tau'] == 1.0 and sr.pair_tau(df, pairs)['n_positive'] == 5
    assert sr.pair_tau(df, tuple((b, a) for a, b in pairs))['tau'] == -1.0


def test_sense_terms_add_nothing_when_delay_alone_decides():
    out = sr.sense_and_information(_df(-0.15, sd=0.01))
    assert out['sense_p'] > 0.05
    assert out['resid_var_delay'] < out['resid_var_bound']


def test_real_world_end_to_end_untrained():
    train_world, world, latent, orc = sr.world_of('Y3', 'y3_floor_n1_r1')
    cores = {20: sr.untrained(train_world, 20)}
    arr, H = sr.collect(train_world, world, latent, 'Y3', cores, n_paths=100)
    assert arr['scored'].sum() > 0 and H[20].shape == (len(arr['label']), 500)
    assert set(np.unique(arr['label'][arr['scored_all']])) == {0, 1, 2, 3}
    out = sr.score_network(arr, H[20], 20)
    assert {'at_scored', 'all_steps'} <= set(out) and out['all_steps']['n_scored'] > 0


def test_scored_steps_are_the_oracle_onsets():
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import oracle
    from project7_retention.pomdp.calibrate import WALK
    _, world, latent, _ = sr.world_of('Y3', 'y3_wall_n1_r1')
    st, ac = world.sample_paths(RandomWalk(), 20, 200, 0)
    res = oracle.run(world, WALK, st, world.observe(st, ac, 0), latents=[latent], ks=(1,))
    m = sr.scored_mask('Y3', world, latent, res, st)
    on = oracle._onsets(res[latent], 1, sr.VALUE_EPS)[:, :sr.T_READ]
    assert np.array_equal(m, on) and 0 < m.sum() < (res[latent]['value'][1][:, :sr.T_READ] > sr.VALUE_EPS).sum()


def test_chance_is_one_over_K_when_groups_miss_classes():
    """Groups that hold only 3 of the 4 classes: a code with no class information scores near 1/4 (the K-way
    decoder cannot know which class is missing), so c must be 1/K and q of that code near 0."""
    H, X, label, group, tid, train, scored = _codes(0.0)
    keep = (label != (group % 4)) | (group % 2 == 0)             # odd groups miss one class, even groups are complete
    sel = np.flatnonzero(keep)
    H, X, label, group, tid, train, scored = H[sel], X[sel], label[sel], group[sel], tid[sel], train[sel], scored[sel]
    pn = sr.heldout_predictions(H, label, group, tid, train, scored, 0)
    s = sr.score(pn, pn, label, group, tid, scored, np.full(len(label), 1.0), 0, K=4)
    assert s['c'] == 0.25 and abs(s['q']) < 0.06 and s['n_scored'] >= sr.MIN_SCORED, s
    loose = sr.score(pn, pn, label, group, tid, scored, np.full(len(label), 1.0), 0)      # every group, c = 1/4
    assert loose['q'] > 0.03                                    # the bias the restriction removes


def test_seed_filter_rejects_missing_and_keeps_requested(tmp_path):
    import json as _json
    import types
    for seed in (20, 25):
        d = tmp_path / 'runs' / 'X' / 'h' / f'seed_{seed}'
        d.mkdir(parents=True)
        (d / 'config.json').write_text(_json.dumps(dict(spec_hash='abc', seed=seed)))
        (d / 'ckpt_final.pt').write_bytes(b'')
    found = sr.find_checkpoints([tmp_path / 'runs'], 'abc')
    assert set(found) == {20, 25}
    assert set(sr.find_checkpoints([tmp_path / 'runs'], 'other')) == set()
    assert set(sr.select_seeds(found, [25])) == {25} and sr.select_seeds(found, []) == found
    with pytest.raises(SystemExit):
        sr.select_seeds(found, [25, 26])
