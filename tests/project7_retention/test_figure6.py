"""Known-answer tests for figure 6 (analysis/figure6.py): the interval statistics, and the network-side
statistics fed with the Bayesian posterior in place of hidden states, which must reproduce the model-side values
of twins.py exactly."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from project7_retention.analysis import figure6 as f6
from project7_retention.analysis import twins
from project7_retention.policies import RandomWalk
from project7_retention.pomdp import layouts, oracle
from project7_retention.pomdp.calibrate import WALK


def test_t_ci_known_answer():
    c = f6.t_ci([1.0, 2.0, 3.0])
    h = stats.t.ppf(0.975, 2) / np.sqrt(3)
    assert c['mean'] == 2.0 and c['lo'] == pytest.approx(2 - h) and c['hi'] == pytest.approx(2 + h) and c['n'] == 3
    p = f6.paired({0: 3.0, 1: 5.0, 2: 4.0, 7: 9.0}, {0: 1.0, 1: 2.0, 2: 2.0})
    assert p['seeds'] == [0, 1, 2] and p['mean'] == pytest.approx(7 / 3)


def test_rho_boot_positive_and_null():
    rng = np.random.default_rng(0)
    x = [0, 1, 5, 10, 20]
    pos = f6.rho_boot(x, [list(v + 0.01 * rng.standard_normal(5)) for v in (0.1, 0.2, 0.3, 0.4, 0.5)], n_boot=500)
    assert pos['rho'] == pytest.approx(1.0) and pos['lo'] > 0.5
    # null calibration: equal world means, seed noise only; the interval should exclude 0 in about 5% of draws
    # (measured 0.025 and 0.065 at 200 draws, 2026-11-20); the bound here allows sampling error at 80 draws
    excl = [(lambda b: b['lo'] > 0 or b['hi'] < 0)(f6.rho_boot(x, [list(rng.standard_normal(5)) for _ in x],
                                                                 n_boot=200, seed=r)) for r in range(80)]
    assert np.mean(excl) <= 0.15
    assert pos['perm_p_one_sided_positive'] == pytest.approx(1 / 120)


def test_a1_network_side_equals_model_side_on_the_posterior():
    test = layouts.make_morph_track('imaging')
    w = layouts.make_morph_track('rare')
    st, ac = test.sample_paths(RandomWalk(), 12, 600, 2)
    obs = test.observe(st, ac, 2)
    post = oracle.run(w, WALK, st, obs, latents=['morph'], ks=(1,))['morph']['post']
    V, lev, signed = f6.a1_trial_vectors(test, st, [(0, st, post.astype(np.float32))])
    assert not signed
    nd, nt = test.params['dark_bins'], test.params['track_bins']
    for q, (i, s0, s1) in enumerate(twins._trials(test, st)):          # twins.run_a1's Bayes trial vector
        b = test.latents['position'].label[st[i, s0:s1 + 1]]
        ref = np.stack([post[i, s0:s1 + 1][b == nd + x].mean(0) for x in range(nt)])
        assert np.abs(V[q] - ref).max() < 1e-6
        assert lev[q] == test.latents['shared'].label[st[i, s0]]


def test_a2_network_side_equals_model_side_on_the_posterior():
    w = layouts.make('compartments', hd='full')
    st, ac = w.sample_paths(RandomWalk(), 10, 400, 4)
    res = oracle.run(w, WALK, st, w.observe(st, ac, 4), latents=['position'], ks=(1,))
    post = res['position']['post']
    rate, cnt, signed = f6.a2_network_rates(w, [(0, st, post.astype(np.float32))])
    count, bayes, sr, eig, _ = twins.model_rates(w, st, post)
    assert not signed and np.array_equal(cnt, count) and np.abs(rate - bayes).max() < 1e-5
    m = f6.a2_measures(w, 'compartment', rate, dict(bayes=bayes, sr_rows=sr))
    bins = twins.aligned_bins(w, 'compartment')
    ref = twins.repetition_index(np.stack([bayes[bins[k]][:, bins.ravel()].T for k in range(4)], 1))['ordered']
    assert m['repetition'] == pytest.approx(ref, abs=1e-6)
    assert m['rsa']['bayes'] == pytest.approx(1.0, abs=1e-3)      # float32 rounding moves rank ties


def test_split_parts_and_untrained_network_runs():
    h = np.array([[[-1.0, 2.0]]])
    assert f6.split_parts(h, True).tolist() == [[[0.0, 2.0, 1.0, 0.0]]]
    w = layouts.make('compartments', hd='full')
    core = f6.untrained_core(w, 0)
    st, ac = w.sample_paths(RandomWalk(), 3, 60, 0)
    (lo, sb, hb), = list(f6.hidden_batches(core, w, st, ac, batch=3))
    assert hb.shape[0] == 3 and hb.shape[2] == 500 and sb.shape == hb.shape[:2]


def _rows():
    """Synthetic networks with a planted learning effect: repetition falls by 0.5 where the payoff is immediate
    (morph tracks, identity odour) and by 0.05 where it is delayed; radial_full separates (0.3)."""
    rng = np.random.default_rng(5)
    rows = []
    final_rep = dict(compartments_full=0.85, compartments_const=0.86, radial_full=0.3, radial_const=0.9,
                     odour_identity=0.4, odour_shared=0.85)
    for s in range(5):
        e = 0.005 * rng.standard_normal()
        for tag, sf in (('morph_rare', 0.1), ('morph_frequent', 0.2)):
            for step, rep, f in (('0', 0.6, 0.3), ('final', 0.1, sf)):
                rows.append(dict(experiment='A1', tag=tag, seed=s, step=step, measures=dict(
                    sf025=f + e, repetition=rep + e, distance=dict(sr_rows=0.3, bayes_own=0.2 if step == '0' else 0.05,
                                                                    bayes_other=0.1))))
        for tag, rep in final_rep.items():
            rows.append(dict(experiment='A2', tag=tag, seed=s, step='0', measures=dict(repetition=0.9 + e)))
            rows.append(dict(experiment='A2', tag=tag, seed=s, step='final', measures=dict(repetition=rep + e)))
    return rows


def test_contrasts_and_learned_split_known_answer():
    rows = _rows()
    ct, c0 = f6.contrasts(rows, 'final'), f6.contrasts(rows, '0')
    learn = lambda k: np.mean([ct[k][s] - c0[k][s] for s in ct[k]])
    assert learn('E1_A1_prior_sf025_frequent_minus_rare') == pytest.approx(0.1)
    assert learn('E3_A2_parallel_minus_radial_random_walk') == pytest.approx(0.55)
    assert learn('E6_A2_odour_shared_minus_identity_random_walk') == pytest.approx(0.45)
    assert learn('E2_A1_rare_D_sr_minus_D_bayes') == pytest.approx(0.15)
    a1 = dict(priors={p: dict(oracle_training_paths=dict(morph=dict(delay=dict(discriminating=dict(median=0.0)))))
                      for p in ('rare', 'frequent')})
    delays = dict(compartments_full=5.0, compartments_const=5.0, odour_identity=1.0, odour_shared=5.0)
    tw = {t: dict(oracle=dict(delay=dict(discriminating=dict(median=d))),
                  models={m: dict(repetition=dict(ordered=0.0)) for m in ('bayes', 'sr_rows', 'sr_eig')})
          for t, d in delays.items()}
    mrep = {p: dict(bayes=0.1, sr_rows=0.1, sr_eig=0.6) for p in ('rare', 'frequent')}
    axis = f6.a5_axis(rows, a1, tw, mrep, 'final', '0')
    split = {a['world']: np.mean(list(a['split'].values())) for a in axis}
    assert split['morph_rare'] == pytest.approx(0.5) and split['compartments_full'] == pytest.approx(0.05)
    r = f6.rho_boot([a['delay'] for a in axis], [list(a['split'].values()) for a in axis], n_boot=300)
    # six worlds with tied delays (0, 0, 1, 5, 5, 5): the smallest attainable exact permutation p is 36 / 720
    assert r['rho'] < -0.7 and r['hi'] < 0 and r['perm_p_one_sided_negative'] == pytest.approx(0.05)


def test_collect_on_a_fake_mirror(tmp_path, monkeypatch):
    """A run directory in the trainer's layout (config.json, ckpt_final.pt, ckpt_0.pt) is found, matched to its
    entry by spec_hash and policy, and measured at both checkpoints; a second pass writes nothing."""
    import json as js
    import torch
    from project7_retention.training import bridge
    world, _ = f6.world_of('A2', 'compartments_full')
    core = f6.untrained_core(world, 3)
    lay = bridge.layout(world)
    d = tmp_path / 'mirror' / 'runs' / 'A2' / 'abc' / 'seed_3'
    d.mkdir(parents=True)
    for step in ('final', '0'):
        torch.save({'model': core.state_dict()}, d / f'ckpt_{step}.pt')
    (d / 'config.json').write_text(js.dumps(dict(spec_hash=world.spec_hash(), seed=3, k=5, hidden=500,
                                                 layout=dict(obs=[dict(width=lay.obs_dim)], act=[dict(width=lay.act_dim)]))))
    monkeypatch.setattr(f6, 'N_PATHS', 6)
    monkeypatch.setattr(f6, 'held_out_paths', lambda w, policy='random_walk', n=6, T=300:
                        w.sample_paths(RandomWalk(), 6, 300, 0))
    models = tmp_path / 'models'
    models.mkdir()
    st, ac = world.sample_paths(RandomWalk(), 6, 300, 0)
    res = oracle.run(world, WALK, st, world.observe(st, ac, 0), latents=['position'], ks=(1,))
    count, b, s_, e, _ = twins.model_rates(world, st, res['position']['post'])
    np.savez_compressed(models / 'a2_rates_compartments_full.npz', bayes=b, sr_rows=s_, sr_eig=e, count=count,
                        spec_hash=world.spec_hash())
    out = tmp_path / 'net'
    out.mkdir()
    w1 = f6.collect([tmp_path / 'mirror'], out, models, tmp_path)
    assert sorted(p.split('/')[-1] for p in w1) == ['A2_compartments_full_seed3_0.json', 'A2_compartments_full_seed3_final.json']
    r0, r1 = (js.load(open(out / f'A2_compartments_full_seed3_{s}.json')) for s in ('0', 'final'))
    assert r0['measures']['repetition'] == r1['measures']['repetition']          # same weights, same paths
    assert f6.collect([tmp_path / 'mirror'], out, models, tmp_path) == []
