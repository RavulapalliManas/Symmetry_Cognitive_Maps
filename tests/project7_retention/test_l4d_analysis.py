"""Ground truth for analysis/l4d_analysis.py (L4d.json tests T1-T3, claim, failure), on synthetic data.

Positive world: over-folding falls by 0.1 per decade of store with seed noise, and Delta is 0.03 at 1,000 paths,
0.015 at 10,000 and 0 at 100,000: T1, T2 and T3 pass and the failure rule does not fire. Negative world: flat
over-folding and Delta 0 plus noise: all three fail and the failure rule fires. Claim: rooms plus 2 of 3 contrast
worlds passing is supported; rooms plus 1 is not; contrast alone without rooms is not. Collection: score files at
the wrong count or the wrong step are ignored, the held-out loss is read at 320,000 updates, and arms come from
config.json (the L4 online network is the online folded arm; the A7 pilot is never selected).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from project7_retention.analysis import l4d_analysis as D


def world_rows(world, positive, rng, slope_sd=0.0):
    rows = []
    for s in range(20, 25):
        b = rng.normal(0, 0.02)
        bs = rng.normal(0, slope_sd)                                  # seed-specific slope (random slope)
        for n in D.STORES:
            lx = np.log10(n)
            for w in (0, 1):
                of = (0.6 - (0.1 + bs) * (lx - 3) if positive else 0.4 + bs * (lx - 3)) + b + rng.normal(0, 0.01)
                d = {1000: 0.03, 10000: 0.015, 100000: 0.0}[n] if positive else 0.0
                hl = 0.05 + rng.normal(0, 0.0005) + (d + rng.normal(0, 0.002) if w == 1 else 0)
                rows.append(dict(arm=f'store{n}_w{w}', world=world, seed=s, store=n, weight=w,
                                 over_folding_secondary=of if w == 0 else of - 0.2, heldout_loss=hl))
        for w in (0, 1):
            rows.append(dict(arm=f'online_w{w}', world=world, seed=s, store=np.nan, weight=w,
                             over_folding_secondary=0.3, heldout_loss=0.05))
    return rows


def frame(passing, rng, slope_sd=0.0):
    return pd.DataFrame([r for w in D.WORLDS for r in world_rows(w, w in passing, rng, slope_sd)])


def test_positive_world_passes_and_negative_fails():
    rep = D.evaluate(frame({'rooms_translation'}, np.random.default_rng(0)))
    pos, neg = rep['worlds']['rooms_translation'], rep['worlds']['contrast_corrected_c5']
    assert pos['T1']['secondary']['passed'] and pos['T2']['passed'] and pos['T3']['passed'] and pos['all_pass']
    assert pos['T1']['secondary']['slope'] == pytest.approx(-0.1, abs=0.02)
    assert not pos['failure']['fails']
    assert not neg['T1']['secondary']['passed'] and not neg['T2']['passed'] and not neg['T3']['passed']
    assert neg['failure']['fails'] and neg['failure']['computable']
    assert pos['online']['delta'] == []                          # L4d_amendment2: no online Delta without the post hoc file
    df = frame({'rooms_translation'}, np.random.default_rng(0))
    ph = dict(rows=[dict(world=r.world, seed=int(r.seed), arm=r.arm, mean=0.05 + 0.01 * r.weight, sd=0.001,
                         logged=0.06, heldout_stream_loss=0.06, logged_minus_mean=0.0)
                    for r in df[df.store.isna()].itertuples()])
    on = D.evaluate(df, ph)['worlds']['rooms_translation']['online']
    assert len(on['delta']) == 5 and all(d['delta'] == pytest.approx(0.01) for d in on['delta'])


@pytest.mark.parametrize('passing, supported', [
    ({'rooms_translation', 'contrast_corrected_c5', 'contrast_corrected_c40'}, True),
    ({'rooms_translation', 'contrast_corrected_c144'}, False),
    ({'contrast_corrected_c5', 'contrast_corrected_c40', 'contrast_corrected_c144'}, False)])
def test_claim_aggregation(passing, supported):
    rep = D.evaluate(frame(passing, np.random.default_rng(1)))
    assert rep['claim']['supported'] is supported


def test_too_few_seeds_is_not_computable():
    df = frame({'rooms_translation'}, np.random.default_rng(2))
    df = df[df.seed == 20]
    r = D.evaluate(df)['worlds']['rooms_translation']
    assert r['T2']['status'] == 'not computable' and not r['T2']['passed']
    assert r['T1']['secondary']['status'] == 'not computable'


def test_select_and_collect(tmp_path):
    from project7_retention.analysis import retention_l4 as L

    def run(mirror, exp, ch, seed, world, **kw):
        d = tmp_path / mirror / 'runs' / exp / ch / f'seed_{seed:02d}'
        d.mkdir(parents=True)
        c = dict(world=world, seed=seed, n_steps=320000, config_hash=ch, room_weight=0.0, source='online') | kw
        (d / 'config.json').write_text(json.dumps(c))
        (d / 'ckpt_final.pt').write_bytes(b'')
        (d / 'training_log.json').write_text(json.dumps(dict(heldout_steps=[0, 320000], heldout_loss=[0.2, 0.04 + seed / 1e4])))
        return d
    a = run('gpu_mirror_1', 'L4', 'aa', 20, 'contrast_corrected_c5')                                      # online folded
    b = run('gpu_mirror_2', 'L4d', 'bb', 20, 'contrast_corrected_c5', source='fixed', store=dict(paths=1000))
    run('gpu_mirror_2', 'L4d', 'cc', 20, 'contrast_corrected_c5', source='fixed', store=dict(paths=1000), room_weight=1.0)
    run('gpu_mirror_1', 'L4_pilot', 'dd', 25, 'contrast_corrected_c5')                                   # never
    run('gpu_mirror_1', 'L4', 'ee', 21, 'arena_s4_hd_full')                                              # not an L4d world
    arms = D.select(tmp_path, (20, 21, 22, 23, 24, 25))
    assert sorted(arms) == ['online_w0', 'store1000_w0', 'store1000_w1']
    assert D.heldout_final(a) == pytest.approx(0.042)
    plan = {('contrast_corrected_c5', 'derived_m4', 'single'): 30000}
    root = tmp_path / 'out'
    for arm, run_dir, n, step, rho in (('store1000_w0', b, 30000, 320000, 0.7), ('store1000_w0', b, 10000, 320000, 0.1),
                                       ('online_w0', a, 30000, 84638, 0.5)):
        f = root / arm / f'n{n}' / f'score_contrast_corrected_c5_s20_{step}.json'
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(dict(world='contrast_corrected_c5', seed=20, step=step, n_paths=n,
                                     checkpoint=str(run_dir / 'ckpt_final.pt'), sets={'derived_m4': dict(rho4=rho, n4=250)})))
    df = D.collect(root, plan)
    assert len(df) == 1 and df.iloc[0]['over_folding_secondary'] == pytest.approx(0.3) and df.iloc[0]['store'] == 1000
    assert L.HELDOUT_PATHS == 10000


def test_t1_registered_random_slope_and_its_fallback(monkeypatch):
    """The registered random-slope model converges and is used with seed-specific slopes (sd 0.03) and with one
    shared slope; it recovers the slope of -0.1 and passes, and the flat world fails. When the random-slope fit
    does not converge, the random-intercept fallback is used and reported."""
    for sd in (0.03, 0.0):
        rep = D.evaluate(frame({'rooms_translation'}, np.random.default_rng(3), slope_sd=sd))
        pos, neg = rep['worlds']['rooms_translation']['T1']['secondary'], rep['worlds']['contrast_corrected_c5']['T1']['secondary']
        assert pos['model_used'] == 'random slope' and pos['passed'] and pos['slope'] == pytest.approx(-0.1, abs=0.03)
        assert not neg['passed']
    real = D._fit

    class NotConverged:
        converged = False
        params = {'lx': 0.0}
        bse = {'lx': 1.0}
        cov_re = np.zeros((2, 2))
    monkeypatch.setattr(D, '_fit', lambda d, y, re: NotConverged() if re == '~lx' else real(d, y, re))
    pos = D.evaluate(frame({'rooms_translation'}, np.random.default_rng(3)))['worlds']['rooms_translation']['T1']['secondary']
    assert pos['model_used'] == 'random intercept' and pos['fallback'] and pos['passed']


def test_every_fit_records_each_optimizer():
    """L4d_amendment2: every T1 and T3 fit reports which optimizer converged, and the slope of each optimizer that
    converged; the estimate is the first that converged in the order BFGS, L-BFGS, Powell, Nelder-Mead."""
    rep = D.evaluate(frame({'rooms_translation'}, np.random.default_rng(3), slope_sd=0.03))
    for r in (rep['worlds']['rooms_translation']['T1']['secondary'], rep['worlds']['rooms_translation']['T3']):
        recs = [x for v in r['optimizers'].values() for x in v]
        assert [x['optimizer'] for x in recs][:4] == list(D.OPTIMIZERS)
        conv = [x for x in r['optimizers'][r['model_used']] if x['converged']]
        assert conv and r['optimizer_used'] == conv[0]['optimizer'] and r['slope'] == pytest.approx(conv[0]['slope'])
        assert all(np.isfinite(x['slope']) for x in conv)


def test_online_delta_uses_posthoc_means_of_both_arms():
    """L4d_amendment2: the online Delta is the post hoc mean of the forced arm minus that of the folded arm (never a
    logged value, never one side post hoc and the other logged); the store arms keep their logged losses; without a
    post hoc file there is no online Delta. Calibration rows are reported next to it."""
    df = frame({'rooms_translation'}, np.random.default_rng(4))
    w = 'rooms_translation'
    ph = dict(rows=[dict(arm='online_w0', world=w, seed=s, mean=0.050) for s in range(20, 25)] +
                   [dict(arm='online_w1', world=w, seed=s, mean=0.053, logged=0.051, heldout_stream_loss=0.0531, sd=0.0004,
                         logged_minus_mean=-0.002) for s in range(20, 25)])
    with_ph, without = D.evaluate(df, ph)['worlds'][w], D.evaluate(df)['worlds'][w]
    assert [round(r['delta'], 6) for r in with_ph['online']['delta']] == [0.003] * 5
    assert without['online']['delta'] == [] and without['T2'] == with_ph['T2'] and without['T3']['slope'] == with_ph['T3']['slope']
    assert len(with_ph['calibration']) == 5 and with_ph['calibration'][0]['logged'] == 0.051
    df2 = df.copy()
    df2.loc[df2.store.isna(), 'heldout_loss'] = 9.9      # a logged online value is never used
    assert [round(r['delta'], 6) for r in D.evaluate(df2, ph)['worlds'][w]['online']['delta']] == [0.003] * 5


def test_select_finds_the_nested_cohort_layout(tmp_path):
    """Cohort A's L4d runs sit in runs/cohortA/L4d/<hash>/seed_NN and its L4 networks in runs/cohortA/L4/...;
    both are found, and seeds keep the cohorts apart."""
    def run(rel, seed, **kw):
        d = tmp_path / 'gpu_mirror_7' / rel / f'seed_{seed:02d}'
        d.mkdir(parents=True)
        c = dict(world='rooms_translation', seed=seed, n_steps=320000, config_hash='h', room_weight=0.0, source='online') | kw
        (d / 'config.json').write_text(json.dumps(c))
        (d / 'ckpt_final.pt').write_bytes(b'')
    run('runs/cohortA/L4_v2/L4/h', 26)                                  # the trainer's layout: cohortA/<group>/<experiment>
    run('runs/cohortA/L4d/L4d/g', 26, source='fixed', store=dict(paths=10000), room_weight=1.0)
    run('runs/L4d/g', 21, source='fixed', store=dict(paths=10000), room_weight=1.0)
    assert sorted(D.select(tmp_path, (25, 26, 27, 28, 29))) == ['online_w0', 'store10000_w1']
    assert sorted(D.select(tmp_path, (20, 21, 22, 23, 24))) == ['store10000_w1']


def test_l4d_cohort_seed_rule(tmp_path):
    """L4d cohort A: the contrast worlds (both arms, and their online folded L4 networks) take seeds 26-30, so a seed-25
    contrast run is rejected; rooms_translation takes 25-29."""
    def run(world, seed, **kw):
        d = tmp_path / 'gpu_mirror_7' / 'runs' / 'cohortA' / 'L4d' / 'L4d' / f'{world[-3:]}{seed}' / f'seed_{seed:02d}'
        d.mkdir(parents=True)
        c = dict(world=world, seed=seed, n_steps=320000, config_hash='h', room_weight=1.0, source='fixed', store=dict(paths=1000)) | kw
        (d / 'config.json').write_text(json.dumps(c))
        (d / 'ckpt_final.pt').write_bytes(b'')
    run('contrast_corrected_c40', 25)
    run('contrast_corrected_c40', 30)
    run('rooms_translation', 25)
    run('rooms_translation', 30)
    got = sorted((w, s) for v in D.select(tmp_path, D.seeds_arg('cohortA')).values() for w, s, _, _ in v)
    assert got == [('contrast_corrected_c40', 30), ('rooms_translation', 25)]
