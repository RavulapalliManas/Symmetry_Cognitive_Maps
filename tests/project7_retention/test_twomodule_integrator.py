"""Path integrator and yoked control of test 3 (project7_retention/twomodule/integrator.py)."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from project7_retention.training import bridge
from project7_retention.training import train as tr
from project7_retention.twomodule import integrator as ig

M6 = ig.PREDICTIONS


@pytest.fixture(scope='module')
def worlds():
    return bridge.worlds_from_predictions(M6, ['matched_junction', 'matched_none'])


def test_displacement_is_exact_in_the_junction_world(worlds):
    """No randomised destination: D_t equals the true displacement cell(s_t) - cell(s_0) on every step."""
    w = worlds['matched_junction']
    st, ac = bridge.paths(w, 200, 200, (12345,))
    D = ig.displacement(w, st, ac)
    true = w.pose[st[:, :200], :2] - w.pose[st[:, :1], :2]
    assert np.array_equal(D, true)
    assert np.abs(D).max() > 5                                   # the paths move


def test_displacement_skips_the_room_jump(worlds):
    """Randomised destination: D_t differs from the true displacement only by whole room translations, and does
    on some paths (the jump is not self-motion)."""
    w = worlds['matched_none']
    room = w.latents['room'].label
    rows = {k: w.pose[room == k, 1].min() for k in (0, 1)}
    delta = rows[1] - rows[0]
    st, ac = bridge.paths(w, 400, 400, (12345,))
    D = ig.displacement(w, st, ac)
    err = w.pose[st[:, :400], :2] - w.pose[st[:, :1], :2] - D
    assert (err[..., 0] == 0).all() and (err[..., 1] % delta == 0).all()
    assert (err[..., 1] != 0).any() and (err[..., 1] == 0).any()


def test_increments_known_answers(worlds):
    w = worlds['matched_junction']
    nxt = w.deterministic_next()
    cell = w.pose[:, :2]
    free = next(s for s in range(w.N) if (cell[nxt[2, s]] != cell[s]).any())
    wall = next(s for s in range(w.N) if (cell[nxt[2, s]] == cell[s]).all())
    st = np.array([[free, nxt[2, free]], [wall, nxt[2, wall]], [free, nxt[0, free]]])
    inc = ig.increments(w, st, np.array([[2], [2], [0]]))
    assert np.array_equal(inc[0, 0], ig.STEP[w.pose[free, 2]]) and np.array_equal(inc[0, 0], cell[nxt[2, free]] - cell[free])
    assert not inc[1].any() and not inc[2].any()                 # blocked forward, turn


def test_yoked_columns_come_from_another_path(worlds):
    w = worlds['matched_junction']
    st, ac = bridge.paths(w, 8, 50, (7,))
    D = ig.displacement(w, st, ac)
    s = ig.scale_of(w)
    own, yok = ig.columns(D, 'integrator', s), ig.columns(D, 'yoked', s)
    assert np.array_equal(yok[:-1], own[1:]) and np.array_equal(yok[-1], own[0])
    assert ig.columns(D, 'none', s) is None and s == 67.0


def test_batches_equal_online_batch_and_differ_only_in_columns(worlds):
    w = worlds['matched_none']
    lay = bridge.layout(w)
    ref = bridge.online_batch(w, lay, 8, 200, 21, 3)
    none, = ig.batch(w, lay, 8, 200, 21, 3, ('none',), ig.scale_of(w))
    for k in ('u8', 'act', 'label'):
        assert np.array_equal(ref[k], none[k]), k
    integ, yok = ig.batch(w, lay, 8, 200, 21, 3, ig.ARMS, ig.scale_of(w))
    assert np.array_equal(integ['u8'], ref['u8']) and np.array_equal(integ['act'][..., :5], ref['act'])
    assert np.array_equal(yok['act'][..., :5], ref['act']) and not np.array_equal(integ['act'][..., 5:], yok['act'][..., 5:])


def _train_args(out, arms, seeds='3-4', extra=()):
    return ig.parser().parse_args(['train', '--world', 'matched_none', '--seeds', seeds, '--arms', *arms,
                                   '--n-steps', '6', '--log-ckpts', '0', '--keep-ckpts', '0', '--workers', '0',
                                   '--threads', '4', '--log-every', '1', '--out', str(out), *extra])


def test_arm_none_equals_train_py(tmp_path):
    tr.train(tr.parser().parse_args(['--nets', 'matched_none:3-4', '--predictions', M6, '--n-steps', '6',
                                     '--log-ckpts', '0', '--keep-ckpts', '0', '--workers', '0', '--threads', '4',
                                     '--out', str(tmp_path / 'a')]))
    outs, _ = ig.train(_train_args(tmp_path / 'b', ['none']))
    for o in outs:
        ref = next((tmp_path / 'a').glob(f'*/{o.name}'))
        assert ref.parent.name == o.parent.name                  # the same config hash as train.py
        ca, cb = (torch.load(d / 'ckpt_final.pt', weights_only=False) for d in (ref, o))
        assert all(torch.equal(ca['model'][k], cb['model'][k]) for k in ca['model']), o


def test_arms_share_initial_weights_and_resume_is_exact(tmp_path, monkeypatch):
    outs, _ = ig.train(_train_args(tmp_path / 'a', list(ig.ARMS), '3-3'))
    (i_dir, y_dir) = outs
    c0 = [torch.load(d / 'ckpt_0.pt', weights_only=False)['model'] for d in outs]
    assert all(torch.equal(c0[0][k], c0[1][k]) for k in c0[0])
    cf = [torch.load(d / 'ckpt_final.pt', weights_only=False)['model'] for d in outs]
    assert not torch.equal(cf[0]['W_in'], cf[1]['W_in'])
    cfg = json.loads((i_dir / 'config.json').read_text())
    assert cfg['integrator']['arm'] == 'integrator' and i_dir.parent != y_dir.parent
    real = ig.Source.get

    def stop(self, b, device):
        if b == 5:
            raise KeyboardInterrupt
        return real(self, b, device)
    monkeypatch.setattr(ig.Source, 'get', stop)
    with pytest.raises(KeyboardInterrupt):
        ig.train(_train_args(tmp_path / 'b', list(ig.ARMS), '3-3', ['--state-every', '3']))
    monkeypatch.setattr(ig.Source, 'get', real)
    outs_b, _ = ig.train(_train_args(tmp_path / 'b', list(ig.ARMS), '3-3', ['--state-every', '3', '--resume']))
    for da, db in zip(outs, outs_b):
        ca, cb = (torch.load(d / 'ckpt_final.pt', weights_only=False)['model'] for d in (da, db))
        assert all(torch.equal(ca[k], cb[k]) for k in ca)


def test_measure_and_summary_run(tmp_path, monkeypatch):
    from project7_retention.analysis import carpenter_twin as ct
    monkeypatch.setattr(ct, 'N_PATHS', 50)
    outs, _ = ig.train(_train_args(tmp_path / 'r', list(ig.ARMS), '3-3'))
    ig.measure(ig.parser().parse_args(['measure', '--runs', *map(str, outs), '--out', str(tmp_path / 'm'),
                                       '--tag', 't']))
    rows = [json.loads(l) for l in open(tmp_path / 'm' / 't.jsonl')]
    assert {(r['arm'], str(r['step'])) for r in rows} == {(a, s) for a in ig.ARMS for s in ('0', 'final')}
    assert all(np.isfinite(r['median_r_active']) for r in rows)
    assert all('room_decode_acc' in r and 'room_decode_chance' in r for r in rows)
    ig.summary(ig.parser().parse_args(['summary', '--out', str(tmp_path / 'm')]))
    s = json.loads((tmp_path / 'm' / 'summary.json').read_text())
    assert s['matched_none']['n'] == 1


def test_sign_test_and_bootstrap():
    assert ig.sign_test_p(10, 10) == 1 / 1024 and ig.sign_test_p(9, 10) == 11 / 1024
    assert ig.sign_test_p(8, 10) > 0.05 and ig.sign_test_p(0, 10) == 1.0
    lo, hi = ig.bootstrap_median_ci(np.arange(1.0, 11.0))
    assert lo < 5.5 < hi


def test_integrator_is_a_function_of_the_inputs(worlds):
    """The gate's first part: speed bit = forward, and moved-or-blocked is fixed by (view, heading)."""
    import collections
    for w in worlds.values():
        assert list(w.action_channels['speed'].sample(np.arange(4)[None], np.random.default_rng(0))[0]) == [0, 0, 1, 0]
        u8, cell, F = bridge._u8_table(w), w.pose[:, :2], w.transition[2]
        grp = collections.defaultdict(set)
        for s in range(w.N):
            for j in F.indices[F.indptr[s]:F.indptr[s + 1]]:
                grp[(u8[s].tobytes(), int(w.pose[s, 2]))].add(bool((cell[j] != cell[s]).any()))
        assert all(len(v) == 1 for v in grp.values())


def test_absolute_reading(worlds, tmp_path):
    """Absolute reading: the true cell in the junction world; off by whole room translations after a randomised
    destination; a config records the reading and a run trains."""
    w = worlds['matched_junction']
    st, ac = bridge.paths(w, 100, 200, (99,))
    assert np.array_equal(ig.reading(w, st, ac, 'absolute'), w.pose[st[:, :200], :2])
    assert np.array_equal(ig.reading(w, st, ac, 'relative'), ig.displacement(w, st, ac))
    outs, _ = ig.train(_train_args(tmp_path / 'abs', list(ig.ARMS), '3-3', ['--reading', 'absolute']))
    cfg = json.loads((outs[0] / 'config.json').read_text())
    assert cfg['integrator']['reading'] == 'absolute'
    rel = json.loads((next((tmp_path).glob('abs/*/seed_03/config.json'))).read_text())
    assert rel['integrator']['reading'] == 'absolute'


def test_rate_check_stops_a_slow_run(tmp_path):
    a = _train_args(tmp_path / 'slow', list(ig.ARMS), '3-3', ['--max-projected-hours', '1e-9', '--path-len', '20', '--anchors', '8', '--no-ckpt'])
    a.n_steps = 1200
    with pytest.raises(SystemExit) as e:
        ig.train(a)
    assert e.value.code == 3
