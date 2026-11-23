"""Independent review of the trainer (project7_retention/training, 20 November 2026).

Tests marked xfail(strict=True) document a confirmed defect: they assert the correct behaviour and fail on
the current code. The others are independent checks that passed; they stay as regression tests.
All run on CPU in seconds (hidden 32, paths of 40 steps).
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from project5_symmetry.training import ensemble as ens
from project7_retention.training import bridge, launch, sampler, train

PRED = 'project7_retention/predictions/deciding_run.json'
M1 = 'project7_retention/predictions/M1.json'
TAG = 'cue_lag_L2'                      # lagged world: one input-only column (the cue), a timer for replay


def _args(out, *extra, nets=(f'{TAG}:0-1',), n_steps=20):
    return train.parser().parse_args(['--nets', *nets, '--predictions', PRED, '--out', str(out), '--n-steps',
                                      str(n_steps), '--hidden', '32', '--workers', '0', '--keep-ckpts', '0',
                                      '--log-every', '1', '--path-len', '40', '--batch-size', '2', '--anchors', '8',
                                      *extra])


def _finals(out):
    res = {}
    for f in sorted(out.glob('*/seed_*/ckpt_final.pt')):
        ck = torch.load(f, map_location='cpu', weights_only=False)
        res[str(f.relative_to(out))] = (ck['model'], ck['room_readout'])
    return res


def _logs(out):
    skip = {'meta', 'hours', 'ms_per_ensemble_step'}          # wall-clock keys differ between any two runs
    return {str(f.relative_to(out)): {k: v for k, v in json.load(open(f)).items() if k not in skip}
            for f in sorted(out.glob('*/seed_*/training_log.json'))}


# ---------------------------------------------------------------- resume
@pytest.mark.parametrize('extra', [(), ('--source', 'fixed', '--store-paths', '50', '--store-seed-offset', '1000',
                                        '--heldout-paths', '4'), ('--replay-compress', '1.0')],
                         ids=['online', 'fixed_store_L4d', 'replay_compress'])
def test_resume_after_a_crash_equals_an_uninterrupted_run(tmp_path, monkeypatch, extra):
    """A run stopped at step 15 and resumed from the step-10 state file ends bit-identical (CPU)."""
    full = tmp_path / 'full'
    train.train(_args(full, '--state-every', '10', *extra))
    cut = tmp_path / 'cut'
    real_get = sampler.OnlineSource.get

    def crash(self, b, device):
        if b == 15:
            raise KeyboardInterrupt('simulated crash at step 15')
        return real_get(self, b, device)
    monkeypatch.setattr(sampler.OnlineSource, 'get', crash)
    with pytest.raises(KeyboardInterrupt):
        train.train(_args(cut, '--state-every', '10', *extra))
    monkeypatch.setattr(sampler.OnlineSource, 'get', real_get)
    train.train(_args(cut, '--state-every', '10', '--resume', *extra))
    a, b = _finals(full), _finals(cut)
    assert a.keys() == b.keys() and len(a) == 2
    for key in a:
        for part in (0, 1):
            for name, t in a[key][part].items():
                assert torch.equal(t, b[key][part][name]), (key, name)
    la, lb = _logs(full), _logs(cut)
    assert la.keys() == lb.keys()
    for key in la:
        assert la[key].keys() == lb[key].keys(), key
        for k in la[key]:
            assert la[key][k] == lb[key][k], (key, k)


# ---------------------------------------------------------------- loss mask, end to end
def test_input_only_column_gets_no_update_end_to_end(tmp_path):
    """The cue column of the lagged world is input-only: its output row and output bias stay at the
    initial values after training; the payoff row moves; the cue's input column moves."""
    out = tmp_path / 'm'
    train.train(_args(out, nets=(f'{TAG}:0-0',), n_steps=5))
    lay = bridge.layout(bridge.worlds_from_predictions(PRED, [TAG])[TAG])
    masked = np.flatnonzero(~lay.loss_mask)
    assert len(masked) == 1
    d = next(out.glob('*/seed_00'))
    c0 = torch.load(d / 'ckpt_0.pt', weights_only=False)['model']
    c1 = torch.load(d / 'ckpt_final.pt', weights_only=False)['model']
    m = int(masked[0])
    assert torch.equal(c0['W_out'][m], c1['W_out'][m])
    assert not torch.equal(c0['W_out'][m + 1], c1['W_out'][m + 1])
    assert not torch.equal(c0['W_in'][:, m], c1['W_in'][:, m])


# ---------------------------------------------------------------- rollout targets
def test_rollout_targets_are_the_observations_at_anchor_plus_step():
    """Known answer: obs[t] = t / 1000. With predOffset 0 and k = 5, target[th, a] = obs[anchor_a + th]
    (th = 0 is the current observation, th = 1..5 the next five)."""
    k, T, A = 5, 40, 8
    net = train.build_net(1, 1, k, 8, 0).eval()
    obs = (torch.arange(T + 1, dtype=torch.float32) / 1000).view(1, T + 1, 1)
    act = torch.zeros(1, T, 1)
    state, nm, nr, aidx = train.draw_noise(None, 1, T, A, k, 8, 'cpu')
    _, target, _ = net(obs, act, aidx, state, nm, nr)
    assert target.shape == (1, k + 1, A, 1)
    want = (aidx.view(1, A) + torch.arange(k + 1).view(k + 1, 1)).float() / 1000
    assert torch.allclose(target[0, :, :, 0], want)


# ---------------------------------------------------------------- report weights per network
def test_report_weight_zero_leaves_the_readout_untouched(tmp_path):
    """Two networks of one ensemble, same tag and seed, weights 0 and 1: the weight-0 readout keeps its
    initial weights exactly; the weight-1 readout moves. Dense labels (state index mod 2), so every step is
    scored; the payoff labels of M3 score only the steps between a cue and its payoff."""
    w = bridge.worlds_from_predictions(PRED, [TAG])[TAG]
    np.savez(tmp_path / 'lab.npz', **{TAG: (np.arange(w.N) % 2).astype(np.int64)})
    out = tmp_path / 'r'
    train.train(_args(out, '--report-labels', str(tmp_path / 'lab.npz'), nets=(f'{TAG}:0-0@0', f'{TAG}:0-0@1'),
                      n_steps=5))
    by_w = {}
    for d in out.glob('*/seed_00'):
        wt = json.load(open(d / 'config.json'))['room_weight']
        h0 = torch.load(d / 'ckpt_0.pt', weights_only=False)['room_readout']
        h1 = torch.load(d / 'ckpt_final.pt', weights_only=False)['room_readout']
        by_w[wt] = torch.equal(h0['weight'], h1['weight'])
    assert by_w == {0.0: True, 1.0: False}


# ---------------------------------------------------------------- confirmed defects
def _core_lr(batch_size, hidden=500, obs=149, act=5):
    p = {'W': torch.zeros(1, hidden, hidden, requires_grad=True),
         'W_in': torch.zeros(1, hidden, obs + act, requires_grad=True),
         'W_out': torch.zeros(1, obs, hidden, requires_grad=True),
         'bias': torch.zeros(1, hidden, requires_grad=True)}
    return tuple(g['lr'] for g in ens.stacked_rmsprop(p, batch_size=batch_size).param_groups)


def test_m1_arms_train_at_one_learning_rate():
    jobs = launch.plan(M1, 'M1')
    lrs = {}
    for j in jobs:
        cmd = launch.command(j, launch_args())
        b = int(cmd[cmd.index('--batch-size') + 1]) if '--batch-size' in cmd else 8
        lrs[(j.get('path_len', 200), j.get('tbptt'))] = _core_lr(b)
    assert len(set(lrs.values())) == 1, lrs


def test_price_grows_with_the_serial_path_length():
    from project7_retention.training import gpu_queue as gq
    jobs = launch.plan(M1, 'M1')
    p200 = next(j for j in jobs if len(j['nets']) == 10 and 'path_len' not in j and 'tbptt' not in j)
    p800 = next(j for j in jobs if len(j['nets']) == 10 and j.get('path_len') == 800 and 'tbptt' not in j)
    assert gq.price(p800) / gq.price(p200) >= 2.0          # at least half the 4x serial length


def launch_args(**kw):
    import argparse
    return argparse.Namespace(**(dict(predictions=M1, runs='runs', experiment='M1', compile='reduce-overhead',
                                      workers=8, report_labels=None) | kw))


def test_m1_learning_rate_factors_measured():
    """The numbers quoted in the review: core learning rate at B = 4 and 2 relative to B = 8."""
    r4 = [x / y for x, y in zip(_core_lr(4), _core_lr(8))]
    r2 = [x / y for x, y in zip(_core_lr(2), _core_lr(8))]
    assert all(math.isclose(x, math.sqrt(2)) for x in r4) and all(math.isclose(x, 2.0) for x in r2)
