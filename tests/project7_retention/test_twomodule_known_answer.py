"""Known-answer tests of the two-module actor-critic: a 2-armed bandit and a cued T-maze, each to
at least 90% of its optimal return. The hippocampal module is frozen at its initialisation
(regime 'frozen'): these episodes are shorter than the prediction horizon k = 5, and the test is
of the actor-critic. The return is that of the trained stochastic policy on 512 fresh episodes."""
import pytest
import torch

from project7_retention.twomodule import train as tm


def _train_and_score(tmp_path, task, n_steps, extra=()):
    a = tm.parser().parse_args(['--task', task, '--seed', '0', '--regime', 'frozen', '--batch-size', '32',
                                '--n-steps', str(n_steps), '--log-every', '10', '--print-every', '100',
                                '--out', str(tmp_path), '--no-ckpt', *extra])
    _, log, S = tm.closed_loop(a)
    torch.manual_seed(0)
    rec = S.collect(10 ** 6, B=512)
    ret = float(rec['rewards'].sum(1).mean())
    first = sum(log['ret'][:5]) / 5
    print(f'{task}: return {ret:.4f} of optimum {S.env.optimum:.4f} ({ret / S.env.optimum:.3f}); '
          f'first 5 logged updates {first:.4f}; updates {n_steps}')
    return ret, S.env.optimum


def test_bandit(tmp_path):
    ret, opt = _train_and_score(tmp_path, 'bandit', 300, ['--path-len', '10'])
    assert ret >= 0.9 * opt


@pytest.mark.parametrize('width', [0, 8])
def test_cued_tmaze(tmp_path, width):
    ret, opt = _train_and_score(tmp_path, 'tmaze', 1500, ['--delay', '2', '--width', str(width)])
    assert ret >= 0.9 * opt
