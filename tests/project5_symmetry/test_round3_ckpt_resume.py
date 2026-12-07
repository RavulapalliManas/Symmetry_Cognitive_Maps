"""run_round3_train.py: checkpoint schedule (--keep-ckpts, --log-ckpts) and ensemble resume (--state-every,
--resume). Defaults must reproduce the original schedule KEEP_CKPTS and the original outputs."""
import argparse
import json
import sys

import pytest
import torch

from project5_symmetry.experiments import run_round3_train as r3
from tests.project5_symmetry.test_round3_train import write_store

class Preempted(Exception):
    pass


J3_CKPTS = (0, 250, 500, 1000, 2000, 4000, 8000, 16000, 32000, 80000)


def _cli_args(monkeypatch, argv):
    seen = {}
    monkeypatch.setattr(r3, 'train_single', lambda a: seen.setdefault('a', a))
    monkeypatch.setattr(sys, 'argv', ['run_round3_train.py'] + argv)
    r3.main()
    return seen['a']


def test_default_schedule_is_keep_ckpts(monkeypatch):
    a = _cli_args(monkeypatch, ['--arm', 'base_tr', '--seed', '20', '--out', 'x', '--data-root', 'y'])
    assert a.keep_ckpts == list(r3.KEEP_CKPTS) and a.log_ckpts == 0 and a.state_every == 0 and not a.resume
    assert r3.ckpt_schedule(a.n_steps, a.keep_ckpts, a.log_ckpts) == r3.KEEP_CKPTS == (0, 2000, 8000, 32000)
    for n in (1, 1000, 2000, 5000, 80_000, 320_000):     # the old test `step in KEEP_CKPTS` for step <= n
        assert set(r3.ckpt_schedule(n)) == {s for s in r3.KEEP_CKPTS if s <= n}


def test_training_length_schedule(monkeypatch):
    argv = ['--arm', 'base_tr', '--seed', '20', '--out', 'x', '--data-root', 'y', '--n-steps', '320000',
            '--keep-ckpts', *map(str, J3_CKPTS), '--log-ckpts', '40']
    a = _cli_args(monkeypatch, argv)
    sched = r3.ckpt_schedule(a.n_steps, a.keep_ckpts, a.log_ckpts)
    log_only = set(r3.ckpt_schedule(320_000, (), 40))
    print(f'{len(sched)} checkpoint steps ({len(log_only)} log-spaced): {sched}')
    assert len(log_only) == 40 and len(sched) >= 40
    assert {0, 16000, 32000, 80000, 320000} <= set(sched) and set(J3_CKPTS) <= set(sched)
    assert sched == tuple(sorted(set(sched))) and min(sched) == 0 and max(sched) == 320_000


@pytest.fixture(scope='module')
def root(tmp_path_factory):
    d = tmp_path_factory.mktemp('data')
    write_store(d / 'compartment/translation', 6, 200, 0)
    return d


def _ns(out, root, **kw):
    a = dict(arm=None, seed=None, ensemble=['base_tr:20-20', 'roomaux:20-20'], out=str(out), data_root=str(root),
             device='cpu', n_steps=6, n_paths=None, batch_size=2, threads=1, log_every=1, compile='none',
             check_init=None, keep_ckpts=list(r3.KEEP_CKPTS), log_ckpts=0, state_every=0, resume=False)
    return argparse.Namespace(**(a | kw))


def _final(out, arm):
    return torch.load(out / arm / 'seed_20' / 'ckpt_final.pt', map_location='cpu', weights_only=False)


def _log(out, arm):
    lg = json.loads((out / arm / 'seed_20' / 'training_log.json').read_text())
    return {k: lg[k] for k in ('steps', 'loss', 'pred_loss', 'room_loss')}


def test_ensemble_resume_equals_uninterrupted_run(root, tmp_path, monkeypatch):
    ref, keep = tmp_path / 'ref', [0, 2, 4]
    r3.train_ensemble(_ns(ref, root, keep_ckpts=keep))                       # no state file: the default path
    files = sorted(p.name for p in (ref / 'base_tr' / 'seed_20').iterdir())
    assert files == ['ckpt_0.pt', 'ckpt_2.pt', 'ckpt_4.pt', 'ckpt_final.pt', 'training_log.json']
    assert not list(ref.glob('resume_*'))

    run = tmp_path / 'run'
    real_save = r3.save_ckpt

    def crash_at_4(out, step, *args):
        if step == 4:
            raise Preempted('simulated preemption')
        return real_save(out, step, *args)
    monkeypatch.setattr(r3, 'save_ckpt', crash_at_4)
    with pytest.raises(Preempted):
        r3.train_ensemble(_ns(run, root, keep_ckpts=keep, state_every=3, resume=True))
    monkeypatch.setattr(r3, 'save_ckpt', real_save)
    assert torch.load(run / 'resume_base_tr-20-20_roomaux-20-20.pt', weights_only=False)['step'] == 3
    with pytest.raises(FileExistsError):                                      # no silent overwrite without --resume
        r3.train_ensemble(_ns(run, root, keep_ckpts=keep, state_every=3))
    r3.train_ensemble(_ns(run, root, keep_ckpts=keep, state_every=3, resume=True))

    for arm in ('base_tr', 'roomaux'):
        a, b = _final(ref, arm), _final(run, arm)
        assert all(torch.equal(a['model'][k], b['model'][k]) for k in a['model']), arm
        assert all(torch.equal(a['room_readout'][k], b['room_readout'][k]) for k in a['room_readout']), arm
        assert _log(ref, arm) == _log(run, arm), arm
    with pytest.raises(FileExistsError):                                      # a finished run is never resumed
        r3.train_ensemble(_ns(run, root, keep_ckpts=keep, state_every=3, resume=True))
