"""Round 6 arms (program/round6_review/DESIGN_round6_20261006.md; experiments/run_round6_train.py): sparse and dense
arms of one level have equal expected room loss, arms differ only in (w, p[, k]), k = 1 keeps j3_comp's initial
weights, and both ensembles train on CPU."""
import argparse

import pytest
import torch

from project5_symmetry.experiments import run_round3_train as r3
from project5_symmetry.experiments import run_round5_train as r5
from project5_symmetry.experiments import run_round6_train as r6

from tests.project5_symmetry.test_round3_train import write_store
from tests.project5_symmetry.test_round5_train import _fake


@pytest.fixture(autouse=True)
def restore():
    saved = (r3.K, r5.ARMS, r5.meta_for)
    yield
    r3.K, r5.ARMS, r5.meta_for = saved


@pytest.fixture(scope='module')
def root(tmp_path_factory):
    d = tmp_path_factory.mktemp('data')
    write_store(d / 'compartment/translation', 8, 200, 0)
    return d


def test_arms_and_equal_expected_payoff():
    base = r6.ARMS['base_tr']
    for arm, c in r6.ARMS.items():
        assert set(c) == set(base)
        assert {k for k in c if c[k] != base[k]} <= {'room_p', 'room_weight', 'k'}, arm
        for k in ('mode', 'store', 'trunc', 'anchors', 'hdwalk'):
            assert c[k] == r3.ARMS['base_tr'][k]
    for name, r in r6.LEVELS.items():
        sp, dn = r6.ARMS[f'sp_{name}'], r6.ARMS[f'dn_{name}']
        assert sp['room_weight'] == 1.0 and dn['room_p'] == 1.0
        assert abs(sp['room_weight'] * sp['room_p'] - dn['room_weight'] * dn['room_p']) < 1e-15
        assert sp['room_p'] == r
    assert r6.ARMS['sp_338']['room_p'] == r5.ARMS['room_p008']['room_p']      # round 5 anchor arm, exactly
    assert r6.LEVELS['peq'] == r6.P_EQ
    assert r6.ARMS['k1_base']['k'] == 1 and r6.ARMS['k1_base']['room_weight'] == 0.0


def test_dense_loss_is_weight_times_full_report():
    for s in range(3):
        pred, target, logits, room = _fake(s)
        u = torch.rand(room.shape, generator=torch.Generator().manual_seed(s))
        sp = r5.sparsify(room, u, 1.0)
        full = r5.losses(pred, target, logits, sp, 1.0)
        w = r6.ARMS['dn_68']['room_weight']
        dn = r5.losses(pred, target, logits, sp, w)
        assert torch.equal(dn[2], full[2]) and torch.allclose(dn[0], full[1] + w * full[2])


def test_one_k_per_ensemble():
    with pytest.raises(ValueError):
        r6.configure(['base_tr', 'k1_base'])


def test_k1_keeps_j3_initial_weights():
    r6.configure(['base_tr'])
    n5 = r5.build('base_tr', 20)
    r6.configure(['k1_base'])
    n1 = r5.build('k1_base', 20)
    assert n1.core.k == 1 and n5.core.k == 5
    s5, s1 = n5.state_dict(), n1.state_dict()
    assert set(s5) == set(s1)
    assert all(torch.equal(s5[k], s1[k]) for k in s5)


@pytest.mark.parametrize('arms', [[a for a in r6.ARMS if a != 'k1_base'], ['k1_base']])
def test_ensemble_smoke_cpu(root, tmp_path, arms):
    from project5_symmetry.analysis.run_spectrum import model_from_checkpoint
    a = argparse.Namespace(ensemble=[f'{x}:20-20' for x in arms], out=str(tmp_path / 'runs'), data_root=str(root),
                           device='cpu', n_steps=2, n_paths=None, batch_size=2, threads=2, log_every=1,
                           compile='none')
    r6.configure(arms)
    r5.train_ensemble(a)
    for arm in arms:
        ck = torch.load(tmp_path / 'runs' / arm / 'seed_20' / 'ckpt_final.pt', weights_only=False)
        m = ck['meta']
        assert m['round'] == 6 and m['k'] == r6.ARMS[arm]['k'] and m['runner'] == 'round6_gpu_vmap'
        assert m['room_p'] == r6.ARMS[arm]['room_p'] and m['room_weight'] == r6.ARMS[arm]['room_weight']
        assert m['mode'] == 'translation' and m['store'] == 'compartment/translation'
        assert model_from_checkpoint(ck, torch.device('cpu')).k == m['k']
        assert all(torch.isfinite(v).all() for v in ck['model'].values())
