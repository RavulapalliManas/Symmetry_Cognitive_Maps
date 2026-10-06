"""Round 5 arms (program/DESIGN_round5_graded_20261006.md; experiments/run_round5_train.py): the arms differ only
in the room-report rate p, the sparse loss divides by all room steps, and p = 1 is round 3's roomaux loss."""
import argparse

import pytest
import torch

from project5_symmetry.experiments import run_round3_train as r3
from project5_symmetry.experiments import run_round5_train as r5

from tests.project5_symmetry.test_round3_train import write_store


@pytest.fixture(scope='module')
def root(tmp_path_factory):
    d = tmp_path_factory.mktemp('data')
    write_store(d / 'compartment/translation', 8, 200, 0)
    return d


def _fake(seed=0, B=4, T=50):
    g = torch.Generator().manual_seed(seed)
    pred, target = torch.randn(B, 5, 7, generator=g), torch.randn(B, 5, 7, generator=g)
    logits = torch.randn(B, T, 2, generator=g)
    room = torch.randint(-1, 2, (B, T), generator=g)
    return pred, target, logits, room


def test_arms_differ_only_in_rate():
    keys = set(r5.ARMS['roomaux'])
    for arm, c in r5.ARMS.items():
        assert set(c) == keys
        diff = {k for k in keys if c[k] != r5.ARMS['roomaux'][k]}
        assert diff <= {'room_p', 'room_weight'}, (arm, diff)
        for k in ('mode', 'store', 'trunc', 'anchors', 'hdwalk'):
            assert c[k] == r3.ARMS['base_tr'][k]
    assert [r5.ARMS[a]['room_p'] for a in ('base_tr', 'room_p008', 'room_p040', 'room_p200', 'roomaux')] == \
        [0.0, 0.008, 0.04, 0.2, 1.0]
    assert r5.ARMS['base_tr']['room_weight'] == 0.0
    assert all(r5.ARMS[a]['room_weight'] == 1.0 for a in r5.ARMS if a != 'base_tr')


def test_p1_is_round3_loss_bit_for_bit():
    for s in range(5):
        pred, target, logits, room = _fake(s)
        u = torch.rand(room.shape, generator=torch.Generator().manual_seed(s))
        a = r3.losses(pred, target, logits, room, 1.0)
        b = r5.losses(pred, target, logits, r5.sparsify(room, u, 1.0), 1.0)
        assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_sparse_loss_divides_by_all_room_steps():
    pred, target, logits, room = _fake(1, B=2, T=400)
    u = torch.rand(room.shape, generator=torch.Generator().manual_seed(9))
    sp = r5.sparsify(room, u, 0.2)
    assert torch.equal(sp == -1, room == -1)                       # outside-room steps untouched
    assert torch.equal(sp != -1, room >= 0)                        # denominator = all room steps
    kept = (sp >= 0)
    assert torch.equal(sp[kept], room[kept])
    ce = torch.nn.functional.cross_entropy(logits.reshape(-1, 2), room.clamp_min(0).reshape(-1),
                                           reduction='none').reshape(room.shape)
    want = (ce * kept).sum() / (room >= 0).sum()
    assert torch.allclose(r5.losses(pred, target, logits, sp, 1.0)[2], want)


def test_kept_sets_are_nested_and_have_rate_p():
    room = torch.zeros(200_000, dtype=torch.long)
    u = torch.rand(room.shape, generator=torch.Generator().manual_seed(r5.KEEP_STREAM + 20))
    prev = None
    for p in (0.008, 0.04, 0.2, 1.0):
        kept = r5.sparsify(room, u, p) >= 0
        assert abs(kept.float().mean().item() - p) < 4 * (p * (1 - p) / room.numel()) ** 0.5 + 1e-12
        if prev is not None:
            assert bool((prev <= kept).all())
        prev = kept


def test_expected_room_loss_scales_with_p():
    pred, target, logits, room = _fake(2, B=8, T=2000)
    full = r5.losses(pred, target, logits, room, 1.0)[2]
    for p in (0.04, 0.2):
        u = torch.rand(room.shape, generator=torch.Generator().manual_seed(3))
        rl = r5.losses(pred, target, logits, r5.sparsify(room, u, p), 1.0)[2]
        assert abs(rl.item() / full.item() - p) < 0.25 * p


def test_ensemble_smoke_cpu(root, tmp_path):
    arms = list(r5.ARMS)
    a = argparse.Namespace(ensemble=[f'{x}:20-20' for x in arms], out=str(tmp_path / 'runs'), data_root=str(root),
                           device='cpu', n_steps=2, n_paths=None, batch_size=2, threads=2, log_every=1,
                           compile='none')
    r5.train_ensemble(a)
    from project5_symmetry.analysis.run_spectrum import model_from_checkpoint
    init = None
    for arm in arms:
        d = tmp_path / 'runs' / arm / 'seed_20'
        ck = torch.load(d / 'ckpt_final.pt', weights_only=False)
        m = ck['meta']
        assert m['room_p'] == r5.ARMS[arm]['room_p'] and m['mode'] == 'translation'
        assert m['store'] == 'compartment/translation' and m['room_loss_norm'] == 'all_room_steps'
        model_from_checkpoint(ck, torch.device('cpu'))
        assert all(torch.isfinite(v).all() for v in ck['model'].values())
        ck0 = torch.load(d / 'ckpt_0.pt', weights_only=False)
        if init is None:
            init = ck0['model']
        assert all(torch.equal(init[k], ck0['model'][k]) for k in init)         # same init across arms of a seed
        assert not all(torch.equal(ck0['model'][k], ck['model'][k]) for k in ck['model'])
    with pytest.raises(FileExistsError):
        r5.train_ensemble(a)
