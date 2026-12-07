"""Round 3 training arms: each differs from its baseline in exactly its declared change
(program/DESIGN_round3_20261005.md, section B; experiments/run_round3_train.py)."""
import argparse

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from project5_symmetry.experiments import run_round3_train as r3
from project5_symmetry.experiments.run_hd_invariance import build_models_k
from project5_symmetry.experiments.run_multi import torch_seed
from project5_symmetry.training import ensemble as ens
from utils.Architectures import prnn_state_dict

DECLARED = {'t600': {'store', 'trunc', 'anchors'}, 'roomaux': {'room_weight'}, 'hdwalk': {'hdwalk'}}


def write_store(d, n, T, seed=0):
    """Synthetic paths in the schema of generate_trajectories (positions inside room A, room B and the corridor)."""
    rng = np.random.default_rng(seed)
    d.mkdir(parents=True)
    cells = [(9 + j, 2 + i) for i in range(6) for j in range(6)] + [(9 + j, 15 + i) for i in range(6)
                                                                     for j in range(6)] + [(18, 4), (19, 4)]
    for i in range(n):
        pos = np.array([cells[k] for k in rng.integers(len(cells), size=T + 1)], np.int32)
        hd = rng.integers(4, size=T + 1).astype(np.int32)
        act = np.zeros((T, 5), np.float32)
        act[:, 0] = rng.integers(2, size=T)
        act[np.arange(T), 1 + hd[:T]] = 1
        obs = (rng.integers(0, 256, size=(T + 1, 147)) / 255.0).astype(np.float32)
        np.savez_compressed(d / f'traj_{i:05d}.npz', obs=obs, act_enc=act, pos=pos, heading=hd)


@pytest.fixture(scope='module')
def stores(tmp_path_factory):
    root = tmp_path_factory.mktemp('data')
    write_store(root / 'compartment/translation', 6, 200, 0)
    write_store(root / 'compartment/rotation', 6, 200, 1)
    write_store(root / 'compartment/translation_T600', 4, 600, 2)
    return root


def test_each_arm_differs_from_its_baseline_only_in_its_declared_change():
    for arm, base in r3.BASELINE_OF.items():
        diff = {k for k in r3.ARMS[arm] if r3.ARMS[arm][k] != r3.ARMS[base][k]}
        assert diff == DECLARED.get(arm, set()), (arm, diff)
    assert r3.ARMS['t600']['store'] == 'compartment/translation_T600' and r3.ARMS['t600']['trunc'] == 600


def test_96_anchors_at_600_steps_match_32_at_200_steps():
    assert r3.ARMS['base_tr']['anchors'] / r3.ARMS['base_tr']['trunc'] == r3.ARMS['t600']['anchors'] / 600 == 0.16
    *_, a200 = r3.draw_noise(None, 2, 200, 32, torch.device('cpu'))
    *_, a600 = r3.draw_noise(None, 2, 600, 96, torch.device('cpu'))
    assert a200.numel() == 32 and a600.numel() == 96 and int(a600.max()) < 595


def test_every_arm_of_a_mode_starts_from_j3_comp_init():
    for mode, arms in (('translation', ('base_tr', 't600', 'roomaux')), ('rotation', ('base_rot', 'hdwalk'))):
        ref = prnn_state_dict(build_models_k([torch_seed({'group': 'compartment', 'name': mode, 'seed': 20})],
                                             torch.device('cpu'), 5)[0])
        for arm in arms:
            net = r3.build(arm, 20)
            sd = prnn_state_dict(net.core)
            assert all(torch.equal(ref[k], sd[k]) for k in ref), arm
            assert net.core.rnn.trunc == r3.ARMS[arm]['trunc']


def _inputs(T, A, seed=3):
    g = torch.Generator().manual_seed(seed)
    obs = torch.rand(2, T + 1, 147, generator=g)
    act = torch.zeros(2, T, 5); act[..., 1] = 1; act[:, ::2, 0] = 1
    room = torch.randint(-1, 2, (2, T), generator=g)
    torch.manual_seed(seed)
    noise = r3.draw_noise(None, 2, T, A, torch.device('cpu'))
    return obs, act, room, noise


def test_readout_forward_is_prnn_forward():
    net = r3.build('base_tr', 20).train()
    obs, act, room, (state, nm, nr, aidx) = _inputs(200, 32)
    torch.manual_seed(7)
    pred, target, _ = net(obs, act, aidx, state, nm, nr)
    torch.manual_seed(7)
    p2, _, t2 = net.core(obs, act, anchor_idx=aidx, state=state, noise_main=nm, noise_roll=nr)
    assert torch.equal(pred, p2) and torch.equal(target, t2)


def _step(net, arm, obs, act, room, noise, plain=False):
    """One optimiser step; plain=True is run_cpu_worker's step on the bare pRNN_th."""
    opt = r3.make_optimizer(net, 2) if not plain else ens.single_rmsprop(net.core, 2)
    state, nm, nr, aidx = noise
    torch.manual_seed(11)
    if plain:
        pred, _, target = net.core(obs, act, anchor_idx=aidx, state=state, noise_main=nm, noise_roll=nr)
        loss = F.mse_loss(pred, target)
        params = list(net.core.parameters())
    else:
        pred, target, logits = net(obs, act, aidx, state, nm, nr)
        loss, _, _ = r3.losses(pred, target, logits, room, r3.ARMS[arm]['room_weight'])
        params = list(net.parameters())
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    grads = {k: p.grad.clone() for k, p in net.core.named_parameters() if p.grad is not None}
    opt.step()
    return grads


@pytest.mark.parametrize('arm', ['base_tr', 'base_rot', 'hdwalk', 't600'])
def test_weight0_readout_leaves_the_network_update_bit_identical(arm):
    T = 600 if arm == 't600' else 200
    obs, act, room, noise = _inputs(T, r3.ARMS[arm]['anchors'])
    a, b = r3.build(arm, 20).train(), r3.build(arm, 20).train()
    ga = _step(a, arm, obs, act, room, noise)
    gb = _step(b, arm, obs, act, room, noise, plain=True)
    assert ga.keys() == gb.keys() and all(torch.equal(ga[k], gb[k]) for k in ga)
    assert all(torch.equal(x, y) for x, y in zip(a.core.state_dict().values(), b.core.state_dict().values()))
    assert torch.equal(a.head.weight, r3.build(arm, 20).head.weight)       # zero gradient, no decay: unchanged


def test_roomaux_changes_only_the_loss_and_scores_room_interior_steps_only():
    obs, act, room, (state, nm, nr, aidx) = _inputs(200, 32)
    net = r3.build('roomaux', 20).train()
    torch.manual_seed(5)
    pred, target, logits = net(obs, act, aidx, state, nm, nr)
    tot, pl, rl = r3.losses(pred, target, logits, room, 1.0)
    _, pl0, rl0 = r3.losses(pred, target, logits, room, 0.0)
    assert torch.equal(pl, pl0) and torch.equal(rl, rl0) and torch.allclose(tot, pl + rl)
    assert torch.equal(pl, F.mse_loss(pred, target))
    out = logits.detach().clone(); out[room < 0] += 100.0                  # corridor logits do not enter
    assert torch.equal(r3.losses(pred, target, out, room, 1.0)[2], r3.losses(pred, target, logits.detach(), room, 1.0)[2])
    m = room >= 0
    ref = F.cross_entropy(logits[m], room[m])
    assert torch.allclose(rl, ref)


def test_trunc600_on_200_step_paths_equals_baseline():
    """Truncation only acts through path length: on 200-step paths trunc 600 and trunc 200 give one gradient."""
    obs, act, room, noise = _inputs(200, 32)
    a, b = r3.build('base_tr', 20).train(), r3.build('base_tr', 20).train()
    b.core.rnn.trunc = 600
    ga, gb = _step(a, 'base_tr', obs, act, room, noise), _step(b, 'base_tr', obs, act, room, noise)
    assert all(torch.equal(ga[k], gb[k]) for k in ga)


def test_hdwalk_replaces_only_heading_and_leaves_the_main_stream(stores):
    st = r3.LeanStore(stores / 'compartment/rotation', 'rotation')
    torch.manual_seed(1)
    o1, a1, r1 = st.batch(4)
    n1 = torch.rand(3)
    torch.manual_seed(1)
    o2, a2, r2 = st.batch(4, torch.Generator().manual_seed(9))
    n2 = torch.rand(3)
    assert torch.equal(o1, o2) and torch.equal(r1, r2) and torch.equal(n1, n2)   # same paths, same main stream
    assert torch.equal(a1[..., 0], a2[..., 0])                                    # speed kept
    assert torch.equal(a2[..., 1:].sum(-1), torch.ones_like(a2[..., 0]))          # still a one-hot heading
    assert not torch.equal(a1[..., 1:], a2[..., 1:])
    donor = torch.randint(st.n, (4,), generator=torch.Generator().manual_seed(9))
    assert torch.equal(a2[..., 1:], st.act[donor].float()[..., 1:])


def test_lean_store_matches_packed_store(stores):
    from project5_symmetry.training.dataset import PackedTrajectoryStore
    d = stores / 'compartment/translation'
    a, b = r3.LeanStore(d, 'translation'), PackedTrajectoryStore(str(d), device='cpu')
    assert torch.equal(a.obs_u8, b.obs_u8) and torch.equal(a.act, b.act)
    torch.manual_seed(4); x = a.batch(3)
    torch.manual_seed(4); y = b.sample_parallel_batches(1, 3)
    assert torch.equal(x[0], y[0][0]) and torch.equal(x[1], y[1][0])


@pytest.mark.parametrize('items,T', [(['base_tr:20-20', 'roomaux:20-20', 'base_rot:20-20', 'hdwalk:20-20'], 200),
                                     (['t600:20-21'], 600)])
def test_ensemble_smoke_cpu(stores, tmp_path, items, T):
    a = argparse.Namespace(ensemble=items, out=str(tmp_path / 'runs'), data_root=str(stores), device='cpu',
                           n_steps=3, n_paths=None, batch_size=2, threads=2, log_every=1, compile='none')
    r3.train_ensemble(a)
    from project5_symmetry.analysis.run_spectrum import model_from_checkpoint
    for it in items:
        arm = it.split(':')[0]
        ck = torch.load(tmp_path / 'runs' / arm / 'seed_20' / 'ckpt_final.pt', weights_only=False)
        assert ck['meta']['path_len'] == T and ck['meta']['store'] == f"compartment/{r3.ARMS[arm]['mode']}"
        model_from_checkpoint(ck, torch.device('cpu'))
        assert all(torch.isfinite(v).all() for v in ck['model'].values())
        ck0 = torch.load(tmp_path / 'runs' / arm / 'seed_20' / 'ckpt_0.pt', weights_only=False)
        if arm != 'roomaux':      # weight 0: the readout never moves
            assert torch.equal(ck0['room_readout']['weight'], ck['room_readout']['weight'])
        else:
            assert not torch.equal(ck0['room_readout']['weight'], ck['room_readout']['weight'])


def test_parse_ensemble_rejects_mixed_graphs():
    with pytest.raises(ValueError):
        r3.parse_ensemble(['base_tr:20-21', 't600:20-21'])
