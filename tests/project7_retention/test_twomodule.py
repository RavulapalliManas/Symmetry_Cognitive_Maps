"""Two-module system (project7_retention/twomodule): bit identity with train.py, the step-by-step
hippocampal cell, replay of the closed loop, and gradient isolation (section 5.8, regime 2)."""
import hashlib
import io

import pytest
import torch

from project7_retention.training import train as tr
from project7_retention.twomodule import system as sysm
from project7_retention.twomodule import train as tm


def _payload_sha(path):
    """sha256 of a checkpoint's weights (step, hippocampal weights, readout), without its meta.
    The meta differs by design: runner and config hash name the twomodule runner."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    buf = io.BytesIO()
    torch.save({'step': ck['step'], 'model': ck['model'], 'room_readout': ck['room_readout']}, buf)
    return hashlib.sha256(buf.getvalue()).hexdigest(), ck


def test_open_loop_bit_identity(tmp_path):
    """Width 0, random-walk paths: the hippocampal module's checkpoints equal train.py's."""
    common = ['--n-steps', '12', '--log-ckpts', '3', '--keep-ckpts', '0', '--workers', '0', '--threads', '4']
    tr.train(tr.parser().parse_args(['--nets', 'rooms_translation:3-3', '--out', str(tmp_path / 'a')] + common))
    o, _ = tm.open_loop(tm.parser().parse_args(['--mode', 'open_loop', '--seed', '3', '--out', str(tmp_path / 'b')]
                                               + common))
    a_dir = next((tmp_path / 'a').glob('*/seed_03'))
    names = sorted(p.name for p in a_dir.glob('ckpt_*.pt'))
    assert names == sorted(p.name for p in o.glob('ckpt_*.pt'))
    assert names == ['ckpt_0.pt', 'ckpt_10.pt', 'ckpt_11.pt', 'ckpt_12.pt', 'ckpt_final.pt']
    for n in names:
        sa, ca = _payload_sha(a_dir / n)
        sb, cb = _payload_sha(o / n)
        print(f'{n} train.py {sa} twomodule {sb}')
        assert sa == sb
        for k in ca['model']:
            assert torch.equal(ca['model'][k], cb['model'][k]), (n, k)
        assert ca['meta']['runner'] == 'project7_retention.training.train'
        assert cb['meta']['runner'] == 'project7_retention.twomodule.train'
    s0, c0 = _payload_sha(o / 'ckpt_0.pt')
    s12, c12 = _payload_sha(o / 'ckpt_12.pt')
    assert s0 != s12 and not torch.equal(c0['model']['W'], c12['model']['W'])   # training moved the weights


def _system(tmp_path, width=4, regime='separate', T=20, B=3):
    a = tm.parser().parse_args(['--seed', '1', '--width', str(width), '--regime', regime, '--path-len', str(T),
                                '--batch-size', str(B), '--anchors', '8', '--out', str(tmp_path)])
    env, _ = tm.make_task(a)
    return tm.System(a, env)


def test_step_cell_equals_main_trajectory(tmp_path):
    S = _system(tmp_path, regime='frozen')
    core = S.hpc.model.core.eval()
    B, T, H = 3, 15, S.hpc.H
    g = torch.Generator().manual_seed(0)
    obs = torch.rand(B, T, S.env.obs_dim, generator=g)
    act = torch.rand(B, T, S.env.act_dim + 4, generator=g)
    noise = 0.03 * torch.randn(B, T, H, generator=g)
    h0 = 0.1 * torch.rand(B, H, generator=g)
    with torch.no_grad():
        ref = core._forward_main_trajectory(obs, act, noise_main=noise, state=h0)
        h, hs, hp = h0, [], S.hpc.cell_params()
        E = S.env.act_dim
        for t in range(T):
            h = sysm.hpc_step(S.hpc.rnn_cell, hp, obs[:, t], act[:, t, :E], act[:, t, E:], noise[:, t], h)
            hs.append(h)
    assert torch.equal(ref, torch.stack(hs, 1))


def test_replay_equals_collection(tmp_path):
    S = _system(tmp_path)
    rec = S.collect(1)
    with torch.no_grad():
        out = sysm.replay(S.pfc, S.hpc.rnn_cell, S.hpc.cell_params(), rec)
    for k in ('logits', 'values', 'chan', 'h', 'v_last'):
        assert torch.equal(out[k], rec[k]), k
    assert rec['obs'].shape == (3, 21, S.env.obs_dim) and rec['chan'].shape == (3, 20, 4)


def test_rl_loss_leaves_no_hippocampal_gradient(tmp_path):
    """The actor-critic loss reaches the channel through the hippocampal activations and stops
    there: no hippocampal weight gets a gradient; the channel and projection do."""
    S = _system(tmp_path)
    rec = S.collect(1)
    rec['rewards'] = torch.randn_like(rec['rewards'])       # a reward signal on every step
    loss, _ = S.rl_loss(rec)
    loss.backward()
    assert all(v.grad is None for v in S.hpc.leaves.values())
    assert all(p.grad is None for p in S.hpc.model.parameters())
    assert S.pfc.channel.weight.grad.abs().sum() > 0
    assert S.pfc.proj.weight.grad.abs().sum() > 0
    S.pfc.zero_grad(set_to_none=True)
    out = sysm.replay(S.pfc, S.hpc.rnn_cell, S.hpc.cell_params(), rec, detach_hpc_to_pfc=True)
    l2, _ = sysm.a2c_loss(out['logits'], out['values'], out['v_last'], rec['actions'], rec['rewards'])
    l2.backward()
    g = S.pfc.channel.weight.grad          # the channel acts on reward only through the hippocampus
    assert g is None or g.abs().sum() == 0


def test_updates_are_isolated(tmp_path):
    """rl_step leaves every hippocampal weight bit for bit; prediction_step leaves every prefrontal
    weight bit for bit and puts no gradient on it."""
    S = _system(tmp_path)
    rec = S.collect(1)
    assert not rec['chan'].requires_grad
    hpc0 = {k: v.detach().clone() for k, v in S.hpc.leaves.items()}
    pfc0 = {k: v.detach().clone() for k, v in S.pfc.state_dict().items()}
    S.rl_step(rec)
    assert all(torch.equal(hpc0[k], v) for k, v in S.hpc.leaves.items())
    assert any(not torch.equal(pfc0[k], v) for k, v in S.pfc.state_dict().items())
    S.pfc.zero_grad(set_to_none=True)
    pfc1 = {k: v.detach().clone() for k, v in S.pfc.state_dict().items()}
    S.prediction_step(rec)
    assert all(torch.equal(pfc1[k], v) for k, v in S.pfc.state_dict().items())
    assert all(p.grad is None for p in S.pfc.parameters())
    assert any(not torch.equal(hpc0[k], v) for k, v in S.hpc.leaves.items())


def test_room_goal_reward(tmp_path):
    """Reward on entry into the room-A goal cell only, never in its room-B twin."""
    S = _system(tmp_path, width=0, regime='frozen')
    env = S.env
    import numpy as np
    w = env.world
    cells = [(int(c), int(r)) for c, r, _ in w.pose]
    assert {cells[i] for i in np.flatnonzero(env.goal)} == {(9, 2)}
    room = w.latents['room'].label
    assert set(room[env.goal]) == {0}
    twin = np.array([c == (9, 15) for c in cells])
    assert set(room[twin]) == {1}
    s = np.flatnonzero(twin)
    env.reset(np.random.default_rng(0), len(s))
    _, r = env.step(s, np.full(len(s), 2), np.random.default_rng(0), 0)
    assert r.sum() == 0
    into = [i for i in range(w.N) if not env.goal[i] and env.goal[env.nxt[2, i]]]
    env.reset(np.random.default_rng(0), len(into))
    _, r = env.step(np.array(into), np.full(len(into), 2), np.random.default_rng(0), 0)
    assert len(into) > 0 and r.min() == 1


def _rooms_args(out, extra=()):
    return tm.parser().parse_args(['--seed', '2', '--width', '4', '--path-len', '20', '--batch-size', '3',
                                   '--anchors', '8', '--n-steps', '6', '--keep-ckpts', '0', '--log-ckpts', '2',
                                   '--log-every', '1', '--out', str(out), *extra])


def test_resume_and_load(tmp_path, monkeypatch):
    """A run stopped after its step-3 resume state and resumed ends with the uninterrupted run's
    weights, bit for bit; tm.load reads the checkpoints; the existing loader rejects width > 0."""
    oa, _, _ = tm.closed_loop(_rooms_args(tmp_path / 'a'))
    real = tm.System.update

    def stop(self, b):
        if b == 5:
            raise KeyboardInterrupt
        return real(self, b)
    monkeypatch.setattr(tm.System, 'update', stop)
    with pytest.raises(KeyboardInterrupt):
        tm.closed_loop(_rooms_args(tmp_path / 'b', ['--state-every', '3']))
    monkeypatch.setattr(tm.System, 'update', real)
    ob, _, _ = tm.closed_loop(_rooms_args(tmp_path / 'b', ['--state-every', '3', '--resume']))
    for name, key in (('ckpt_final.pt', 'model'), ('pfc_final.pt', 'pfc')):
        ca = torch.load(oa / name, weights_only=False)
        cb = torch.load(ob / name, weights_only=False)
        assert all(torch.equal(ca[key][k], cb[key][k]) for k in ca[key]), name
    c0 = torch.load(oa / 'ckpt_0.pt', weights_only=False)
    assert not torch.equal(c0['model']['W'], torch.load(oa / 'ckpt_final.pt', weights_only=False)['model']['W'])
    core, pfc, cfg = tm.load(oa)
    t = cfg['twomodule']
    assert core.W_in.shape[1] == t['obs_dim'] + t['act_dim'] + 4 and pfc.channel.out_features == 4
    from project7_retention.analysis import symmetry_part1 as p1
    with pytest.raises(RuntimeError):
        p1.load_network(oa)
