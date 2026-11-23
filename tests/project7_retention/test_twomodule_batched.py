"""The batched two-module runner (project7_retention/twomodule/batched.py): the hippocampal ensemble
equals train.py's ensemble bit for bit; the device-table world equals RoomGoal bit for bit; on the
same recorded episodes the batched actor-critic loss and gradients equal System's within float
tolerance (vmap's kernels differ in the last bits); networks do not interact; updates stay isolated;
resume is exact."""
import numpy as np
import pytest
import torch

from project7_retention.training import bridge
from project7_retention.training import train as tr
from project7_retention.twomodule import batched as bt
from project7_retention.twomodule import train as tm


def _args(out, seeds='1', width=4, T=20, B=3, extra=()):
    return bt.parser().parse_args(['--seeds', seeds, '--width', str(width), '--refractory', '3', '--path-len', str(T),
                                   '--batch-size', str(B), '--anchors', '8', '--out', str(out), *extra])


def _ensemble(tmp_path, seeds='1', **kw):
    a = _args(tmp_path, seeds, **kw)
    env, _ = tm.make_task(a)
    return bt.Ensemble(a, env, bt.parse_seeds(seeds)), a, env


def test_hippocampal_ensemble_equals_train_py(tmp_path):
    """Hippocampus with seeds [3, 4] on train.py's random-walk batches = train.py --nets rooms_translation:3-4."""
    common = ['--n-steps', '6', '--log-ckpts', '0', '--keep-ckpts', '0', '--workers', '0', '--threads', '4']
    tr.train(tr.parser().parse_args(['--nets', 'rooms_translation:3-4', '--out', str(tmp_path / 'a')] + common))
    worlds = bridge.worlds_from_predictions(tr.PREDICTIONS, ['rooms_translation'])
    lay = bridge.layout(worlds['rooms_translation'])
    from project7_retention.training.sampler import OnlineSource
    nets = [('rooms_translation', 3), ('rooms_translation', 4)]
    src = OnlineSource(worlds, nets, 8, 200, 0, 4, schedules={'rooms_translation': None},
                       policies={'rooms_translation': 'random_walk'})
    torch.set_num_threads(4)
    from project7_retention.twomodule.hippocampus import Hippocampus
    hpc = Hippocampus(lay.obs_dim, lay.act_dim, [3, 4])
    obs, act, room = src.get(0, 'cpu')
    hpc.start(obs, act)
    for step in range(1, 7):
        hpc.update(*src.get(step, 'cpu'))
    src.close()
    for i, s in enumerate((3, 4)):
        ref = torch.load(next((tmp_path / 'a').glob(f'*/seed_{s:02d}')) / 'ckpt_final.pt', weights_only=False)
        hpc.save(tmp_path / f'b{s}', 'final', {}, i)
        got = torch.load(tmp_path / f'b{s}' / 'ckpt_final.pt', weights_only=False)
        assert all(torch.equal(ref['model'][k], got['model'][k]) for k in ref['model']), s
    assert not torch.equal(hpc.leaves['core.W'][0], hpc.leaves['core.W'][1])


def test_table_world_equals_room_goal(tmp_path):
    E, a, env = _ensemble(tmp_path)
    W, rng = E.world, np.random.default_rng(5)
    s = rng.integers(0, env.world.N, 64)
    act = rng.integers(0, env.n_actions, 64)
    o, e, lb = env.observe(s, act, 0, (1, 1))
    st, at = torch.as_tensor(s), torch.as_tensor(act)
    assert torch.equal(W.obs[st], o) and torch.equal(W.eff[at, st], e) and np.array_equal(W.label[st].numpy(), lb)
    env.reset(rng, 64)                                       # a 50-step walk: next state and reward
    since = torch.full((64,), 10 ** 9)
    cur = st.clone()
    for t in range(50):
        a_t = rng.integers(0, env.n_actions, 64)
        s2, r = env.step(cur.numpy(), a_t, rng, t)
        at = torch.as_tensor(a_t)
        n2 = W.nxt[at, cur]
        since += 1
        hit = W.goal[n2] & ~W.goal[cur] & (since > W.refractory)
        since[hit] = 0
        assert np.array_equal(n2.numpy(), s2) and np.array_equal(hit.float().numpy(), r)
        cur = n2


def test_replay_matches_system_within_tolerance(tmp_path):
    """Same weights, same recorded episodes: batched loss and gradients = System's within 1e-5."""
    E, a, env = _ensemble(tmp_path)
    S = tm.System(tm.parser().parse_args(['--seed', '1', '--width', '4', '--refractory', '3', '--path-len', '20',
                                          '--batch-size', '3', '--anchors', '8', '--out', str(tmp_path)]), env)
    rec = S.collect(1)
    rec['rewards'] = torch.randn_like(rec['rewards'])
    l1, _ = S.rl_loss(rec)
    l1.backward()
    brec = {k: (v[None] if torch.is_tensor(v) else v) for k, v in rec.items()}
    l2, _ = E.rl_loss(brec)
    l2.backward()
    diffs = {k: float((p.grad - E.pp[k].grad[0]).abs().max() / (p.grad.abs().max() + 1e-12))
             for k, p in S.pfc.named_parameters() if p.grad is not None}
    print(f'loss {float(l1):.8f} {float(l2):.8f}; max relative gradient difference {max(diffs.values()):.2e}')
    assert abs(float(l1) - float(l2)) <= 1e-5 * max(1.0, abs(float(l1)))
    assert max(diffs.values()) < 1e-4


def test_networks_do_not_interact(tmp_path):
    """Changing network 0's rewards leaves network 1's gradients unchanged, bit for bit."""
    E, a, env = _ensemble(tmp_path, seeds='1-2')
    rec = E.collect(1)
    rec['rewards'] = torch.randn_like(rec['rewards'])
    l, _ = E.rl_loss(rec)
    l.backward()
    g1 = {k: v.grad[1].clone() for k, v in E.pp.items() if v.grad is not None}
    E.opt.zero_grad(set_to_none=True)
    rec['rewards'][0] += 1.0
    l, _ = E.rl_loss(rec)
    l.backward()
    assert all(torch.equal(g1[k], E.pp[k].grad[1]) for k in g1)
    assert any(not torch.equal(v.grad[0], v.grad[1]) for v in E.pp.values() if v.grad is not None)


def test_batched_updates_are_isolated(tmp_path):
    E, a, env = _ensemble(tmp_path, seeds='1-2')
    rec = E.collect(1)
    assert not rec['chan'].requires_grad
    hpc0 = {k: v.detach().clone() for k, v in E.hpc.leaves.items()}
    pp0 = {k: v.detach().clone() for k, v in E.pp.items()}
    E.rl_step(rec)
    assert all(torch.equal(hpc0[k], v) for k, v in E.hpc.leaves.items())
    assert any(not torch.equal(pp0[k], v) for k, v in E.pp.items())
    E.opt.zero_grad(set_to_none=True)
    pp1 = {k: v.detach().clone() for k, v in E.pp.items()}
    E.prediction_step(rec)
    assert all(torch.equal(pp1[k], v) for k, v in E.pp.items())
    assert all(v.grad is None for v in E.pp.values())
    assert any(not torch.equal(hpc0[k], v) for k, v in E.hpc.leaves.items())


@pytest.mark.parametrize('width', [0, 8])
def test_resume_and_load(tmp_path, monkeypatch, width):
    run = lambda out, extra=(): bt.run(_args(out, '1-2', width=width,
                                             extra=['--n-steps', '6', '--keep-ckpts', '0', '--log-ckpts', '2',
                                                    '--log-every', '1', *extra]))
    oa, _, _ = run(tmp_path / 'a')
    real = bt.Ensemble.update

    def stop(self, b):
        if b == 5:
            raise KeyboardInterrupt
        return real(self, b)
    monkeypatch.setattr(bt.Ensemble, 'update', stop)
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path / 'b', ['--state-every', '3'])
    monkeypatch.setattr(bt.Ensemble, 'update', real)
    ob, _, _ = run(tmp_path / 'b', ['--state-every', '3', '--resume'])
    for da, db in zip(oa, ob):
        for name, key in (('ckpt_final.pt', 'model'), ('pfc_final.pt', 'pfc')):
            ca, cb = torch.load(da / name, weights_only=False), torch.load(db / name, weights_only=False)
            assert all(torch.equal(ca[key][k], cb[key][k]) for k in ca[key]), (da, name)
        core, pfc, cfg = tm.load(da)
        assert core.W_in.shape[1] == cfg['twomodule']['obs_dim'] + cfg['twomodule']['act_dim'] + width
        assert cfg['twomodule']['runner'] == 'batched'
    c0 = torch.load(oa[0] / 'pfc_final.pt', weights_only=False)['pfc']
    c1 = torch.load(oa[1] / 'pfc_final.pt', weights_only=False)['pfc']
    assert not torch.equal(c0['actor.weight'], c1['actor.weight'])
