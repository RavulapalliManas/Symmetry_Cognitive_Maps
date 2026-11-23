"""The bridge from a pomdp World to the trainer, the online sampler and the loss mask.

1. Legacy observation: on the translated rooms (and the fourfold arena) the World's inputs equal
   the MiniGrid generator's on the same pose sequence, exactly, and the paths equal it too.
2. paths() equals World.sample_paths, on deterministic and stochastic worlds; encode() equals
   World.observe channel for channel.
3. Layouts of the lagged and matched worlds: input-only columns, the payoff shift.
4. Loss mask: off is bit-identical to the current trainer (ensemble.make_loss_and_grad_fn and
   run_round3_train's grad fn); on, a masked column gets exactly zero gradient.
5. Online source: a batch depends only on (world, seed, step), with or without workers.
6. Worlds rebuild from the prediction file with the stored spec_hash; a short CPU training run.
7. L4 as registered: the landmark-corrected heading block, the per-entry training block (plan,
   inits, seeds, config hashes of entries without it unchanged), the staged head-direction noise
   per update, the launcher's contrast gate and throughput guard.
8. L4d: the fixed-data store and its held-out set; the report readout learns a recoverable label
   and stays at chance on an unrecoverable one.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad_and_value, stack_module_state, vmap

from project5_symmetry.analysis import ceiling_exact as ce
from project5_symmetry.environments.compartment_arenas import make_compartment_env
from project5_symmetry.environments.generate_trajectories import collect_trajectory
from project5_symmetry.experiments import run_round3_train as r3
from project5_symmetry.experiments.run_multi import torch_seed
from project5_symmetry.training import ensemble as ens
from project7_retention.policies import RandomWalk
from project7_retention.pomdp import lagged, layouts, matched
from project7_retention.training import bridge, launch, train
from project7_retention.training.sampler import OnlineSource
from utils.Architectures import prnn_state_dict

T = 200
PRED = 'project7_retention/predictions/deciding_run.json'
L4 = 'project7_retention/predictions/L4.json'


@pytest.fixture(scope='module')
def rooms():
    return layouts.make('rooms', mode='translation', side=6)


@pytest.fixture(scope='module')
def lag2():
    return lagged.make_lagged(2, sigma=0.65625)


# ---------------------------------------------------------------- 1. legacy observation
def _pose_states(world, tr):
    index = {tuple(int(x) for x in p): i for i, p in enumerate(world.pose)}
    return np.array([index[(int(p[0]), int(p[1]), int(h))] for p, h in zip(tr['pos'], tr['heading'])])


@pytest.mark.parametrize('family, params, env_fn', [
    ('rooms', dict(mode='translation', side=6), lambda: make_compartment_env('translation')),
    ('arena', dict(symmetry='s4'), lambda: ce.make_world_env('s4')),
])
@pytest.mark.parametrize('seed', range(3))
def test_legacy_observation_equals_minigrid(family, params, env_fn, seed):
    world = layouts.make(family, **params)
    lay = bridge.layout(world)
    assert lay.legacy and lay.obs_dim == 147 and lay.act_dim == 5 and lay.loss_mask is None
    tr = collect_trajectory(env_fn(), T, rng=np.random.default_rng([seed, 0]))
    st, ac = bridge.paths(world, 1, T, (seed,))
    assert np.array_equal(st[0], _pose_states(world, tr))            # same poses from the same Generator
    enc = bridge.encode(world, lay, st, ac, obs_seed=seed)
    assert np.array_equal(enc['act'][0], tr['act_enc'])
    assert np.array_equal(enc['u8'][0].astype(np.float32) / 255.0, tr['obs'])
    # the trainer's input: the old store rounds obs to uint8 and decodes; the bridge sends the uint8
    old_u8 = torch.round(torch.from_numpy(tr['obs']).clamp(0, 1) * 255.0).to(torch.uint8)
    assert torch.equal(old_u8, torch.from_numpy(enc['u8'][0]))
    new = torch.from_numpy(enc['u8'][0]).float().mul_(bridge.DECODE)
    assert torch.equal(new, old_u8.float().mul_(1.0 / 255.0))


# ---------------------------------------------------------------- 2. paths and channels
def _worlds():
    return [layouts.make('rooms', mode='translation', side=6),
            lagged.make_lagged(2, sigma=0.65625),
            matched.make_matched('doorway_cue', sigma=0.7),
            matched.make_matched('odour')]


@pytest.mark.parametrize('i', range(4))
def test_paths_equal_world_sample_paths(i):
    world = _worlds()[i]
    st, ac = bridge.paths(world, 12, 300, (5,))
    st0, ac0 = world.sample_paths(RandomWalk(), 12, 300, 5)
    assert np.array_equal(st, st0) and np.array_equal(ac, ac0)
    if i > 0:     # the randomised destination makes these worlds stochastic
        assert world.deterministic_next() is None


@pytest.mark.parametrize('i', range(4))
def test_encode_equals_world_observe(i):
    world = _worlds()[i]
    lay = bridge.layout(world)
    st, ac = bridge.paths(world, 6, 120, (1,))
    enc = bridge.encode(world, lay, st, ac, obs_seed=3, batch=7)
    ref = world.observe(st, ac, seed=3, batch=7)
    col = 0
    for c in lay.obs:
        if c.kind == 'u8':
            assert np.array_equal(enc['u8'], np.round(ref['vision'] * 255).astype(np.uint8))
            continue
        want = ref[c.name] if c.kind == 'float' else np.eye(c.width)[ref[c.name]]
        got = enc['extra'][..., col:col + c.width]
        assert np.array_equal(got, (np.asarray(want, np.float64) + c.offset).astype(np.float32)), c.name
        col += c.width
    assert col == (0 if enc['extra'] is None else enc['extra'].shape[-1])
    assert np.array_equal(enc['act'][..., 0], ref['speed'].astype(np.float32))
    assert np.array_equal(enc['act'][..., 1:5], lay.hd_table[ref['hd'][:, :-1]].astype(np.float32))


# ---------------------------------------------------------------- 3. layouts
def test_lagged_layout(lag2):
    lay = bridge.layout(lag2)
    assert [(c.name, c.kind, c.width, c.predicted) for c in lay.obs] == [
        ('vision', 'u8', 147, True), ('cue', 'float', 1, False), ('payoff', 'float', 1, True)]
    assert lay.obs[2].offset == 0.5 and lay.obs[1].offset == 0.0
    assert lay.obs_dim == 149 and lay.act_dim == 5 and not lay.legacy
    assert lay.loss_mask.tolist() == [True] * 147 + [False, True]
    st, ac = bridge.paths(lag2, 40, 400, (0,))
    enc = bridge.encode(lag2, lay, st, ac, 0)
    a = lag2.params['lagged']['a']
    pay = enc['extra'][..., 1]
    assert set(np.unique(pay).tolist()) <= {np.float32(0.5 - a), np.float32(0.5), np.float32(0.5 + a)}
    assert (pay != np.float32(0.5)).any()


def test_matched_layouts():
    odour = bridge.layout(matched.make_matched('odour'))
    assert [(c.name, c.kind, c.predicted) for c in odour.obs] == [('vision', 'u8', True), ('odour', 'onehot', False)]
    tex = bridge.layout(matched.make_matched('texture'))
    assert [(c.name, c.predicted) for c in tex.obs] == [('vision', True), ('touch', False)]
    assert tex.loss_mask.sum() == 147
    with pytest.raises(ValueError, match='span'):        # texture +1 / -1 as a target cannot fit a sigmoid
        bridge.layout(matched.make_matched('texture', predict_cues=True))


@pytest.mark.parametrize('hd, block', [('axis', [0.5, 0, 0.5, 0]), ('parity', [0.5, 0.5, 0, 0]),
                                       ('const', [0.25] * 4)])
def test_hd_blocks_are_the_paper_encodings(hd, block):
    from project5_symmetry.environments.hd_encodings import apply_hd
    world = layouts.make('arena', symmetry='s4', hd=hd)
    lay = bridge.layout(world)
    st, ac = bridge.paths(world, 4, 50, (2,))
    enc = bridge.encode(world, lay, st, ac, 0)
    h = world.pose[st[:, :-1], 2]
    legacy = apply_hd(torch.cat([torch.from_numpy(enc['act'][..., :1]),
                                 F.one_hot(torch.from_numpy(h).long(), 4).float()], -1), hd)
    assert torch.equal(torch.from_numpy(enc['act']), legacy)
    assert np.array_equal(lay.hd_table[0], block)


def test_harmonic_hd_is_two_act_columns():
    lay = bridge.layout(layouts.make('arena', symmetry='s4', hd='harmonic1'))
    assert [(c.name, c.width) for c in lay.act] == [('speed', 1), ('hd', 2)] and lay.hd_table is None


# ---------------------------------------------------------------- 4. loss mask
def _small_ensemble(obs_dim, S=2, seed=0):
    nets = [train.build_net(obs_dim, 5, 5, 500, seed + i) for i in range(S)]
    B, Tl, A = 2, 40, 8
    g = torch.Generator().manual_seed(1)
    obs = torch.rand(S, B, Tl + 1, obs_dim, generator=g)
    act = torch.rand(S, B, Tl, 5, generator=g)
    torch.manual_seed(2)
    state, nm, nr, aidx = train.draw_noise(S, B, Tl, A, 5, 500, 'cpu')
    for i, m in enumerate(nets):
        m.eval()
        with torch.no_grad():
            m(obs[i], act[i], aidx, state[i], nm[i], nr[i])
        m.train()
    params, _ = stack_module_state(nets)
    leaves = {k: v.detach().requires_grad_(k in r3.TRAINABLE) for k, v in params.items()}
    room = torch.full((S, B, Tl), -1, dtype=torch.long)
    return nets, leaves, (obs, act, room, torch.zeros(S), state, nm, nr, aidx)


def _run(fn, leaves, args, seed=3):
    torch.manual_seed(seed)                      # dropout draws
    return fn(leaves, *args)


def test_masked_mse_off_is_mse_loss():
    g = torch.Generator().manual_seed(0)
    p, t = torch.rand(3, 6, 4, 149, generator=g), torch.rand(3, 6, 4, 149, generator=g)
    assert torch.equal(ens.masked_mse(p, t, None), F.mse_loss(p, t))
    assert ens.loss_columns(None) is None


def test_mask_off_is_bit_identical_to_run_round3_train():
    nets, leaves, args = _small_ensemble(147)
    base, buffers = copy.deepcopy(nets[0]).train(), dict(nets[0].named_buffers())
    g_old, (l_old, _) = _run(r3.make_ensemble_grad_fn(base, buffers), leaves, args)
    g_new, (l_new, _) = _run(train.make_grad_fn(base, buffers, cols=None), leaves, args)
    assert torch.equal(l_old, l_new)
    for k in r3.TRAINABLE:
        assert torch.equal(g_old[k], g_new[k]), k


def test_mask_off_is_bit_identical_in_ensemble_module():
    """make_loss_and_grad_fn with its new default equals the previous code (F.mse_loss)."""
    models = [train.build_net(147, 5, 5, 500, s).core for s in (0, 1)]
    _, _, (obs, act, _, _, state, nm, nr, aidx) = _small_ensemble(147)
    for i, m in enumerate(models):
        ens.warm_buffers(m, obs[i], act[i], anchor_idx=aidx, state=state[i], noise_main=nm[i], noise_roll=nr[i])
    params, buffers, base = ens.stack_models(models)

    def old_loss(p, o, a, st, n1, n2, ai):          # ensemble.make_loss_fn before the change
        pred, _, target = functional_call(base, (p, buffers), (o, a), {'anchor_idx': ai, 'state': st,
                                                                         'noise_main': n1, 'noise_roll': n2})
        return F.mse_loss(pred, target)
    old = vmap(grad_and_value(old_loss), in_dims=ens._IN_DIMS, randomness='different')
    args = (obs, act, state, nm, nr, aidx)
    g0, l0 = _run(old, params, args)
    g1, l1 = _run(ens.make_loss_and_grad_fn(base, buffers), params, args)
    assert torch.equal(l0, l1)
    for k in ens.TRAINABLE:
        assert torch.equal(g0[k], g1[k]), k


def test_mask_on_gives_zero_gradient_to_masked_columns():
    mask = torch.tensor([True] * 147 + [False, True])            # the lagged layout: cue masked
    cols = ens.loss_columns(mask)
    nets, leaves, args = _small_ensemble(149)
    base, buffers = copy.deepcopy(nets[0]).train(), dict(nets[0].named_buffers())
    g, (loss, (pl, *_)) = _run(train.make_grad_fn(base, buffers, cols=cols), leaves, args)
    assert torch.all(g['core.W_out'][:, 147] == 0)               # the cue's output row: exactly zero
    assert torch.all(g['core.W_out'][:, 148].abs().sum(-1) > 0)  # the payoff's: not (units at 0 give 0)
    assert torch.all(g['core.W_in'][:, :, 147].abs().sum(-1) > 0)  # the cue still enters the input
    g_off, _ = _run(train.make_grad_fn(base, buffers, cols=None), leaves, args)
    assert torch.all(g_off['core.W_out'][:, 147].abs().sum(-1) > 0)
    # the loss is the mean over the predicted columns only
    p = torch.rand(2, 6, 8, 149, requires_grad=True)
    t = torch.rand(2, 6, 8, 149)
    ens.masked_mse(p, t, cols).backward()
    assert torch.all(p.grad[..., 147] == 0) and torch.all(p.grad[..., 148] != 0)
    assert torch.allclose(ens.masked_mse(p, t, cols), F.mse_loss(p[..., mask], t[..., mask]))


def test_build_net_equals_j3_comp_init():
    for s in (20, 27):
        a = prnn_state_dict(train.build_net(147, 5, 5, 500, train.init_seed('j3_comp', s)).core)
        b = prnn_state_dict(r3.build('base_tr', s).core)
        assert all(torch.equal(a[k], b[k]) for k in b)
        assert train.init_seed('j3_comp', s) == torch_seed({'group': 'compartment', 'name': 'translation', 'seed': s})


# ---------------------------------------------------------------- 5. online source
def test_online_batches_depend_only_on_seed_and_step(lag2, rooms):
    worlds = {'lag': lag2}
    nets = [('lag', 0), ('lag', 1)]
    a = OnlineSource(worlds, nets, 4, 60, workers=0, prefetch=2)
    for b in (3, 4):
        a.get(b, 'cpu')
    o5, ac5, l5 = a.get(5, 'cpu')
    b = OnlineSource(worlds, nets, 4, 60, workers=2, prefetch=3)
    o, ac, lab = b.get(5, 'cpu')
    b.close()
    assert torch.equal(o, o5) and torch.equal(ac, ac5) and torch.equal(lab, l5)
    assert o.shape == (2, 4, 61, 149) and ac.shape == (2, 4, 60, 5)
    assert not torch.equal(o[0], o[1])                            # seeds 0 and 1 differ
    o6, _, _ = a.get(6, 'cpu')
    assert not torch.equal(o6, o5)
    with pytest.raises(ValueError, match='layout'):
        OnlineSource({'lag': lag2, 'rooms': rooms}, [('lag', 0), ('rooms', 0)], 4, 60, workers=0)
    # worlds whose head-direction blocks differ share a graph; each is encoded with its own block
    ax = layouts.make('arena', symmetry='s4', hd='axis')
    c = OnlineSource({'rooms': rooms, 'ax': ax}, [('rooms', 0), ('ax', 0)], 2, 30, workers=0)
    _, act, _ = c.get(1, 'cpu')
    assert set(act[0, ..., 1:].unique().tolist()) == {0.0, 1.0} and set(act[1, ..., 1:].unique().tolist()) == {0.0, 0.5}


_CLOSE_LOOP = """
import os, sys, torch
from project7_retention.pomdp import lagged
from project7_retention.training.sampler import OnlineSource
torch.set_num_threads(4)
x = torch.randn(64, 500); [torch.mm(x, x.T).sum() for _ in range(20)]      # torch threads before the forks
w = lagged.make_lagged(2, sigma=0.65625)
for i in range(int(sys.argv[1])):
    src = OnlineSource({'w': w}, [('w', 0), ('w', 1)], 4, 60, workers=2, prefetch=3)
    src.get(5, 'cpu')                                                         # batches 6-7 still in flight
    src.close()
    assert src.pool is None
def workers():   # descendants from /proc (pgrep would count its own shell), minus the forkserver
    tab = {}         # and the resource tracker, which live on; pool workers are forkserver children
    for d in os.listdir('/proc'):
        try:
            if d.isdigit():
                ppid = int(open(f'/proc/{d}/stat').read().rsplit(')', 1)[1].split()[1])
                tab[int(d)] = (ppid, open(f'/proc/{d}/cmdline', 'rb').read())
        except OSError:
            pass
    out, todo = [], [os.getpid()]
    while todo:
        p = todo.pop()
        for k, (pp, cmd) in tab.items():
            if pp == p:
                todo.append(k)
                if b'forkserver' not in cmd and b'resource_tracker' not in cmd:
                    out.append(k)
    return out
left = workers()
src = OnlineSource({'w': w}, [('w', 0)], 4, 60, workers=2, prefetch=3)      # never closed: atexit closes it
src.get(5, 'cpu')
print('closes ok', i + 1, 'workers left', len(left))
"""


def test_close_with_batches_in_flight_does_not_hang():
    """Pool.terminate() with tasks in flight deadlocked (the previous close, reproduced on
    cpu-angad). The loop runs in a subprocess so that a hang fails this test instead of the suite;
    the last source is never closed, so the process exit runs the atexit close."""
    import subprocess
    import sys
    r = subprocess.run([sys.executable, '-c', _CLOSE_LOOP, '40'], capture_output=True, text=True, timeout=300,
                       env=dict(os.environ, PYTHONPATH='.'))
    assert r.returncode == 0, r.stderr[-2000:]
    assert 'closes ok 40 workers left 0' in r.stdout


def _batches(src, steps):
    out = [src.get(b, 'cpu') for b in steps]
    src.close()
    return out


def test_forkserver_batches_equal_fork_batches(lag2):
    """The forkserver pool (default) gives the same batches as the forked pool, bit for bit: online
    paths on a stochastic world, the staged schedule, the fixed-data store and a label table."""
    tag = 'l4_arena_s4_hd_staged'
    arena = bridge.worlds_from_predictions(L4, [tag])[tag]
    sched = bridge.training_blocks(L4, [tag])[tag]['hd_sigma_schedule']
    st, ac = bridge.store_paths(lag2, 40, 30, 7)
    lab = np.arange(lag2.N) % 3
    cases = [(dict(worlds={'lag': lag2}, nets=[('lag', 0), ('lag', 1)]), [0, 1, 2, 7]),
             (dict(worlds={tag: arena}, nets=[(tag, 20)], schedules={tag: sched}), [0, 1, 40_000, 40_001]),
             (dict(worlds={'lag': lag2}, nets=[('lag', 3)], store={'lag': (st, ac)}, store_seed=7), [5, 6]),
             (dict(worlds={'lag': lag2}, nets=[('lag', 0)], labels={'lag': lab}), [3, 4])]
    for kw, steps in cases:
        a = _batches(OnlineSource(B=4, T=30, workers=2, prefetch=2, start_method='fork', **kw), steps)
        b = _batches(OnlineSource(B=4, T=30, workers=2, prefetch=2, start_method='forkserver', **kw), steps)
        for x, y in zip(a, b):
            assert all(torch.equal(u, v) for u, v in zip(x, y)), kw['nets']
    assert int(a[0][2].max()) == 2                                     # the label table reached the workers


def test_forkserver_workers_are_not_children_of_the_trainer(lag2):
    """A worker's parent is the forkserver, so it cannot inherit the trainer's CUDA state or threads;
    with start_method='fork' the parent is the trainer."""
    for method, child in (('forkserver', False), ('fork', True)):
        src = OnlineSource({'lag': lag2}, [('lag', 0)], 4, 30, workers=2, prefetch=1, start_method=method)
        ppids = {src.pool.apply(os.getppid) for _ in range(4)}
        src.close()
        assert (ppids == {os.getpid()}) == child, (method, ppids, os.getpid())


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
def test_pinned_copy_gives_the_same_tensors(lag2):
    from project7_retention.training.sampler import to_device
    parts = [bridge.online_batch(lag2, bridge.layout(lag2), 2, 30, s, 1) for s in (0, 1)]
    for x, y in zip(to_device(parts, 'cuda', pin=False), to_device(parts, 'cuda', pin=True)):
        assert torch.equal(x, y)


# ---------------------------------------------------------------- 6. prediction file and a run
@pytest.mark.parametrize('tag', ['rooms_translation', 'cue_lag_L2', 'contrast_corrected_c5'])
def test_world_from_prediction_entry(tag):
    doc = json.load(open(PRED))['entries'][tag]['document']
    w = bridge.world_from_entry(doc)
    assert w.spec_hash() == doc['spec_hash']


def test_cpu_training_run(tmp_path):
    a = train.parser().parse_args(['--nets', 'cue_lag_L2:0-1', '--out', str(tmp_path / 'run'), '--n-steps', '3',
                                   '--workers', '0', '--keep-ckpts', '0', '--log-every', '1',
                                   '--loss-log', str(tmp_path / 'loss.json')])
    train.train(a)
    dirs = sorted((tmp_path / 'run').glob('*/seed_*'))
    assert len(dirs) == 2 and all((d / 'ckpt_final.pt').exists() for d in dirs)
    cfg = json.load(open(dirs[0] / 'config.json'))
    assert cfg['loss_mask'] and cfg['layout']['obs_dim'] == 149 and cfg['k'] == 5
    log = json.load(open(tmp_path / 'loss.json'))
    assert len(log['logs'][0]['loss']) == 3 and all(np.isfinite(log['logs'][0]['loss']))
    with pytest.raises(FileExistsError):
        train.train(a)


# ---------------------------------------------------------------- 7. L4 as registered
def test_landmark_corrected_heading_is_the_full_block_of_the_reading():
    world = layouts.make('arena', symmetry='s4', hd='landmark_corrected', hd_drift=0.2)
    lay = bridge.layout(world)
    assert [(c.name, c.kind) for c in lay.act] == [('speed', 'bit'), ('hd', 'hd_block')]
    assert np.array_equal(lay.hd_table, np.eye(4))
    st, ac = bridge.paths(world, 8, 200, (4,))
    enc = bridge.encode(world, lay, st, ac, obs_seed=4, batch=2)
    ref = world.observe(st, ac, seed=4, batch=2)
    assert np.array_equal(enc['act'][..., 1:5], np.eye(4, dtype=np.float32)[ref['hd'][:, :-1]])
    # the input is the drifting reading, not the true heading: the two differ on some steps
    heading = world.pose[st[:, :-1], 2]
    assert (ref['hd'][:, :-1] != heading).any() and (ref['hd'][:, :-1] == heading).any()


@pytest.fixture(scope='module')
def l4_plan():
    return launch.plan(L4, 'L4')


def test_l4_plan_follows_the_training_blocks(l4_plan):
    blocks = bridge.training_blocks(L4)
    nets = [n for j in l4_plan for n in j['nets']]
    assert len(nets) == 185 == 5 * len(blocks) and len(set(nets)) == 185
    for j in l4_plan:
        tags = {t for t, _ in j['nets']}
        assert len(j['nets']) <= 32
        assert {s for _, s in j['nets']} <= set(range(20, 25))
        assert (j['k'], j['hidden'], j['n_steps'], j['log_ckpts'], j['source']) == (5, 500, 320_000, 40, 'online')
        assert j['init'] == ('j3_comp' if tags == {'rooms_translation'} else 'seed')       # one init per ensemble
        assert 'rooms_translation' not in tags or tags == {'rooms_translation'}
        assert j['gated'] == any(t.startswith('contrast_corrected_c') for t in tags)
        assert j['gated'] == all(t.startswith('contrast_corrected_c') for t in tags)
        cmd = launch.command(j, launch_args())
        assert cmd[cmd.index('--init') + 1] == j['init'] and cmd[cmd.index('--n-steps') + 1] == '320000'
    gated = [j['gated'] for j in l4_plan]
    assert gated == sorted(gated) and sum(len(j['nets']) for j in l4_plan if j['gated']) == 35
    staged = [j for j in l4_plan if any(t == 'l4_arena_s4_hd_staged' for t, _ in j['nets'])]
    assert len(staged) == 1 and staged[0]['act'] == 3                 # the harmonic graph
    sel = launch.plan(L4, 'L4', tags=['l4_arena_s4_hd_staged', 'rooms_translation'])
    assert sorted((len(j['nets']), j['init']) for j in sel) == [(5, 'j3_comp'), (5, 'seed')]
    with pytest.raises(KeyError):
        launch.plan(L4, 'L4', tags=['no_such_entry'])


def launch_args(**kw):
    import argparse
    return argparse.Namespace(**(dict(predictions=L4, runs='runs', experiment='L4', compile='reduce-overhead',
                                      workers=8) | kw))


def test_plan_without_training_block_keeps_the_old_settings():
    jobs = launch.plan(PRED, 'L4')
    assert sum(len(j['nets']) for j in jobs) == 160
    for j in jobs:
        assert {s for _, s in j['nets']} == set(range(5)) and j['init'] == 'seed'
        assert (j['k'], j['hidden'], j['n_steps'], j['log_ckpts']) == (5, 500, 320_000, 40)
    l8 = launch.plan(L4, 'L8', tags=['rooms_translation'])     # the arm overrides the block's k
    assert sorted(j['k'] for j in l8) == [1, 2, 4, 8] and {j['init'] for j in l8} == {'j3_comp'}


@pytest.mark.parametrize('pred, tag, digest', [
    (PRED, 'cue_lag_L2', '1f516d5d963dc255'), (PRED, 'rooms_translation', '4435ef97db046730'),
    (L4, 'arena_s4_hd_harmonic1', '53d6c67845d397be'), (L4, 'l4_cue_lag_refractory_L8', 'c138dd3459a11c92')])
def test_config_hash_unchanged_without_schedule(pred, tag, digest):
    """Digests recorded from train.py before the training block, the report loss and the store."""
    w = bridge.worlds_from_predictions(pred, [tag])[tag]
    a = train.parser().parse_args(['--nets', f'{tag}:0-1', '--out', 'x', '--predictions', pred])
    lay = bridge.layout(w)
    assert train.digest(train.config_of(a, tag, w, lay, lay.loss_mask)) == digest
    sched = bridge.training_blocks(L4, ['l4_arena_s4_hd_staged'])['l4_arena_s4_hd_staged']['hd_sigma_schedule']
    assert train.digest(train.config_of(a, tag, w, lay, lay.loss_mask, sched)) != digest


def _hd_residual(world, src, b, seed):
    """act hd columns of network 0, batch b, minus the noise-free harmonic table at the states."""
    _, act, _ = src.get(b, 'cpu')
    st, _ = bridge.paths(world, 8, 200, (bridge.ONLINE_STREAM, seed, b))
    return act[0, ..., 1:3].numpy().astype(np.float64) - world.channels['hd'].mean()[st[:, :200]]


def test_staged_hd_noise_follows_the_schedule():
    tag = 'l4_arena_s4_hd_staged'
    world = bridge.worlds_from_predictions(L4, [tag])[tag]           # the end world: spec hash checked
    assert world.params['hd'] == 'harmonic1' and world.channels['hd'].sigma == 0
    sched = bridge.training_blocks(L4, [tag])[tag]['hd_sigma_schedule']
    assert sched == layouts.STAGED
    src = OnlineSource({tag: world}, [(tag, 20)], 8, 200, workers=0, prefetch=1, schedules={tag: sched})
    for b, want in ((0, 64.0), (40_000, 32.0), (80_000, 0.0), (320_000, 0.0)):
        r = _hd_residual(world, src, b, 20)
        if want == 0:
            assert np.all(r == 0), b
        else:
            assert abs(r.std() / want - 1) < 0.05 and abs(r.mean()) < 4 * want / np.sqrt(r.size), (b, r.std())
    # the same world without the block: no noise at any update
    plain = OnlineSource({tag: world}, [(tag, 20)], 8, 200, workers=0, prefetch=1)
    for b in (0, 40_000):
        assert np.all(_hd_residual(world, plain, b, 20) == 0)
    # the same batches through forked workers
    w2 = OnlineSource({tag: world}, [(tag, 20)], 8, 200, workers=2, prefetch=2, schedules={tag: sched})
    assert torch.equal(w2.get(40_000, 'cpu')[1], src.get(40_000, 'cpu')[1])
    w2.close()


class _Proc:
    def __init__(self, rc=0):
        self.rc, self.killed = rc, False

    def poll(self):
        return self.rc

    def terminate(self):
        self.killed = True


def _jobs():
    return [dict(id=i, nets=[0] * n, gated=g, n_steps=1000) for i, n, g in
            (('a', 30, False), ('b', 5, False), ('g', 18, True))]


def test_launcher_runs_the_contrast_sweep_last_and_only_with_go(tmp_path):
    started = []
    start = lambda j, f: started.append(j['id']) or _Proc()               # noqa: E731
    run = lambda: launch.execute(_jobs(), tmp_path, start, stagger=0, tick=0, log=lambda m: None)  # noqa: E731
    assert run() == 'waiting' and started == ['a', 'b']
    assert (tmp_path / 'WAITING_CONTRAST').exists() and not (tmp_path / 'DONE').exists()
    assert not (tmp_path / 'CONTRAST_GO').exists()                      # never written by the launcher
    (tmp_path / 'CONTRAST_GO').write_text('6.0\n')
    assert run() == 'done' and started == ['a', 'b', 'g']               # finished ensembles skipped
    assert (tmp_path / 'DONE').exists()


def test_launcher_failure_blocks_done(tmp_path):
    (tmp_path / 'CONTRAST_GO').write_text('6.0\n')
    started = []
    start = lambda j, f: started.append(j['id']) or _Proc(1 if j['id'] == 'b' else 0)   # noqa: E731
    assert launch.execute(_jobs(), tmp_path, start, stagger=0, tick=0, log=lambda m: None) == 'failed'
    assert started == ['a', 'b'] and (tmp_path / 'FAILED').exists() and not (tmp_path / 'DONE').exists()
    assert (tmp_path / 'logs' / 'ensemble_b.failed').read_text() == 'exit code 1\n'


def _log(ms_per_update, compile_s=500.0, steps=range(1000, 14_000, 1000), head='ensemble S=5 ...\n'):
    return head + ''.join(f'step {n:>6}/320000 mean pred loss 0.01000 {(compile_s + ms_per_update * n / 1000) / n * 1000:.1f}'
                          f' ms/step peak 9.00 GB eta 1 min\n' for n in steps)


def test_measured_step_time_excludes_compile_and_follows_a_resume():
    assert abs(launch.measured_ms(_log(40.0)) - 40.0) < 0.2
    naive = float(_log(40.0).splitlines()[-1].split()[6])           # cumulative, compile included
    assert naive > 75
    assert launch.measured_ms(_log(40.0, steps=range(1000, 2001, 1000))) is None     # one row past 2,000
    assert launch.measured_ms(_log(40.0, steps=range(1000, 2000, 500))) is None      # none past 2,000
    # a resumed process: its rows count updates from the resume step; only its own rows are used
    resumed = _log(40.0) + 'ensemble S=5 ...\nresumed from x.pt at step 13000\n' + ''.join(
        f'step {13000 + n:>6}/320000 mean pred loss 0.01 {(300 + 25.0 * n / 1000) / n * 1000:.1f} ms/step\n'
        for n in range(1000, 9000, 1000))
    assert abs(launch.measured_ms(resumed) - 25.0) < 0.2 and launch.progress(resumed) == 21000
    assert launch.progress('') == 0
    assert launch.compile_s('ensemble S=5\nfirst step (incl. compile) 422s peak 1.52 GB\n') == 422.0
    assert launch.compile_s(_log(40.0)) is None


def test_prediction_counts_one_compile_per_unstarted_ensemble():
    jobs = [dict(id='a', nets=[0] * 5, n_steps=1000), dict(id='b', nets=[0] * 5, n_steps=1000)]
    upd = 1000 * launch.step_ms_at(5) / 3.6e6
    fresh = {k: dict(ms=None, step=0, done=False, alone=True) for k in 'ab'}
    assert abs(launch.predict(jobs, fresh, 0.0) - 2 * (upd + launch.COMPILE_S / 3600)) < 1e-12
    started = fresh | {'a': dict(ms=None, step=0, done=False, alone=True, started=True, compile=300.0)}
    assert abs(launch.predict(jobs, started, 0.0) - (2 * upd + 300.0 / 3600)) < 1e-12     # measured compile
    assert abs(launch.predict(jobs, fresh, 0.0, pair_small=True, pair_factor=1.5)
               - 2 * (1.5 * upd + launch.COMPILE_S / 3600) / 2) < 1e-12                # paired: half


class _Sim:
    """A fake clock and fake train.py processes that write their log lines as fake time passes."""

    def __init__(self, ms, compile_s=100.0):
        self.t, self.ms, self.compile_s, self.procs, self.spans = 0.0, ms, compile_s, [], {}

    def clock(self):
        return self.t

    def sleep(self, dt):
        self.t += dt
        for p in self.procs:
            p.write()

    def start(self, job, logfile):
        p = _SimProc(self, job, logfile)
        self.procs.append(p)
        self.spans[job['id']] = [self.t, None]
        return p


class _SimProc:
    def __init__(self, sim, job, logfile):
        self.sim, self.job, self.f, self.t0, self.killed = sim, job, logfile, sim.t, False
        self.ms = sim.ms[job['id']]
        self.write()

    def steps(self):
        return int(min(self.job['n_steps'], max(0.0, self.sim.t - self.t0 - self.sim.compile_s) / self.ms * 1000))

    def write(self):
        n = self.steps()
        rows = range(1000, n + 1, 1000)
        first = f'first step (incl. compile) {self.sim.compile_s:.0f}s peak 1 GB\n' if n else ''
        self.f.write_text(f'ensemble S={len(self.job["nets"])}\n' + first + ''.join(
            f'step {k:>6}/{self.job["n_steps"]} mean pred loss 0.01 {(self.sim.compile_s + self.ms * k / 1000) / k * 1000:.1f}'
            f' ms/step\n' for k in rows))

    def poll(self):
        if self.steps() >= self.job['n_steps']:
            if self.sim.spans[self.job['id']][1] is None:
                self.sim.spans[self.job['id']][1] = self.sim.t
            return 0
        return None

    def terminate(self):
        self.killed = True


def _sim_jobs(sizes, n_steps=None):
    """Ids starting with 'g' are gated (the contrast sweep)."""
    return [dict(id=k, nets=[0] * n, gated=k.startswith('g'), n_steps=(n_steps or {}).get(k, 20_000)) for k, n in sizes]


def _sim_run(tmp_path, sizes, ms, budget, n_steps=None, **kw):
    sim = _Sim(ms)
    got = launch.execute(_sim_jobs(sizes, n_steps), tmp_path, sim.start, budget_hours=budget, clock=sim.clock,
                         sleep=sim.sleep, log=lambda m: None, **kw)
    return got, sim


def test_budget_guard_runs_everything_within_budget(tmp_path):
    sizes = (('a', 30), ('b', 25), ('c', 5))
    ms = {k: launch.step_ms_at(n) for k, n in sizes}                 # the bench step times
    got, sim = _sim_run(tmp_path, sizes, ms, budget=1.0)
    assert got == 'done' and list(sim.spans) == ['a', 'b', 'c'] and not (tmp_path / 'PAUSED_BUDGET').exists()
    used = float((tmp_path / 'GPU_HOURS').read_text())
    want = sum(100 + 20_000 * ms[k] / 1000 for k in ms) / 3600       # compile + updates, one at a time
    assert want <= used < want + 3 * 90 / 3600                       # plus at most a stagger and a tick each


def test_budget_guard_pauses_and_never_kills(tmp_path):
    """The first ensemble runs 10x slower than the bench: before the second start the prediction
    exceeds the budget, so nothing more starts and the first ensemble runs to its end."""
    sizes = (('a', 30), ('b', 25), ('c', 5))
    ms = {k: 10 * launch.step_ms_at(n) for k, n in sizes}
    bench = launch.predict(_sim_jobs(sizes), {k: dict(ms=None, step=0, done=False, alone=True) for k, _ in sizes}, 0.0)
    budget = 2 * bench                                               # the bench prediction fits
    got, sim = _sim_run(tmp_path, sizes, ms, budget)
    assert got == 'paused' and list(sim.spans) == ['a']
    assert sim.spans['a'][1] is not None and not sim.procs[0].killed     # ran to its end
    text = (tmp_path / 'PAUSED_BUDGET').read_text()
    assert "not started: ['b', 'c']" in text and float(text.split('predicted total ')[1].split()[0]) > budget
    assert (tmp_path / 'logs' / 'ensemble_a.done').exists() and not (tmp_path / 'DONE').exists()


def test_budget_guard_uses_every_measured_ensemble(tmp_path):
    """a and b run at the bench rate, c (5 networks) 3x slower; d is long (200,000 updates). With
    c's measurement the predicted time of d exceeds the budget and d is not started; the same
    prediction without c's measurement stays within it."""
    sizes = (('a', 30), ('b', 25), ('c', 5), ('d', 5))
    ms = {k: launch.step_ms_at(n) for k, n in sizes}
    ms['c'] *= 3
    n_steps = {'d': 200_000}
    got, sim = _sim_run(tmp_path, sizes, ms, 1.7, n_steps)
    assert got == 'paused' and list(sim.spans) == ['a', 'b', 'c'] and all(sp[1] is not None for sp in sim.spans.values())
    assert "not started: ['d']" in (tmp_path / 'PAUSED_BUDGET').read_text()
    used = float((tmp_path / 'GPU_HOURS').read_text())
    jobs = _sim_jobs(sizes, n_steps)
    done = {k: dict(ms=ms[k], step=20_000, done=True, alone=True, compile=100.0) for k in 'abc'}
    d = {'d': dict(ms=None, step=0, done=False, alone=True)}
    with_c = launch.predict(jobs, done | d, used)
    without_c = launch.predict(jobs, done | {'c': dict(ms=None, step=20_000, done=True, alone=True, compile=100.0)} | d,
                               used)
    assert with_c > 1.7 > without_c and abs(float((tmp_path / 'PAUSED_BUDGET').read_text().split(
        'predicted total ')[1].split()[0]) - with_c) < 0.01


def test_small_ensembles_run_in_pairs_only_next_to_each_other(tmp_path):
    sizes = (('a', 30), ('b', 20), ('c', 5), ('d', 5), ('e', 5))
    ms = {k: launch.step_ms_at(n) for k, n in sizes}
    got, sim = _sim_run(tmp_path, sizes, ms, budget=10.0, pair_small=True, pair_factor=1.5)
    assert got == 'done'
    sp = sim.spans
    overlap = lambda x, y: sp[x][0] < sp[y][1] and sp[y][0] < sp[x][1]      # noqa: E731
    assert not any(overlap(big, k) for big in 'ab' for k in sp if k != big)    # 20 or more networks: alone
    assert overlap('c', 'd') and sp['e'][0] >= min(sp['c'][1], sp['d'][1])   # at most two at once
    for t in np.linspace(0, sim.t, 500):
        assert sum(sp[k][0] <= t < sp[k][1] for k in sp) <= 2
    got1, sim1 = _sim_run(tmp_path / 'one', sizes, ms, budget=10.0)          # without the flag: one at a time
    assert not any(sim1.spans[x][0] < sim1.spans[y][1] and sim1.spans[y][0] < sim1.spans[x][1]
                   for x in sim1.spans for y in sim1.spans if x < y)


def test_ungated_cap_excludes_the_contrast_ensembles(tmp_path):
    """The gated ensemble g is long (200,000 updates): with it the total exceeds the cap, without it
    the ungated ensembles fit. They all run; g waits for CONTRAST_GO; nothing pauses."""
    sizes, n_steps = (('a', 30), ('b', 5), ('g', 18)), {'g': 200_000}
    ms = {k: launch.step_ms_at(n) for k, n in sizes}
    fresh = {k: dict(ms=None, step=0, done=False, alone=True) for k, _ in sizes}
    jobs = _sim_jobs(sizes, n_steps)
    ungated = launch.predict([j for j in jobs if not j['gated']], fresh, 0.0)
    cap = 2 * ungated
    assert launch.predict(jobs, fresh, 0.0) > cap                  # the old rule would pause at once
    got, sim = _sim_run(tmp_path, sizes, ms, cap, n_steps)
    assert got == 'waiting' and list(sim.spans) == ['a', 'b'] and not (tmp_path / 'PAUSED_BUDGET').exists()
    assert 'CONTRAST_GO absent' in (tmp_path / 'WAITING_CONTRAST').read_text()
    assert not (tmp_path / 'GPU_HOURS_CONTRAST').exists()


@pytest.mark.parametrize('go, want', [('', 'waiting'), ('cap 0.1 hours\n', 'paused'), ('cap 5 hours\n', 'done')])
def test_contrast_ensembles_use_the_cap_in_contrast_go(tmp_path, go, want):
    """g needs about 1.4 GPU hours (compile + 200,000 updates at the bench step time of 18
    networks). A CONTRAST_GO without a number starts nothing; a cap of 0.1 hours pauses g before
    its start; a cap of 5 hours runs it. The ungated cap does not apply to g."""
    sizes, n_steps = (('a', 5), ('g', 18)), {'g': 200_000}
    ms = {k: launch.step_ms_at(n) for k, n in sizes}
    (tmp_path / 'CONTRAST_GO').write_text(go)
    got, sim = _sim_run(tmp_path, sizes, ms, 0.5, n_steps)          # 0.5 h: enough for a, not for g
    assert got == want
    assert list(sim.spans) == (['a', 'g'] if want == 'done' else ['a'])
    if want == 'waiting':
        assert 'no cap' in (tmp_path / 'WAITING_CONTRAST').read_text()
    if want == 'paused':
        text = (tmp_path / 'PAUSED_BUDGET').read_text()
        assert 'contrast:' in text and "not started: ['g']" in text
        assert float(text.split('predicted total ')[1].split()[0]) > 0.1
    if want == 'done':
        assert float((tmp_path / 'GPU_HOURS_CONTRAST').read_text()) > 1.0 > float((tmp_path / 'GPU_HOURS').read_text())
    assert launch.contrast_cap(tmp_path / 'CONTRAST_GO') == {'': None, 'cap 0.1 hours\n': 0.1, 'cap 5 hours\n': 5.0}[go]


def test_gpu_hours_carry_over_reruns(tmp_path):
    (tmp_path / 'GPU_HOURS').write_text('25.58\n')
    got, sim = _sim_run(tmp_path, (('a', 5),), {'a': 10.0}, budget=25.6)
    assert got == 'paused' and not sim.spans                       # 25.58 used + 0.07 remaining > 25.6
    got, sim = _sim_run(tmp_path / 'fresh', (('a', 5),), {'a': 10.0}, budget=25.6)
    assert got == 'done' and list(sim.spans) == ['a']


def test_record_code_refuses_changed_code(tmp_path, monkeypatch):
    f = tmp_path / 'a.py'
    f.write_text('x = 1\n')
    monkeypatch.setattr(launch, 'CODE', (str(f),))
    launch.record_code(tmp_path, PRED)
    launch.record_code(tmp_path, PRED)                 # same code: fine
    f.write_text('x = 2\n')
    with pytest.raises(RuntimeError, match='differs'):
        launch.record_code(tmp_path, PRED)
    # an accepted change: a new record, only with CODE_CHANGE.txt; the old record is untouched
    old = (tmp_path / 'code_sha256.txt').read_text()
    with pytest.raises(RuntimeError, match='CODE_CHANGE'):
        launch.record_code(tmp_path, PRED, 'code_sha256_v2.txt')
    (tmp_path / 'CODE_CHANGE.txt').write_text('reason\n')
    launch.record_code(tmp_path, PRED, 'code_sha256_v2.txt')
    launch.record_code(tmp_path, PRED, 'code_sha256_v2.txt')        # same code: fine
    assert (tmp_path / 'code_sha256.txt').read_text() == old
    assert (tmp_path / 'code_sha256_v2.txt').read_text() != old
    f.write_text('x = 3\n')
    with pytest.raises(RuntimeError, match='differs'):
        launch.record_code(tmp_path, PRED, 'code_sha256_v2.txt')


# ---------------------------------------------------------------- 8. L4d and the report readout
def test_fixed_store_and_heldout(lag2):
    st, ac = bridge.store_paths(lag2, 50, 30, 7, chunk=16)
    st2, ac2 = bridge.store_paths(lag2, 50, 30, 7)
    assert st.shape == (50, 31) and ac.shape == (50, 30) and st.dtype == np.int32 and ac.dtype == np.int8
    assert np.array_equal(st, st2) and np.array_equal(ac, ac2)          # chunking does not matter
    assert not np.array_equal(bridge.store_paths(lag2, 50, 30, 8)[0], st)
    ho, _ = bridge.heldout_paths(lag2, 40, 30)
    rows = {r.tobytes() for r in st}
    assert not any(r.tobytes() in rows for r in ho)
    i1, i2 = bridge.store_draw(50, 8, 0, 5), bridge.store_draw(50, 8, 0, 5)
    assert np.array_equal(i1, i2) and len(set(i1.tolist())) == 8
    assert not np.array_equal(i1, bridge.store_draw(50, 8, 0, 6)) and not np.array_equal(i1, bridge.store_draw(50, 8, 1, 5))
    lay = bridge.layout(lag2)
    src = OnlineSource({'lag': lag2}, [('lag', 0)], 8, 30, workers=0, prefetch=1, store={'lag': (st, ac)}, store_seed=7)
    o, a, _ = src.get(5, 'cpu')
    ref = bridge.encode_paths(lag2, lay, st[i1], ac[i1], 7, i1)
    assert np.array_equal(o[0, ..., :147].mul(255).round().to(torch.uint8).numpy(), ref['u8'])
    assert np.array_equal(a[0].numpy(), ref['act'])
    on = OnlineSource({'lag': lag2}, [('lag', 0)], 8, 30, workers=0, prefetch=1)
    assert not torch.equal(on.get(5, 'cpu')[0], o)
    with pytest.raises(ValueError, match='do not combine'):
        OnlineSource({'lag': lag2}, [('lag', 0)], 8, 30, workers=0, schedules={'lag': layouts.STAGED},
                     store={'lag': (st, ac)})


def test_store_observation_noise_is_fixed_per_path():
    world = matched.make_matched('doorway_cue', sigma=0.7)               # Gaussian observation noise
    lay = bridge.layout(world)
    st, ac = bridge.store_paths(world, 12, 40, 1)
    x = bridge.encode_paths(world, lay, st[[3, 5]], ac[[3, 5]], 1, np.array([3, 5]))
    y = bridge.encode_paths(world, lay, st[[5, 9]], ac[[5, 9]], 1, np.array([5, 9]))
    assert np.array_equal(x['extra'][1], y['extra'][0])                    # path 5: same noise in both
    z = bridge.encode(world, lay, st[[3, 5]], ac[[3, 5]], 1, batch=0)    # batch encoding: noise moves
    assert not np.array_equal(z['extra'][1], y['extra'][0])


def _fixed_run(tmp_path, name, heldout):
    a = train.parser().parse_args(['--nets', 'cue_lag_L2:0-1', '--out', str(tmp_path / name), '--n-steps', '3',
                                   '--hidden', '64', '--workers', '0', '--keep-ckpts', '0', '3', '--log-every', '1',
                                   '--source', 'fixed',
                                   '--store-paths', '32', '--store-seed', '3', '--heldout-paths', str(heldout),
                                   '--loss-log', str(tmp_path / f'{name}.json')])
    train.train(a)
    return json.load(open(tmp_path / f'{name}.json'))


def test_fixed_source_training_logs_heldout_loss(tmp_path):
    log = _fixed_run(tmp_path, 'f16', 16)
    for lg in log['logs']:
        assert lg['heldout_steps'] == [0, 3] and all(np.isfinite(lg['heldout_loss']))
    cfg = json.load(open(next((tmp_path / 'f16').glob('*/seed_00')) / 'config.json'))
    assert cfg['source'] == 'fixed' and cfg['store']['paths'] == 32 and cfg['store']['heldout_paths'] == 16
    # the held-out evaluation does not touch the training stream
    other = _fixed_run(tmp_path, 'f8', 8)
    assert [lg['loss'] for lg in other['logs']] == [lg['loss'] for lg in log['logs']]
    assert other['logs'][0]['heldout_loss'] != log['logs'][0]['heldout_loss']


def test_report_readout_learns_a_recoverable_label_only(tmp_path):
    """Label = the true heading of every state of the fourfold arena. With the full compass the
    heading is in the input (positive); with hd = 'const' the views are fourfold symmetric and
    the heading has no information at all, so accuracy must stay at chance 0.25 (negative)."""
    world = bridge.worlds_from_predictions(L4, ['arena_s4_hd_full'])['arena_s4_hd_full']
    labels = tmp_path / 'heading.npz'
    np.savez(labels, label=world.pose[:, 2].astype(np.int64))
    a = train.parser().parse_args(['--nets', 'arena_s4_hd_full:20-20', 'arena_s4_hd_const:20-20', '--predictions', L4,
                                   '--out', str(tmp_path / 'rep'), '--n-steps', '300', '--hidden', '64',
                                   '--workers', '0', '--keep-ckpts', '0', '--log-every', '10', '--no-ckpt',
                                   '--report-labels', str(labels), '--report-weight', '1.0',
                                   '--loss-log', str(tmp_path / 'rep.json')])
    train.train(a)
    full, const = (np.array(lg['report_acc']) for lg in json.load(open(tmp_path / 'rep.json'))['logs'])
    assert full[-5:].mean() > 0.6 and full[-5:].mean() > full[:3].mean() + 0.2
    assert 0.15 < const[-10:].mean() < 0.35



# ---------------------------------------------------------------- 9. link 2: truncation, compressed replay
LM = 'project7_retention/predictions/L_mechanism.json'


def _grads_with_trunc(trunc, Tl=40):
    torch.manual_seed(0)
    nets = [train.build_net(147, 5, 5, 64, s, trunc=trunc) for s in (0, 1)]
    g = torch.Generator().manual_seed(1)
    obs, act = torch.rand(2, 2, Tl + 1, 147, generator=g), torch.rand(2, 2, Tl, 5, generator=g)
    torch.manual_seed(2)
    state, nm, nr, aidx = train.draw_noise(2, 2, Tl, 8, 5, 64, 'cpu')
    for i, m in enumerate(nets):
        m.eval()
        with torch.no_grad():
            m(obs[i], act[i], aidx, state[i], nm[i], nr[i])
        m.train()
    params, _ = stack_module_state(nets)
    leaves = {k: v.detach().requires_grad_(k in r3.TRAINABLE) for k, v in params.items()}
    base, buffers = copy.deepcopy(nets[0]).train(), dict(nets[0].named_buffers())
    room = torch.full((2, 2, Tl), -1, dtype=torch.long)
    return _run(train.make_grad_fn(base, buffers), leaves, (obs, act, room, torch.zeros(2), state, nm, nr, aidx))


def test_tbptt_window_at_the_path_length_is_full_bptt():
    g_full, (l_full, _) = _grads_with_trunc(None)            # trunc = T = 200 > the 40-step path
    g_w, (l_w, _) = _grads_with_trunc(40)                    # W = path length
    assert torch.equal(l_full, l_w) and all(torch.equal(g_full[k], g_w[k]) for k in r3.TRAINABLE)
    g_cut, _ = _grads_with_trunc(20)                         # a cut at t = 20, inside the anchor range (anchors < 35)
    assert not all(torch.equal(g_full[k], g_cut[k]) for k in r3.TRAINABLE)


def _input_grad(trunc, t, Tl=20):
    core = train.build_net(147, 5, 5, 64, 0, trunc=trunc).core
    g = torch.Generator().manual_seed(3)
    obs = torch.rand(2, Tl + 1, 147, generator=g).requires_grad_(True)
    act = torch.rand(2, Tl, 5, generator=g)
    h = core._forward_main_trajectory(obs, act, torch.zeros(2, Tl, 64), torch.zeros(2, 64))
    h[:, t].sum().backward()
    return obs.grad.abs().sum(dim=(0, 2))                     # (Tl + 1,) gradient reaching each input step


def test_tbptt_cuts_the_gradient_at_window_boundaries():
    g1 = _input_grad(1, 9)                                   # W = 1: the state at t sees only input t
    assert g1[9] > 0 and g1[8] == 0 and g1[7] == 0
    g4 = _input_grad(4, 9)                                   # W = 4: windows 8-11: inputs 8, 9 reach h_9
    assert g4[9] > 0 and g4[8] > 0 and g4[7] == 0 and g4[:8].sum() == 0
    gf = _input_grad(None, 9)                                # full BPTT: every earlier input reaches h_9
    assert (gf[:10] > 0).all() and gf[10:].sum() == 0


@pytest.fixture(scope='module')
def lag8():
    tag = 'l4_cue_lag_refractory_L8'
    return bridge.worlds_from_predictions(L4, [tag])[tag]


def test_replay_p0_is_the_online_stream(lag8):
    lay = bridge.layout(lag8)
    for b in (0, 3, 17):
        a = bridge.online_batch(lag8, lay, 8, 200, 20, b)
        for p in (0.0, 1e-12):                               # p = 0, and a p > 0 that replaces no path
            x = bridge.online_batch(lag8, lay, 8, 200, 20, b, replay=dict(mode='compress', p=p))
            assert x['replayed'] == 0
            assert all(np.array_equal(a[k], x[k]) for k in ('u8', 'extra', 'act', 'label', 'cues'))
    on = OnlineSource({'w': lag8}, [('w', 20)], 8, 200, workers=2, prefetch=1)
    off = OnlineSource({'w': lag8}, [('w', 20)], 8, 200, workers=2, prefetch=1, replay=dict(mode='sham', p=0.0))
    x, y = _batches(on, [4, 5]), _batches(off, [4, 5])
    assert all(torch.equal(u, v) for bx, by in zip(x, y) for u, v in zip(bx, by))


def test_compression_removes_every_cue_to_payoff_gap(lag8):
    j = bridge.timer_of(lag8)
    st, ac = bridge.paths(lag8, 1, 20_000, (9,))
    cue = np.flatnonzero(j[st[0]] == 0)
    assert len(cue) >= 3 and (j[st[0][cue[:-1] + 1]] == 1).all()      # online: the gap is there
    cs, ca = bridge.compress(lag8, st[0], ac[0])
    jc = j[cs]
    c = np.flatnonzero(jc[:-1] == 0)
    assert len(c) == len(cue) - (jc[-1] == 0) and (jc[c + 1] == 8).all()   # each cue followed by its payoff
    assert not ((jc >= 1) & (jc <= 7)).any() or j[st[0][0]] > 0            # no gap left (except a path that starts in one)
    assert len(ca) == len(cs) - 1 and np.isin(cs, st[0]).all()


def test_replay_matches_the_cue_count_of_the_replaced_path(lag8):
    lay = bridge.layout(lag8)
    exact = total = 0
    jumps = {'compress': 0, 'sham': 0}
    for b in range(24):
        on, _ = bridge.paths(lag8, 8, 200, (bridge.ONLINE_STREAM, 20, b))
        want = bridge.cue_count(lag8, on)
        for mode in jumps:
            x = bridge.online_batch(lag8, lay, 8, 200, 20, b, replay=dict(mode=mode, p=1.0))
            assert x['replayed'] == int((want >= 1).sum())        # every cue-holding path, no other
            exact += int((x['cues'] == want).sum()); total += 8
            jumps[mode] += x['jumps']
    assert exact == total, (exact, total)
    assert jumps['compress'] > 0 and 0.8 <= jumps['sham'] / jumps['compress'] <= 1.25, jumps   # matched jumps
    for target in (0, 1, 2):                                 # cue events are rare (0.57 per 1,000 steps)
        s, a, m, _ = bridge.replay_path(lag8, 200, (bridge.REPLAY_STREAM, 20, 0, target), target)
        jc = bridge.timer_of(lag8)[s]
        assert m and (jc == 0).sum() == target and len(s) == 201 and len(a) == 200 and jc[-1] != 0
        for mode, gap in (('compress', 1), ('sham', 8)):     # every cue with its payoff inside the window
            s2, _, m2, nj = bridge.replay_path(lag8, 200, (bridge.REPLAY_STREAM, 20, 0, target), target, mode)
            j2 = bridge.timer_of(lag8)[s2]
            assert m2 and all(c + gap < len(j2) and j2[c + gap] == 8 for c in np.flatnonzero(j2 == 0))
    assert ((jc[:-1] == 0) <= (jc[1:] == 8)).all()                       # every cue is followed by its payoff


def test_sham_keeps_every_gap_and_jumps_before_the_cue(lag8):
    j = bridge.timer_of(lag8)
    st, ac = bridge.paths(lag8, 1, 20_000, (9,))
    cs, ca = bridge.compress(lag8, st[0], ac[0], 'sham')
    jc = j[cs]
    for c in np.flatnonzero(jc == 0):
        if c + 8 < len(jc):
            assert (jc[c:c + 9] == np.arange(9)).all()            # the cue-to-payoff gap is intact
    keep = bridge.cut(lag8, st[0], 'sham')
    jumps_at = keep[:-1][np.diff(keep) > 1]                         # last kept state before each jump
    nxt = keep[np.searchsorted(keep, jumps_at) + 1]
    assert len(jumps_at) > 0 and (j[st[0][nxt]] == 0).all()         # every jump lands on a cue
    with pytest.raises(ValueError, match='mode'):
        bridge.cut(lag8, st[0], 'other')


def test_per_network_stores_and_cue_log(tmp_path):
    def run(name, extra):
        a = train.parser().parse_args(['--nets', 'cue_lag_L2:0-1', '--out', str(tmp_path / name), '--n-steps', '3',
                                       '--hidden', '64', '--workers', '0', '--keep-ckpts', '0', '--log-every', '1',
                                       '--store-dir', str(tmp_path / 'stores'), '--loss-log', str(tmp_path / f'{name}.json'),
                                       *extra])
        train.train(a)
        return json.load(open(tmp_path / f'{name}.json'))
    log = run('a', ['--source', 'fixed', '--store-paths', '16', '--store-seed-offset', '1000', '--heldout-paths', '8'])
    files = sorted(p.name for p in (tmp_path / 'stores').iterdir())
    assert len(files) == 4 and any('seed1000' in f for f in files) and any('seed1001' in f for f in files)
    s0, s1 = (np.load(tmp_path / 'stores' / f) for f in files if f.endswith('_states.npy'))
    assert s0.shape == (16, 201) and not np.array_equal(s0, s1)            # one store per network
    mtimes = {f: (tmp_path / 'stores' / f).stat().st_mtime_ns for f in files}
    run('b', ['--source', 'fixed', '--store-paths', '16', '--store-seed-offset', '1000', '--heldout-paths', '8'])
    assert {f: (tmp_path / 'stores' / f).stat().st_mtime_ns for f in files} == mtimes   # reused, not rewritten
    assert all(len(lg['cues']) == 3 for lg in log['logs'])
    cfg = json.load(open(next((tmp_path / 'a').glob('*/seed_00')) / 'config.json'))
    assert cfg['store']['seed_offset'] == 1000 and 'seed' not in cfg['store']


def test_replay_run_logs_replaced_paths_and_rejects_worlds_without_timer(tmp_path):
    a = train.parser().parse_args(['--nets', 'l4_cue_lag_refractory_L8:20-20', '--predictions', L4, '--out',
                                   str(tmp_path / 'r'), '--n-steps', '12', '--hidden', '64', '--workers', '0',
                                   '--no-ckpt', '--log-every', '1', '--replay-compress', '1.0',
                                   '--loss-log', str(tmp_path / 'r.json')])
    train.train(a)
    lg = json.load(open(tmp_path / 'r.json'))['logs'][0]
    assert sum(lg['replayed']) > 0 and len(lg['cues']) == 12 and sum(lg['jumps']) > 0
    bad = train.parser().parse_args(['--nets', 'rooms_translation:20-20', '--predictions', L4, '--out',
                                     str(tmp_path / 'x'), '--n-steps', '1', '--workers', '0', '--no-ckpt',
                                     '--replay-compress', '0.5'])
    with pytest.raises(ValueError, match='timer'):
        train.train(bad)


def test_mechanism_and_l4d_plans():
    lm = launch.plan(LM, 'LM')
    nets = [n for j in lm for n in j['nets']]
    assert len(nets) == 50 and len(lm) == 5 and not any(j['gated'] for j in lm)
    assert {t for t, _ in nets} == {'l4_cue_lag_refractory_L8', 'l4_cue_lag_refractory_L32'}
    assert sorted({(j.get('tbptt', 0), j.get('replay_compress', 0), j.get('replay_sham', 0)) for j in lm}) == [
        (0, 0, 0), (0, 0, 1.0), (0, 1.0, 0), (4, 0, 0), (16, 0, 0)]
    cmd = launch.command(next(j for j in lm if j.get('tbptt') == 4), launch_args(predictions=LM))
    assert cmd[cmd.index('--tbptt') + 1] == '4'
    l4d = launch.plan('project7_retention/predictions/L4d.json', 'L4d')
    assert sum(len(j['nets']) for j in l4d) == 140 and not any(j['gated'] for j in l4d)
    forced = next(j for j in l4d if j.get('report_weight') and j['source'] == 'fixed')
    with pytest.raises(ValueError, match='report-labels'):
        launch.command(forced, launch_args())
    cmd = launch.command(forced, launch_args(report_labels='labels.npz'))
    assert cmd[cmd.index('--store-seed-offset') + 1] == '1000' and cmd[cmd.index('--report-labels') + 1] == 'labels.npz'



def test_split_plans_cover_the_full_plans():
    for full, halves in (('L6', ('L6_250', 'L6_1000')), ('L8', ('L8_k12', 'L8_k48'))):
        ids = {j['id']: j['gated'] for j in launch.plan(L4, full)}
        parts = [{j['id']: j['gated'] for j in launch.plan(L4, h)} for h in halves]
        assert not set(parts[0]) & set(parts[1]) and {**parts[0], **parts[1]} == ids



# ---------------------------------------------------------------- 10. full-paper brief: M1, M3, M7
def test_payoff_labels_mark_the_pending_payoff(lag8):
    lab, j = bridge.payoff_labels(lag8), bridge.timer_of(lag8)
    lr = lag8.latents['last_room']
    assert set(np.unique(lab)) == {-1, 0, 1}
    assert (lab[(j < 0) | (j >= 8)] == -1).all() and (lab[(j >= 0) & (j <= 7)] >= 0).all()
    assert (lab[lab >= 0] == np.where(lr.label[lab >= 0] == list(lr.values).index('A'), 0, 1)).all()
    with pytest.raises(ValueError, match='timer'):
        bridge.payoff_labels(layouts.make('rooms', mode='translation', side=6))


def test_per_network_report_weights_and_path_length(tmp_path):
    w = bridge.worlds_from_predictions(PRED, ['cue_lag_L2'])['cue_lag_L2']
    np.savez(tmp_path / 'lab.npz', cue_lag_L2=bridge.payoff_labels(w))
    assert train.parse_weights(['a:0-1@0.1', 'b:3-3'], 0.0) == [0.1, 0.1, 0.0]
    assert train.parse_nets(['a:0-1@0.1', 'b:3-3']) == [('a', 0), ('a', 1), ('b', 3)]
    a = train.parser().parse_args(['--nets', 'cue_lag_L2:0-0@0', 'cue_lag_L2:0-0@1', '--out', str(tmp_path / 'w'),
                                   '--n-steps', '2', '--hidden', '64', '--workers', '0', '--keep-ckpts', '0',
                                   '--log-every', '1', '--report-labels', str(tmp_path / 'lab.npz')])
    train.train(a)
    cfgs = sorted(json.load(open(c))['room_weight'] for c in (tmp_path / 'w').glob('*/seed_00/config.json'))
    assert cfgs == [0.0, 1.0]                                              # one ensemble, two weights, two folders
    b = train.parser().parse_args(['--nets', 'cue_lag_L2:0-0', '--out', str(tmp_path / 'p'), '--n-steps', '2',
                                   '--hidden', '64', '--workers', '0', '--keep-ckpts', '0', '--path-len', '400',
                                   '--batch-size', '4', '--anchors', '64'])
    train.train(b)
    cfg = json.load(open(next((tmp_path / 'p').glob('*/seed_00/config.json'))))
    assert cfg['path_len'] == 400 and cfg['batch_size'] == 4 and cfg['anchors'] == 64


def test_brief_plans():
    m1 = launch.plan('project7_retention/predictions/M1.json', 'M1')
    assert sum(len(j['nets']) for j in m1) == 105 and len(m1) == 14
    j8 = next(j for j in m1 if j.get('path_len') == 800 and 'tbptt' not in j and j['obs'] == 149)
    cmd = launch.command(j8, launch_args(predictions='M1.json'))
    assert cmd[cmd.index('--path-len') + 1] == '800' and cmd[cmd.index('--paths-per-update') + 1] == '2'
    assert '--batch-size' not in cmd                       # the learning rate stays that of the 200-step arm
    assert all(j['n_steps'] == 80_000 for j in m1)
    m3 = launch.plan('project7_retention/predictions/M3.json', 'M3')
    assert sum(len(j['nets']) for j in m3) == 40 and max(len(j['nets']) for j in m3) <= 32
    assert {sp.rpartition('@')[2] for j in m3 for sp in j['spec']} == {'0.0', '0.01', '0.1', '1.0'}
    with pytest.raises(ValueError, match='report-labels'):
        launch.command(m3[0], launch_args())
    m7 = launch.plan('project7_retention/predictions/M7.json', 'M7')
    assert sum(len(j['nets']) for j in m7) == 120 and sorted(len(j['nets']) for j in m7) == [10, 10, 10, 30, 30, 30]
    assert sorted({j['hidden'] for j in m7}) == [250, 500, 1000]



def test_gpu_queue_assigns_largest_first_and_the_worker_runs_in_order(tmp_path):
    from project7_retention.training import gpu_queue as gq
    pool = ['a', 'b', 'c']
    plan, load = gq.assign('M7', 'project7_retention/predictions/M7.json', pool, {'a': 5.0, 'b': 0.0, 'c': 0.0})
    ids = [j['id'] for js in plan.values() for j in js]
    assert len(ids) == 6 == len(set(ids))                                  # every ensemble once
    assert plan['b'][0]['hidden'] == 1000 and plan['c'][0]['hidden'] == 1000   # the largest go to the empty ones
    assert abs(sum(load.values()) - 5.0 - sum(gq.price(j) for js in plan.values() for j in js)) < 1e-9
    root = tmp_path / 'q'
    (root / 'pending').mkdir(parents=True)
    for name, code in (('1_x', 'print(1)'), ('2_y', 'raise SystemExit(3)')):
        json.dump(dict(experiment='E', argv=[sys.executable, '-c', code], hours=0.1), open(root / 'pending' / f'{name}.json', 'w'))
    a = argparse.Namespace(root=str(root), code=str(tmp_path), hb=str(tmp_path / 'hb' / 'w.hb'), tick=0.05,
                           runs=str(tmp_path / 'runs'), exit_when_empty=True)
    gq.cmd_worker(a)
    assert [f.name for f in (root / 'done').iterdir()] == ['1_x.json']
    assert [f.name for f in (root / 'failed').iterdir()] == ['2_y.json']
    assert (tmp_path / 'runs' / 'E' / 'launcher_1_x.log').read_text().strip() == '1'
    assert 'idle' in (tmp_path / 'hb' / 'w.hb').read_text()



def test_policy_key_keeps_random_walk_batches_and_records_rodent(tmp_path):
    tag = 'arena_s4_hd_full'
    w = bridge.worlds_from_predictions(L4, [tag])[tag]
    lay = bridge.layout(w)
    a = bridge.online_batch(w, lay, 4, 60, 20, 3)
    b = bridge.online_batch(w, lay, 4, 60, 20, 3, policy='random_walk')
    assert all(np.array_equal(a[k], b[k]) for k in ('u8', 'act', 'label'))
    r = bridge.online_batch(w, lay, 4, 60, 20, 3, policy='rodent')
    assert r['u8'].shape == a['u8'].shape and not np.array_equal(r['u8'], a['u8'])
    src = json.load(open(L4))
    entries = {t: {'document': src['entries'][tag]['document'],
                   'training': dict(src['entries'][tag]['training'], policy=p)} for t, p in (('rw', 'random_walk'), ('rod', 'rodent'))}
    pred = tmp_path / 'pol.json'
    json.dump({'entries': entries}, open(pred, 'w'))
    t = train.parser().parse_args(['--nets', 'rw:20-20', 'rod:20-20', '--predictions', str(pred), '--out', str(tmp_path / 'o'),
                                   '--n-steps', '2', '--hidden', '64', '--workers', '0', '--keep-ckpts', '0'])
    train.train(t)
    cfg = {c['world']: c for c in (json.load(open(f)) for f in (tmp_path / 'o').glob('*/seed_20/config.json'))}
    assert cfg['rod']['policy'] == 'rodent' and cfg['rw']['policy'] == 'random_walk'   # config_of's own key
    # Policy provenance (parent rule, 20 Nov 2026): name, parameters, file and its sha256 in every config.json;
    # the rodent file hash is also in the hashed config, the random walk's config keys are unchanged.
    import hashlib
    from project7_retention import rodent
    sha = lambda f: hashlib.sha256((bridge.REPO / f).read_bytes()).hexdigest()   # noqa: E731
    assert cfg['rw']['policy_record'] == dict(name='random_walk', params={}, file='project7_retention/policies.py',
                                              sha256=sha('project7_retention/policies.py'))
    rec = cfg['rod']['policy_record']
    assert rec['file'] == 'project7_retention/rodent.py' and rec['sha256'] == sha('project7_retention/rodent.py')
    assert rec['params']['speed_mean'] == rodent.RodentParams().speed_mean and rec['name'] == 'rodent'
    assert cfg['rod']['policy_sha256'] == rec['sha256'] and 'policy_sha256' not in cfg['rw']
    hashed = {k: v for k, v in cfg['rod'].items() if k not in ('lr_batch', 'lr', 'seed', 'config_hash', 'runner',
                                                                 'policy_record')}
    assert train.digest(hashed) == cfg['rod']['config_hash']          # the kernel hash is part of the folder name
    assert bridge.policy_record('random_walk_stay0.25')['params'] == dict(p_stay=0.25)
    # The launcher refuses a rodent job without the job file's hash or with another one; random walk needs none.
    jobs = launch.plan(str(pred), 'Y5b')
    rw_only = [dict(j, nets=[n for n in j['nets'] if n[0] == 'rw']) for j in jobs]
    assert launch.check_policy_hash(str(pred), rw_only, None) is None
    with pytest.raises(SystemExit, match='need --policy-sha256'):
        launch.check_policy_hash(str(pred), jobs, None)
    with pytest.raises(SystemExit, match='!= 0000'):
        launch.check_policy_hash(str(pred), jobs, '0' * 64)
    assert launch.check_policy_hash(str(pred), jobs, rec['sha256']) == rec['sha256']
    from project7_retention.training import gpu_queue
    argv = gpu_queue.job_file('Y5b', str(pred), jobs, [])['argv']
    assert argv[argv.index('--policy-sha256') + 1] == rec['sha256']
    assert '--policy-sha256' not in gpu_queue.job_file('Y5b', str(pred), rw_only, [])['argv']



def test_per_network_store_observation_noise_follows_the_network_seed(tmp_path):
    """Review fix: networks with their own stores draw their own observation noise (seed = network seed +
    offset), not a shared seed 0. cue_lag_L2's cue has Gaussian noise."""
    w = bridge.worlds_from_predictions(PRED, ['cue_lag_L2'])['cue_lag_L2']
    lay = bridge.layout(w)
    store = {('w', s): bridge.store_paths(w, 20, 30, s + 1000) for s in (0, 1)}
    src = OnlineSource({'w': w}, [('w', 0), ('w', 1)], 4, 30, workers=0, prefetch=1, store=store,
                       store_seed_offset=1000)
    obs, _, _ = src.get(3, 'cpu')
    for i, s in enumerate((0, 1)):
        st, ac = store[('w', s)]
        idx = bridge.store_draw(20, 4, s, 3)
        want = bridge.encode_paths(w, lay, st[idx], ac[idx], s + 1000, idx)['extra']
        shared = bridge.encode_paths(w, lay, st[idx], ac[idx], 0, idx)['extra']
        assert np.array_equal(obs[i, ..., 147:].numpy(), want) and not np.array_equal(want, shared)



def test_job_file_replans_with_the_assignment_S():
    """A job assigned with --S 16 must carry --S 16: the launcher re-plans, and ensemble ids depend on S."""
    from project7_retention.training import gpu_queue as gq
    plan, _ = gq.assign('M7', 'project7_retention/predictions/M7.json', ['a'], {'a': 0.0}, S=16)
    jf = gq.job_file('M7', 'project7_retention/predictions/M7.json', plan['a'], [], 16)
    argv = jf['argv']
    assert argv[argv.index('--S') + 1] == '16'
    replan = {j['id'] for j in launch.plan('project7_retention/predictions/M7.json', 'M7', None, 16)}
    assert set(argv[argv.index('--jobs') + 1:]) <= replan


# ---------------------------------------------------------------- architecture control B: the GRU cell (21 Nov 2026)
def test_gru_cell_forward_gradient_and_shared_initialisation():
    """The GRU cell has the RNN cell's interface; a GRU network and the RNN network of the same seed share every
    non-gate parameter at initialisation; every trainable key, gates included, gets a nonzero gradient."""
    from project7_retention.training.cells import GATE_KEYS, LayerNormGRUCell
    rnn = train.build_net(147, 5, 5, 64, 20)
    gru = train.build_net(147, 5, 5, 64, 20, cell='layernorm_gru')
    assert isinstance(gru.core.rnn.cell, LayerNormGRUCell)
    sr, sg = dict(rnn.named_parameters()), dict(gru.named_parameters())
    assert set(sg) - set(sr) == {'core.' + k for k in GATE_KEYS}
    assert all(torch.equal(sr[k], sg[k]) for k in sr)                      # same W_in, W, bias, W_out, readout
    cell = gru.core.rnn.cell
    h = torch.rand(4, 64)
    out, (h2, z) = cell(torch.rand(4, 152), torch.zeros(4, 64), (h, 0))
    assert out.shape == (4, 64) and torch.equal(out, h2) and z == 0
    loss = out.square().sum()
    loss.backward()
    for k in ('weight_ih', 'weight_hh', 'bias', 'gate_ih', 'gate_hh', 'gate_bias'):
        assert getattr(cell, k).grad is not None and getattr(cell, k).grad.abs().sum() > 0, k
    assert train.trainable() == r3.TRAINABLE
    assert set(train.trainable('layernorm_gru')) - set(r3.TRAINABLE) == {'core.' + k for k in GATE_KEYS}


def test_gru_cpu_run_trains_every_gate_and_keeps_default_hashes(tmp_path):
    """A CPU ensemble run with --cell layernorm_gru: 'cell' enters the hashed config, gate parameters change, the
    loss is finite. The same run without --cell writes no 'cell' key (default config hashes unchanged)."""
    common = ['--nets', 'l4_cue_lag_refractory_L8:20-21', '--predictions', L4, '--n-steps', '3', '--hidden', '32',
              '--workers', '0', '--keep-ckpts', '0', '3', '--compile', 'none']
    train.train(train.parser().parse_args(common + ['--out', str(tmp_path / 'g'), '--cell', 'layernorm_gru']))
    train.train(train.parser().parse_args(common + ['--out', str(tmp_path / 'r')]))
    g = json.load(open(next((tmp_path / 'g').glob('*/seed_20/config.json'))))
    r = json.load(open(next((tmp_path / 'r').glob('*/seed_20/config.json'))))
    assert g['cell'] == 'layernorm_gru' and 'cell' not in r and g['config_hash'] != r['config_hash']
    c0 = torch.load(next((tmp_path / 'g').glob('*/seed_20/ckpt_0.pt')), weights_only=False)['model']
    c3 = torch.load(next((tmp_path / 'g').glob('*/seed_20/ckpt_3.pt')), weights_only=False)['model']
    gate = [k for k in c0 if k.endswith('gate_hh')]
    assert gate and not torch.equal(c0[gate[0]], c3[gate[0]])                 # the gates are saved and train
    net = train.build_net(149, 5, 5, 32, 20, cell='layernorm_gru')
    net.core.load_state_dict(c3, strict=True)                                 # a checkpoint restores the whole GRU
    log = json.load(open(next((tmp_path / 'g').glob('*/seed_20/training_log.json'))))
    assert 'NaN' not in json.dumps(log)
    with pytest.raises(ValueError, match='needs --init seed'):
        train.train(train.parser().parse_args(common + ['--out', str(tmp_path / 'j'), '--cell', 'layernorm_gru',
                                                        '--init', 'j3_comp']))


def test_gru_compiles_under_vmap():
    """make_grad_fn (vmap over the ensemble) runs and torch.compile traces it with the GRU cell (CPU, inductor)."""
    from torch.func import stack_module_state
    lay_obs, H, S = 149, 32, 2
    models = [train.build_net(lay_obs, 5, 5, H, s, cell='layernorm_gru') for s in (20, 21)]
    obs = torch.rand(S, 2, 40, lay_obs); act = torch.rand(S, 2, 40, 5); room = torch.zeros(S, 2, 40, dtype=torch.long)
    state, nm, nr, aidx = train.draw_noise(S, 2, 40, 4, 5, H, 'cpu')
    for i, m in enumerate(models):
        m.eval()
        with torch.no_grad():
            m(obs[i], act[i], aidx, state[i], nm[i], nr[i])
        m.train()
    params, _ = stack_module_state(models)
    leaves = {k: v.detach().requires_grad_(k in train.trainable('layernorm_gru')) for k, v in params.items()}
    base = copy.deepcopy(models[0]).train()
    for mod in base.modules():                     # dropout off: eager and inductor draw different masks
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    assert any(isinstance(mod, torch.nn.Dropout) for mod in base.modules())
    gfn = train.make_grad_fn(base, dict(models[0].named_buffers()))
    w = torch.zeros(S)
    eager, _ = gfn(leaves, obs, act, room, w, state, nm, nr, aidx)
    comp, _ = torch.compile(gfn)(leaves, obs, act, room, w, state, nm, nr, aidx)
    for k in ('core.rnn.cell.gate_hh', 'core.W'):
        assert eager[k].shape == leaves[k].shape and torch.allclose(eager[k], comp[k], rtol=1e-4, atol=1e-6), k
