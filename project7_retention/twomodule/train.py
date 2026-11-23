#!/usr/bin/env python3
"""Train one two-module network (section 5.8): the hippocampal module (train.py's predictive RNN,
trained only on prediction) and the prefrontal module (actor-critic), in a closed loop.

Modes:
  closed_loop   (default) each update collects --batch-size episodes of --path-len steps with the
                prefrontal policy (system.collect), then
                  1. the actor-critic update of the prefrontal module (system.replay, a2c_loss);
                     the reward gradient passes through the hippocampal activations into the
                     channel and leaves no gradient on hippocampal weights;
                  2. --regime separate: one train.py update of the hippocampal module on the same
                     episodes (obs, efference copy plus channel as recorded data);
                     --regime frozen: no hippocampal update ("frozen map"; --hpc-init loads a
                     trained checkpoint, else the network stays at its initialisation).
                Regime 3 of section 5.8 (one network, both losses) is not implemented here.
  open_loop     width 0, random-walk paths from train.py's OnlineSource, hippocampal update only:
                train.py for one network, call for call (the bit-identity test).

    python -m project7_retention.twomodule.train --task rooms_goal --seed 0 --width 8 \\
        --n-steps 80000 --log-ckpts 40 --state-every 2000 --resume --out runs/twomodule

Output (train.py's convention): <out>/<config_hash>/seed_<s>/ with config.json, ckpt_<step>.pt
(hippocampal module, r3.save_ckpt format, loadable by the existing measures), pfc_<step>.pt
(prefrontal module) at the same log-spaced steps, training_log.json. config_hash is the sha256
(16 hex) of the configuration without the seed. Resume state: <seed dir>/resume.pt.

Peak memory (closed loop, rooms, B = 8, T = 200, hidden 500, prefrontal 128): the hippocampal
update as train.py with S = 1 (about 0.3 GB measured with torch), plus the recorded episode and
its replay graph (under 20 MB).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from project5_symmetry.experiments import run_round3_train as r3
from project5_symmetry.experiments.run_ensemble_sweep import _enable_tf32
from project5_symmetry.training import ensemble as ens
from project7_retention.training import bridge
from project7_retention.training import train as tr
from project7_retention.twomodule import system as sysm
from project7_retention.twomodule import tasks
from project7_retention.twomodule.hippocampus import Hippocampus

HERE = Path(__file__).resolve().parent
SOURCES = ('hippocampus.py', 'system.py', 'tasks.py', 'train.py', 'batched.py')


def source_sha256():
    return {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in SOURCES}


def make_task(a):
    if a.task == 'bandit':
        return tasks.Bandit(T=a.path_len), None
    if a.task == 'tmaze':
        return tasks.CuedTMaze(delay=a.delay), None
    world = bridge.worlds_from_predictions(a.predictions, [a.world])[a.world]
    goal = [tuple(int(x) for x in g.split(',')) for g in a.goal]
    return tasks.RoomGoal(world, goal, a.refractory, a.path_len), world


def config(a, env, world, mode):
    tm = dict(mode=mode, width=a.width, regime=a.regime, hpc_init=a.hpc_init, pfc_hidden=a.pfc_hidden, proj=a.proj,
              pfc_lr=a.pfc_lr, pfc_clip=1.0, gamma=a.gamma, lam=a.lam, entropy=a.entropy, value_coef=a.value_coef,
              task=a.task, pfc_stream=sysm.PFC_STREAM, collect_stream=sysm.COLLECT_STREAM, sources=source_sha256(),
              n_actions=getattr(env, 'n_actions', None), obs_dim=getattr(env, 'obs_dim', None),
              act_dim=getattr(env, 'act_dim', None))
    if mode == 'open_loop':
        tm = dict(mode=mode, width=0, sources=source_sha256())
    elif a.task == 'rooms_goal':
        tm.update(goal_cells=env.goal_cells, refractory=env.refractory)
    elif a.task == 'tmaze':
        tm['delay'] = a.delay
    ns = SimpleNamespace(k=a.k, hidden=a.hidden, paths_per_update=0, batch_size=a.batch_size, path_len=env.T if
                         mode == 'closed_loop' else a.path_len, anchors=a.anchors, n_steps=a.n_steps, init=a.init,
                         source='closed_loop' if mode == 'closed_loop' else 'online', amp='fp32', report_weight=0.0)
    if world is None:
        c = dict(world=a.task, k=ns.k, hidden=ns.hidden, batch_size=ns.batch_size, path_len=ns.path_len,
                 anchors=ns.anchors, n_steps=ns.n_steps, init=ns.init, source=ns.source)
    else:
        lay = bridge.layout(world)
        cols = lay.loss_mask if a.loss_mask == 'auto' else None
        c = tr.config_of(ns, a.world, world, lay, cols, None, None, 0.0)
    if mode == 'closed_loop':
        c['policy'] = 'prefrontal_actor_critic'
    return c | {'twomodule': tm}


def seed_dir(a, cfg):
    h = tr.digest(cfg)
    return h, Path(a.out) / h / f'seed_{a.seed:02d}'


def meta_of(cfg, h, a, hpc):
    return cfg | {'lr_batch': hpc.lr_batch, 'seed': a.seed, 'config_hash': h,
                  'runner': 'project7_retention.twomodule.train',
                  'lr': None if hpc.opt is None else [g['lr'] for g in hpc.opt.param_groups]}


def check_out(o, resume):
    if (o.exists() and not resume) or (o / 'ckpt_final.pt').exists():
        raise FileExistsError(f'{o}: refusing to overwrite (one writer per output)')


# ---------------------------------------------------------------- open loop (train.py, one network)
def open_loop(a):
    if a.width:
        raise ValueError('open_loop is train.py itself: width 0')
    worlds = bridge.worlds_from_predictions(a.predictions, [a.world])
    world = worlds[a.world]
    lay = bridge.layout(world)
    cols_np = lay.loss_mask if a.loss_mask == 'auto' else None
    from project7_retention.training.sampler import OnlineSource
    src = OnlineSource(worlds, [(a.world, a.seed)], a.batch_size, a.path_len, a.workers, a.prefetch,
                       schedules={a.world: None}, policies={a.world: 'random_walk'})
    device = torch.device(a.device)
    _enable_tf32(device)
    torch.set_num_threads(a.threads)
    cols = None if cols_np is None else ens.loss_columns(torch.as_tensor(cols_np)).to(device)
    cfg = config(a, SimpleNamespace(T=a.path_len), world, 'open_loop')
    h, o = seed_dir(a, cfg)
    if not a.no_ckpt:
        check_out(o, False)
    hpc = Hippocampus(lay.obs_dim, lay.act_dim, a.seed, width=0, k=a.k, hidden=a.hidden, anchors=a.anchors,
                      path_len=a.path_len, lr_batch=a.batch_size, init=a.init, cols=cols, device=device)
    obs, act, room = src.get(0, device)
    hpc.start(obs, act)
    meta = meta_of(cfg, h, a, hpc)
    keep = set(r3.ckpt_schedule(a.n_steps, a.keep_ckpts, a.log_ckpts))
    log = {'steps': [], 'loss': [], 'pred_loss': [], 'room_loss': []}
    if not a.no_ckpt:
        hpc.save(o, 0, meta)
        with open(o / 'config.json', 'w') as f:
            json.dump(meta, f, indent=1, default=str)
    for step in range(1, a.n_steps + 1):
        obs, act, room = src.get(step, device)
        tot, pl, rl, acc = hpc.update(obs, act, room)
        if step % a.log_every == 0 or step == 1:
            log['steps'].append(step); log['loss'].append(float(tot[0].detach())); log['pred_loss'].append(float(pl[0].detach()))
            log['room_loss'].append(float(rl[0].detach()))
        if step in keep and not a.no_ckpt:
            hpc.save(o, step, meta)
    if not a.no_ckpt:
        hpc.save(o, 'final', meta)
        with open(o / 'training_log.json', 'w') as f:
            json.dump(log | {'meta': meta}, f)
    src.close()
    return o, log


# ---------------------------------------------------------------- closed loop
class System:
    """Both modules and their optimisers for one network."""

    def __init__(self, a, env, cols=None):
        self.a, self.env = a, env
        self.device = torch.device(a.device)
        self.hpc = Hippocampus(env.obs_dim, env.act_dim, a.seed, width=a.width, k=a.k, hidden=a.hidden,
                               anchors=a.anchors, path_len=env.T, lr_batch=a.batch_size, init=a.init, cols=cols,
                               compile=a.compile, device=self.device)
        if a.hpc_init:
            self.hpc.load(a.hpc_init)
        self.pfc = sysm.build_prefrontal(a.seed, a.hidden, env.n_actions, a.width, a.pfc_hidden, a.proj, self.device)
        self.opt = torch.optim.Adam(self.pfc.parameters(), lr=a.pfc_lr)
        self.gen = sysm.make_generator(a.seed, self.device)
        if a.regime == 'separate':
            T, B = env.T, a.batch_size
            self.hpc.start(torch.zeros(1, B, T + 1, env.obs_dim, device=self.device),
                           torch.zeros(1, B, T, env.act_dim + a.width, device=self.device))

    def collect(self, b, B=None, greedy=False):
        return sysm.collect(self.env, self.pfc, self.hpc.rnn_cell, self.hpc.cell_params(), B or self.a.batch_size,
                            self.env.T, (self.a.seed, b), self.gen, self.device, greedy)

    def rl_loss(self, rec):
        a = self.a
        out = sysm.replay(self.pfc, self.hpc.rnn_cell, self.hpc.cell_params(), rec)
        return sysm.a2c_loss(out['logits'], out['values'], out['v_last'], rec['actions'], rec['rewards'],
                             a.gamma, a.lam, a.entropy, a.value_coef, self.env.terminal)

    def rl_step(self, rec):
        """The prefrontal update: actor-critic loss on the replayed episodes, prefrontal optimiser."""
        loss, parts = self.rl_loss(rec)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.pfc.parameters(), 1.0)
        self.opt.step()
        return parts

    def prediction_step(self, rec):
        """The hippocampal update: train.py's update on the recorded episodes; the channel enters
        `act` as recorded data (collected under no_grad)."""
        act = torch.cat([rec['eff'], rec['chan']], dim=-1)
        return self.hpc.update(rec['obs'][None], act[None], rec['label'][None])

    def update(self, b):
        rec = self.collect(b)
        parts = self.rl_step(rec)          # before the hippocampal update: the episodes' own weights
        res = dict(ret=float(rec['rewards'].sum(1).mean()), **{k: float(v) for k, v in parts.items()})
        if self.a.regime == 'separate':
            res['pred_loss'] = float(self.prediction_step(rec)[1][0].detach())
        return res, rec

    def state(self):
        return {'pfc': self.pfc.state_dict(), 'opt': self.opt.state_dict(), 'gen': self.gen.get_state(),
                'rng_cpu': torch.get_rng_state(),
                'hpc_leaves': None if self.hpc.leaves is None else {k: v.detach().cpu() for k, v in self.hpc.leaves.items()},
                'hpc_opt': None if self.hpc.opt is None else self.hpc.opt.state_dict()}

    def load_state(self, st):
        self.pfc.load_state_dict(st['pfc'])
        self.opt.load_state_dict(st['opt'])
        self.gen.set_state(st['gen'])
        torch.set_rng_state(st['rng_cpu'])
        if st['hpc_leaves'] is not None:
            with torch.no_grad():
                for k, v in self.hpc.leaves.items():
                    v.copy_(st['hpc_leaves'][k])
            self.hpc.opt.load_state_dict(st['hpc_opt'])


def closed_loop(a):
    env, world = make_task(a)
    device = torch.device(a.device)
    _enable_tf32(device)
    torch.set_num_threads(a.threads)
    cols = None
    if world is not None and a.loss_mask == 'auto' and env.lay.loss_mask is not None:
        cols = ens.loss_columns(torch.as_tensor(env.lay.loss_mask)).to(device)
    if a.regime == 'separate' and env.T <= a.k:
        raise ValueError('--regime separate needs paths longer than k (the toy tasks use --regime frozen)')
    cfg = config(a, env, world, 'closed_loop')
    h, o = seed_dir(a, cfg)
    sp = o / 'resume.pt'
    resume = a.resume and sp.exists()
    if not a.no_ckpt:
        check_out(o, resume)
    S = System(a, env, cols)
    meta = meta_of(cfg, h, a, S.hpc)
    keep = set(r3.ckpt_schedule(a.n_steps, a.keep_ckpts, a.log_ckpts))
    log = {'steps': [], 'ret': [], 'pg': [], 'value': [], 'entropy': [], 'pred_loss': []}
    start, sec0 = 0, 0.0
    if resume:
        st = torch.load(sp, map_location='cpu', weights_only=False)
        S.load_state(st)
        log, start, sec0 = st['log'], st['step'], st['sec']
        print(f'resumed from {sp} at step {start}', flush=True)

    def save(step):
        if a.no_ckpt:
            return
        S.hpc.save(o, step, meta)
        name = 'pfc_final.pt' if step == 'final' else f'pfc_{step}.pt'
        torch.save({'step': step, 'pfc': {k: v.detach().cpu() for k, v in S.pfc.state_dict().items()}, 'meta': meta},
                   o / f'{name}.tmp')
        os.replace(o / f'{name}.tmp', o / name)

    def dump(extra=None):
        if not a.no_ckpt:
            with open(o / 'training_log.json', 'w') as f:
                json.dump(log | {'meta': meta} | (extra or {}), f)

    if not resume:
        save(0)
        if not a.no_ckpt:
            with open(o / 'config.json', 'w') as f:
                json.dump(meta, f, indent=1, default=str)
    print(f'twomodule task={a.task} width={a.width} regime={a.regime} B={a.batch_size} T={env.T} '
          f'hidden={a.hidden} pfc={a.pfc_hidden} device={device} out={o}', flush=True)
    t0 = time.perf_counter()
    step = start
    for step in range(start + 1, a.n_steps + 1):
        res, _ = S.update(step)
        if step % a.log_every == 0 or step == 1:
            if not all(np.isfinite(v) for v in res.values()):
                raise FloatingPointError(f'non-finite loss at step {step}: {res}')
            log['steps'].append(step)
            for k in ('ret', 'pg', 'value', 'entropy', 'pred_loss'):
                log[k].append(res.get(k))
        if step % a.print_every == 0 or step == a.n_steps:
            el = time.perf_counter() - t0
            print(f'step {step}/{a.n_steps} return {np.mean(log["ret"][-10:]):.3f} '
                  f'{el / (step - start) * 1000:.1f} ms/update rss {r3.rss_mb():.0f} MB', flush=True)
            dump()
        if step in keep:
            save(step)
        if a.state_every and step % a.state_every == 0 and not a.no_ckpt:
            torch.save(S.state() | {'step': step, 'sec': sec0 + time.perf_counter() - t0, 'log': log},
                       sp.with_suffix('.tmp'))
            os.replace(sp.with_suffix('.tmp'), sp)
        if a.max_seconds and time.perf_counter() - t0 > a.max_seconds:
            print(f'stopped at step {step}: --max-seconds {a.max_seconds}', flush=True)
            break
    else:
        save('final')
    tot = sec0 + time.perf_counter() - t0
    done = max(step - start, 1)
    dump({'seconds': tot, 'ms_per_update': (time.perf_counter() - t0) / done * 1000})
    return o, log, S


def load(run_dir, step='final'):
    """(hippocampal core, prefrontal module, config) of a closed-loop network directory, at a
    checkpoint step, in eval mode. The hippocampal input is obs_dim + act_dim + width wide: the
    existing loaders (for example analysis/symmetry_part1.load_network) take act_dim from the
    layout and load only width-0 networks."""
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / 'config.json').read_text())
    t = cfg['twomodule']
    net = tr.build_net(t['obs_dim'], t['act_dim'] + t['width'], cfg['k'], cfg['hidden'], 0)
    ck = torch.load(run_dir / f'ckpt_{step}.pt', map_location='cpu', weights_only=False)
    net.core.load_state_dict(ck['model'])
    pfc = sysm.Prefrontal(cfg['hidden'], t['n_actions'], t['width'], t['pfc_hidden'], t['proj'])
    pfc.load_state_dict(torch.load(run_dir / f'pfc_{step}.pt', map_location='cpu', weights_only=False)['pfc'])
    return net.core.eval(), pfc.eval(), cfg


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='closed_loop', choices=['closed_loop', 'open_loop'])
    ap.add_argument('--task', default='rooms_goal', choices=['rooms_goal', 'bandit', 'tmaze'])
    ap.add_argument('--world', default='rooms_translation')
    ap.add_argument('--predictions', default=tr.PREDICTIONS)
    ap.add_argument('--goal', nargs='+', default=['9,2'], help='goal cells col,row (rooms_goal)')
    ap.add_argument('--refractory', type=int, default=0, help='steps after a reward in which entries pay nothing')
    ap.add_argument('--delay', type=int, default=2, help='tmaze: blank steps between cue and junction')
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--width', type=int, default=0, help='channel width (section 5.8: 2, 4, 8, 16)')
    ap.add_argument('--regime', default='separate', choices=['separate', 'frozen'])
    ap.add_argument('--hpc-init', default=None, help='hippocampal checkpoint (frozen map)')
    ap.add_argument('--pfc-hidden', type=int, default=128)
    ap.add_argument('--proj', type=int, default=64)
    ap.add_argument('--pfc-lr', type=float, default=1e-3)
    ap.add_argument('--gamma', type=float, default=0.95)
    ap.add_argument('--lam', type=float, default=0.95)
    ap.add_argument('--entropy', type=float, default=0.01)
    ap.add_argument('--value-coef', type=float, default=0.5)
    ap.add_argument('--out', required=True)
    ap.add_argument('--init', default='seed', choices=['seed', 'j3_comp'])
    ap.add_argument('--k', type=int, default=r3.K)
    ap.add_argument('--hidden', type=int, default=500)
    ap.add_argument('--anchors', type=int, default=32)
    ap.add_argument('--path-len', type=int, default=tr.T)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--loss-mask', default='auto', choices=['auto', 'off'])
    ap.add_argument('--n-steps', type=int, default=80_000)
    ap.add_argument('--keep-ckpts', type=int, nargs='+', default=list(r3.KEEP_CKPTS))
    ap.add_argument('--log-ckpts', type=int, default=0)
    ap.add_argument('--log-every', type=int, default=40)
    ap.add_argument('--print-every', type=int, default=1000)
    ap.add_argument('--state-every', type=int, default=0)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--compile', default='none', choices=['none', 'default', 'reduce-overhead'])
    ap.add_argument('--workers', type=int, default=8, help='open_loop: online sampler processes')
    ap.add_argument('--prefetch', type=int, default=4)
    ap.add_argument('--no-ckpt', action='store_true')
    ap.add_argument('--max-seconds', type=float, default=0)
    return ap


if __name__ == '__main__':
    a = parser().parse_args()
    (open_loop if a.mode == 'open_loop' else closed_loop)(a)
