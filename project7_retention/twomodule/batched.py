#!/usr/bin/env python3
"""The closed loop for S networks in one process: the same two-module model as train.py's System,
batched over networks as train.py batches its ensembles.

What is batched, and how:
  * world      TableWorld: the RoomGoal world as device tables (observation per state, efference
               copy per (action, state), next state, goal, report label), so S x B paths step
               together on the GPU with no host round trip per step. The tables are bridge.encode's
               own values; the build checks that the world's channels are noiseless (two observation
               keys give the same tables) and refuses a noisy world.
  * prefrontal the S Prefrontal modules stacked (torch.func.stack_module_state) and run under vmap;
               one Adam over the stacked tensors (elementwise, so equal to S Adams); gradient
               clipping at norm 1 per network, as clip_grad_norm_ per module.
  * hippocampus Hippocampus with S seeds: train.py's vmap ensemble update, unchanged; the closed-loop
               steps of the S cells run under vmap.
  * actions    sampled by inverse CDF from uniforms drawn once per update (B x T per network, from
               that network's generator), not by a multinomial call per step: the same policy
               distribution, a different random stream from System.

Differences from System (train.py, closed_loop), stated because they change bits, not the model:
vmap's batched kernels differ from the plain modules in the last bits (measured: S = 1 under vmap
against the plain modules, 30 steps, gradients differ by up to 1.8e-4), and the action stream
differs. Runs of this runner are therefore not bit-identical to System runs; the config records
runner 'batched' so they hash to their own folders. Each network's paths, losses and updates
are its own: no quantity is shared across networks except the hippocampal noise stream, which is
train.py's ensemble stream (TRAIN_STREAM + min(seed)).

    python -m project7_retention.twomodule.batched --seeds 0-4 --width 8 --n-steps 80000 \\
        --log-ckpts 40 --state-every 2000 --resume --device cuda --out runs/twomodule

Output: train.py's convention per network, <out>/<config_hash>/seed_<s>/ (config.json, ckpt_<step>.pt,
pfc_<step>.pt, training_log.json); twomodule.train.load reads them. Resume state:
<out>/resume_<hash of the network hashes>.pt.

Peak memory: S times the single-network figure: host about 1 GB plus 0.1 GB per network on CPU;
GPU about 170 MB per network (measured for S = 1 on an RTX 4090), plus the tables (N x (obs + A x
act) x 4 bytes: 400 x 167 x 4 = 0.3 MB for the translated rooms).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, stack_module_state, vmap

from project5_symmetry.experiments import run_round3_train as r3
from project5_symmetry.experiments.run_ensemble_sweep import HIDDEN_INIT_SIGMA, NOISE_STD, _enable_tf32
from project5_symmetry.training import ensemble as ens
from project7_retention.training import bridge
from project7_retention.training.sampler import to_device
from project7_retention.twomodule import system as sysm
from project7_retention.twomodule import train as tm
from project7_retention.twomodule.hippocampus import Hippocampus


class TableWorld:
    """A deterministic RoomGoal world as device tables."""

    def __init__(self, env, device):
        w, lay, dev = env.world, env.lay, torch.device(device)
        N, A = w.N, w.A
        st = np.arange(N)

        def tables(obs_seed):
            enc = bridge.encode(w, lay, np.stack([st, st], 1), np.zeros((N, 1), np.int8), obs_seed, obs_seed, 'room')
            obs, _, lab = to_device([enc], dev)
            eff = []
            for a in range(A):
                e = bridge.encode(w, lay, np.stack([st, st], 1), np.full((N, 1), a, np.int8), obs_seed, obs_seed, 'room')
                eff.append(to_device([e], dev)[1][0, :, 0])
            return obs[0, :, 0], torch.stack(eff), lab[0, :, 0]

        self.obs, self.eff, self.label = tables(0)
        o2, e2, _ = tables(1)
        if not (torch.equal(self.obs, o2) and torch.equal(self.eff, e2)):
            raise ValueError('TableWorld needs noiseless channels: two observation keys gave different tables')
        self.nxt = torch.as_tensor(env.nxt, dtype=torch.long, device=dev)          # (A, N)
        self.goal = torch.as_tensor(env.goal, device=dev)
        self.env, self.refractory, self.T, self.A = env, env.refractory, env.T, A
        self.terminal = False

    def starts(self, seeds, b, B):
        """(S, B) start states: per network the numpy stream System uses, default_rng([COLLECT_STREAM, seed, b])."""
        out = []
        for s in seeds:
            rng = np.random.default_rng([sysm.COLLECT_STREAM, s, b])
            out.append([self.env.world.sample_start(rng) for _ in range(B)])
        return torch.as_tensor(np.array(out, np.int64), device=self.obs.device)


class Ensemble:
    """S two-module networks of one width and regime, trained together."""

    def __init__(self, a, env, seeds, cols=None):
        self.a, self.env, self.seeds, self.S = a, env, list(seeds), len(seeds)
        self.dev = torch.device(a.device)
        self.world = TableWorld(env, self.dev)
        self.hpc = Hippocampus(env.obs_dim, env.act_dim, self.seeds, width=a.width, k=a.k, hidden=a.hidden,
                               anchors=a.anchors, path_len=env.T, lr_batch=a.batch_size, init=a.init, cols=cols,
                               compile=a.compile, device=self.dev)
        pfcs = [sysm.build_prefrontal(s, a.hidden, env.n_actions, a.width, a.pfc_hidden, a.proj, self.dev)
                for s in self.seeds]
        req = {k: p.requires_grad for k, p in pfcs[0].named_parameters()}
        params, _ = stack_module_state(pfcs)
        self.pp = {k: v.detach().requires_grad_(req[k]) for k, v in params.items()}
        self.pfc_base = copy.deepcopy(pfcs[0]).to('meta')
        self.width, self.Z = a.width, a.pfc_hidden
        self.opt = torch.optim.Adam([v for v in self.pp.values() if v.requires_grad], lr=a.pfc_lr)
        self.gens = [sysm.make_generator(s, self.dev) for s in self.seeds]
        self.cell = self.hpc.rnn_cell
        if a.regime == 'separate':
            T, B = env.T, a.batch_size
            self.hpc.start(torch.zeros(self.S, B, T + 1, env.obs_dim, device=self.dev),
                           torch.zeros(self.S, B, T, env.act_dim + a.width, device=self.dev))
        self._pfc = vmap(lambda p, h, z, n: functional_call(self.pfc_base, p, (h, z, n)))
        self._hpc = vmap(lambda p, o, e, c, n, h: sysm.hpc_step(self.cell, p, o, e, c, n, h))

    # ------------------------------------------------------------ closed loop
    def _draws(self, B, T, H):
        """Per network, from its own generator: initial states, hidden noise, action uniforms."""
        Z, dev = self.Z, self.dev
        d = [(torch.rand(B, H, generator=g, device=dev) * HIDDEN_INIT_SIGMA,
              torch.rand(B, Z, generator=g, device=dev) * HIDDEN_INIT_SIGMA,
              NOISE_STD * torch.randn(B, T, H, generator=g, device=dev),
              NOISE_STD * torch.randn(B, T + 1, Z, generator=g, device=dev),
              torch.rand(B, T, generator=g, device=dev)) for g in self.gens]
        return [torch.stack(x) for x in zip(*d)]

    @torch.no_grad()
    def collect(self, b, B=None):
        a, W = self.a, self.world
        B, T = B or a.batch_size, W.T
        hp = self.hpc.stacked_cell_params()
        H = hp['weight_hh'].shape[1]
        h0, z0, nh, nz, U = self._draws(B, T, H)
        s = W.starts(self.seeds, b, B)
        since = torch.full((self.S, B), 10 ** 9, dtype=torch.long, device=self.dev)
        h, z = h0, z0
        rec = {k: [] for k in ('obs', 'eff', 'label', 'chan', 'actions', 'rewards', 'values', 'h', 'z', 'states')}
        rec['states'].append(s)
        for t in range(T):
            z, logits, v, c = self._pfc(self.pp, h, z, nz[:, :, t])
            cdf = torch.softmax(logits, -1).cumsum(-1)
            act = (cdf < U[:, :, t, None]).sum(-1).clamp_max(W.A - 1)
            o, e = W.obs[s], W.eff[act, s]
            h = self._hpc(hp, o, e, c, nh[:, :, t], h)
            s2 = W.nxt[act, s]
            since += 1
            hit = W.goal[s2] & ~W.goal[s] & (since > W.refractory)
            since[hit] = 0
            for k, x in (('obs', o), ('eff', e), ('label', W.label[s]), ('chan', c), ('actions', act),
                         ('rewards', hit.float()), ('values', v), ('h', h), ('z', z), ('states', s2)):
                rec[k].append(x)
            s = s2
        rec['obs'].append(W.obs[s])
        _, _, v_last, _ = self._pfc(self.pp, h, z, nz[:, :, T])
        out = {k: torch.stack(x, dim=2) for k, x in rec.items()}          # (S, B, T[+1], ...)
        return out | dict(v_last=v_last, h0=h0, z0=z0, nh=nh, nz=nz)

    def replay(self, rec):
        """The recorded episodes with gradients; hippocampal weights detached (system.replay)."""
        hp = {k: v.detach() for k, v in self.hpc.stacked_cell_params().items()}
        h, z = rec['h0'], rec['z0']
        T = rec['actions'].shape[2]
        logits, values = [], []
        for t in range(T):
            z, lg, v, c = self._pfc(self.pp, h, z, rec['nz'][:, :, t])
            h = self._hpc(hp, rec['obs'][:, :, t], rec['eff'][:, :, t], c, rec['nh'][:, :, t], h)
            logits.append(lg); values.append(v)
        _, _, v_last, _ = self._pfc(self.pp, h, z, rec['nz'][:, :, T])
        return torch.stack(logits, 2), torch.stack(values, 2), v_last

    def rl_loss(self, rec):
        """Sum over networks of system.a2c_loss on each network's own episodes: S times the mean
        over (S x B) paths, since every network has B paths of T steps."""
        a, S = self.a, self.S
        logits, values, v_last = self.replay(rec)
        fl = lambda x: x.reshape(S * x.shape[1], *x.shape[2:])
        loss, parts = sysm.a2c_loss(fl(logits), fl(values), fl(v_last), fl(rec['actions']), fl(rec['rewards']),
                                    a.gamma, a.lam, a.entropy, a.value_coef, self.world.terminal)
        return loss * S, parts

    def rl_step(self, rec):
        loss, parts = self.rl_loss(rec)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        grads = [p.grad for p in self.pp.values() if p.grad is not None]
        norms = torch.stack([g.reshape(self.S, -1).norm(dim=1) for g in grads], 1)     # clip_grad_norm_ per network
        coef = (1.0 / (norms.norm(dim=1) + 1e-6)).clamp(max=1.0)
        for g in grads:
            g.mul_(coef.view(self.S, *[1] * (g.dim() - 1)))
        self.opt.step()
        return parts

    def prediction_step(self, rec):
        act = torch.cat([rec['eff'], rec['chan']], dim=-1)
        return self.hpc.update(rec['obs'], act, rec['label'])

    def update(self, b):
        rec = self.collect(b)
        parts = self.rl_step(rec)
        res = dict(ret=rec['rewards'].sum(2).mean(1).tolist(), **{k: float(v) for k, v in parts.items()})
        if self.a.regime == 'separate':
            res['pred_loss'] = self.prediction_step(rec)[1].detach().tolist()
        return res, rec

    # ------------------------------------------------------------ state
    def pfc_state(self, i):
        return {k: v[i].detach().cpu().clone() for k, v in self.pp.items()}

    def state(self):
        return {'pp': {k: v.detach().cpu() for k, v in self.pp.items()}, 'opt': self.opt.state_dict(),
                'gens': [g.get_state() for g in self.gens], 'rng_cpu': torch.get_rng_state(),
                'rng_cuda': torch.cuda.get_rng_state(self.dev) if self.dev.type == 'cuda' else None,
                'hpc_leaves': None if self.hpc.leaves is None else {k: v.detach().cpu() for k, v in self.hpc.leaves.items()},
                'hpc_opt': None if self.hpc.opt is None else self.hpc.opt.state_dict()}

    def load_state(self, st):
        with torch.no_grad():
            for k, v in self.pp.items():
                v.copy_(st['pp'][k])
        self.opt.load_state_dict(st['opt'])
        for g, x in zip(self.gens, st['gens']):
            g.set_state(x)
        torch.set_rng_state(st['rng_cpu'])
        if st['rng_cuda'] is not None:
            torch.cuda.set_rng_state(st['rng_cuda'], self.dev)
        if st['hpc_leaves'] is not None:
            with torch.no_grad():
                for k, v in self.hpc.leaves.items():
                    v.copy_(st['hpc_leaves'][k])
            self.hpc.opt.load_state_dict(st['hpc_opt'])


def parse_seeds(text):
    lo, _, hi = text.partition('-')
    return list(range(int(lo), int(hi or lo) + 1))


def run(a):
    if a.task != 'rooms_goal':
        raise ValueError('the batched runner steps the rooms_goal world (TableWorld); toy tasks use twomodule.train')
    if a.hpc_init:
        raise ValueError('--hpc-init (frozen map from a checkpoint) is not implemented for the batched runner')
    seeds = parse_seeds(a.seeds)
    a.seed = seeds[0]
    env, world = tm.make_task(a)
    dev = torch.device(a.device)
    _enable_tf32(dev)
    torch.set_num_threads(a.threads)
    cols = None
    if a.loss_mask == 'auto' and env.lay.loss_mask is not None:
        cols = ens.loss_columns(torch.as_tensor(env.lay.loss_mask)).to(dev)
    cfg = tm.config(a, env, world, 'closed_loop')
    cfg['twomodule']['runner'] = 'batched'
    h = tm.tr.digest(cfg)
    outs = [Path(a.out) / h / f'seed_{s:02d}' for s in seeds]
    sp = Path(a.out) / f'resume_{tm.tr.digest([h, seeds])}.pt'
    resume = a.resume and sp.exists()
    if not a.no_ckpt:
        for o in outs:
            tm.check_out(o, resume)
    E = Ensemble(a, env, seeds, cols)
    lr = None if E.hpc.opt is None else [g['lr'] for g in E.hpc.opt.param_groups]
    metas = [cfg | {'lr_batch': a.batch_size, 'seed': s, 'config_hash': h, 'lr': lr,
                    'runner': 'project7_retention.twomodule.batched', 'ensemble_seeds': seeds} for s in seeds]
    keep = set(r3.ckpt_schedule(a.n_steps, a.keep_ckpts, a.log_ckpts))
    logs = [{'steps': [], 'ret': [], 'pg': [], 'value': [], 'entropy': [], 'pred_loss': []} for _ in seeds]
    start, sec0 = 0, 0.0
    if resume:
        st = torch.load(sp, map_location='cpu', weights_only=False)
        E.load_state(st)
        logs, start, sec0 = st['logs'], st['step'], st['sec']
        print(f'resumed from {sp} at step {start}', flush=True)

    def save(step):
        if a.no_ckpt:
            return
        for i, (o, m) in enumerate(zip(outs, metas)):
            E.hpc.save(o, step, m, i)
            name = 'pfc_final.pt' if step == 'final' else f'pfc_{step}.pt'
            torch.save({'step': step, 'pfc': E.pfc_state(i), 'meta': m}, o / f'{name}.tmp')
            os.replace(o / f'{name}.tmp', o / name)

    def dump(extra=None):
        if a.no_ckpt:
            return
        for o, lg, m in zip(outs, logs, metas):
            with open(o / 'training_log.json', 'w') as f:
                json.dump(lg | {'meta': m} | (extra or {}), f)

    if not resume:
        save(0)
        if not a.no_ckpt:
            for o, m in zip(outs, metas):
                with open(o / 'config.json', 'w') as f:
                    json.dump(m, f, indent=1, default=str)
    print(f'twomodule batched S={len(seeds)} width={a.width} regime={a.regime} B={a.batch_size} T={env.T} '
          f'device={dev} out={Path(a.out) / h}', flush=True)
    t0 = time.perf_counter()
    step = start
    for step in range(start + 1, a.n_steps + 1):
        res, _ = E.update(step)
        if step % a.log_every == 0 or step == 1:
            flat = [*res['ret'], *(res.get('pred_loss') or []), res['pg'], res['value'], res['entropy']]
            if not all(np.isfinite(x) for x in flat):
                raise FloatingPointError(f'non-finite loss at step {step}: {res}')
            for i, lg in enumerate(logs):
                lg['steps'].append(step); lg['ret'].append(res['ret'][i])
                lg['pred_loss'].append(res['pred_loss'][i] if 'pred_loss' in res else None)
                for k in ('pg', 'value', 'entropy'):       # the batch means over the ensemble
                    lg[k].append(res[k])
        if step % a.print_every == 0 or step == a.n_steps:
            el = time.perf_counter() - t0
            print(f'step {step}/{a.n_steps} return {np.mean([lg["ret"][-1] for lg in logs]):.3f} '
                  f'{el / (step - start) * 1000:.1f} ms/update ({el / (step - start) * 1000 / len(seeds):.1f} per '
                  f'network) rss {r3.rss_mb():.0f} MB', flush=True)
            dump()
        if step in keep:
            save(step)
        if a.state_every and step % a.state_every == 0 and not a.no_ckpt:
            torch.save(E.state() | {'step': step, 'sec': sec0 + time.perf_counter() - t0, 'logs': logs},
                       sp.with_suffix('.tmp'))
            os.replace(sp.with_suffix('.tmp'), sp)
        if a.max_seconds and time.perf_counter() - t0 > a.max_seconds:
            print(f'stopped at step {step}: --max-seconds {a.max_seconds}', flush=True)
            break
    else:
        save('final')
    done = max(step - start, 1)
    dump({'seconds': sec0 + time.perf_counter() - t0,
          'ms_per_update': (time.perf_counter() - t0) / done * 1000})
    return outs, logs, E


def parser():
    ap = tm.parser()
    for act in ap._actions:                # --seed comes from --seeds here
        if act.dest == 'seed':
            act.required = False
    ap.add_argument('--seeds', required=True, help='lo-hi network seeds, trained together')
    return ap


if __name__ == '__main__':
    run(parser().parse_args())
