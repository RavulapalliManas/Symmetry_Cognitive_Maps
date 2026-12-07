#!/usr/bin/env python3
"""Round 3 training controls (program/DESIGN_round3_20261005.md, section B).

Baseline = the j3_comp configuration, reproduced from its checkpoints' meta and run_multi.py:
pRNN_th, LayerNormRNNCellEager, hidden 500, k = 5, T = trunc = 200, B = 8, dropout 0.15, hidden noise 0.03,
initial state U(0, 0.1), 32 random anchors per path, RMSprop (training/ensemble.single_rmsprop / stacked_rmsprop),
clip 1.0 per model, 80,000 steps, initial weights from torch.manual_seed(run_multi.torch_seed(...)) -- bit-identical
to j3_comp's ckpt_0.pt (checked by --check-init). The GPU run's per-step random stream is not reproduced; the
baseline arms are same-seed, same-init, same-distribution reruns trained alongside the changed arms.

Arms (each adds ONE change to the baseline of its mode; tests/project5_symmetry/test_round3_train.py checks this):
  base_tr   translation, unchanged
  t600      translation, paths of 600 steps, truncation 600, and 96 anchors per path (3 x 32: the same anchor
            density per path step as 32 per 200 steps; user decision 2026-10-05) [exp 6]
  roomaux   translation, + linear room readout on the main-trajectory state, cross-entropy on room-interior steps,
            weight 1 (copied from run_overfolding.py's 'capacity' block: Linear(500, 2), lr GLOBAL_LR / sqrt(500),
            no weight decay, clipped together with the network) [exp 5]
  base_rot  rotation, unchanged
  hdwalk    rotation, heading one-hot of the training input taken from an independent path of the same store
            (an independent random walk with the same statistics); speed and views unchanged. Evaluation uses
            the true heading (the checkpoint is an ordinary pRNN_th) [exp 7]
Every network carries the readout; its loss weight is 0 except in roomaux. A weight-0 readout receives zero
gradient and leaves the network's gradient, clipping and update bit-identical (tested), so all arms share one
code path and the 200-step arms share one GPU graph.

Evaluation store for every arm: the baseline's 200-step store of its mode (meta['store']).

Modes:
  CPU, one network:  --arm A --seed S --out DIR --data-root ROOT [--device cpu]
  GPU, vmap ensemble of networks that share a graph (same path length and anchor count):
                     --ensemble base_tr:20-25 roomaux:20-25 ... --device cuda --out DIR --data-root ROOT

Peak memory, CPU (per process): uint8 views N x (T+1) x 147 (10,000 x 201 x 147 = 296 MB; T600: 886 MB) + act
float16 (20 / 60 MB) + autograd graph ~ T x B x 500 x 4 B x ~12 tensors (200: 38 MB, 600: 115 MB) + ~350 MB
torch. Bound < 1.5 GB; measured 838 MB (200-step pilot). GPU: j3_comp's S = 16 ensemble peaked at 5.1 GB.

Checkpoint steps: --keep-ckpts (default KEEP_CKPTS) plus --log-ckpts N steps log-spaced from 10 to --n-steps
(ckpt_schedule). Step 0 and ckpt_final are always written.
Resume (GPU ensemble path only): --state-every N writes <out>/resume_<ensemble>.pt (parameters, optimiser state,
RNG states, logs) at step 0 and every N steps; --resume continues from it after an interruption. On CPU the resumed
run equals the uninterrupted one bit for bit (tested); on GPU it is the same random stream up to kernel
non-determinism.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from project5_symmetry.analysis.run_compartments import label_rooms
from project5_symmetry.experiments.run_ensemble_sweep import (DROPOUT_P, HIDDEN_INIT_SIGMA, HIDDEN_SIZE, NOISE_STD,
                                                             OBS, PRED_OFFSET, T, _enable_tf32, _sample_anchor_idx)
from project5_symmetry.experiments.run_hd_invariance import build_models_k
from project5_symmetry.experiments.run_multi import torch_seed
from project5_symmetry.training import ensemble as ens
from utils.Architectures import prnn_state_dict

K = 5
BASE = dict(trunc=T, anchors=32, room_weight=0.0, hdwalk=False)
ARMS = {
    'base_tr':  dict(BASE, mode='translation', store='compartment/translation'),
    't600':     dict(BASE, mode='translation', store='compartment/translation_T600', trunc=600, anchors=96),
    'roomaux':  dict(BASE, mode='translation', store='compartment/translation', room_weight=1.0),
    'base_rot': dict(BASE, mode='rotation', store='compartment/rotation'),
    'hdwalk':   dict(BASE, mode='rotation', store='compartment/rotation', hdwalk=True),
}
BASELINE_OF = {'base_tr': 'base_tr', 't600': 'base_tr', 'roomaux': 'base_tr',
               'base_rot': 'base_rot', 'hdwalk': 'base_rot'}
KEEP_CKPTS = (0, 2000, 8000, 32000)
TRAIN_STREAM = 50_000          # training random stream = TRAIN_STREAM + seed (same across arms of a seed)
DONOR_STREAM = 60_000          # hdwalk donor-path draws: a separate generator, so the main stream is untouched
TRAINABLE = tuple('core.' + n for n in ens.TRAINABLE) + ('head.weight', 'head.bias')


NEW_OPTS = dict(keep_ckpts=KEEP_CKPTS, log_ckpts=0, state_every=0, resume=False)   # defaults = original behaviour


def option(a, name):
    """A training-length option; Namespaces built before these options existed (tests) fall back to the default."""
    return getattr(a, name, NEW_OPTS[name])


def ckpt_schedule(n_steps, keep=KEEP_CKPTS, n_log=0, log_start=10):
    """Checkpoint steps: `keep` plus n_log steps log-spaced from log_start to n_steps (rounded), within [0, n_steps]."""
    steps = set(keep)
    if n_log:
        steps |= {int(round(x)) for x in np.geomspace(log_start, n_steps, n_log)}
    return tuple(sorted(s for s in steps if 0 <= s <= n_steps))


class LeanStore:
    """PackedTrajectoryStore's tensors (obs uint8 = round(clamp(obs) * 255), act float16), loaded one file at a
    time, plus the per-step room label (label_rooms on pos, -1 outside the rooms)."""

    def __init__(self, data_dir, mode, limit=None, device='cpu'):
        files = sorted(glob.glob(str(Path(data_dir) / 'traj_*.npz')))[:limit]
        if not files:
            raise FileNotFoundError(data_dir)
        z = np.load(files[0])
        n, t1 = len(files), z['obs'].shape[0]
        self.obs_u8 = torch.empty(n, t1, z['obs'].shape[1], dtype=torch.uint8)
        self.act = torch.empty(n, t1 - 1, 5, dtype=torch.float16)
        self.room = torch.empty(n, t1 - 1, dtype=torch.long)
        for i, f in enumerate(files):
            z = np.load(f)
            self.obs_u8[i] = torch.round(torch.from_numpy(z['obs']).clamp_(0.0, 1.0) * 255.0).to(torch.uint8)
            self.act[i] = torch.from_numpy(z['act_enc']).to(torch.float16)
            self.room[i] = torch.from_numpy(label_rooms(z['pos'][:-1].astype(np.int64), mode)[0])
        self.obs_u8, self.act, self.room = (x.to(device) for x in (self.obs_u8, self.act, self.room))
        self.n, self.device = n, torch.device(device)

    def batch(self, B, gen_donor=None):
        """Same draw as PackedTrajectoryStore.sample_parallel_batches(1, B)[.., 0] (one randint of B)."""
        idx = torch.randint(self.n, (1, B), device=self.device)[0]
        obs = self.obs_u8[idx].float().mul_(1.0 / 255.0)
        act = self.act[idx].float()
        if gen_donor is not None:
            donor = torch.randint(self.n, (B,), generator=gen_donor, device=self.device)
            act = swap_heading(act, self.act[donor].float())
        return obs, act, self.room[idx]


def swap_heading(act, donor_act):
    """Exp 7: heading one-hot (columns 1-4 of SpeedHD) from the donor paths; speed (column 0) kept."""
    out = act.clone()
    out[..., 1:5] = donor_act[..., 1:5]
    return out


class R3Net(nn.Module):
    """pRNN_th plus a room readout on its main-trajectory states. forward() is pRNN_th.forward's own sequence of
    calls (same dropout draws, same order), keeping the main-trajectory states for the readout; the test checks
    pred and target equal pRNN_th.forward's bit for bit."""

    def __init__(self, core, head):
        super().__init__()
        self.core, self.head = core, head

    def forward(self, obs, act, anchor_idx, state, noise_main, noise_roll):
        core = self.core
        anchor_idx = core._normalize_anchor_idx(anchor_idx, act.size(1) - core.k, obs.device)
        _, target, _ = core.restructure_inputs(obs, act, anchor_idx=anchor_idx)
        obs_dropped = core.droplayer(obs)
        h_all = core._forward_main_trajectory(obs_dropped[:, :act.size(1), :], act, noise_main=noise_main, state=state)
        pred = core._rollout_from_anchors(h_all, act, anchor_idx, noise_roll=noise_roll)
        return pred, target, self.head(h_all)


def losses(pred, target, logits, room, room_weight):
    pred_loss = F.mse_loss(pred, target)
    mask = room >= 0
    ce = F.cross_entropy(logits.reshape(-1, 2), room.clamp_min(0).reshape(-1), reduction='none').reshape(room.shape)
    room_loss = (ce * mask).sum() / mask.sum().clamp_min(1)
    return pred_loss + room_weight * room_loss, pred_loss, room_loss


def build(arm, seed, device='cpu'):
    """R3Net with j3_comp's core init (trunc draws nothing from the RNG; the readout is drawn after the core)."""
    c = ARMS[arm]
    init = torch_seed({'group': 'compartment', 'name': c['mode'], 'seed': seed})
    core = build_models_k([init], torch.device('cpu'), K)[0]
    core.rnn.trunc = c['trunc']
    return R3Net(core, nn.Linear(HIDDEN_SIZE, 2)).to(device)


def make_optimizer(net, B):
    opt = ens.single_rmsprop(net.core, batch_size=B)
    opt.add_param_group(dict(params=list(net.head.parameters()), lr=ens.GLOBAL_LR * HIDDEN_SIZE ** -0.5,
                             weight_decay=0.0))
    return opt


def draw_noise(S, B, Tlen, A, device):
    """Per-step randomness in run_cpu_worker's order: state, main noise, rollout noise, anchors."""
    shp = () if S is None else (S,)
    state = torch.rand(*shp, B, HIDDEN_SIZE, device=device) * HIDDEN_INIT_SIGMA
    nm = NOISE_STD * torch.randn(*shp, B, Tlen, HIDDEN_SIZE, device=device)
    nr = NOISE_STD * torch.randn(*shp, B, K, A, HIDDEN_SIZE, device=device)
    aidx = _sample_anchor_idx(Tlen - K, device, A)
    return state, nm, nr, aidx


def loss_step(net, arm, obs, act, room, B, Tlen):
    c = ARMS[arm]
    state, nm, nr, aidx = draw_noise(None, B, Tlen, c['anchors'], obs.device)
    pred, target, logits = net(obs, act, aidx, state, nm, nr)
    return losses(pred, target, logits, room, c['room_weight'])


def meta_for(arm, seed, B, Tlen, n_steps, runner):
    c = ARMS[arm]
    return {'obs_size': OBS, 'k': K, 'trunc': c['trunc'], 'hidden_size': HIDDEN_SIZE, 'F': 7, 'batch_size': B,
            'noise_std': NOISE_STD, 'dropout_p': DROPOUT_P, 'hidden_init_sigma': HIDDEN_INIT_SIGMA,
            'pred_offset': PRED_OFFSET, 'n_steps': n_steps, 'runner': runner, 'arm': arm, 'group': 'compartment',
            'seed': seed, 'mode': c['mode'], 'store': f'compartment/{c["mode"]}', 'train_store': c['store'],
            'path_len': Tlen, 'anchors': c['anchors'], 'room_weight': c['room_weight'], 'hdwalk': c['hdwalk']}


def save_ckpt(out, step, model_sd, head_sd, meta):
    out.mkdir(parents=True, exist_ok=True)
    name = 'ckpt_final.pt' if step == 'final' else f'ckpt_{step}.pt'
    torch.save({'step': step, 'model': model_sd, 'room_readout': head_sd, 'meta': meta}, out / f'{name}.tmp')
    os.replace(out / f'{name}.tmp', out / name)


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


# ------------------------------------------------------------------------------------------------ CPU, one network
def train_single(a):
    torch.set_num_threads(a.threads)
    c, B = ARMS[a.arm], a.batch_size
    out = Path(a.out) / a.arm / f'seed_{a.seed:02d}'
    if (out / 'ckpt_final.pt').exists():
        raise FileExistsError(f'{out}: finished run exists; refusing to overwrite')
    net = build(a.arm, a.seed)
    if a.check_init:
        ref = torch.load(a.check_init, map_location='cpu', weights_only=False)['model']
        mine = prnn_state_dict(net.core)
        bad = [k for k in ref if not torch.equal(ref[k], mine[k])]
        print(f'init vs {a.check_init}: {"IDENTICAL" if not bad else "DIFFERS in " + str(bad)}', flush=True)
        if bad:
            raise SystemExit(1)
    net.train()
    opt = make_optimizer(net, B)
    t0 = time.perf_counter()
    store = LeanStore(Path(a.data_root) / c['store'], c['mode'])
    Tlen = store.act.shape[1]
    print(f'[{a.arm} s{a.seed}] store {c["store"]}: {store.n} paths x {Tlen} steps, '
          f'loaded in {time.perf_counter() - t0:.0f}s, rss {rss_mb():.0f} MB', flush=True)
    torch.manual_seed(TRAIN_STREAM + a.seed)
    gdon = torch.Generator().manual_seed(DONOR_STREAM + a.seed) if c['hdwalk'] else None
    meta = meta_for(a.arm, a.seed, B, Tlen, a.n_steps, 'round3_cpu')
    save = lambda step: save_ckpt(out, step, prnn_state_dict(net.core), net.head.state_dict(), meta)  # noqa: E731
    keep = set(ckpt_schedule(a.n_steps, option(a, 'keep_ckpts'), option(a, 'log_ckpts')))
    log = {'steps': [], 'loss': [], 'pred_loss': [], 'room_loss': [], 'sec': []}
    save(0)
    t0 = time.perf_counter()
    for step in range(1, a.n_steps + 1):
        obs, act, room = store.batch(B, gdon)
        loss, pl, rl = loss_step(net, a.arm, obs, act, room, B, Tlen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(net.parameters()), 1.0)
        opt.step()
        if step % a.log_every == 0 or step == 1:
            for k_, v in (('steps', step), ('loss', loss.item()), ('pred_loss', pl.item()), ('room_loss', rl.item()),
                          ('sec', time.perf_counter() - t0)):
                log[k_].append(v)
        if step % 1000 == 0:
            el = time.perf_counter() - t0
            print(f'[{a.arm} s{a.seed}] {step:>6}/{a.n_steps} loss {loss.item():.5f} pred {pl.item():.5f} '
                  f'room {rl.item():.4f} {el / step * 1000:.0f} ms/step rss {rss_mb():.0f} MB', flush=True)
            with open(out / 'training_log.json', 'w') as f:
                json.dump(log | {'meta': meta}, f)
        if step in keep:
            save(step)
    save('final')
    with open(out / 'training_log.json', 'w') as f:
        json.dump(log | {'meta': meta, 'peak_rss_mb': rss_mb(), 'hours': (time.perf_counter() - t0) / 3600}, f)
    print(f'[{a.arm} s{a.seed}] DONE {(time.perf_counter() - t0) / 3600:.2f} h peak rss {rss_mb():.0f} MB', flush=True)


# ------------------------------------------------------------------------------------------------ GPU, vmap ensemble
def parse_ensemble(items):
    spec = []
    for it in items:
        arm, _, seeds = it.partition(':')
        lo, _, hi = seeds.partition('-')
        spec += [(arm, s) for s in range(int(lo), int(hi or lo) + 1)]
    for arm, _ in spec:
        if arm not in ARMS:
            raise ValueError(arm)
    if len({ARMS[a]['store'].endswith('_T600') for a, _ in spec}) != 1 or len({ARMS[a]['anchors'] for a, _ in spec}) != 1:
        raise ValueError('an ensemble must share path length and anchor count (one graph)')
    return spec


def make_ensemble_grad_fn(base, buffers):
    from torch.func import functional_call, grad_and_value, vmap

    def loss_fn(p, obs, act, room, w, state, nm, nr, aidx):
        pred, target, logits = functional_call(base, (p, buffers), (obs, act, aidx, state, nm, nr))
        total, pl, rl = losses(pred, target, logits, room, w)
        return total, (pl, rl)
    return vmap(grad_and_value(loss_fn, has_aux=True), in_dims=(0, 0, 0, 0, 0, 0, 0, 0, None),
                randomness='different')


def train_ensemble(a):
    from torch.func import stack_module_state
    device = torch.device(a.device)
    _enable_tf32(device)
    torch.set_num_threads(a.threads)
    spec = parse_ensemble(a.ensemble)
    S, B = len(spec), a.batch_size
    outs = [Path(a.out) / arm / f'seed_{s:02d}' for arm, s in spec]
    state_path = Path(a.out) / ('resume_' + '_'.join(x.replace(':', '-') for x in a.ensemble) + '.pt')
    resume = option(a, 'resume') and state_path.exists()
    for o in outs:
        if (o.exists() and not resume) or (o / 'ckpt_final.pt').exists():
            raise FileExistsError(f'{o}: refusing to overwrite (one writer per output)')
    stores = {}
    for arm, _ in spec:
        st = ARMS[arm]['store']
        if st not in stores:
            stores[st] = LeanStore(Path(a.data_root) / st, ARMS[arm]['mode'], limit=a.n_paths, device=device)
    Tlen = next(iter(stores.values())).act.shape[1]
    A = ARMS[spec[0][0]]['anchors']
    print(f'ensemble S={S} B={B} T={Tlen} anchors={A} steps={a.n_steps} device={device}', flush=True)
    nets = [build(arm, s, device) for arm, s in spec]
    torch.manual_seed(TRAIN_STREAM + min(s for _, s in spec))
    gdon = {i: torch.Generator(device=device).manual_seed(DONOR_STREAM + s)
            for i, (arm, s) in enumerate(spec) if ARMS[arm]['hdwalk']}
    weights = torch.tensor([ARMS[arm]['room_weight'] for arm, _ in spec], device=device)

    def batch():
        o, ac, r = zip(*(stores[ARMS[arm]['store']].batch(B, gdon.get(i)) for i, (arm, _) in enumerate(spec)))
        return torch.stack(o), torch.stack(ac), torch.stack(r)

    obs, act, room = batch()
    state, nm, nr, aidx = draw_noise(S, B, Tlen, A, device)
    for i, n in enumerate(nets):           # materialise the lazy Toeplitz buffers
        n.eval()
        with torch.no_grad():
            n(obs[i], act[i], aidx, state[i], nm[i], nr[i])
        n.train()
    params, _ = stack_module_state(nets)
    buffers = dict(nets[0].named_buffers())
    base = copy.deepcopy(nets[0]).train()
    leaves = {k: v.detach().requires_grad_(k in TRAINABLE) for k, v in params.items()}
    core = {k.removeprefix('core.'): v for k, v in leaves.items() if k.startswith('core.')}
    opt = ens.stacked_rmsprop(core, batch_size=B)
    opt.add_param_group(dict(params=[leaves['head.weight'], leaves['head.bias']],
                             lr=ens.GLOBAL_LR * HIDDEN_SIZE ** -0.5, weight_decay=0.0))
    gfn = make_ensemble_grad_fn(base, buffers)
    if a.compile != 'none':
        gfn = torch.compile(gfn, mode=a.compile)
    metas = [meta_for(arm, s, B, Tlen, a.n_steps, 'round3_gpu_vmap') for arm, s in spec]
    logs = [{'steps': [], 'loss': [], 'pred_loss': [], 'room_loss': []} for _ in spec]
    keep = set(ckpt_schedule(a.n_steps, option(a, 'keep_ckpts'), option(a, 'log_ckpts')))
    start, sec_before = 0, 0.0

    def save_state(step, sec):
        st = {'step': step, 'spec': spec, 'n_steps': a.n_steps, 'sec': sec, 'logs': logs,
              'leaves': {k: v.detach().cpu() for k, v in leaves.items()}, 'opt': opt.state_dict(),
              'rng_cpu': torch.get_rng_state(),
              'rng_cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
              'rng_donor': {i: g.get_state() for i, g in gdon.items()}}
        torch.save(st, state_path.with_suffix('.tmp'))
        os.replace(state_path.with_suffix('.tmp'), state_path)

    if resume:
        st = torch.load(state_path, map_location='cpu', weights_only=False)
        if st['spec'] != spec or st['n_steps'] != a.n_steps:
            raise ValueError(f'{state_path}: saved for {st["spec"]}, {st["n_steps"]} steps')
        with torch.no_grad():
            for k, v in leaves.items():
                v.copy_(st['leaves'][k])
        opt.load_state_dict(st['opt'])
        torch.set_rng_state(st['rng_cpu'])
        if st['rng_cuda'] is not None:
            torch.cuda.set_rng_state(st['rng_cuda'], device)
        for i, g in gdon.items():
            g.set_state(st['rng_donor'][i])
        logs, start, sec_before = st['logs'], st['step'], st['sec']
        print(f'resumed from {state_path} at step {start}', flush=True)

    def save(step):
        for i, (o, m) in enumerate(zip(outs, metas)):
            sd = ens.unstack_state_dict({k.removeprefix('core.'): v for k, v in leaves.items()
                                         if k.startswith('core.')}, i)
            hd = {'weight': leaves['head.weight'][i].detach().clone().cpu(),
                  'bias': leaves['head.bias'][i].detach().clone().cpu()}
            save_ckpt(o, step, {k: v.cpu() for k, v in sd.items()}, hd, m)

    def dump(extra=None):
        for o, lg, m in zip(outs, logs, metas):
            with open(o / 'training_log.json', 'w') as f:
                json.dump(lg | {'meta': m} | (extra or {}), f)

    if not resume:
        save(0)
        if option(a, 'state_every'):
            save_state(0, 0.0)
    t0 = time.perf_counter()
    for step in range(start + 1, a.n_steps + 1):
        obs, act, room = batch()
        state, nm, nr, aidx = draw_noise(S, B, Tlen, A, device)
        grads, (tot, (pl, rl)) = gfn(leaves, obs, act, room, weights, state, nm, nr, aidx)
        grads = {k: grads[k].clone() for k in TRAINABLE}
        ens.clip_per_slice(grads, max_norm=1.0, keys=TRAINABLE)
        opt.zero_grad(set_to_none=True)
        ens.apply_grads(leaves, grads, keys=TRAINABLE)
        opt.step()
        if step == start + 1:
            mem = torch.cuda.max_memory_allocated() / 1e9 if device.type == 'cuda' else rss_mb() / 1e3
            print(f'first step (incl. compile) {time.perf_counter() - t0:.0f}s peak {mem:.1f} GB', flush=True)
        if step % a.log_every == 0 or step == 1:
            v = torch.stack([tot, pl, rl]).detach().cpu().tolist()
            if not all(np.isfinite(x) for row in v for x in row):
                raise FloatingPointError(f'non-finite loss at step {step}')
            for i, lg in enumerate(logs):
                lg['steps'].append(step); lg['loss'].append(v[0][i]); lg['pred_loss'].append(v[1][i])
                lg['room_loss'].append(v[2][i])
        if step % 1000 == 0 or step == a.n_steps:
            el, done = time.perf_counter() - t0, step - start
            print(f'step {step:>6}/{a.n_steps} mean pred loss {float(pl.detach().mean()):.5f} {el / done * 1000:.1f} ms/step '
                  f'eta {(a.n_steps - step) * el / done / 60:.0f} min', flush=True)
            dump()
        if step in keep:
            save(step)
        if option(a, 'state_every') and step % option(a, 'state_every') == 0:
            save_state(step, sec_before + time.perf_counter() - t0)
    save('final')
    tot_s = sec_before + time.perf_counter() - t0
    dump({'hours': tot_s / 3600, 'ms_per_ensemble_step': tot_s / a.n_steps * 1000})
    print(f'DONE {a.n_steps} steps in {tot_s / 60:.1f} min ({tot_s / a.n_steps * 1000:.1f} ms/step, S={S})', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=ARMS)
    ap.add_argument('--seed', type=int)
    ap.add_argument('--ensemble', nargs='+', help='arm:lo-hi ... (GPU vmap path)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--data-root', required=True, help='dir holding compartment/<store>')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--n-steps', type=int, default=80_000)
    ap.add_argument('--n-paths', type=int, default=None, help='limit the store (smoke tests only)')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--log-every', type=int, default=40)
    ap.add_argument('--compile', default='none', choices=['default', 'none'])
    ap.add_argument('--check-init', default=None, help="j3_comp ckpt_0.pt to compare the initial weights with")
    ap.add_argument('--keep-ckpts', type=int, nargs='+', default=list(KEEP_CKPTS), help='checkpoint steps')
    ap.add_argument('--log-ckpts', type=int, default=0, help='add N steps log-spaced from 10 to --n-steps')
    ap.add_argument('--state-every', type=int, default=0, help='ensemble: write the resume state every N steps')
    ap.add_argument('--resume', action='store_true', help='ensemble: continue from the resume state in --out')
    a = ap.parse_args()
    if a.ensemble:
        train_ensemble(a)
    else:
        if a.arm is None or a.seed is None:
            ap.error('--arm and --seed, or --ensemble')
        train_single(a)


if __name__ == '__main__':
    main()
