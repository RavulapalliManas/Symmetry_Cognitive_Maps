#!/usr/bin/env python3
"""L6 redesign: train the 2x2 context arms (training/context_arms.py) on FLOAT tints, one vmap ensemble.

Data: training/float_tint_store.FloatTintStore over the untinted base store weakbreak/d0p00
(the same 10,000 trajectories as every weakbreak store), with the room-B tint added in float
per model row, then pixel noise sigma 0.05 per step (as run_multi.sample_batches).

Tint levels (single-step d' = tint * sqrt(147) / 0.05):
    t0  tint 0       d' 0
    t1  tint 1/255   d' 0.951
    t2  tint 2/255   d' 1.902
These are also the tints the j6 pRNN baseline was effectively trained on (uint8 rounding of
d0p00 / d0p86 / d1p71), so j6 at those names is the matched no-context control, and the
constructor seeds use those names (run_multi.torch_seed) so main weights are paired with it.

Everything else mirrors run_multi --groups weakbreak: B, T, k, hidden noise, dropout, anchor
subsampling, per-model clipping, RMSprop groups and learning-rate rule, checkpoint steps.
Context parameters: W_hc, W_oc at the fan-in rate GLOBAL_LR * H**-0.5, W_gc, W_ac at
GLOBAL_LR * n_ctx**-0.5, b_c at the bias rate, no weight decay.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn
from torch.func import functional_call, grad_and_value, stack_module_state, vmap

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.experiments.run_ensemble_sweep import (  # noqa: E402
    ACT, ANCHOR_SUBSAMPLE_N, DROPOUT_P, HIDDEN_INIT_SIGMA, HIDDEN_SIZE, NOISE_STD, OBS,
    PRED_OFFSET, T, _enable_tf32, _sample_anchor_idx)
from project5_symmetry.experiments.run_multi import CHECKPOINT_STEPS, WEAKBREAK_SIGMA, torch_seed  # noqa: E402
from project5_symmetry.training import ensemble as ens  # noqa: E402
from project5_symmetry.training.context_arms import CTX_TRAINABLE, build_arm_model  # noqa: E402
from project5_symmetry.training.float_tint_store import FloatTintStore  # noqa: E402

TRAINABLE = ens.TRAINABLE + CTX_TRAINABLE
LEVELS = {'t0': (0.0, 'd0p00'), 't1': (1.0 / 255.0, 'd0p86'), 't2': (2.0 / 255.0, 'd1p71')}


def dprime(tint):
    return tint * math.sqrt(OBS) / WEAKBREAK_SIGMA


def build_optimizer(params, batch_size, n_ctx):
    lr_scale = math.sqrt(ens.REFERENCE_BATCH_SIZE / batch_size)
    lr_h = ens.GLOBAL_LR * (1.0 / params['W'].shape[1]) ** 0.5 * lr_scale
    lr_io = ens.GLOBAL_LR * (1.0 / params['W_in'].shape[2]) ** 0.5 * lr_scale
    lr_bias = ens.GLOBAL_LR * ens.BIAS_LR_SCALE * lr_scale
    lr_gc = ens.GLOBAL_LR * (1.0 / n_ctx) ** 0.5 * lr_scale
    groups = [
        {'params': [params['W']], 'lr': lr_h, 'weight_decay': 0.0},
        {'params': [params['W_in']], 'lr': lr_io, 'weight_decay': 0.0},
        {'params': [params['W_out']], 'lr': lr_h, 'weight_decay': 0.0},
        {'params': [params['bias']], 'lr': lr_bias, 'weight_decay': ens.WEIGHT_DECAY * lr_bias},
        {'params': [params['W_hc'], params['W_oc']], 'lr': lr_h, 'weight_decay': 0.0},
        {'params': [params['W_gc'], params['W_ac']], 'lr': lr_gc, 'weight_decay': 0.0},
        {'params': [params['b_c']], 'lr': lr_bias, 'weight_decay': 0.0},
    ]
    return (torch.optim.RMSprop(groups, alpha=ens.RMSPROP_ALPHA, eps=ens.RMSPROP_EPS),
            {'lr_h': lr_h, 'lr_io': lr_io, 'lr_bias': lr_bias, 'lr_gc': lr_gc})


def unstack(params, i):
    sd = {k: v[i].detach().clone() for k, v in params.items()}
    sd['rnn.cell.weight_ih'] = sd['W_in']
    sd['rnn.cell.weight_hh'] = sd['W']
    sd['rnn.cell.bias'] = sd['bias']
    sd['outlayer.0.weight'] = sd['W_out']
    return sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--base-store', required=True, help='untinted store, e.g. ~/symm/data/weakbreak/d0p00')
    ap.add_argument('--arms', nargs='+', default=['IM', 'IA', 'EM', 'EA'])
    ap.add_argument('--levels', nargs='+', default=['t0', 't1', 't2'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[20, 21, 22])
    ap.add_argument('--n-steps', type=int, default=80_000)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--n-ctx', type=int, default=8)
    ap.add_argument('--tau-ctx', type=float, default=20.0)
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--max-traj', type=int, default=None)
    ap.add_argument('--compile', default='default', choices=['default', 'none'])
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--log-every', type=int, default=40)
    a = ap.parse_args()

    device = torch.device(a.device)
    _enable_tf32(device)
    k, B, T_k = a.k, a.batch_size, T - a.k
    spec = [{'arm': arm, 'level': lv, 'tint': LEVELS[lv][0], 'j6name': LEVELS[lv][1], 'seed': s}
            for arm in a.arms for lv in a.levels for s in a.seeds]
    S = len(spec)
    out_root = Path(a.out); out_root.mkdir(parents=True, exist_ok=True)
    print(f'device {device}  torch {torch.__version__}  S={S}  B={B} T={T} k={k} steps={a.n_steps} '
          f'n_ctx={a.n_ctx} tau_ctx={a.tau_ctx}', flush=True)

    store = FloatTintStore(a.base_store, device, max_traj=a.max_traj)
    print(f'  base store {a.base_store}: {len(store)} trajectories, base quantisation error '
          f'{store.base_quant_err:.2e}', flush=True)
    if store.base_quant_err > 1e-6:
        raise SystemExit('base store is not an untinted uint8 render; refusing to train')
    tints = torch.tensor([e['tint'] for e in spec], device=device, dtype=torch.float32)

    models = []
    for e in spec:
        torch.manual_seed(torch_seed({'group': 'weakbreak', 'name': e['j6name'], 'seed': e['seed']}))
        models.append(build_arm_model(e['arm'], OBS, ACT, k, HIDDEN_SIZE, a.n_ctx, a.tau_ctx, DROPOUT_P,
                                      T, PRED_OFFSET, HIDDEN_INIT_SIGMA).to(device))

    def draw():
        obs, act = store.sample(tints, B)
        obs = obs + WEAKBREAK_SIGMA * torch.randn_like(obs)
        state = torch.rand(S, B, HIDDEN_SIZE, device=device) * HIDDEN_INIT_SIGMA
        nm = NOISE_STD * torch.randn(S, B, T, HIDDEN_SIZE, device=device)
        nr = NOISE_STD * torch.randn(S, B, k, ANCHOR_SUBSAMPLE_N, HIDDEN_SIZE, device=device)
        return obs, act, state, nm, nr, _sample_anchor_idx(T_k, device, ANCHOR_SUBSAMPLE_N)

    obs, act, state, nm, nr, aidx = draw()
    for i, m in enumerate(models):
        m.eval()
        ens.warm_buffers(m, obs[i], act[i], anchor_idx=aidx, state=state[i], noise_main=nm[i], noise_roll=nr[i])
        m.train()

    params, _ = stack_module_state(models)
    buffers = {n: b for n, b in models[0].named_buffers()}
    base = copy.deepcopy(models[0]); base.train()
    leaves = {}
    for n, t_ in params.items():
        leaf = t_.detach(); leaf.requires_grad_(n in TRAINABLE); leaves[n] = leaf
    missing = [n for n in TRAINABLE + ('sw', 'P') if n not in leaves]
    if missing:
        raise RuntimeError(f'stacked params lack {missing}; got {sorted(leaves)}')
    opt, lrs = build_optimizer(leaves, B, a.n_ctx)
    print(f'  lrs {lrs}', flush=True)

    def loss_fn(p, o, ac, st, n_main, n_roll, ai):
        pred, _, target = functional_call(base, (p, buffers), (o, ac),
                                          {'anchor_idx': ai, 'state': st, 'noise_main': n_main,
                                           'noise_roll': n_roll})
        return Fn.mse_loss(pred, target)

    gfn = vmap(grad_and_value(loss_fn), in_dims=(0, 0, 0, 0, 0, 0, None), randomness='different')
    if a.compile != 'none':
        gfn = torch.compile(gfn, mode=a.compile)

    meta = {'arch': 'ContextArmRNN', 'n_ctx': a.n_ctx, 'tau_ctx': a.tau_ctx, 'obs_size': OBS, 'k': k,
            'trunc': T, 'hidden_size': HIDDEN_SIZE, 'batch_size': B, 'noise_std': NOISE_STD,
            'dropout_p': DROPOUT_P, 'hidden_init_sigma': HIDDEN_INIT_SIGMA, 'pred_offset': PRED_OFFSET,
            'n_steps': a.n_steps, 'runner': 'run_l6_arms', 'store': 'weakbreak/d0p00',
            'tint_mode': 'float, added at batch time to the uint8 base (FloatTintStore)',
            'sigma': WEAKBREAK_SIGMA, 'mode': 'translation', 'group': 'weakbreak_float'}

    def ckdir(e):
        return out_root / e['arm'] / e['level'] / f"seed_{e['seed']:02d}"

    def save(step):
        for i, e in enumerate(spec):
            d = ckdir(e); d.mkdir(parents=True, exist_ok=True)
            extra = {'arm': e['arm'], 'level': e['level'], 'tint': e['tint'], 'd_prime': dprime(e['tint']),
                     'seed': e['seed'], 'paired_j6_name': e['j6name']}
            torch.save({'step': step, 'model': unstack(leaves, i), 'meta': meta | extra},
                       d / ('ckpt_final.pt' if step == 'final' else f'ckpt_{step}.pt'))

    key = lambda e: f"{e['arm']}/{e['level']}/seed_{e['seed']:02d}"
    log = {key(e): {'steps': [], 'loss': []} for e in spec}
    save(0)
    print('compiling + training...', flush=True)
    t0 = time.perf_counter()
    for step in range(1, a.n_steps + 1):
        obs, act, state, nm, nr, aidx = draw()
        grads, losses = gfn(leaves, obs, act, state, nm, nr, aidx)
        grads = {kk: v.clone() for kk, v in grads.items()}
        ens.clip_per_slice(grads, max_norm=1.0, keys=TRAINABLE)
        opt.zero_grad(set_to_none=True)
        ens.apply_grads(leaves, grads, keys=TRAINABLE)
        opt.step()
        if step == 1 and device.type == 'cuda':
            print(f'  first step (incl. compile) {time.perf_counter()-t0:.0f}s  '
                  f'peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB', flush=True)
        if step % a.log_every == 0 or step == 1:
            l_ = losses.detach().cpu().tolist()
            for e, v in zip(spec, l_):
                log[key(e)]['steps'].append(step); log[key(e)]['loss'].append(v)
            if step % 5000 == 0 or step == a.n_steps:
                el = time.perf_counter() - t0
                print(f'  step {step:>6}/{a.n_steps}  mean loss {np.mean(l_):.5f}  {el/step*1000:.1f} ms/step  '
                      f'eta {(a.n_steps-step)*el/step/60:.0f} min', flush=True)
        if step in CHECKPOINT_STEPS:
            save(step)
            print(f'  [ckpt] {step}', flush=True)
    save('final')
    for e in spec:
        with open(ckdir(e) / 'training_log.json', 'w') as f:
            json.dump(log[key(e)] | {'meta': meta | {'arm': e['arm'], 'level': e['level'], 'seed': e['seed']}}, f)
    if device.type == 'cuda':
        print(f'peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB', flush=True)
    tot = time.perf_counter() - t0
    print(f'\nDONE  {a.n_steps} steps in {tot/60:.1f} min ({tot/a.n_steps*1000:.1f} ms/step)', flush=True)


if __name__ == '__main__':
    main()
