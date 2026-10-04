#!/usr/bin/env python3
"""L6: train ContextGainRNN on the weak-cue translation maze, as one vmap ensemble.

Mirrors experiments/run_multi.py --groups weakbreak in everything except the model class:
same stores (PackedTrajectoryStore, i.e. the same uint8 round trip), same per-step pixel
noise (run_multi.sample_batches, sigma 0.05), same B, T, k, hidden noise, dropout, anchor
subsampling, per-model clipping, RMSprop groups and learning-rate rule, same checkpoint
steps, and the same constructor seeds (run_multi.torch_seed), so the main weights at step 0
equal the baseline's at the same (d', seed). The context parameters get their own groups:
W_hc and W_gc use train.py's fan-in rule (GLOBAL_LR * fan_in**-0.5), b_c the bias rate,
none with weight decay.

Peak GPU memory: measured and printed after step 1 (j6_weakbreak: 31.0 GB at S=96 pRNN_th).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.func import functional_call, grad_and_value, stack_module_state, vmap
import torch.nn.functional as Fn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.experiments.run_ensemble_sweep import (  # noqa: E402
    ACT, ANCHOR_SUBSAMPLE_N, DROPOUT_P, HIDDEN_INIT_SIGMA, HIDDEN_SIZE, NOISE_STD, OBS,
    PRED_OFFSET, T, _enable_tf32, _sample_anchor_idx)
from project5_symmetry.experiments.run_multi import (CHECKPOINT_STEPS, WEAKBREAK_SIGMA,  # noqa: E402
                                                     build_spec, sample_batches, torch_seed)
from project5_symmetry.training import ensemble as ens  # noqa: E402
from project5_symmetry.training.context_gain import CTX_PARAMS, build_context_model  # noqa: E402
from project5_symmetry.training.dataset import PackedTrajectoryStore  # noqa: E402

TRAINABLE = ens.TRAINABLE + CTX_PARAMS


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
        {'params': [params['W_hc']], 'lr': lr_h, 'weight_decay': 0.0},
        {'params': [params['W_gc']], 'lr': lr_gc, 'weight_decay': 0.0},
        {'params': [params['b_c']], 'lr': lr_bias, 'weight_decay': 0.0},
    ]
    return torch.optim.RMSprop(groups, alpha=ens.RMSPROP_ALPHA, eps=ens.RMSPROP_EPS), \
        {'lr_h': lr_h, 'lr_io': lr_io, 'lr_bias': lr_bias, 'lr_gc': lr_gc}


def unstack(params, i):
    sd = {k: v[i].detach().clone() for k, v in params.items()}
    sd['rnn.cell.weight_ih'] = sd['W_in']
    sd['rnn.cell.weight_hh'] = sd['W']
    sd['rnn.cell.bias'] = sd['bias']
    sd['outlayer.0.weight'] = sd['W_out']
    return sd


def save_checkpoints(params, spec, out_root, step, meta):
    for i, e in enumerate(spec):
        d = Path(out_root) / e['group'] / e['name'] / f"seed_{e['seed']:02d}"
        d.mkdir(parents=True, exist_ok=True)
        extra = {'group': e['group'], 'seed': e['seed'], 'store': e['store'], 'mode': 'translation',
                 'tint': e['tint'], 'd_prime': e['d_prime'], 'sigma': WEAKBREAK_SIGMA}
        torch.save({'step': step, 'model': unstack(params, i), 'meta': meta | extra},
                   d / ('ckpt_final.pt' if step == 'final' else f'ckpt_{step}.pt'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--names', nargs='+', default=['d0p00', 'd0p86', 'd1p29', 'd1p71'])
    ap.add_argument('--n-steps', type=int, default=80_000)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--n-seeds', type=int, default=6)
    ap.add_argument('--seed-offset', type=int, default=20)
    ap.add_argument('--n-ctx', type=int, default=8)
    ap.add_argument('--tau-ctx', type=float, default=20.0)
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--compile', default='default', choices=['default', 'none'])
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--log-every', type=int, default=40)
    a = ap.parse_args()

    device = torch.device(a.device)
    _enable_tf32(device)
    k, B, T_k = a.k, a.batch_size, T - a.k
    spec = [e for e in build_spec(a.n_seeds, ('weakbreak',), a.seed_offset) if e['name'] in a.names]
    spec = sorted(spec, key=lambda e: e['store'])
    S = len(spec)
    if S == 0:
        raise SystemExit(f'no spec entries for names {a.names}')
    out_root = Path(a.out); out_root.mkdir(parents=True, exist_ok=True)
    print(f'device {device}  torch {torch.__version__}  S={S}  B={B} T={T} k={k} steps={a.n_steps} '
          f'n_ctx={a.n_ctx} tau_ctx={a.tau_ctx}', flush=True)

    stores = {}
    for st in dict.fromkeys(e['store'] for e in spec):
        stores[st] = PackedTrajectoryStore(str(Path(a.data_root) / st), device=device)
        print(f'  {st}: {len(stores[st])} trajectories', flush=True)

    models = []
    for e in spec:
        torch.manual_seed(torch_seed(e))
        models.append(build_context_model(OBS, ACT, k, HIDDEN_SIZE, a.n_ctx, a.tau_ctx, DROPOUT_P,
                                          T, PRED_OFFSET, HIDDEN_INIT_SIGMA).to(device))

    obs, act = sample_batches(stores, spec, B)
    state = torch.rand(S, B, HIDDEN_SIZE, device=device) * HIDDEN_INIT_SIGMA
    nm = NOISE_STD * torch.randn(S, B, T, HIDDEN_SIZE, device=device)
    nr = NOISE_STD * torch.randn(S, B, k, ANCHOR_SUBSAMPLE_N, HIDDEN_SIZE, device=device)
    aidx = _sample_anchor_idx(T_k, device, ANCHOR_SUBSAMPLE_N)
    for i, m in enumerate(models):
        m.eval()
        ens.warm_buffers(m, obs[i], act[i], anchor_idx=aidx, state=state[i],
                         noise_main=nm[i], noise_roll=nr[i])
        m.train()

    params, _ = stack_module_state(models)
    buffers = {n: b for n, b in models[0].named_buffers()}
    import copy
    base = copy.deepcopy(models[0]); base.train()
    leaves = {}
    for n, t in params.items():
        leaf = t.detach(); leaf.requires_grad_(n in TRAINABLE); leaves[n] = leaf
    missing = [n for n in TRAINABLE if n not in leaves]
    if missing:
        raise RuntimeError(f'stacked params lack {missing}; got {sorted(leaves)}')
    opt, lrs = build_optimizer(leaves, B, a.n_ctx)
    print(f'  lrs {lrs}', flush=True)

    def loss_fn(p, o, ac, st, n_main, n_roll, ai):
        pred, _, target = functional_call(base, (p, buffers), (o, ac),
                                          {'anchor_idx': ai, 'state': st,
                                           'noise_main': n_main, 'noise_roll': n_roll})
        return Fn.mse_loss(pred, target)

    gfn = vmap(grad_and_value(loss_fn), in_dims=(0, 0, 0, 0, 0, 0, None), randomness='different')
    if a.compile != 'none':
        gfn = torch.compile(gfn, mode=a.compile)

    meta = {'arch': 'ContextGainRNN', 'n_ctx': a.n_ctx, 'tau_ctx': a.tau_ctx,
            'obs_size': OBS, 'k': k, 'trunc': T, 'hidden_size': HIDDEN_SIZE, 'batch_size': B,
            'noise_std': NOISE_STD, 'dropout_p': DROPOUT_P, 'hidden_init_sigma': HIDDEN_INIT_SIGMA,
            'pred_offset': PRED_OFFSET, 'n_steps': a.n_steps, 'runner': 'run_l6_context_gain'}
    key = lambda e: f"{e['group']}/{e['name']}/seed_{e['seed']:02d}"
    log = {key(e): {'steps': [], 'loss': [], 'gc_norm_steps': [], 'gc_norm': []} for e in spec}

    def log_gc(step):
        g = leaves['W_gc'].detach().reshape(S, -1).norm(dim=1).cpu().tolist()
        for e, v in zip(spec, g):
            log[key(e)]['gc_norm_steps'].append(step); log[key(e)]['gc_norm'].append(v)
        return g

    save_checkpoints(leaves, spec, out_root, 0, meta)
    log_gc(0)
    print('compiling + training...', flush=True)
    t0 = time.perf_counter()
    for step in range(1, a.n_steps + 1):
        obs, act = sample_batches(stores, spec, B)
        state = torch.rand(S, B, HIDDEN_SIZE, device=device) * HIDDEN_INIT_SIGMA
        nm = NOISE_STD * torch.randn(S, B, T, HIDDEN_SIZE, device=device)
        nr = NOISE_STD * torch.randn(S, B, k, ANCHOR_SUBSAMPLE_N, HIDDEN_SIZE, device=device)
        aidx = _sample_anchor_idx(T_k, device, ANCHOR_SUBSAMPLE_N)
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
                g = log_gc(step)
                print(f'  step {step:>6}/{a.n_steps}  mean loss {sum(l_)/len(l_):.5f}  '
                      f'|W_gc| mean {sum(g)/len(g):.3f}  {el/step*1000:.1f} ms/step  '
                      f'eta {(a.n_steps-step)*el/step/60:.0f} min', flush=True)
        if step in CHECKPOINT_STEPS:
            save_checkpoints(leaves, spec, out_root, step, meta)
            print(f'  [ckpt] {step}', flush=True)

    save_checkpoints(leaves, spec, out_root, 'final', meta)
    for e in spec:
        d = out_root / e['group'] / e['name'] / f"seed_{e['seed']:02d}"
        with open(d / 'training_log.json', 'w') as f:
            json.dump(log[key(e)] | {'meta': meta | {'group': e['group'], 'variant': e['name'],
                                                     'seed': e['seed']}}, f)
    if device.type == 'cuda':
        print(f'peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB', flush=True)
    tot = time.perf_counter() - t0
    print(f'\nDONE  {a.n_steps} steps in {tot/60:.1f} min ({tot/a.n_steps*1000:.1f} ms/step)', flush=True)


if __name__ == '__main__':
    main()
