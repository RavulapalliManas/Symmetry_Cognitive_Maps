#!/usr/bin/env python3
"""L4 training: pRNN_th in the C2 arena (s2) with a ring-coded heading input, one vmap ensemble.

Arms (experiments/l4_ring.py): offset (task control (i)), ring_c2 (mechanism control), ring (task
arm (ii): ring attractor, random initial phase, angular velocity only). Everything else matches
run_hd_invariance.py --learned-hd (the j2_learned reference): k=5, T=200, hidden 500,
LayerNormRNNCellEager, neuralTimescale=2, dropout 0.15, noise 0.03, B=8, RMSprop groups from
training/ensemble.py, 80,000 steps. One difference is forced by the input: act_size is 37
(speed + 36 ring units) instead of 5, so W_in has 184 columns and its learning rate, which
ensemble.stacked_rmsprop scales by fan-in^-1/2, is sqrt(152/184) = 0.91 of the reference's.

The ring is simulated per batch on the GPU, outside the differentiated function, so each model
sees a fresh initial phase and noise draw on every training trajectory.

Checkpoints: <out>/<arm>/seed_NN/ckpt_{0,20000,40000,final}.pt with meta (arm, seed, act_size,
ring parameters). GPU memory: the j2_learned run (S=10) peaked at 3.1 GB; S=24 is expected
near 8 GB.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.experiments import l4_ring as ring  # noqa: E402
from project5_symmetry.experiments.run_ensemble_sweep import (  # noqa: E402
    ANCHOR_SUBSAMPLE_N, DROPOUT_P, F, HIDDEN_INIT_SIGMA, HIDDEN_SIZE, K, NOISE_STD, OBS,
    PRED_OFFSET, T, _enable_tf32, _sample_anchor_idx)
from project5_symmetry.training import ensemble as ens  # noqa: E402
from project5_symmetry.training.dataset import PackedTrajectoryStore  # noqa: E402
from utils.Architectures import pRNN_th  # noqa: E402
from utils.thetaRNN import LayerNormRNNCellEager  # noqa: E402

CKPT_STEPS = (0, 20000, 40000)


def build_model(init_seed, device, k=K):
    torch.manual_seed(init_seed)
    return pRNN_th(obs_size=OBS, act_size=ring.ACT_SIZE, k=k, hidden_size=HIDDEN_SIZE,
                   cell=LayerNormRNNCellEager, dropp=DROPOUT_P, trunc=T, neuralTimescale=2,
                   predOffset=PRED_OFFSET, hidden_init_sigma=HIDDEN_INIT_SIGMA).to(device)


def init_seed(arm, seed):
    return 7000 + 100 * ring.ARMS.index(arm) + seed


def sample(store, spec, B, W, gen):
    obs, act = store.sample_parallel_batches(len(spec), B)            # (S,B,T+1,147), (S,B,T,5)
    S = len(spec)
    arms = [a for a, _ in spec for _ in range(B)]
    enc, _ = ring.encode_act(act.reshape(S * B, *act.shape[2:]), arms, W, gen)
    return obs, enc.reshape(S, B, act.shape[2], ring.ACT_SIZE)


def unstack(params, i):
    return ens.unstack_state_dict(params, i)


def save(params, spec, out, step, meta):
    for i, (arm, seed) in enumerate(spec):
        d = Path(out) / arm / f'seed_{seed:02d}'
        d.mkdir(parents=True, exist_ok=True)
        name = 'ckpt_final.pt' if step == 'final' else f'ckpt_{step}.pt'
        torch.save({'step': step, 'model': unstack(params, i),
                    'meta': meta | {'arm': arm, 'seed': seed, 'condition': 's2', 'hd_mode': f'l4_{arm}'}},
                   d / name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--data-root', required=True, help='dir holding s2/')
    ap.add_argument('--arms', nargs='+', default=list(ring.ARMS))
    ap.add_argument('--n-seeds', type=int, default=8)
    ap.add_argument('--n-steps', type=int, default=80_000)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--compile', default='default', choices=['default', 'none'])
    ap.add_argument('--log-every', type=int, default=200)
    a = ap.parse_args()

    device = torch.device('cuda')
    _enable_tf32(device)
    k, B, T_k = K, a.batch_size, T - K
    spec = [(arm, s) for arm in a.arms for s in range(a.n_seeds)]
    S = len(spec)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    print(f'device : {torch.cuda.get_device_name(0)}  torch {torch.__version__}')
    print(f'models : S={S}  arms {a.arms} x {a.n_seeds} seeds; act_size {ring.ACT_SIZE}')
    print(f'ring   : N={ring.N_RING} kappa_w={ring.KAPPA_W} j_inh={ring.J_INH} sigma={ring.SIGMA}')
    print(f'config : B={B} T={T} k={k} steps={a.n_steps} compile={a.compile}\n', flush=True)

    store = PackedTrajectoryStore(str(Path(a.data_root) / 's2'), device=device)
    print(f'  s2: {len(store)} trajectories', flush=True)
    W = ring.ring_weights(device)
    gen = torch.Generator(device=device).manual_seed(12345)

    models = [build_model(init_seed(arm, s), device, k) for arm, s in spec]
    obs, act = sample(store, spec, B, W, gen)
    state = torch.rand(S, B, HIDDEN_SIZE, device=device) * HIDDEN_INIT_SIGMA
    nm = NOISE_STD * torch.randn(S, B, T, HIDDEN_SIZE, device=device)
    nr = NOISE_STD * torch.randn(S, B, k, ANCHOR_SUBSAMPLE_N, HIDDEN_SIZE, device=device)
    aidx = _sample_anchor_idx(T_k, device, ANCHOR_SUBSAMPLE_N)
    for i, m in enumerate(models):
        m.eval()
        ens.warm_buffers(m, obs[i], act[i], anchor_idx=aidx, state=state[i], noise_main=nm[i], noise_roll=nr[i])
        m.train()
    params, buffers, base = ens.stack_models(models)
    base.train()
    leaves = ens.as_leaves(params)
    opt = ens.stacked_rmsprop(leaves, batch_size=B)
    gfn = ens.make_loss_and_grad_fn(base, buffers, randomness='different')
    if a.compile != 'none':
        gfn = torch.compile(gfn, mode=a.compile)

    meta = {'obs_size': OBS, 'act_size': ring.ACT_SIZE, 'k': k, 'trunc': T, 'hidden_size': HIDDEN_SIZE,
            'F': F, 'batch_size': B, 'noise_std': NOISE_STD, 'dropout_p': DROPOUT_P,
            'hidden_init_sigma': HIDDEN_INIT_SIGMA, 'pred_offset': PRED_OFFSET, 'n_steps': a.n_steps,
            'ring': {'n': ring.N_RING, 'kappa_w': ring.KAPPA_W, 'j_inh': ring.J_INH, 'sigma': ring.SIGMA,
                     'settle': ring.SETTLE},
            'runner': 'run_l4_anchoring'}
    log = {f'{arm}/seed_{s:02d}': {'steps': [], 'loss': []} for arm, s in spec}
    save(leaves, spec, out, 0, meta)

    print('compiling + training...', flush=True)
    t0 = time.perf_counter()
    for step in range(1, a.n_steps + 1):
        obs, act = sample(store, spec, B, W, gen)
        state = torch.rand(S, B, HIDDEN_SIZE, device=device) * HIDDEN_INIT_SIGMA
        nm = NOISE_STD * torch.randn(S, B, T, HIDDEN_SIZE, device=device)
        nr = NOISE_STD * torch.randn(S, B, k, ANCHOR_SUBSAMPLE_N, HIDDEN_SIZE, device=device)
        aidx = _sample_anchor_idx(T_k, device, ANCHOR_SUBSAMPLE_N)
        grads, losses = gfn(leaves, obs, act, state, nm, nr, aidx)
        grads = {kk: v.clone() for kk, v in grads.items()}
        ens.clip_per_slice(grads, max_norm=1.0)
        opt.zero_grad(set_to_none=True)
        ens.apply_grads(leaves, grads)
        opt.step()
        if step == 1:
            print(f'  first step (incl. compile) {time.perf_counter()-t0:.0f}s  '
                  f'peak {torch.cuda.max_memory_allocated()/1e9:.1f} GB', flush=True)
        if step % a.log_every == 0 or step == 1:
            l_ = losses.detach().cpu().tolist()
            for (arm, s), v in zip(spec, l_):
                log[f'{arm}/seed_{s:02d}']['steps'].append(step)
                log[f'{arm}/seed_{s:02d}']['loss'].append(v)
            if step % (a.log_every * 25) == 0:
                el = time.perf_counter() - t0
                per_arm = {arm: sum(v for (aa, _), v in zip(spec, l_) if aa == arm) / a.n_seeds for arm in a.arms}
                print(f'  step {step:>6}/{a.n_steps}  loss ' + ' '.join(f'{k_}={v:.5f}' for k_, v in per_arm.items())
                      + f'  {el/step*1000:.1f} ms/step  eta {(a.n_steps-step)*el/step/60:.0f} min', flush=True)
        if step in CKPT_STEPS:
            save(leaves, spec, out, step, meta)
            print(f'  [ckpt] {step}', flush=True)
    save(leaves, spec, out, 'final', meta)
    for arm, s in spec:
        with open(out / arm / f'seed_{s:02d}' / 'training_log.json', 'w') as f:
            json.dump(log[f'{arm}/seed_{s:02d}'] | {'meta': meta}, f)
    tot = time.perf_counter() - t0
    print(f'\nDONE  {a.n_steps} steps in {tot/60:.1f} min ({tot/a.n_steps*1000:.1f} ms/ensemble-step)', flush=True)


if __name__ == '__main__':
    main()
