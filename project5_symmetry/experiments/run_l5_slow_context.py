#!/usr/bin/env python3
"""L5 training: two-room compartments (translation, rotation) with slow context units, one vmap ensemble.

Arms, PAIRED within (mode, seed) -- identical initial weights, only alpha differs:
    control   LeakyLayerNormRNNCell with alpha = 1 everywhere (bit-identical to the standard cell)
    slow      20% of units at tau = 50 steps (experiments/l5_cell.py documents the choice)
Everything else matches run_multi.py's compartment group (the j3_comp reference): k=5, T=200,
hidden 500, neuralTimescale=2, dropout 0.15, noise 0.03, B=8, 80,000 steps, same RMSprop groups.
The control arm re-trains the reference in this pipeline, so slow-vs-control is a same-code
comparison; j3_comp (n = 8 per mode) is the external check on the control.

Checkpoints: <out>/<mode>/<arm>/seed_NN/ckpt_{0,20000,40000,final}.pt; meta carries mode, arm,
seed, frac_slow, tau_slow, store. GPU memory: j3_comp (S=16) peaked at 5.1 GB; S=32 is expected
near 10 GB.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.experiments import l5_cell  # noqa: E402
from project5_symmetry.experiments.run_ensemble_sweep import (  # noqa: E402
    ACT, ANCHOR_SUBSAMPLE_N, DROPOUT_P, F, HIDDEN_INIT_SIGMA, HIDDEN_SIZE, K, NOISE_STD, OBS,
    PRED_OFFSET, T, _enable_tf32, _sample_anchor_idx)
from project5_symmetry.training import ensemble as ens  # noqa: E402
from project5_symmetry.training.dataset import PackedTrajectoryStore  # noqa: E402
from utils.Architectures import pRNN_th  # noqa: E402

MODES = ('translation', 'rotation')
ARMS = ('control', 'slow')
CKPT_STEPS = (0, 20000, 40000)


def build_model(mode, arm, seed, device, k=K):
    torch.manual_seed(9000 + 100 * MODES.index(mode) + seed)      # same draw for both arms
    m = pRNN_th(obs_size=OBS, act_size=ACT, k=k, hidden_size=HIDDEN_SIZE,
                cell=l5_cell.LeakyLayerNormRNNCell, dropp=DROPOUT_P, trunc=T, neuralTimescale=2,
                predOffset=PRED_OFFSET, hidden_init_sigma=HIDDEN_INIT_SIGMA)
    if arm == 'slow':
        l5_cell.set_timescales(m, l5_cell.FRAC_SLOW, l5_cell.TAU_SLOW)
    return m.to(device)


def unstack(params, i):
    sd = ens.unstack_state_dict(params, i)
    sd['rnn.cell.alpha'] = params['rnn.cell.alpha'][i].detach().clone()
    return sd


def save(params, spec, out, step, meta):
    for i, (mode, arm, seed) in enumerate(spec):
        d = Path(out) / mode / arm / f'seed_{seed:02d}'
        d.mkdir(parents=True, exist_ok=True)
        name = 'ckpt_final.pt' if step == 'final' else f'ckpt_{step}.pt'
        torch.save({'step': step, 'model': unstack(params, i),
                    'meta': meta | {'mode': mode, 'arm': arm, 'seed': seed, 'store': f'compartment/{mode}',
                                    'group': 'compartment', 'cell': 'LeakyLayerNormRNNCell',
                                    'frac_slow': l5_cell.FRAC_SLOW if arm == 'slow' else 0.0,
                                    'tau_slow': l5_cell.TAU_SLOW if arm == 'slow' else 1.0}},
                   d / name)


def sample(stores, spec, B):
    obs_p, act_p = [], []
    for mode in dict.fromkeys(m for m, _, _ in spec):            # spec is grouped by mode
        n = sum(1 for m, _, _ in spec if m == mode)
        o, a = stores[mode].sample_parallel_batches(n, B)
        obs_p.append(o); act_p.append(a)
    return torch.cat(obs_p, 0), torch.cat(act_p, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--data-root', required=True, help='dir holding translation/ and rotation/')
    ap.add_argument('--n-seeds', type=int, default=8)
    ap.add_argument('--n-steps', type=int, default=80_000)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--compile', default='default', choices=['default', 'none'])
    ap.add_argument('--log-every', type=int, default=200)
    a = ap.parse_args()

    device = torch.device('cuda')
    _enable_tf32(device)
    k, B, T_k = K, a.batch_size, T - K
    spec = [(m, arm, s) for m in MODES for arm in ARMS for s in range(a.n_seeds)]
    S = len(spec)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    print(f'device : {torch.cuda.get_device_name(0)}  torch {torch.__version__}')
    print(f'models : S={S}  {MODES} x {ARMS} x {a.n_seeds} seeds; slow = {l5_cell.FRAC_SLOW:.0%} units '
          f'at tau {l5_cell.TAU_SLOW}')
    print(f'config : B={B} T={T} k={k} steps={a.n_steps} compile={a.compile}\n', flush=True)
    stores = {m: PackedTrajectoryStore(str(Path(a.data_root) / m), device=device) for m in MODES}
    for m in MODES:
        print(f'  {m}: {len(stores[m])} trajectories', flush=True)

    models = [build_model(m, arm, s, device, k) for m, arm, s in spec]
    for i in range(0, S, 2 * a.n_seeds):                         # pairing check: control vs slow
        for s in range(a.n_seeds):
            c, sl = models[i + s], models[i + a.n_seeds + s]
            assert all(torch.equal(getattr(c, nm), getattr(sl, nm)) for nm in ('W', 'W_in', 'W_out', 'bias'))
    print('  paired init check passed; slow units per slow model:',
          int((models[a.n_seeds].rnn.cell.alpha < 1).sum()), flush=True)

    obs, act = sample(stores, spec, B)
    state = torch.rand(S, B, HIDDEN_SIZE, device=device) * HIDDEN_INIT_SIGMA
    nm = NOISE_STD * torch.randn(S, B, T, HIDDEN_SIZE, device=device)
    nr = NOISE_STD * torch.randn(S, B, k, ANCHOR_SUBSAMPLE_N, HIDDEN_SIZE, device=device)
    aidx = _sample_anchor_idx(T_k, device, ANCHOR_SUBSAMPLE_N)
    for i, m in enumerate(models):
        m.eval()
        ens.warm_buffers(m, obs[i], act[i], anchor_idx=aidx, state=state[i], noise_main=nm[i], noise_roll=nr[i])
        m.train()
    params, buffers, base = ens.stack_models(models)
    assert params['rnn.cell.alpha'].shape == (S, HIDDEN_SIZE)
    alpha0 = params['rnn.cell.alpha'].detach().clone()
    base.train()
    leaves = ens.as_leaves(params)
    opt = ens.stacked_rmsprop(leaves, batch_size=B)
    gfn = ens.make_loss_and_grad_fn(base, buffers, randomness='different')
    if a.compile != 'none':
        gfn = torch.compile(gfn, mode=a.compile)

    meta = {'obs_size': OBS, 'act_size': ACT, 'k': k, 'trunc': T, 'hidden_size': HIDDEN_SIZE, 'F': F,
            'batch_size': B, 'noise_std': NOISE_STD, 'dropout_p': DROPOUT_P,
            'hidden_init_sigma': HIDDEN_INIT_SIGMA, 'pred_offset': PRED_OFFSET, 'n_steps': a.n_steps,
            'runner': 'run_l5_slow_context'}
    key = lambda e: f'{e[0]}/{e[1]}/seed_{e[2]:02d}'
    log = {key(e): {'steps': [], 'loss': []} for e in spec}
    save(leaves, spec, out, 0, meta)

    print('compiling + training...', flush=True)
    t0 = time.perf_counter()
    for step in range(1, a.n_steps + 1):
        obs, act = sample(stores, spec, B)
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
            for e, v in zip(spec, l_):
                log[key(e)]['steps'].append(step)
                log[key(e)]['loss'].append(v)
            if step % (a.log_every * 25) == 0:
                el = time.perf_counter() - t0
                grp = {}
                for (m, arm, _), v in zip(spec, l_):
                    grp.setdefault(f'{m[:5]}/{arm}', []).append(v)
                print(f'  step {step:>6}/{a.n_steps}  loss ' + ' '.join(f'{g}={sum(v)/len(v):.5f}' for g, v in grp.items())
                      + f'  {el/step*1000:.1f} ms/step  eta {(a.n_steps-step)*el/step/60:.0f} min', flush=True)
        if step in CKPT_STEPS:
            save(leaves, spec, out, step, meta)
            print(f'  [ckpt] {step}', flush=True)
    assert torch.equal(leaves['rnn.cell.alpha'], alpha0), 'alpha changed in training'
    save(leaves, spec, out, 'final', meta)
    for e in spec:
        with open(out / e[0] / e[1] / f'seed_{e[2]:02d}' / 'training_log.json', 'w') as f:
            json.dump(log[key(e)] | {'meta': meta}, f)
    tot = time.perf_counter() - t0
    print(f'\nDONE  {a.n_steps} steps in {tot/60:.1f} min ({tot/a.n_steps*1000:.1f} ms/ensemble-step)', flush=True)


if __name__ == '__main__':
    main()
