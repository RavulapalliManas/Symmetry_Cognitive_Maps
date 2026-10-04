#!/usr/bin/env python3
"""L1: train GRU / LSTM / causal-transformer next-observation predictors under the four heading encodings.

Same arena data (s2), same heading encodings (environments/hd_encodings.apply_hd), MSE on observations.
Model and objective: models/alt_predictors.py (next-step prediction, x_t = [obs_t, act_t, act_{t+1}]).
One invocation trains one architecture: every (hd mode, seed) model, interleaved step by step, each with
its own independent batches. Trajectories 0..9743 train; the last 256 (9744..9999) are a fixed held-out
set for the validation loss curve. The analyses later read states from all 10,000, as for pRNN_th.

Optimisers: GRU/LSTM Adam lr 1e-3; transformer AdamW lr 3e-4, betas (0.9, 0.95), weight decay 0.01,
linear warm-up over 500 steps. Constant learning rate after that, so a flat curve is a plateau and not a
schedule. Gradient clipping at norm 1.0 per model.

Early stopping (added 2026-10-03 after the first GRU run: its validation loss bottomed out near step 14,000
and then rose by 8% by step 27,000). Each model's weights at its lowest validation loss (checked every
`--val-every` steps, step 0 included) are saved as ckpt_final.pt -- the checkpoint every analysis reads --
with meta selected_step / selected_val_loss. The weights at the last step are saved as ckpt_last.pt.

Batches: GRU/LSTM, B whole trajectories (199 steps). Transformer, B random 64-step windows; every window
position is trained, as in GPT training.

Peak GPU memory: the s2 store (10,000 x 201 x 147 uint8 = 0.30 GB) plus one model's activations at a time
(GRU/LSTM: 32 x 199 x 500 x ~8 floats x 4 B ~ 0.1 GB; transformer: 64 x 64 x 256 x ~30 x 4 B ~ 0.13 GB)
plus parameters and Adam state for all models (20 x 1.4M x 16 B ~ 0.45 GB). Under 2 GB.

`--objective k5` (L1b, GRU only, added 2026-10-04): pRNN_th's k=5 rollout instead of next-step prediction
(models/alt_predictors.rollout_loss); the validation loss and early stopping then use the same objective,
and the next-step validation loss is logged alongside as val_loss_next_step.

`--save-init` also writes every model's initial weights, in the same layout, under `<out>_init/`, with
meta n_steps = 0: the untrained baseline, same init seeds as the trained networks.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.environments.hd_encodings import MODES, apply_hd  # noqa: E402
from project5_symmetry.models.alt_predictors import ARCHS, build, build_inputs, rollout_loss  # noqa: E402
from project5_symmetry.training.dataset import PackedTrajectoryStore  # noqa: E402

N_VAL = 256
DEFAULTS = {
    'gru':         {'hidden_size': 500, 'lr': 1e-3, 'batch_size': 32},
    'lstm':        {'hidden_size': 500, 'lr': 1e-3, 'batch_size': 32},
    'transformer': {'d_model': 256, 'n_layers': 4, 'n_heads': 4, 'context': 64, 'lr': 3e-4,
                    'batch_size': 64, 'warmup': 500},
}


def init_seed(arch, hd, seed):
    return 10_000 * ARCHS.index(arch) + 100 * MODES.index(hd) + seed


def sample(store, n_train, B, device):
    idx = torch.randint(n_train, (B,), device=store.obs_u8.device)
    return store.obs_u8[idx].float().div_(255.0).to(device), store.act[idx].float().to(device)


def windows(x, y, c):
    """Random c-step windows, one per sequence."""
    B, L, _ = x.shape
    s = torch.randint(0, L - c + 1, (B, 1), device=x.device)
    i = s + torch.arange(c, device=x.device)
    take = lambda t: torch.gather(t, 1, i.unsqueeze(-1).expand(-1, -1, t.size(-1)))
    return take(x), take(y)


@torch.no_grad()
def val_loss(model, obs, act, hd, chunk=64, objective='next_step'):
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, obs.size(0), chunk):
        a = apply_hd(act[i:i + chunk], hd)
        if objective == 'k5':                            # equal chunks, so the mean of means is exact
            tot += rollout_loss(model, obs[i:i + chunk], a).item() * obs[i:i + chunk].size(0)
            n += obs[i:i + chunk].size(0)
            continue
        x, y = build_inputs(obs[i:i + chunk], a)
        p, _ = model.states(x)
        tot += F.mse_loss(p, y, reduction='sum').item()
        n += y.numel()
    model.train()
    return tot / n


def cpu_state(m):
    return {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}


def save(state, root, a, cfg, hd, s, step, n_train, copy_mse, log, name='ckpt_final.pt', extra=None):
    meta = {'arch': a.arch, **cfg, 'condition': a.condition, 'hd_mode': hd, 'seed': s,
            'init_seed': init_seed(a.arch, hd, s),
            'objective': 'next_step' if a.objective == 'next_step' else 'k5_rollout',
            'input': '[obs_t, act_t, act_t+1]', 'n_steps': step, 'n_train': n_train,
            'n_val': N_VAL, 'copy_last_frame_val_mse': copy_mse, 'runner': 'run_alt_predictors'} | (extra or {})
    d = root / a.condition / hd / f'seed_{s:02d}'
    d.mkdir(parents=True, exist_ok=True)
    torch.save({'step': meta.get('selected_step', step), 'model': state, 'meta': meta}, d / name)
    if log:
        with open(d / 'training_log.json', 'w') as f:
            json.dump(log | {'meta': meta}, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', required=True, choices=ARCHS)
    ap.add_argument('--hd-modes', nargs='+', default=list(MODES))
    ap.add_argument('--seeds', nargs='+', type=int, default=[20, 21, 22, 23, 24])
    ap.add_argument('--n-steps', type=int, required=True)
    ap.add_argument('--batch-size', type=int, default=None)
    ap.add_argument('--lr', type=float, default=None)
    ap.add_argument('--condition', default='s2')
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--log-every', type=int, default=100)
    ap.add_argument('--val-every', type=int, default=1000)
    ap.add_argument('--save-init', action='store_true')
    ap.add_argument('--objective', default='next_step', choices=['next_step', 'k5'])
    ap.add_argument('--max-minutes', type=float, default=220.0,
                    help='stop early (all models at the same step) and save, to stay inside the queue limit')
    a = ap.parse_args()

    device = torch.device(a.device)
    assert a.objective == 'next_step' or a.arch == 'gru', 'k5 rollout is implemented for the GRU only'
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    cfg = dict(DEFAULTS[a.arch])
    if a.batch_size:
        cfg['batch_size'] = a.batch_size
    if a.lr:
        cfg['lr'] = a.lr
    B = cfg['batch_size']
    spec = [(hd, s) for hd in a.hd_modes for s in a.seeds]

    store = PackedTrajectoryStore(str(Path(a.data_root) / a.condition), device=device)
    n_train = len(store) - N_VAL
    vobs = store.obs_u8[n_train:].float().div_(255.0)
    vact = store.act[n_train:].float()
    copy_mse = F.mse_loss(vobs[:, :-2], vobs[:, 1:-1]).item()   # predict obs_{t+1} = obs_t, t = 0..198
    print(f'arch {a.arch}  models {len(spec)}  B={B}  steps {a.n_steps}  n_train {n_train}  '
          f'copy-last-frame val MSE {copy_mse:.6f}', flush=True)

    models, opts = [], []
    for hd, s in spec:
        torch.manual_seed(init_seed(a.arch, hd, s))
        m = build({'arch': a.arch, **cfg}).to(device).train()
        models.append(m)
        if a.arch == 'transformer':
            opts.append(torch.optim.AdamW(m.parameters(), lr=cfg['lr'], betas=(0.9, 0.95), weight_decay=0.01))
        else:
            opts.append(torch.optim.Adam(m.parameters(), lr=cfg['lr']))
    n_params = sum(p.numel() for p in models[0].parameters())
    print(f'params per model {n_params:,}', flush=True)
    if a.save_init:
        for m, (hd, s) in zip(models, spec):
            save(cpu_state(m), Path(a.out + '_init'), a, cfg, hd, s, 0, n_train, copy_mse, {})

    obj = a.objective
    logs = [{'steps': [], 'train_loss': [], 'val_steps': [0], 'val_loss': [val_loss(m, vobs, vact, hd, objective=obj)]}
            for m, (hd, _) in zip(models, spec)]
    if obj == 'k5':
        for l, m, (hd, _) in zip(logs, models, spec):
            l['val_loss_next_step'] = [val_loss(m, vobs, vact, hd)]
    best = [(l['val_loss'][0], 0, cpu_state(m)) for l, m in zip(logs, models)]

    def validate(step):
        for i, (m, (hd, _)) in enumerate(zip(models, spec)):
            v = val_loss(m, vobs, vact, hd, objective=obj)
            logs[i]['val_steps'].append(step)
            logs[i]['val_loss'].append(v)
            if obj == 'k5':
                logs[i]['val_loss_next_step'].append(val_loss(m, vobs, vact, hd))
            if v < best[i][0]:
                best[i] = (v, step, cpu_state(m))
    run = [0.0] * len(models)
    t0 = time.perf_counter()
    step = 0
    for step in range(1, a.n_steps + 1):
        if a.arch == 'transformer' and step <= cfg['warmup']:
            for o in opts:
                for g in o.param_groups:
                    g['lr'] = cfg['lr'] * step / cfg['warmup']
        for i, (m, o, (hd, _)) in enumerate(zip(models, opts, spec)):
            obs, act = sample(store, n_train, B, device)
            if obj == 'k5':
                loss = rollout_loss(m, obs, apply_hd(act, hd))
            else:
                x, y = build_inputs(obs, apply_hd(act, hd))
                if a.arch == 'transformer':
                    x, y = windows(x, y, cfg['context'])
                p, _ = m(x)
                loss = F.mse_loss(p, y)
            o.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            o.step()
            run[i] += loss.detach()
        if step % a.log_every == 0:
            for i in range(len(models)):
                logs[i]['steps'].append(step)
                logs[i]['train_loss'].append(float(run[i]) / a.log_every)
                run[i] = 0.0
        if step % a.val_every == 0:
            validate(step)
            el = time.perf_counter() - t0
            mean_v = sum(l['val_loss'][-1] for l in logs) / len(logs)
            print(f'  step {step:>6}/{a.n_steps}  mean val {mean_v:.6f}  {el / step * 1000:.0f} ms/step  '
                  f'eta {(a.n_steps - step) * el / step / 60:.0f} min', flush=True)
        if (time.perf_counter() - t0) / 60 > a.max_minutes:
            print(f'  max-minutes reached at step {step}; saving', flush=True)
            break
    if a.n_steps and logs[0]['val_steps'][-1] != step:
        validate(step)

    for i, (m, (hd, s)) in enumerate(zip(models, spec)):
        sel = {'selection': 'min_val_loss', 'selected_step': best[i][1], 'selected_val_loss': best[i][0]}
        logs[i] |= sel
        save(best[i][2], Path(a.out), a, cfg, hd, s, step, n_train, copy_mse, logs[i], 'ckpt_final.pt', sel)
        save(cpu_state(m), Path(a.out), a, cfg, hd, s, step, n_train, copy_mse, {}, 'ckpt_last.pt')
        print(f'  {hd}/seed_{s:02d}: val {logs[i]["val_loss"][0]:.6f} -> min {best[i][0]:.6f} '
              f'at step {best[i][1]} -> last {logs[i]["val_loss"][-1]:.6f}', flush=True)
    print(f'DONE {step} steps in {(time.perf_counter() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
