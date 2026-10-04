"""L6 self-test of ContextGainRNN, on CPU, with random inputs (no data, < 100 MB).

  T1  paired init: under the same torch seed, ContextGainRNN's W_in, W, W_out, bias equal
      pRNN_th's as built by run_hd_invariance.build_models_k.
  T2  W_gc = 0  =>  forward (pred, h) bit-exact equal to pRNN_th, same state and noise.
  T3  W_gc != 0 =>  forward differs (the gate is live), and c moves.
  T4  vmap(functional_call) loss and grads for 2 stacked models equal per-model autograd
      (dropout off), to fp32 reassociation.
Writes one CSV row per test: name, max_abs_diff, pass.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
import torch.nn.functional as Fn
from torch.func import functional_call, grad_and_value, stack_module_state, vmap

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.experiments.run_ensemble_sweep import (ACT, HIDDEN_INIT_SIGMA,  # noqa: E402
                                                              HIDDEN_SIZE, OBS, PRED_OFFSET, T)
from project5_symmetry.experiments.run_hd_invariance import build_models_k  # noqa: E402
from project5_symmetry.training.context_gain import build_context_model  # noqa: E402

K = 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.set_num_threads(4)
    rows = []
    seed = 1000 * 7 + 20
    base = build_models_k([seed], torch.device('cpu'), K)[0]
    torch.manual_seed(seed)
    ctx = build_context_model(OBS, ACT, K, HIDDEN_SIZE, 8, 20.0, 0.0, T, PRED_OFFSET, HIDDEN_INIT_SIGMA)
    d1 = max(float((getattr(base, n) - getattr(ctx, n)).abs().max()) for n in ('W_in', 'W', 'W_out', 'bias'))
    rows.append({'test': 'T1_paired_init', 'max_abs_diff': d1, 'pass': d1 == 0.0})

    base.eval(); ctx.eval()
    g = torch.Generator().manual_seed(0)
    B, A = 2, 16
    obs = torch.rand(B, T + 1, OBS, generator=g)
    act = torch.rand(B, T, ACT, generator=g)
    state = torch.rand(B, HIDDEN_SIZE, generator=g) * 0.1
    nm = 0.03 * torch.randn(B, T, HIDDEN_SIZE, generator=g)
    nr = 0.03 * torch.randn(B, K, A, HIDDEN_SIZE, generator=g)
    aidx = torch.randperm(T - K, generator=g)[:A]
    kw = dict(anchor_idx=aidx, state=state, noise_main=nm, noise_roll=nr)
    with torch.no_grad():
        p0, h0, t0 = base(obs, act, **kw)
        p1, h1, t1 = ctx(obs, act, **kw)
        full0 = base(obs, act, state=state)
        full1 = ctx(obs, act, state=state)
    d2 = max(float((p0 - p1).abs().max()), float((h0 - h1).abs().max()), float((t0 - t1).abs().max()),
             float((full0[0] - full1[0]).abs().max()), float((full0[1] - full1[1]).abs().max()))
    rows.append({'test': 'T2_gate_zero_equals_pRNN_th', 'max_abs_diff': d2, 'pass': d2 == 0.0})

    with torch.no_grad():
        ctx.W_gc.normal_(0, 1.0, generator=g)
        p2, h2, _, c2 = ctx(obs, act, return_ctx=True, **kw)
    d3 = float((h2 - h0).abs().max())
    c_sd = float(c2.std())
    rows.append({'test': 'T3_gate_live', 'max_abs_diff': d3, 'pass': d3 > 1e-3 and c_sd > 1e-3})
    rows.append({'test': 'T3_ctx_sd', 'max_abs_diff': c_sd, 'pass': c_sd > 1e-3})

    torch.manual_seed(seed + 1)
    ctx2 = build_context_model(OBS, ACT, K, HIDDEN_SIZE, 8, 20.0, 0.0, T, PRED_OFFSET, HIDDEN_INIT_SIGMA)
    with torch.no_grad():
        ctx2.W_gc.normal_(0, 1.0, generator=g)
        ctx2.eval(); ctx2(obs, act, **kw)          # materialise the lazy Toeplitz buffers
    models = [ctx, ctx2]
    for m in models:
        m.train()
    params, _ = stack_module_state(models)
    buffers = {n: b for n, b in models[0].named_buffers()}
    import copy
    basem = copy.deepcopy(models[0])
    obs2, act2 = obs.unsqueeze(0).expand(2, -1, -1, -1), act.unsqueeze(0).expand(2, -1, -1, -1)
    st2, nm2, nr2 = (x.unsqueeze(0).expand(2, *x.shape) for x in (state, nm, nr))

    def loss_fn(p, o, ac, st, n_main, n_roll, ai):
        pred, _, target = functional_call(basem, (p, buffers), (o, ac),
                                          {'anchor_idx': ai, 'state': st, 'noise_main': n_main,
                                           'noise_roll': n_roll})
        return Fn.mse_loss(pred, target)

    grads, losses = vmap(grad_and_value(loss_fn), in_dims=(0, 0, 0, 0, 0, 0, None),
                         randomness='different')(params, obs2, act2, st2, nm2, nr2, aidx)
    dl, dg = 0.0, 0.0
    for i, m in enumerate(models):
        m.zero_grad()
        pred, _, target = m(obs, act, **kw)
        loss = Fn.mse_loss(pred, target)
        loss.backward()
        dl = max(dl, abs(float(loss) - float(losses[i])))
        for n in ('W', 'W_in', 'W_out', 'bias', 'W_hc', 'b_c', 'W_gc'):
            ref = getattr(m, n).grad
            dg = max(dg, float((ref - grads[n][i]).abs().max() / (ref.abs().max() + 1e-12)))
    rows.append({'test': 'T4_vmap_loss', 'max_abs_diff': dl, 'pass': dl < 1e-6})
    rows.append({'test': 'T4_vmap_grad_rel', 'max_abs_diff': dg, 'pass': dg < 1e-4})

    for r in rows:
        print(r, flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
