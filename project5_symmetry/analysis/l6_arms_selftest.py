"""L6 redesign self-test of ContextArmRNN, CPU, random inputs.

  A1  paired init: every arm's W_in, W, W_out, bias equal pRNN_th's (build_models_k) under the
      same seed; all four arms share W_hc, W_oc, P, b_c.
  A2  W_gc = W_ac = 0 (init): every arm's forward is bit-exact pRNN_th.
  A3  IM arm with random W_gc equals the pilot ContextGainRNN with the same weights, bit-exact.
  A4  with random W_gc and W_ac, each arm's UNUSED context matrices get an exact-zero gradient
      and its used ones a nonzero gradient.
  A5  external arms: perturbing the observation changes c even with W_in frozen at its value
      (c sees o directly); internal arms: c changes only through h (checked by zeroing W_hc ->
      c constant = its b_c fixed point path).
  A6  vmap(functional_call) over the 4 arms stacked equals per-model autograd (loss and grads).
"""
from __future__ import annotations

import argparse
import copy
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
from project5_symmetry.training.context_arms import ARMS, CTX_TRAINABLE, build_arm_model  # noqa: E402
from project5_symmetry.training.context_gain import build_context_model  # noqa: E402

K = 5
USED = {'IM': {'W_hc', 'b_c', 'W_gc'}, 'IA': {'W_hc', 'b_c', 'W_ac'},
        'EM': {'W_oc', 'b_c', 'W_gc'}, 'EA': {'W_oc', 'b_c', 'W_ac'}}


def arm(a, seed, dropp=0.0):
    torch.manual_seed(seed)
    return build_arm_model(a, OBS, ACT, K, HIDDEN_SIZE, 8, 20.0, dropp, T, PRED_OFFSET, HIDDEN_INIT_SIGMA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.set_num_threads(4)
    rows = []
    add = lambda t, v, ok: rows.append({'test': t, 'value': v, 'pass': bool(ok)})
    seed = 1000 * 7 + 20
    base = build_models_k([seed], torch.device('cpu'), K)[0].eval()
    models = {k: arm(k, seed).eval() for k in ARMS}
    d = max(float((getattr(base, n) - getattr(m, n)).abs().max()) for m in models.values()
            for n in ('W_in', 'W', 'W_out', 'bias'))
    add('A1_main_weights_equal_pRNN_th', d, d == 0.0)
    d = max(float((getattr(models['IM'], n) - getattr(m, n)).abs().max()) for m in models.values()
            for n in ('W_hc', 'W_oc', 'P', 'b_c'))
    add('A1_context_weights_shared_across_arms', d, d == 0.0)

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
        p0, h0, _ = base(obs, act, **kw)
        for k_, m in models.items():
            p1, h1, _ = m(obs, act, **kw)
            d = max(float((p0 - p1).abs().max()), float((h0 - h1).abs().max()))
            add(f'A2_{k_}_init_equals_pRNN_th', d, d == 0.0)

    torch.manual_seed(seed)
    pilot = build_context_model(OBS, ACT, K, HIDDEN_SIZE, 8, 20.0, 0.0, T, PRED_OFFSET, HIDDEN_INIT_SIGMA).eval()
    with torch.no_grad():
        Wg = torch.randn(HIDDEN_SIZE, 8, generator=g)
        Wa = 0.3 * torch.randn(HIDDEN_SIZE, 8, generator=g)
        pilot.W_gc.copy_(Wg)
        for m in models.values():
            m.W_gc.copy_(Wg); m.W_ac.copy_(Wa)
        d = float((pilot.W_hc - models['IM'].W_hc).abs().max())
        add('A3_IM_W_hc_equals_pilot_W_hc', d, d == 0.0)
        pp, hp, _ = pilot(obs, act, **kw)
        pi, hi, _ = models['IM'](obs, act, **kw)
        d = max(float((pp - pi).abs().max()), float((hp - hi).abs().max()))
        add('A3_IM_equals_pilot_forward', d, d == 0.0)

    for k_, m in models.items():
        m.zero_grad()
        pred, _, tgt = m(obs, act, **kw)
        Fn.mse_loss(pred, tgt).backward()
        unused = [n for n in CTX_TRAINABLE if n not in USED[k_]]
        zu = max(float(getattr(m, n).grad.abs().max()) for n in unused)
        nz = min(float(getattr(m, n).grad.abs().max()) for n in USED[k_])
        add(f'A4_{k_}_unused_grad_max ({",".join(unused)})', zu, zu == 0.0)
        add(f'A4_{k_}_used_grad_min ({",".join(sorted(USED[k_]))})', nz, nz > 0.0)

    with torch.no_grad():
        obs2 = obs.clone(); obs2[:, 50:60] += 0.2
        for k_ in ('EM', 'IM'):
            m = copy.deepcopy(models[k_])
            m.W.zero_(); m.W_in.zero_()          # cut every path from o to h: h no longer sees o
            _, _, _, c1 = m(obs, act, return_ctx=True, **kw)
            _, _, _, c2 = m(obs2, act, return_ctx=True, **kw)
            d = float((c1 - c2).abs().max())
            add(f'A5_{k_}_c_responds_to_obs_with_o_to_h_cut', d, (d > 1e-4) if k_ == 'EM' else (d == 0.0))

    ms = [copy.deepcopy(models[k_]).train() for k_ in ARMS]
    params, _ = stack_module_state(ms)
    buffers = {n: b for n, b in ms[0].named_buffers()}
    basem = copy.deepcopy(ms[0])
    S = len(ms)
    ex = lambda x: x.unsqueeze(0).expand(S, *x.shape)

    def loss_fn(p, o, ac, st, n_main, n_roll, ai):
        pred, _, tgt = functional_call(basem, (p, buffers), (o, ac),
                                       {'anchor_idx': ai, 'state': st, 'noise_main': n_main, 'noise_roll': n_roll})
        return Fn.mse_loss(pred, tgt)

    grads, losses = vmap(grad_and_value(loss_fn), in_dims=(0, 0, 0, 0, 0, 0, None), randomness='different')(
        params, ex(obs), ex(act), ex(state), ex(nm), ex(nr), aidx)
    dl = dg = 0.0
    for i, m in enumerate(ms):
        m.zero_grad()
        pred, _, tgt = m(obs, act, **kw)
        loss = Fn.mse_loss(pred, tgt); loss.backward()
        dl = max(dl, abs(float(loss) - float(losses[i])))
        for n in ('W', 'W_in', 'W_out', 'bias') + CTX_TRAINABLE:
            ref = getattr(m, n).grad
            dg = max(dg, float((ref - grads[n][i]).abs().max() / (ref.abs().max() + 1e-12)))
    add('A6_vmap_loss', dl, dl < 1e-6)
    add('A6_vmap_grad_rel', dg, dg < 1e-4)

    for r in rows:
        print(r, flush=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"all pass: {all(r['pass'] for r in rows)}  wrote {a.out}")


if __name__ == '__main__':
    main()
