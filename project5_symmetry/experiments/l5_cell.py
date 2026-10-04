#!/usr/bin/env python3
"""L5 cell: the LayerNorm RNN cell with per-unit time constants (slow context units).

    f_t = relu(LN(W_in x_t + W h_{t-1}) + b + noise_t)          (LayerNormRNNCellEager, unchanged)
    h_t = (1 - alpha) * h_{t-1} + alpha * f_t,   alpha_i = 1 / tau_i

alpha = 1 for every unit gives exactly LayerNormRNNCellEager: (1 - 1) * h + 1 * f == f in
floating point (selftest checks bit equality). alpha is a Parameter with requires_grad=False,
like the cell's `scale`, so torch.func.stack_module_state stacks it PER MODEL (a buffer would be
shared from model 0 by training/ensemble.stack_models) and ensemble.as_leaves never trains it.

Chosen values (fixed, not learned): 20% of units (the first 100 of 500; units are exchangeable at
initialisation) get tau = 50 steps, the rest tau = 1 (the standard cell).
Why 50. In the trained two-room translation networks, room identity decodes at 0.634 in the
first 2 steps after entry, 0.518 at steps 3-9 and 0.493 from step 10 on (room_block, n = 8),
and 26k of 28k in-room states sit 10 or more steps after entry. A slow unit keeps exp(-t/tau)
of a value written at entry: at tau = 50 that is 0.82 at step 10 and 0.37 at step 50, so an
entry code written once can survive the bin where the current networks lose it, without the
unit becoming a constant (tau = 200 would retain 0.78 at step 50 and barely respond to entry).
The 5-s persistence in mice (Keinath et al. 2020) sets the target qualitatively; there is no
calibrated step-to-second conversion in this model, so tau is an operating point, not a fit.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch.nn import Parameter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from utils.thetaRNN import LayerNormRNNCellEager  # noqa: E402

FRAC_SLOW, TAU_SLOW = 0.2, 50.0


class LeakyLayerNormRNNCell(LayerNormRNNCellEager):
    def __init__(self, input_size, hidden_size, musig=[0.0, 1.0]):
        super().__init__(input_size, hidden_size, musig)
        self.alpha = Parameter(torch.ones(hidden_size), requires_grad=False)

    def forward_projected(self, xproj, internal, hx):
        f = super().forward_projected(xproj, internal, hx)
        return (1.0 - self.alpha) * hx + self.alpha * f

    def forward(self, input, internal, state):
        hy = self.forward_projected(self.project_input(input), internal, state[0])
        return hy, (hy, 0)


def set_timescales(model, frac_slow=FRAC_SLOW, tau_slow=TAU_SLOW):
    """Units [0, n_slow) get alpha = 1/tau_slow; the rest alpha = 1."""
    H = model.rnn.cell.hidden_size
    n = int(round(frac_slow * H))
    with torch.no_grad():
        model.rnn.cell.alpha.fill_(1.0)
        model.rnn.cell.alpha[:n] = 1.0 / tau_slow
    return n


def selftest():
    from utils.Architectures import pRNN_th
    ok = True
    torch.manual_seed(0)
    a = pRNN_th(obs_size=147, act_size=5, k=5, hidden_size=500, cell=LayerNormRNNCellEager, dropp=0.0,
                trunc=200, neuralTimescale=2, predOffset=0, hidden_init_sigma=0.1).eval()
    torch.manual_seed(0)
    b = pRNN_th(obs_size=147, act_size=5, k=5, hidden_size=500, cell=LeakyLayerNormRNNCell, dropp=0.0,
                trunc=200, neuralTimescale=2, predOffset=0, hidden_init_sigma=0.1).eval()
    obs, act = torch.rand(2, 201, 147), torch.rand(2, 200, 5)
    h0 = torch.rand(2, 500) * 0.1
    with torch.no_grad():
        pa, ha, _ = a(obs, act, state=h0)
        pb, hb, _ = b(obs, act, state=h0)
    eq = bool(torch.equal(ha, hb) and torch.equal(pa, pb))
    print(('PASS' if eq else 'FAIL') + ' alpha = 1 reproduces LayerNormRNNCellEager bit for bit')
    ok &= eq
    n = set_timescales(b)
    with torch.no_grad():
        # slow units: an impulse decays as (1 - 1/tau)^t once the drive is removed
        cell = b.rnn.cell
        h = torch.zeros(1, 500); h[0, :n] = 1.0
        x = torch.zeros(1, cell.input_size)
        hs = [h]
        for _ in range(50):
            f = LayerNormRNNCellEager.forward_projected(cell, cell.project_input(x), torch.zeros(1, 500), hs[-1])
            hs.append(cell.forward_projected(cell.project_input(x), torch.zeros(1, 500), hs[-1]))
            want = (1 - 1 / TAU_SLOW) * hs[-2][:, :n] + (1 / TAU_SLOW) * f[:, :n]
            ok &= bool(torch.allclose(hs[-1][:, :n], want))
            ok &= bool(torch.equal(hs[-1][:, n:], f[:, n:]))
    print(('PASS' if ok else 'FAIL') + f' leaky update exact for {n} slow units (tau {TAU_SLOW}) and fast units')
    st = dict(b.named_parameters())
    ok &= 'rnn.cell.alpha' in st and not st['rnn.cell.alpha'].requires_grad
    print(('PASS' if ok else 'FAIL') + ' alpha is a non-trainable Parameter (stacked per model)')
    return ok


if __name__ == '__main__':
    raise SystemExit(0 if selftest() else 1)
