"""Recurrent cells for train.py's --cell option (architecture control B, owner approval 21 Nov 2026).

LayerNormGRUCell keeps utils.thetaRNN.LayerNormRNNCellEager's interface and its candidate path, and adds GRU gating:

    r  = sigmoid(Gi_r x + Gh_r h + b_r)                       reset gate
    z  = sigmoid(Gi_z x + Gh_z h + b_z)                       update gate
    n  = ReLU(LN(W_ih x + r * (W_hh h)) + bias + internal)    candidate: the current cell's update, reset-gated
    h' = (1 - z) * n + z * h

LN is the current cell's hand-rolled normalisation, (x - mean) / (std + 1e-4). The noise `internal` enters where
it enters the current cell. The candidate keeps the ReLU and LayerNorm of the current cell, so gating is the only
change. A standard GRU uses tanh here; that choice is ours and is stated, not inherited.

weight_ih, weight_hh, bias and scale have the current cell's names and shapes, so pRNN_th's aliases (W_in, W, bias),
its identity initialisation of W and the stacked optimiser groups apply unchanged. The gate parameters (gate_ih,
gate_hh, gate_bias) are drawn from a separate generator seeded from torch.initial_seed(), so a GRU network and the
RNN network of the same seed share W_in, W, bias, W_out and the readout at initialisation.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import Parameter

GATE_STREAM = 0x6A7E      # xor-ed into torch.initial_seed() for the gate parameters' generator
GATE_KEYS = ('rnn.cell.gate_ih', 'rnn.cell.gate_hh', 'rnn.cell.gate_bias')


def _ln(x: Tensor) -> Tensor:
    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, keepdim=True, unbiased=False)
    return (x - mean) / (std + 1e-4)


class LayerNormGRUCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, musig: List[float] = [0.0, 1.0]):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        rootk_h = np.sqrt(1.0 / hidden_size)
        rootk_i = np.sqrt(1.0 / input_size)
        # Candidate path: the current cell's parameters, drawn from the global stream in the same order.
        self.weight_ih = Parameter(torch.rand(hidden_size, input_size) * 2 * rootk_i - rootk_i)
        self.weight_hh = Parameter(torch.rand(hidden_size, hidden_size) * 2 * rootk_h - rootk_h)
        self.bias = Parameter(torch.zeros(hidden_size))
        self.scale = Parameter(torch.ones(hidden_size), requires_grad=False)
        # Gates: their own generator, so the global stream (and every later draw) is the RNN's.
        g = torch.Generator().manual_seed(int(torch.initial_seed()) ^ GATE_STREAM)
        self.gate_ih = Parameter(torch.rand(2 * hidden_size, input_size, generator=g) * 2 * rootk_i - rootk_i)
        self.gate_hh = Parameter(torch.rand(2 * hidden_size, hidden_size, generator=g) * 2 * rootk_h - rootk_h)
        self.gate_bias = Parameter(torch.zeros(2 * hidden_size))
        self.actfun = nn.ReLU()

    def forward(self, input: Tensor, internal: Tensor, state: Tuple[Tensor, int]) -> Tuple[Tensor, Tuple[Tensor, int]]:
        h = state[0]
        gates = torch.sigmoid(input @ self.gate_ih.t() + h @ self.gate_hh.t() + self.gate_bias)
        r, z = gates.chunk(2, dim=-1)
        n = self.actfun(_ln(input @ self.weight_ih.t() + r * (h @ self.weight_hh.t())) + self.bias + internal)
        hy = (1.0 - z) * n + z * h
        return hy, (hy, 0)


class LeakyLayerNormRNNCell(nn.Module):
    """Continuous-time (leaky) version of utils.thetaRNN.LayerNormRNNCellEager (ledger section 105, part B):

        n  = ReLU(LN(W_ih x + W_hh h) + bias + internal)      the current cell's update (LN as in the current cell)
        h' = (1 - alpha) h + alpha n                          Euler step of tau dh/dt = -h + n with alpha = dt / tau

    LN = False drops the normalisation: n = ReLU(W_ih x + W_hh h + bias + internal). Parameters, names, shapes and the
    order of draws are the current cell's, so a network of one seed starts from the same weights in every arm; alpha = 1
    with LN = True is the current cell. Subclasses fix ALPHA and LN (train.py --cell)."""
    ALPHA = 1.0
    LN = True

    def __init__(self, input_size: int, hidden_size: int, musig: List[float] = [0.0, 1.0]):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        rootk_h = np.sqrt(1.0 / hidden_size)
        rootk_i = np.sqrt(1.0 / input_size)
        self.weight_ih = Parameter(torch.rand(hidden_size, input_size) * 2 * rootk_i - rootk_i)
        self.weight_hh = Parameter(torch.rand(hidden_size, hidden_size) * 2 * rootk_h - rootk_h)
        self.bias = Parameter(torch.zeros(hidden_size))
        self.scale = Parameter(torch.ones(hidden_size), requires_grad=False)
        self.actfun = nn.ReLU()

    def forward(self, input: Tensor, internal: Tensor, state: Tuple[Tensor, int]) -> Tuple[Tensor, Tuple[Tensor, int]]:
        h = state[0]
        x = input @ self.weight_ih.t() + h @ self.weight_hh.t()
        n = self.actfun((_ln(x) if self.LN else x) + self.bias + internal)
        hy = n if self.ALPHA == 1.0 else (1.0 - self.ALPHA) * h + self.ALPHA * n
        return hy, (hy, 0)


def _leaky(name, alpha, ln):
    return type(name, (LeakyLayerNormRNNCell,), dict(ALPHA=alpha, LN=ln))


LEAKY_CELLS = {'layernorm_leak02': _leaky('LayerNormLeak02', 0.2, True),
               'layernorm_leak05': _leaky('LayerNormLeak05', 0.5, True),
               'relu_rnn': _leaky('ReluRNN', 1.0, False),
               'relu_leak02': _leaky('ReluLeak02', 0.2, False)}
