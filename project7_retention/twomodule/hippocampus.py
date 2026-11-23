"""The hippocampal module: the predictive RNN of project7_retention/training/train.py and its
update, for one network or an ensemble of S networks (train.py's vmap ensemble).

Every call is train.train's own, in its order: build_net per network, the TRAIN_STREAM + min(seed)
seed, draw_noise, the materialising forward of each network, stack_module_state, stacked RMSprop
plus the readout group, make_grad_fn, clip_per_slice, apply_grads, opt.step, and r3.save_ckpt.
Nothing is reimplemented, so with the same data the checkpoints equal train.py's
(tests/project7_retention/test_twomodule.py: S = 1 in the open loop, S = 2 in the batched test).

The prefrontal channel enters as `width` extra columns after the efference copy in `act`: input
only, never predicted, and given as data (no gradient reaches the prefrontal module from the
prediction loss). width = 0 is train.py's input.

Peak memory: train.py's for S networks (about 1.3 MB of weights per network at hidden 500, plus
the graph of one batch: S x B x T x hidden x 4 bytes per stored activation, about 30 MB per
network at B = 8, T = 200).
"""
from __future__ import annotations

import copy

import torch
from torch.func import stack_module_state

from project5_symmetry.experiments import run_round3_train as r3
from project5_symmetry.training import ensemble as ens
from project7_retention.training import train as tr


class Hippocampus:
    def __init__(self, obs_dim, act_dim, seed, *, width=0, k=r3.K, hidden=500, anchors=32, path_len=tr.T,
                 lr_batch=8, init='seed', cell=tr.DEFAULT_CELL, n_out=2, report_weight=0.0, cols=None,
                 compile='none', device='cpu'):
        """seed: one network seed, or a list of S seeds (an ensemble, train.py's order)."""
        self.device = torch.device(device)
        self.seeds = [int(s) for s in seed] if isinstance(seed, (list, tuple)) else [int(seed)]
        self.seed, self.S = self.seeds[0], len(self.seeds)
        self.k, self.H, self.A = int(k), int(hidden), int(anchors)
        self.width, self.cell, self.cols, self.lr_batch, self.compile = int(width), cell, cols, lr_batch, compile
        self.TRAIN = tr.trainable(cell)
        self.models = [tr.build_net(obs_dim, act_dim + self.width, k, hidden, tr.init_seed(init, s), self.device,
                                    n_out, path_len, cell) for s in self.seeds]
        self.model = self.models[0]
        self.weights = torch.tensor([report_weight] * self.S, dtype=torch.float32, device=self.device)
        self.leaves = self.opt = self.gfn = None

    def load(self, path, i=0):
        """Weights of a saved hippocampal checkpoint (r3.save_ckpt format) into network i, before start()."""
        ck = torch.load(path, map_location='cpu', weights_only=False)
        self.models[i].core.load_state_dict(ck['model'])
        self.models[i].head.load_state_dict(ck['room_readout'])
        return ck.get('meta')

    def start(self, obs, act):
        """train.train from its TRAIN_STREAM seed to the grad function. obs (S, B, T + 1, O),
        act (S, B, T, E + width): only their shapes are used (the Toeplitz buffers and the
        noise draw); train.py passes its step-0 batch."""
        torch.manual_seed(r3.TRAIN_STREAM + min(self.seeds))
        B, Tlen = act.shape[1], act.shape[2]
        state, nm, nr, aidx = tr.draw_noise(self.S, B, Tlen, self.A, self.k, self.H, self.device)
        for i, m in enumerate(self.models):
            m.eval()
            with torch.no_grad():
                m(obs[i], act[i], aidx, state[i], nm[i], nr[i])
            m.train()
        params, _ = stack_module_state(self.models)
        buffers = dict(self.models[0].named_buffers())
        base = copy.deepcopy(self.models[0]).train()
        self.leaves = {kk: v.detach().requires_grad_(kk in self.TRAIN) for kk, v in params.items()}
        core = {kk.removeprefix('core.'): v for kk, v in self.leaves.items() if kk.startswith('core.')}
        self.opt = ens.stacked_rmsprop(core, batch_size=self.lr_batch)
        self.opt.add_param_group(dict(params=[self.leaves['head.weight'], self.leaves['head.bias']],
                                      lr=ens.GLOBAL_LR * self.H ** -0.5, weight_decay=0.0))
        if self.cell == 'layernorm_gru':
            g_h, g_io, g_b = self.opt.param_groups[0], self.opt.param_groups[1], self.opt.param_groups[3]
            self.opt.add_param_group(dict(params=[self.leaves['core.rnn.cell.gate_hh']], lr=g_h['lr'], weight_decay=0.0))
            self.opt.add_param_group(dict(params=[self.leaves['core.rnn.cell.gate_ih']], lr=g_io['lr'], weight_decay=0.0))
            self.opt.add_param_group(dict(params=[self.leaves['core.rnn.cell.gate_bias']], lr=g_b['lr'],
                                          weight_decay=g_b['weight_decay']))
        self.gfn = tr.make_grad_fn(base, buffers, self.cols, None)
        if self.compile != 'none':
            self.gfn = torch.compile(self.gfn, mode=self.compile)

    def update(self, obs, act, room):
        """One train.py update on (S, B, T + 1, O), (S, B, T, E + width), (S, B, T). Returns the
        (S,) total loss, prediction loss, readout loss and readout accuracy."""
        B, Tlen = act.shape[1], act.shape[2]
        state, nm, nr, aidx = tr.draw_noise(self.S, B, Tlen, self.A, self.k, self.H, self.device)
        if self.compile == 'reduce-overhead':
            torch.compiler.cudagraph_mark_step_begin()
        grads, (tot, (pl, rl, acc)) = self.gfn(self.leaves, obs, act, room, self.weights, state, nm, nr, aidx)
        grads = {kk: grads[kk].clone() for kk in self.TRAIN}
        ens.clip_per_slice(grads, max_norm=1.0, keys=self.TRAIN)
        self.opt.zero_grad(set_to_none=True)
        ens.apply_grads(self.leaves, grads, keys=self.TRAIN)
        self.opt.step()
        return tot, pl, rl, acc

    def stacked_cell_params(self):
        """The recurrent cells' current weight_ih, weight_hh and bias, stacked (S, ...)."""
        if self.cell != tr.DEFAULT_CELL:
            raise ValueError('the closed loop steps the layernorm_rnn cell only')
        if self.leaves is None:
            cs = [m.core for m in self.models]
            return {'weight_ih': torch.stack([c.W_in for c in cs]), 'weight_hh': torch.stack([c.W for c in cs]),
                    'bias': torch.stack([c.bias for c in cs])}
        return {'weight_ih': self.leaves['core.W_in'], 'weight_hh': self.leaves['core.W'],
                'bias': self.leaves['core.bias']}

    def cell_params(self):
        """Network 0's cell weights (the single-network closed loop, S = 1)."""
        return {k: v[0] for k, v in self.stacked_cell_params().items()}

    @property
    def rnn_cell(self):
        return self.model.core.rnn.cell

    def save(self, out, step, meta, i=0):
        """train.train's save(step) for network i (r3.save_ckpt: ckpt_<step>.pt)."""
        if self.leaves is None:
            m = self.models[i]
            sd = {kk: v.detach().clone() for kk, v in m.core.state_dict().items()}
            hd = {kk: v.detach().clone() for kk, v in m.head.state_dict().items()}
        else:
            sd = ens.unstack_state_dict({kk.removeprefix('core.'): v for kk, v in self.leaves.items()
                                         if kk.startswith('core.')}, i)
            for kk in self.TRAIN[len(r3.TRAINABLE):]:
                sd[kk.removeprefix('core.')] = self.leaves[kk][i].detach().clone()
            hd = {'weight': self.leaves['head.weight'][i].detach().clone().cpu(),
                  'bias': self.leaves['head.bias'][i].detach().clone().cpu()}
        r3.save_ckpt(out, step, {kk: v.cpu() for kk, v in sd.items()}, hd, meta)
