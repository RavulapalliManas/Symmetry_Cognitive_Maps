"""L6: a slow context latent that multiplicatively gains a shared pRNN map.

    h_raw_t = LayerNormRNNCell(x_t, h_{t-1})                     (the pRNN_th cell, unchanged)
    c_t     = (1 - 1/tau) c_{t-1} + (1/tau) tanh(W_hc h_raw_t + b_c)    n_ctx units, tau >> 2
    h_t     = h_raw_t * (1 + tanh(W_gc c_t))                     per-unit gain in (0, 2)

h_t (the gated state) is what the recurrence, the readout, and every analysis see. The
theta rollout (k steps from each anchor, no observation) runs the same two updates, starting
from the anchor's (h, c).

W_gc is initialised to ZERO, so at step 0 every gain is exactly 1 and the network is
functionally identical to pRNN_th with the same main weights (checked bit-exact in
analysis/l6_model_selftest.py). The main weights are drawn first, in pRNN_th's order, so a
ContextGainRNN built under torch.manual_seed(s) shares W_in, W, W_out and bias with the
pRNN_th that run_multi builds under the same seed: the design is paired with the baseline.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import Parameter

from utils.Architectures import pRNN_th, load_prnn_state_dict, strip_compile_prefix  # noqa: F401
from utils.thetaRNN import LayerNormRNNCellEager

CTX_PARAMS = ('W_hc', 'b_c', 'W_gc')


class ContextGainRNN(pRNN_th):
    def __init__(self, obs_size, act_size, k, hidden_size=500, n_ctx=8, tau_ctx=20.0, **kw):
        super().__init__(obs_size, act_size, k, hidden_size=hidden_size, **kw)
        self.n_ctx = int(n_ctx)
        self.tau_ctx = float(tau_ctx)
        r = (1.0 / hidden_size) ** 0.5
        self.W_hc = Parameter(torch.rand(n_ctx, hidden_size) * 2 * r - r)
        self.b_c = Parameter(torch.zeros(n_ctx))
        self.W_gc = Parameter(torch.zeros(hidden_size, n_ctx))

    def _ctx_step(self, h_raw, c):
        a = 1.0 / self.tau_ctx
        c = (1.0 - a) * c + a * torch.tanh(h_raw @ self.W_hc.t() + self.b_c)
        return h_raw * (1.0 + torch.tanh(c @ self.W_gc.t())), c

    def _forward_main_trajectory(self, obs, act, noise_main=torch.tensor([]), state=torch.tensor([])):
        B, T_act = obs.size(0), act.size(1)
        H = self.rnn.cell.hidden_size
        device = obs.device
        if torch.is_tensor(state) and state.numel() > 0:
            hx = state.squeeze(0) if state.dim() == 3 else state
            if hx.size(0) == 1 and B > 1:
                hx = hx.expand(B, -1).contiguous()
            hx = hx.to(device)
        else:
            hx = torch.empty(B, H, device=device).uniform_(0.0, self.rnn.hidden_init_sigma)
        c = torch.zeros(B, self.n_ctx, device=device, dtype=hx.dtype)
        noise_main = self._prepare_main_noise(noise_main, B, T_act, H, device)
        cell, trunc = self.rnn.cell, self.rnn.trunc
        h_list, c_list = [], []
        for t in range(T_act):
            if t % trunc == 0 and t > 0:
                hx, c = hx.detach(), c.detach()
            x = torch.cat([obs[:, t, :], act[:, t, :]], dim=-1)
            h_raw, _ = cell(x, noise_main[:, t, :], (hx, 0))
            hx, c = self._ctx_step(h_raw, c)
            h_list.append(hx)
            c_list.append(c)
        return torch.stack(h_list, dim=1), torch.stack(c_list, dim=1)

    def _rollout_from_anchors(self, h_all, c_all, act, anchor_idx, noise_roll=torch.tensor([])):
        B, H = h_all.size(0), h_all.size(2)
        device = h_all.device
        A = anchor_idx.numel()
        obs_size = self.outlayer[0].out_features
        act_idx = self._get_act_theta_idx(act.size(1), device=device)[:, anchor_idx]
        act_theta = act[:, act_idx]
        noise_roll = self._prepare_roll_noise(noise_roll, B, A, H, device)
        hx = h_all[:, anchor_idx, :].reshape(B * A, H)
        c = c_all[:, anchor_idx, :].reshape(B * A, self.n_ctx)
        preds = []
        for th in range(self.k + 1):
            pred = self.outlayer(hx).view(B, A, obs_size)
            preds.append(pred)
            if th < self.k:
                x = torch.cat([torch.zeros(B, A, obs_size, device=device, dtype=pred.dtype),
                               act_theta[:, th + 1, :, :]], dim=-1)
                h_raw, _ = self.rnn.cell(x.reshape(B * A, -1),
                                         noise_roll[:, th, :, :].reshape(B * A, H), (hx, 0))
                hx, c = self._ctx_step(h_raw, c)
        return torch.stack(preds, dim=1)

    def forward(self, obs, act, noise_t=torch.tensor([]), state=torch.tensor([]), theta=None,
                anchor_idx=None, noise_main=torch.tensor([]), noise_roll=torch.tensor([]),
                return_ctx=False):
        T_k = act.size(1) - self.k
        anchor_idx = self._normalize_anchor_idx(anchor_idx, T_k, obs.device)
        _, obs_target, _ = self.restructure_inputs(obs, act, anchor_idx=anchor_idx)
        obs_dropped = self.droplayer(obs)
        h_all, c_all = self._forward_main_trajectory(obs_dropped[:, :act.size(1), :], act,
                                                     noise_main=noise_main, state=state)
        pred = self._rollout_from_anchors(h_all, c_all, act, anchor_idx, noise_roll=noise_roll)
        sel = anchor_idx if anchor_idx.numel() < T_k else torch.arange(T_k, device=obs.device)
        h_t, c_t = h_all[:, sel, :], c_all[:, sel, :]
        common_h = min(pred.size(1), obs_target.size(1))
        common_t = min(pred.size(2), obs_target.size(2))
        pred = pred[:, :common_h, :common_t, :]
        obs_target = obs_target[:, :common_h, :common_t, :]
        h_t, c_t = h_t[:, :common_t, :], c_t[:, :common_t, :]
        if return_ctx:
            return pred, h_t, obs_target, c_t
        return pred, h_t, obs_target


def build_context_model(obs_size, act_size, k, hidden_size, n_ctx, tau_ctx, dropp, trunc,
                        pred_offset, hidden_init_sigma):
    """Same constructor arguments as run_hd_invariance.build_models_k uses for pRNN_th."""
    return ContextGainRNN(obs_size=obs_size, act_size=act_size, k=k, hidden_size=hidden_size,
                          n_ctx=n_ctx, tau_ctx=tau_ctx, cell=LayerNormRNNCellEager, dropp=dropp,
                          trunc=trunc, neuralTimescale=2, predOffset=pred_offset,
                          hidden_init_sigma=hidden_init_sigma)


def context_model_from_checkpoint(ckpt, device):
    m = ckpt['meta']
    if m.get('arch') != 'ContextGainRNN':
        raise KeyError(f"checkpoint arch is {m.get('arch')!r}, not ContextGainRNN")
    model = build_context_model(m['obs_size'], 5, m['k'], m['hidden_size'], m['n_ctx'],
                                m['tau_ctx'], m.get('dropout_p', 0.0), m['trunc'],
                                m.get('pred_offset', 0), m.get('hidden_init_sigma', 0.1))
    load_prnn_state_dict(model, ckpt['model'])
    return model.to(device).eval()
