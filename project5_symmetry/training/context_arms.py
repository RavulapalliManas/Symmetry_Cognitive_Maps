"""L6 redesign: a slow context latent c with two drives x two entries (2x2), one class.

    h_raw_t = pRNN_th cell(x_t, h_{t-1})                         (unchanged)
    c_t     = (1 - 1/tau) c_{t-1} + (1/tau) tanh(s_int W_hc h_raw_t + s_ext W_oc P o_t + b_c)
    h_t     = h_raw_t * (1 + m_mul tanh(W_gc c_t)) + m_add W_ac c_t

    arm   s_int s_ext m_mul m_add
    IM      1     0     1     0     internal drive (hidden state), multiplicative entry
    IA      1     0     0     1     internal drive, additive entry
    EM      0     1     1     0     external drive (observation, LEC-like), multiplicative
    EA      0     1     0     1     external drive, additive

o_t is the observation the cell receives (after input dropout); during the k-step theta
rollout the observation is masked to zero, so the external drive is zero there. P (500 x 147)
is a FIXED random projection (N(0, 1/147), rank 147, not trained), so the external drive
matrix W_oc has the same shape (8 x 500) as the internal W_hc: every arm trains exactly
8,008 context parameters in use (drive 4,000 + b_c 8 + entry 4,000). Unused matrices are
multiplied by an exact 0 switch, receive an exact zero gradient and never change (checked
in l6_arms_selftest.py and after training).

W_gc = W_ac = 0 at init: at step 0 every arm is bit-exact pRNN_th with the same main
weights. All context weights are drawn in a fixed order after the main weights, so the four
arms at one (seed) share every initial weight and differ only in the switches; the main
weights equal run_multi's pRNN_th at the same torch seed, and IM's W_hc equals the pilot
ContextGainRNN's.
"""
from __future__ import annotations

import torch
from torch.nn import Parameter

from utils.Architectures import load_prnn_state_dict, pRNN_th
from utils.thetaRNN import LayerNormRNNCellEager

ARMS = {'IM': (1.0, 0.0, 1.0, 0.0), 'IA': (1.0, 0.0, 0.0, 1.0),
        'EM': (0.0, 1.0, 1.0, 0.0), 'EA': (0.0, 1.0, 0.0, 1.0)}
CTX_TRAINABLE = ('W_hc', 'W_oc', 'b_c', 'W_gc', 'W_ac')


class ContextArmRNN(pRNN_th):
    def __init__(self, obs_size, act_size, k, hidden_size=500, n_ctx=8, tau_ctx=20.0, arm='IM', **kw):
        super().__init__(obs_size, act_size, k, hidden_size=hidden_size, **kw)
        self.n_ctx, self.tau_ctx, self.arm = int(n_ctx), float(tau_ctx), arm
        r = (1.0 / hidden_size) ** 0.5
        self.W_hc = Parameter(torch.rand(n_ctx, hidden_size) * 2 * r - r)
        self.b_c = Parameter(torch.zeros(n_ctx))
        self.W_gc = Parameter(torch.zeros(hidden_size, n_ctx))
        self.W_oc = Parameter(torch.rand(n_ctx, hidden_size) * 2 * r - r)
        self.P = Parameter(torch.randn(hidden_size, obs_size) / obs_size ** 0.5, requires_grad=False)
        self.W_ac = Parameter(torch.zeros(hidden_size, n_ctx))
        self.sw = Parameter(torch.tensor(ARMS[arm], dtype=torch.float32), requires_grad=False)

    def _ctx_step(self, h_raw, c, ext):
        a = 1.0 / self.tau_ctx
        drive = self.sw[0] * (h_raw @ self.W_hc.t()) + self.sw[1] * ext + self.b_c
        c = (1.0 - a) * c + a * torch.tanh(drive)
        h = h_raw * (1.0 + self.sw[2] * torch.tanh(c @ self.W_gc.t())) + self.sw[3] * (c @ self.W_ac.t())
        return h, c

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
        ext = (obs[:, :T_act, :] @ self.P.t()) @ self.W_oc.t()          # (B, T, n_ctx), one GEMM
        noise_main = self._prepare_main_noise(noise_main, B, T_act, H, device)
        cell, trunc = self.rnn.cell, self.rnn.trunc
        h_list, c_list = [], []
        for t in range(T_act):
            if t % trunc == 0 and t > 0:
                hx, c = hx.detach(), c.detach()
            x = torch.cat([obs[:, t, :], act[:, t, :]], dim=-1)
            h_raw, _ = cell(x, noise_main[:, t, :], (hx, 0))
            hx, c = self._ctx_step(h_raw, c, ext[:, t, :])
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
        ext0 = torch.zeros(B * A, self.n_ctx, device=device, dtype=hx.dtype)   # obs masked
        preds = []
        for th in range(self.k + 1):
            pred = self.outlayer(hx).view(B, A, obs_size)
            preds.append(pred)
            if th < self.k:
                x = torch.cat([torch.zeros(B, A, obs_size, device=device, dtype=pred.dtype),
                               act_theta[:, th + 1, :, :]], dim=-1)
                h_raw, _ = self.rnn.cell(x.reshape(B * A, -1),
                                         noise_roll[:, th, :, :].reshape(B * A, H), (hx, 0))
                hx, c = self._ctx_step(h_raw, c, ext0)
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


def build_arm_model(arm, obs_size, act_size, k, hidden_size, n_ctx, tau_ctx, dropp, trunc,
                    pred_offset, hidden_init_sigma):
    return ContextArmRNN(obs_size=obs_size, act_size=act_size, k=k, hidden_size=hidden_size,
                         n_ctx=n_ctx, tau_ctx=tau_ctx, arm=arm, cell=LayerNormRNNCellEager,
                         dropp=dropp, trunc=trunc, neuralTimescale=2, predOffset=pred_offset,
                         hidden_init_sigma=hidden_init_sigma)


def arm_model_from_checkpoint(ckpt, device):
    m = ckpt['meta']
    if m.get('arch') != 'ContextArmRNN':
        raise KeyError(f"checkpoint arch is {m.get('arch')!r}, not ContextArmRNN")
    model = build_arm_model(m['arm'], m['obs_size'], 5, m['k'], m['hidden_size'], m['n_ctx'],
                            m['tau_ctx'], m.get('dropout_p', 0.0), m['trunc'],
                            m.get('pred_offset', 0), m.get('hidden_init_sigma', 0.1))
    load_prnn_state_dict(model, ckpt['model'])
    return model.to(device).eval()
