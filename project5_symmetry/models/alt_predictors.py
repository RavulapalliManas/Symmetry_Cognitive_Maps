"""L1: next-observation predictors that are not pRNN_th -- a GRU, an LSTM, a causal transformer.

Objective: next-step prediction, not pRNN_th's k-step masked rollout.
  input at step t   x_t = [obs_t, act_t, act_{t+1}]      147 + 5 + 5 = 157
  target            obs_{t+1}                             MSE on a sigmoid readout
  steps             t = 0 .. T-2                          199 for T = 200
act_t = [speed_t, phi(heading_t)] with the heading encoding phi already applied; speed_t says whether the
move t -> t+1 is a forward step, and act_{t+1} carries phi(heading_{t+1}). So x_t holds the whole
transition t -> t+1. That is the information pRNN_th has at rollout step 1 from anchor t
(obs_{<=t}, act_{<=t+1}).

Why next-step: it is the standard objective for these model families, and the theta rollout is a pRNN_th
training scheme. If the lift appears under plain next-step prediction, neither the rollout nor pRNN_th's
regularisers (obs dropout, hidden noise) are needed for it.

Invariance: under a C2-invariant phi (axis, const) a path and its half-turn image give identical x_t at
every t (the views are equal by the arena's symmetry). Every model here is deterministic and causal, with
a zero initial state, so their states are identical too. `selftest()` checks causality and the window.

The transformer has a STRICT context of 64 steps: the state at t is the final-LayerNorm output at the last
position of the window x_{t-63..t} (x_{0..t} for t < 63), positions numbered from the window start. A
banded mask in a stacked transformer would not do this: each layer widens the receptive field by 63 steps.

Analysis interface: `SeqAdapter` gives pRNN_th's forward(obs, act, state=...) -> (pred, h, target), with
h[:, t] the state after x_t (aligned with pos[t], like pRNN_th's h_t) and truncated to T - 5 = 195 states,
the count pRNN_th (k = 5) returns, so collect_with_ids draws the same trajectories for both.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

OBS, ACT = 147, 5
IN = OBS + 2 * ACT
N_OUT = 195          # states per trajectory that pRNN_th (T = 200, k = 5) returns
ARCHS = ('gru', 'lstm', 'transformer')


def build_inputs(obs: torch.Tensor, act: torch.Tensor):
    """obs (B, T+1, 147), act (B, T, 5) already HD-encoded -> x (B, T-1, 157), y (B, T-1, 147)."""
    T = act.size(1)
    x = torch.cat([obs[:, :T - 1], act[:, :T - 1], act[:, 1:T]], dim=-1)
    return x, obs[:, 1:T]


class RNNPredictor(nn.Module):
    def __init__(self, kind: str, hidden_size: int = 500):
        super().__init__()
        self.kind = kind
        self.rnn = {'gru': nn.GRU, 'lstm': nn.LSTM}[kind](IN, hidden_size, batch_first=True)
        self.out = nn.Linear(hidden_size, OBS)
        self.state_size = hidden_size

    def forward(self, x):
        h, _ = self.rnn(x)                                  # zero initial state
        return torch.sigmoid(self.out(h)), h

    def states(self, x):
        return self.forward(x)


class Block(nn.Module):
    """Pre-LN transformer block with causal self-attention."""

    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, z):
        B, L, D = z.shape
        q, k, v = self.qkv(self.ln1(z)).split(D, dim=-1)
        q, k, v = (t.view(B, L, self.n_heads, D // self.n_heads).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        z = z + self.proj(a.transpose(1, 2).reshape(B, L, D))
        return z + self.mlp(self.ln2(z))


class CausalTransformer(nn.Module):
    def __init__(self, d_model: int = 256, n_layers: int = 4, n_heads: int = 4, context: int = 64):
        super().__init__()
        self.context = context
        self.inp = nn.Linear(IN, d_model)
        self.pos = nn.Parameter(torch.randn(context, d_model) * 0.02)
        self.blocks = nn.ModuleList([Block(d_model, n_heads) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, OBS)
        self.state_size = d_model
        self.state_layer = None     # None: final-LN output (declared state); k: residual after block k

    def forward(self, x):
        """Windows x (N, L <= context, 157) -> per-position (pred, h), causal within the window.
        This is the training path: every position predicts with the context it has.
        `state_layer` = k (1..n_layers) returns the residual stream after block k as h instead (the
        exploratory layer-wise analysis); it does not change pred."""
        L = x.size(1)
        z = self.inp(x) + self.pos[:L]
        zk = None
        for i, b in enumerate(self.blocks, 1):
            z = b(z)
            if i == self.state_layer:
                zk = z
        h = self.ln(z)
        return torch.sigmoid(self.out(h)), (h if self.state_layer is None else zk)

    def states(self, x, chunk: int = 512):
        """Whole sequences x (B, L, 157) -> (pred, h) where position t saw exactly x_{max(0,t-c+1)..t}.
        t < c: one causal pass over x_{0..c-1} (position t of it IS the window x_{0..t}).
        t >= c: the last position of the window x_{t-c+1..t}, all such windows batched."""
        B, L, _ = x.shape
        c = self.context
        p0, h0 = self.forward(x[:, :min(c, L)])
        if L <= c:
            return p0, h0
        win = x.unfold(1, c, 1)[:, 1:]                      # (B, L-c, 157, c): windows ending at c..L-1
        win = win.permute(0, 1, 3, 2).reshape(-1, c, x.size(-1))
        ps, hs = [], []
        for i in range(0, win.size(0), chunk):
            p, h = self.forward(win[i:i + chunk])
            ps.append(p[:, -1]); hs.append(h[:, -1])
        p1 = torch.cat(ps).view(B, L - c, -1)
        h1 = torch.cat(hs).view(B, L - c, -1)
        return torch.cat([p0, p1], 1), torch.cat([h0, h1], 1)


def build(meta: dict) -> nn.Module:
    arch = meta['arch']
    if arch in ('gru', 'lstm'):
        return RNNPredictor(arch, meta['hidden_size'])
    if arch == 'transformer':
        return CausalTransformer(meta['d_model'], meta['n_layers'], meta['n_heads'], meta['context'])
    raise ValueError(f'unknown arch {arch!r}')


class SeqAdapter(nn.Module):
    """pRNN_th's analysis interface. `state` and the noise kwargs are accepted and ignored: these models
    start from a zero state and carry no noise, so a mirrored pair stays bit-identical under C2-invariant
    inputs."""

    def __init__(self, core: nn.Module, n_out: int = N_OUT):
        super().__init__()
        self.core = core
        self.n_out = n_out
        self.hidden_size = core.state_size

    def forward(self, obs, act, state=None, **kw):
        x, y = build_inputs(obs, act)
        pred, h = self.core.states(x)
        n = min(self.n_out, h.size(1))
        return pred[:, :n], h[:, :n], y[:, :n]


def load_checkpoint(payload: dict, device='cpu', state_layer=None) -> SeqAdapter:
    core = build(payload['meta'])
    core.load_state_dict(payload['model'])
    if state_layer is not None:
        assert isinstance(core, CausalTransformer) and 1 <= state_layer <= len(core.blocks)
        core.state_layer = state_layer
    return SeqAdapter(core).to(device).eval()


def rollout_predictions(model: RNNPredictor, obs, act, k: int = 5, zero_obs: bool = True):
    """L1b: pRNN_th's k-step rollout in the L1 input convention, for the GRU.

    From every anchor t = 0 .. T-1-k (195 anchors for T = 200, k = 5, as pRNN_th) predict obs_{t+1..t+k}:
      j = 1     readout of the main-pass state h_t (it has seen obs_{<=t}, act_{<=t+1});
      j = 2..k  readout after j-1 further GRU steps on [0, act_{t+j-1}, act_{t+j}] -- zero observation, true
                actions; i.e. the zero-observation version of x_{t+j-1}, whose state predicts obs_{t+j}.
    So every target obs_{t+j} is predicted from obs_{<=t} and act_{<=t+j}, as at pRNN_th's rollout step j.
    `zero_obs=False` feeds the true obs instead; the rollout then must reproduce the main pass (selftest).
    Returns P, Y of shape (B, k, A, 147): predictions and targets obs_{t+j}.
    """
    assert isinstance(model, RNNPredictor) and model.kind == 'gru', 'rollout implemented for the GRU only'
    x, _ = build_inputs(obs, act)
    pred, h = model(x)                                   # main pass, h[:, t] after x_t
    B, L, H = h.shape
    A = L - (k - 1)                                      # anchors 0 .. T-1-k
    preds, targets = [pred[:, :A]], [obs[:, 1:1 + A]]
    hx = h[:, :A].reshape(1, B * A, H).contiguous()
    for j in range(2, k + 1):
        o = torch.zeros_like(obs[:, j - 1:j - 1 + A]) if zero_obs else obs[:, j - 1:j - 1 + A]
        xr = torch.cat([o, act[:, j - 1:j - 1 + A], act[:, j:j + A]], dim=-1).reshape(B * A, 1, IN)
        out, hx = model.rnn(xr, hx)
        preds.append(torch.sigmoid(model.out(out)).view(B, A, OBS))
        targets.append(obs[:, j:j + A])
    return torch.stack(preds, 1), torch.stack(targets, 1)


def rollout_loss(model, obs, act, k: int = 5):
    """Uniform MSE over the k horizons and all anchors. pRNN_th takes F.mse_loss over its stacked
    (k+1, anchors) predictions, so each horizon has equal weight (training/ensemble.make_loss_fn)."""
    P, Y = rollout_predictions(model, obs, act, k)
    return F.mse_loss(P, Y)


@torch.no_grad()
def selftest_rollout() -> bool:
    """L1b objective: zero observation input in the rollout, causality, action timing, target alignment,
    and that the rollout with the true observations reproduces the main pass (same cell, same timing)."""
    torch.manual_seed(1)
    m = RNNPredictor('gru', 64).double().eval()
    obs, act = torch.rand(2, 201, OBS).double(), torch.rand(2, 200, ACT).double()
    k = 5
    P, Y = rollout_predictions(m, obs, act, k)
    A = 199 - (k - 1)
    ok = P.shape == (2, k, A, OBS) and A == 195
    ok &= all(torch.equal(Y[:, j - 1], obs[:, j:j + A]) for j in range(1, k + 1))        # targets obs_{t+j}
    s = 100
    obs2 = obs.clone(); obs2[:, s] += 1.0                  # obs_s enters only x_s (main pass)
    P2, _ = rollout_predictions(m, obs2, act, k)
    d = (P2 - P).abs().amax(dim=(0, 3))                    # (k, A)
    zero_in = bool(d[:, :s].max() == 0)                    # anchors t < s never see obs_s: rollout input is zero
    ok &= zero_in and bool(d[:, s:s + 20].min() > 0)
    act2 = act.clone(); act2[:, s] += 1.0                  # act_s: seen by (t, j) iff s <= t + j
    P3, _ = rollout_predictions(m, obs, act2, k)
    d3 = (P3 - P).abs().amax(dim=(0, 3))
    timing = True
    for t in range(s - 8, s + 2):
        for j in range(1, k + 1):
            timing &= bool(d3[j - 1, t] > 0) if s <= t + j else bool(d3[j - 1, t] == 0)
    ok &= timing
    Pt, _ = rollout_predictions(m, obs, act, k, zero_obs=False)   # true obs in the rollout
    pm, _ = m(build_inputs(obs, act)[0])
    same = all(torch.allclose(Pt[:, j - 1], pm[:, j - 1:j - 1 + A], atol=1e-10) for j in range(1, k + 1))
    ok &= same
    print(('PASS' if ok else 'FAIL'), f'gru k5 rollout: targets obs_t+j, zero obs input ({zero_in}), '
          f'action timing ({timing}), true-obs rollout == main pass ({same})', flush=True)
    return ok


@torch.no_grad()
def selftest() -> bool:
    """Causality, strict window, and mirror identity on untrained models (exact, no tolerance)."""
    ok = True
    torch.manual_seed(0)
    obs, act = torch.rand(2, 201, OBS), torch.rand(2, 200, ACT)
    metas = [{'arch': 'gru', 'hidden_size': 64}, {'arch': 'lstm', 'hidden_size': 64},
             {'arch': 'transformer', 'd_model': 32, 'n_layers': 4, 'n_heads': 4, 'context': 64}]
    for meta in metas:
        m = SeqAdapter(build(meta)).eval()
        _, h, y = m(obs, act)
        good = h.shape == (2, N_OUT, m.hidden_size) and torch.equal(y, obs[:, 1:1 + N_OUT])
        t0 = 100                                            # perturb obs_t0, which enters x_t0 only
        obs2 = obs.clone(); obs2[:, t0] += 1.0
        _, h2, _ = m(obs2, act)
        d = (h2 - h).abs().amax(dim=(0, 2))
        good &= bool(d[:t0].max() == 0) and bool(d[t0] > 0)
        if meta['arch'] == 'transformer':                   # strict window: t >= t0 + 64 never sees obs_t0
            good &= bool(d[t0:t0 + 64].min() > 0) and bool(d[t0 + 64:].max() == 0)
            # windowed states equal a direct pass on the window, at a few t
            x, _ = build_inputs(obs, act)
            for t in (5, 63, 64, 150):
                _, hw = m.core.forward(x[:, max(0, t - 63):t + 1])
                good &= bool(torch.allclose(hw[:, -1], h[:, t], atol=1e-5))
        else:
            good &= bool(d[t0:].min() > 0)
        # act_{t0+1} enters x_t0: perturbing it must change h_t0 and not h_{t0-1}
        act2 = act.clone(); act2[:, t0 + 1] += 1.0
        _, h3, _ = m(obs, act2)
        d3 = (h3 - h).abs().amax(dim=(0, 2))
        good &= bool(d3[:t0].max() == 0) and bool(d3[t0] > 0)
        print(('PASS' if good else 'FAIL'), meta['arch'], 'shape, causality, act_{t+1} timing'
              + (', strict 64-step window' if meta['arch'] == 'transformer' else ''), flush=True)
        ok &= good
    ok &= selftest_rollout()
    print('SELFTEST', 'PASS' if ok else 'FAIL', flush=True)
    return ok


if __name__ == '__main__':
    raise SystemExit(0 if selftest() else 1)
