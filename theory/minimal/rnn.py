"""Ensemble of independent linear RNNs trained by gradient descent on next-step squared error.

h_{t+1} = W_h h_t + W_x x_t,  yhat_t = W_y h_{t+1},  h_0 = 0   (Proca et al. 2025, Eqs. (1)-(2)).
Loss per network = mean over the batch of (1/2) sum_t ||y_t - yhat_t||^2, so its expectation is the
population energy of modes.py with tau = 1 and training time t_theta = lr * step.

Memory of z at payoff (NOTES.md section 2.4): the network's lag-D gain from the cue input to the payoff
output, g_D = (W_y W_h^D W_x)[w, u]. E[yhat_payoff z] = g_D mu, and M = g_D / beta*.
"""
from __future__ import annotations

import numpy as np
import torch

from theory.minimal.process import IN_U, N_IN, N_OUT, OUT_W, Process, sample


def init_weights(n_net, n_hidden, scale, mode, gen, dtype=torch.float32):
    """Small initialisation.

    mode 'random': every entry N(0, scale^2 / n_hidden), so columns of W_x, rows of W_y and the spectral
    radius of W_h are of order `scale`.
    mode 'aligned': Assumption 3 of Proca et al. Hidden unit 0 carries the z mode with a = c = b = scale
    (W_x[0, u], W_h[0, 0], W_y[w, 0]); all other entries touching unit 0, the u input or the w output are 0;
    the rest is random as above.
    """
    sd = scale / np.sqrt(n_hidden)
    Wx = sd * torch.randn(n_net, n_hidden, N_IN, generator=gen, dtype=dtype)
    Wh = sd * torch.randn(n_net, n_hidden, n_hidden, generator=gen, dtype=dtype)
    Wy = sd * torch.randn(n_net, N_OUT, n_hidden, generator=gen, dtype=dtype)
    if mode == 'aligned':
        Wx[:, 0, :] = 0
        Wx[:, :, IN_U] = 0
        Wx[:, 0, IN_U] = scale
        Wh[:, 0, :] = 0
        Wh[:, :, 0] = 0
        Wh[:, 0, 0] = scale
        Wy[:, :, 0] = 0
        Wy[:, OUT_W, :] = 0
        Wy[:, OUT_W, 0] = scale
    elif mode != 'random':
        raise ValueError(mode)
    return [W.requires_grad_(True) for W in (Wx, Wh, Wy)]


def forward(Wx, Wh, Wy, x):
    """x (E, B, T, N_IN) -> yhat (E, B, T, N_OUT), hidden states h_1 .. h_T (E, B, T, N_h)."""
    E, B, T, _ = x.shape
    h = torch.zeros(E, B, Wh.shape[1], dtype=x.dtype)
    hs = []
    for t in range(T):
        h = torch.bmm(h, Wh.transpose(1, 2)) + torch.bmm(x[:, :, t], Wx.transpose(1, 2))
        hs.append(h)
    H = torch.stack(hs, dim=2)
    return torch.einsum('ebth,eoh->ebto', H, Wy), H


@torch.no_grad()
def kernel(Wx, Wh, Wy, n_lags):
    """g_k = (W_y W_h^k W_x)[w, u] for k = 0 .. n_lags-1, shape (E, n_lags)."""
    out = []
    P = Wx[:, :, IN_U]
    for _ in range(n_lags):
        out.append(torch.einsum('eh,eh->e', Wy[:, OUT_W, :], P))
        P = torch.bmm(Wh, P[:, :, None])[:, :, 0]
    return torch.stack(out, 1)


def train(procs, n_hidden=16, scale=0.1, init='aligned', lr=0.02, steps=20000, batch=128,
          log_every=10, kernel_every=100, seed=0, freeze_wh=False, threads=4):
    """Train one network per process. `lr` is a float or one learning rate per network.
    Returns a dict of numpy arrays.

    gain (E, n_log): g_D at each logged step; t (E, n_log): training time lr_e * step;
    kern (E, n_kern, T): full kernel g_k; mode (E, n_log, 3): (a, b, c) of hidden unit 0 (aligned only);
    loss (E, n_log): minibatch loss.
    """
    torch.set_num_threads(threads)
    gen = torch.Generator().manual_seed(seed)
    E, T = len(procs), procs[0].T
    lr = np.broadcast_to(np.asarray(lr, dtype=np.float64), (E,)).copy()
    lr_t = torch.tensor(lr, dtype=torch.float32)
    Wx, Wh, Wy = init_weights(E, n_hidden, scale, init, gen)
    w_init = [W.detach().numpy().copy() for W in (Wx, Wh, Wy)]
    if freeze_wh:
        Wh.requires_grad_(False)
    Ds = torch.tensor([p.D for p in procs])
    n_log = steps // log_every + 1
    gain = np.zeros((E, n_log), np.float32)
    loss_log = np.zeros((E, n_log), np.float32)
    mode = np.zeros((E, n_log, 3), np.float32)
    kern = []
    tk = []
    params = [W for W in (Wx, Wh, Wy) if W.requires_grad]
    for step in range(steps + 1):
        x, y, _ = sample(procs, batch, gen)
        yhat, _ = forward(Wx, Wh, Wy, x)
        per_net = 0.5 * ((y - yhat) ** 2).sum(dim=(2, 3)).mean(dim=1)
        if step % log_every == 0:
            j = step // log_every
            K = kernel(Wx, Wh, Wy, T)
            gain[:, j] = K[torch.arange(E), Ds].numpy()
            loss_log[:, j] = per_net.detach().numpy()
            mode[:, j] = torch.stack([Wx[:, 0, IN_U], Wh[:, 0, 0], Wy[:, OUT_W, 0]], 1).detach().numpy()
            if step % kernel_every == 0:
                kern.append(K.numpy())
                tk.append(step)
        if step == steps:
            break
        grads = torch.autograd.grad(per_net.sum(), params)
        with torch.no_grad():
            for W, g in zip(params, grads):
                W -= lr_t[:, None, None] * g
    steps_log = np.arange(n_log) * log_every
    return dict(t=lr[:, None] * steps_log[None, :], gain=gain, loss=loss_log, mode=mode,
                kern=np.stack(kern, 1), t_kern=lr[:, None] * np.array(tk)[None, :], lr=lr,
                weights_init=w_init, weights=[W.detach().numpy() for W in (Wx, Wh, Wy)])


def probe_decodability(Wx, Wh, Wy, procs, n=4000, seed=123, chunk=16):
    """Chunked over networks so peak memory stays near chunk * n * T * N_h * 8 bytes (16 networks: 66 MB)."""
    out = []
    for k in range(0, len(procs), chunk):
        sl = slice(k, k + chunk)
        out.append(_probe(Wx[sl], Wh[sl], Wy[sl], procs[sl], n, seed))
    return np.concatenate(out)


@torch.no_grad()
def _probe(Wx, Wh, Wy, procs, n=4000, seed=123):
    """Diagnostic: cross-validated accuracy of a least-squares linear probe for z on the hidden state that
    feeds the payoff prediction (h_{t0+D+1}). Features standardised; half for fitting, half for testing.
    Returns (E,) accuracies. Ideal-observer accuracy is Phi(mu)."""
    gen = torch.Generator().manual_seed(seed)
    Wx, Wh, Wy = (torch.as_tensor(W) for W in (Wx, Wh, Wy))
    x, _, z = sample(procs, n, gen, dtype=torch.float64)
    _, H = forward(Wx.double(), Wh.double(), Wy.double(), x)
    acc = []
    for e, p in enumerate(procs):
        h = H[e, :, p.t_out].numpy()
        h = (h - h.mean(0)) / (h.std(0) + 1e-300)
        zz = z[e].numpy()
        tr, te = slice(0, n // 2), slice(n // 2, n)
        X = np.c_[h, np.ones(n)]
        coef, *_ = np.linalg.lstsq(X[tr], zz[tr], rcond=None)
        acc.append(float(np.mean(np.sign(X[te] @ coef) == zz[te])))
    return np.array(acc)
