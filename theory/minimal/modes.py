"""Per-mode learning equations for the z mode (cue channel u -> payoff channel w). NOTES.md section 3.

Sources (read from the primary papers, 19 November 2026):
- Proca, Domine, Shanahan, Mediano, ICML 2025 (PMLR 267:49860-49902), Appendix M, Eqs. (152)-(156):
  per-mode gradient flow and energy for the T-output (autoregressive) linear RNN under whitened input.
- Fokam, Akpevwoghene, Dawson, arXiv 2609.00420, Lemma 1, Eq. (8) and Appendix B, Eq. (B.4):
  the same energy with input covariance C_ij I in place of the identity.

Adapted energy of the z mode (gradient flow with tau = 1, additive constant dropped):

    E(a, b, c) = - s c a b^D + (1/2) (c a)^2 G(b),     G(b) = sum_k w_k b^(2k),
    w_k = sum_{i=0}^{T-1-k} C_ii,  s = v mu,  C_ii = sigma^2 (i != t0), 1 + mu^2 (i = t0).
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from theory.minimal.process import Process


def lag_weights(proc: Process) -> np.ndarray:
    """w_k = sum over output steps t and input steps i = t - k of C_ii (k = 0 .. T-1)."""
    c = proc.cue_variance()
    T = proc.T
    return np.array([c[:T - k].sum() for k in range(T)])


def G(b, wk):
    k = np.arange(len(wk))
    return float(np.sum(wk * b ** (2 * k)))


def dG(b, wk):
    k = np.arange(1, len(wk))
    return float(np.sum(2 * k * wk[1:] * b ** (2 * k - 1)))


def energy(a, b, c, proc: Process, wk=None):
    wk = lag_weights(proc) if wk is None else wk
    u = c * a
    return -proc.s * u * b ** proc.D + 0.5 * u ** 2 * G(b, wk)


def grad(a, b, c, proc: Process, wk=None):
    """(dE/da, dE/db, dE/dc)."""
    wk = lag_weights(proc) if wk is None else wk
    s, D = proc.s, proc.D
    g, bD = G(b, wk), b ** D
    dEa = -s * c * bD + c * c * a * g
    dEc = -s * a * bD + a * a * c * g
    dEb = (-s * c * a * D * b ** (D - 1) if D > 0 else 0.0) + 0.5 * (c * a) ** 2 * dG(b, wk)
    return dEa, dEb, dEc


def integrate(proc: Process, a0, b0, c0, t_eval, freeze_b=False, rtol=1e-9, atol=1e-12):
    """Gradient flow d(a,b,c)/dt = -grad E. Returns dict of arrays a, b, c, gain = c a b^D, M = gain / beta*."""
    wk = lag_weights(proc)

    def rhs(_t, y):
        ga, gb, gc = grad(y[0], y[1], y[2], proc, wk)
        return [-ga, 0.0 if freeze_b else -gb, -gc]

    sol = solve_ivp(rhs, (0.0, float(t_eval[-1])), [a0, b0, c0], t_eval=t_eval, method='LSODA',
                    rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    a, b, c = sol.y
    gain = c * a * b ** proc.D
    M = gain / proc.beta_star if proc.beta_star != 0 else np.full_like(gain, np.nan)
    return dict(t=sol.t, a=a, b=b, c=c, gain=gain, M=M)


def closed_form_u(proc: Process, u0, b, t):
    """Proca et al. Eq. (157) with b frozen, adapted: sum_{t,i} b^(t-i) s_{t,i} -> s b^D and
    sum_{t,i} b^(2(t-i)) -> G(b) (the covariance-weighted cost of Fokam et al. Eq. (B.4)). Needs a = c."""
    S = proc.s * b ** proc.D
    g = G(b, lag_weights(proc))
    e = np.exp(2 * np.asarray(t) * S)
    return e * S / (S / u0 - g + e * g)


def closed_form_split(proc: Process, u0, theta, b=0.0):
    """Training time at which u b^D = theta beta* under Eq. (157) with b frozen; inf if never."""
    S = proc.s * b ** proc.D
    g = G(b, lag_weights(proc))
    target = theta * proc.beta_star / b ** proc.D if proc.D > 0 else theta * proc.beta_star
    if S <= 0 or target >= S / g:
        return np.inf
    if u0 >= target:
        return 0.0
    return float(np.log(target * (S / u0 - g) / (S - target * g)) / (2 * S))


def asymptote(proc: Process, b_max=1.5, n=30001):
    """Global minimum of E over (u = ca, b): M_inf = (1 + mu^2) max_b b^(2D) / G(b) and the arg max b*.
    Returns (M_inf, b_star). b ranges over [0, b_max]; for D = 0 the maximiser is b = 0."""
    wk = lag_weights(proc)
    bs = np.linspace(0.0, b_max, n)
    k = np.arange(len(wk))
    Gb = (wk[None, :] * bs[:, None] ** (2 * k[None, :])).sum(1)
    f = bs ** (2 * proc.D) / Gb
    i = int(np.argmax(f))
    return float((1 + proc.mu ** 2) * f[i]), float(bs[i])


def split_time(t, M, theta, sustain=3):
    """First t at which M >= theta and stays there for `sustain` consecutive samples; inf if never.
    Linear interpolation between the sample before the crossing and the crossing sample."""
    t, M = np.asarray(t), np.asarray(M)
    above = M >= theta
    run = np.convolve(above.astype(int), np.ones(sustain, int), 'valid') == sustain
    idx = np.flatnonzero(run)
    if len(idx) == 0:
        return np.inf
    i = int(idx[0])
    if i == 0:
        return float(t[0])
    m0, m1 = M[i - 1], M[i]
    return float(t[i - 1] + (theta - m0) / (m1 - m0) * (t[i] - t[i - 1]))
