#!/usr/bin/env python3
"""L4 heading modules: a fixed head-direction ring attractor, and the offset-compass control.

Question. Networks given angular velocity in the C2 arena fold (e4 consistency 0.533). Does a
heading state that persists and commits within an episode turn the fold into anchoring?

The heading block of `act` (4-way one-hot of the true heading) is replaced by the 36-unit
activity of a ring network. Three arms share the ring code, so they differ only in the ring's
initial phase and noise:

    offset    noise-free ring, initial phase = true heading + b * 180 deg, b ~ Bernoulli(0.5) per
              episode. The ring then reports true heading + a fixed per-episode offset in
              {0, 180}: a consistent but arbitrary heading (task control (i)).
    ring_c2   the same initial phase, ring noise on. Separates ring drift from the phase prior.
              Uses the true heading at t = 0 only (a mechanism control, not task arm (ii)).
    ring      ring noise on, initial phase uniform on the circle and independent of the true
              heading (disorientation). The ring sees only angular velocity. No true heading
              enters anywhere (task arm (ii)).

Ring network (fixed weights, N = 36 units, 10 deg apart). One environment step:
    u   = W r                        W_ij = exp(KAPPA_W (cos(th_i - th_j) - 1)) - J_INH
    u   = roll(u, 9 * turn)          velocity pathway: turn in {-1, 0, +1} quarter turns. W is
                                     circulant, so roll(W r, s) = W_s r with W_s the kernel
                                     offset by s units (offset projections, as in the
                                     Drosophila compass circuit).
    u   = relu(u + SIGMA * noise)
    r   = u**2 / ||u**2||            squaring sharpens, W widens: a stable bump.
Measured on cpu-angad (prototype, 400 episodes, 200 steps with dataset-like turns):
noise-free RMS phase error 0.1 deg at 200 steps; with SIGMA = 0.1, RMS drift 8.9 / 12.6 /
17.2 deg at 50 / 100 / 200 steps (diffusive). selftest() re-measures these and fails if the
noise-free ring does not integrate exactly.

Heading index h: 0=E 1=S 2=W 3=N (MiniGrid). Phase is in ring units; heading h <-> 9 h units.
Turns: turn_t = h_t - h_{t-1} mod 4 in {0, 1, 3}; 3 -> -1; 2 never occurs (asserted).

Memory: the ring state is (episodes, 36) float32; a training batch of 24 x 8 episodes x 200
steps x 36 units is 5.5 MB.
"""
from __future__ import annotations

import math

import torch

N_RING = 36
UNITS_PER_QUARTER = N_RING // 4          # 9
KAPPA_W, J_INH, SIGMA = 2.0, 0.3, 0.1
SETTLE = 5                               # noise-free iterations that shape the initial bump
ARMS = ('offset', 'ring_c2', 'ring')
ACT_SIZE = 1 + N_RING                    # [speed, ring activity]


def ring_weights(device=None, dtype=torch.float32):
    th = torch.arange(N_RING, dtype=torch.float64) * 2 * math.pi / N_RING
    W = torch.exp(KAPPA_W * (torch.cos(th[:, None] - th[None, :]) - 1)) - J_INH
    return W.to(device=device, dtype=dtype)


def template(phase_units, device=None, kappa=8.0):
    """(B,) phases in ring units -> (B, N) von Mises bumps, unit L2 norm."""
    th = torch.arange(N_RING, device=device, dtype=torch.float32) * 2 * math.pi / N_RING
    phi = phase_units.to(device=device, dtype=torch.float32)[:, None] * 2 * math.pi / N_RING
    r = torch.exp(kappa * (torch.cos(th[None, :] - phi) - 1))
    return r / r.norm(dim=1, keepdim=True)


def ring_step(r, turn, W, sigma, generator=None, noise=None, drive=None):
    """r (B, N); turn (B,) long in {-1, 0, 1}; sigma scalar or (B,) tensor; noise optional (B, N) draw;
    drive optional (B, N) external (landmark) input added after the velocity shift, before the noise."""
    B = r.shape[0]
    u = r @ W.T
    idx = (torch.arange(N_RING, device=r.device)[None, :] - UNITS_PER_QUARTER * turn[:, None]) % N_RING
    u = torch.gather(u, 1, idx)                       # roll each row by 9 * turn units
    if drive is not None:
        u = u + drive
    if torch.is_tensor(sigma) or sigma > 0:
        if noise is None:
            noise = torch.randn(u.shape, device=r.device, generator=generator)
        s = sigma[:, None] if torch.is_tensor(sigma) else sigma
        u = u + s * noise
    u = torch.relu(u) ** 2
    return u / u.norm(dim=1, keepdim=True).clamp_min(1e-12)


def init_state(phase_units, W):
    r = template(phase_units, device=W.device)
    zero = torch.zeros(r.shape[0], dtype=torch.long, device=W.device)
    for _ in range(SETTLE):
        r = ring_step(r, zero, W, 0.0)
    return r


def ring_phase(r):
    """(…, N) activity -> population-vector phase in ring units, in [0, N)."""
    th = torch.arange(N_RING, device=r.device, dtype=r.dtype) * 2 * math.pi / N_RING
    ang = torch.atan2((r * torch.sin(th)).sum(-1), (r * torch.cos(th)).sum(-1))
    return (ang * N_RING / (2 * math.pi)) % N_RING


def turns_from_heading(hd):
    """(..., T) heading index -> (..., T) turn in {-1, 0, 1}; turn[..., 0] = 0."""
    d = (hd - torch.roll(hd, 1, dims=-1)) % 4
    d[..., 0] = 0
    assert not bool((d == 2).any()), 'a 180-degree turn in one step: not in this dataset'
    return torch.where(d == 3, torch.full_like(d, -1), d)


def initial_phase(arm, hd0, generator=None):
    """Per-episode initial phase (ring units) and offset (ring units, phase - 9 * h0).

    offset / ring_c2: 9 h0 + 18 b, b ~ Bernoulli(0.5).   ring: uniform on [0, 36).
    """
    B, dev = hd0.shape[0], hd0.device
    if arm in ('offset', 'ring_c2'):
        b = torch.randint(0, 2, (B,), device=dev, generator=generator)
        phase = (UNITS_PER_QUARTER * hd0 + 2 * UNITS_PER_QUARTER * b).float()
    elif arm == 'ring':
        phase = torch.rand(B, device=dev, generator=generator) * N_RING
    else:
        raise ValueError(arm)
    offset = (phase - UNITS_PER_QUARTER * hd0.float()) % N_RING
    return phase, offset


def arm_sigma(arm):
    return 0.0 if arm == 'offset' else SIGMA


def run_ring(phase0, turns, sigma, W, generator=None, noise=None):
    """phase0 (B,), turns (B, T), sigma scalar or (B,) -> R (B, T, N); R[:, t] encodes heading_t.
    noise: optional pre-drawn (B, T, N) standard normals (evaluation: per-episode reproducible draws)."""
    r = init_state(phase0, W)
    out = [r]
    for t in range(1, turns.shape[1]):
        r = ring_step(r, turns[:, t], W, sigma, generator, None if noise is None else noise[:, t])
        out.append(r)
    return torch.stack(out, 1)


def encode_act(act, arms, W, generator=None, phase0=None, noise=None):
    """act (B, T, 5) SpeedHD -> (B, T, 37) [speed, ring], plus per-episode offsets (ring units).

    `arms` is a length-B sequence of arm names (one per episode). `phase0` (B,) overrides the
    random initial phase (used by evaluation harnesses that fix the frame).
    """
    hd = act[..., 1:].argmax(-1)
    turns = turns_from_heading(hd)
    B = act.shape[0]
    if phase0 is None:
        phase0 = torch.empty(B, device=act.device)
        for arm in sorted(set(arms)):
            m = torch.tensor([a == arm for a in arms], device=act.device)
            p, _ = initial_phase(arm, hd[m, 0], generator)
            phase0[m] = p
    sig = torch.tensor([arm_sigma(a) for a in arms], device=act.device, dtype=torch.float32)
    R = run_ring(phase0, turns, sig, W, generator, noise)
    offset = (phase0 - UNITS_PER_QUARTER * hd[:, 0].float()) % N_RING
    return torch.cat([act[..., :1], R.to(act.dtype)], -1), offset


class RingStepper:
    """Closed-loop ring for evaluation: one episode per row, stepped by the agent's own turns."""

    def __init__(self, arm, W, generator=None):
        self.arm, self.W, self.gen = arm, W, generator
        self.sigma = arm_sigma(arm)
        self.r, self.prev_hd = None, None

    def reset(self, phase0, hd0):
        self.r = init_state(phase0, self.W)
        self.prev_hd = torch.as_tensor(hd0).long().clone()

    def advance(self, hd):
        hd = torch.as_tensor(hd).long()
        turn = turns_from_heading(torch.stack([self.prev_hd, hd], -1))[..., 1]
        self.r = ring_step(self.r, turn, self.W, self.sigma, self.gen)
        self.prev_hd = hd.clone()
        return self.r


def selftest():
    """Ground truth for the module itself. Returns (ok, rows)."""
    ok, rows = True, []
    g = torch.Generator().manual_seed(0)
    W = ring_weights()
    B, T = 400, 200
    # dataset-like turn statistics (measured on s2: 0.70 straight, 0.15 left, 0.15 right)
    turns = torch.multinomial(torch.tensor([0.15, 0.70, 0.15]), B * T, replacement=True,
                              generator=g).view(B, T) - 1
    turns[:, 0] = 0
    phase0 = torch.rand(B, generator=g) * N_RING
    cum = UNITS_PER_QUARTER * turns.cumsum(1).float()
    for sigma in (0.0, SIGMA):
        R = run_ring(phase0, turns, sigma, W, g)
        err = (ring_phase(R) - phase0[:, None] - cum + N_RING / 2) % N_RING - N_RING / 2
        rms = [float(err[:, t - 1].pow(2).mean().sqrt()) * 360 / N_RING for t in (50, 100, 200)]
        rows.append({'check': f'integration_rms_deg_sigma{sigma}', 't50': round(rms[0], 2),
                     't100': round(rms[1], 2), 't200': round(rms[2], 2)})
        if sigma == 0.0:
            ok &= rms[2] < 1.0
        else:
            ok &= 5.0 < rms[2] < 30.0
        width = float(((R[:, -1] > R[:, -1].max(1, keepdim=True).values / 2).sum(1)).float().mean()) * 10
        rows.append({'check': f'bump_fwhm_deg_sigma{sigma}', 't200': round(width, 1)})
        ok &= 30.0 <= width <= 90.0
    # persistence with no turns, noise-free: phase must not move
    R0 = run_ring(phase0, torch.zeros(B, T, dtype=torch.long), 0.0, W)
    d0 = float(((ring_phase(R0[:, -1]) - phase0 + N_RING / 2) % N_RING - N_RING / 2).abs().max()) * 10
    rows.append({'check': 'persistence_maxdev_deg_noise_free', 't200': round(d0, 3)})
    ok &= d0 < 1.0
    # offset arm == the true heading rotated by b * 180, exactly, for a dataset-like heading path
    hd = (torch.randint(0, 4, (B,), generator=g)[:, None] + turns.cumsum(1)) % 4
    act = torch.cat([torch.ones(B, T, 1), torch.nn.functional.one_hot(hd, 4).float()], -1)
    enc, off = encode_act(act, ['offset'] * B, W, g)
    ph = ring_phase(enc[..., 1:])
    want = (UNITS_PER_QUARTER * hd.float() + off[:, None]) % N_RING
    dev = float(((ph - want + N_RING / 2) % N_RING - N_RING / 2).abs().max()) * 10
    offs = sorted(set(round(float(o), 3) for o in off))
    rows.append({'check': 'offset_arm_maxdev_deg', 't200': round(dev, 4), 'offsets_units': str(offs)})
    ok &= dev < 0.5 and offs == [0.0, 18.0]
    # ring arm: offset independent of the true initial heading (circular mean resultant per h0)
    enc, off = encode_act(act, ['ring'] * B, W, g)
    res = []
    for h in range(4):
        o = off[hd[:, 0] == h] * 2 * math.pi / N_RING
        res.append(float(torch.complex(torch.cos(o).mean(), torch.sin(o).mean()).abs()))
    rows.append({'check': 'ring_arm_offset_resultant_per_h0', 't200': str([round(x, 3) for x in res])})
    ok &= max(res) < 0.3
    return bool(ok), rows


if __name__ == '__main__':
    import argparse
    import csv
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', help='CSV for the selftest rows')
    a = ap.parse_args()
    ok, rows = selftest()
    for r in rows:
        print(r)
    if a.out:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(a.out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys + ['selftest'])
            w.writeheader()
            w.writerows([r | {'selftest': 'PASS' if ok else 'FAIL'} for r in rows])
    print('SELFTEST', 'PASS' if ok else 'FAIL')
    raise SystemExit(0 if ok else 1)
