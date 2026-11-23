"""L5 minimal linear model (theory/minimal): generator known answers, the per-mode energy, the two trivial
limits, and the collapse test on synthetic ground truth."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from theory.minimal import modes, rnn
from theory.minimal.analysis import collapse_test, wiener_asymptote
from theory.minimal.process import IN_A, IN_Q, IN_U, IN_W, OUT_Q, OUT_U, OUT_W, Process, sample
from theory.minimal.sweep import learning_rate


# ------------------------------------------------------------------ generator

def test_generator_known_answer():
    p = Process(v=1.5, D=3, dprime=2.0, sigma=0.3)
    n = 200_000
    x, y, z = sample([p], n, torch.Generator().manual_seed(0), dtype=torch.float64)
    x, y, z = x[0].numpy(), y[0].numpy(), z[0].numpy()
    T, t0, tp = p.T, p.t0, p.t0 + p.D + 1
    # position: q_0 = 0 and q_{t+1} = q_t + a_t / sqrt(T), exactly
    assert np.all(x[:, 0, IN_Q] == 0)
    assert np.allclose(y[:, :, OUT_Q] - x[:, :, IN_Q], x[:, :, IN_A] / np.sqrt(T))
    assert set(np.unique(x[:, :, IN_A])) == {-1.0, 1.0}
    # targets are the next observations
    assert np.array_equal(y[:, :-1, OUT_U], x[:, 1:, IN_U])
    assert np.array_equal(y[:, :-1, OUT_W], x[:, 1:, IN_W])
    se = 1 / np.sqrt(n)
    # cue: u_t0 = mu z + N(0, 1); u elsewhere N(0, sigma^2), independent of z
    u0 = x[:, t0, IN_U]
    assert abs(np.mean(u0 * z) - p.mu) < 5 * se * np.sqrt(1 + p.mu ** 2)
    assert abs(np.var(u0 - p.mu * z) - 1.0) < 0.02
    other = np.delete(x[:, :, IN_U], t0, axis=1)
    assert abs(other.var() - p.sigma ** 2) < 0.01 * p.sigma ** 2 + 1e-3
    assert np.max(np.abs((other * z[:, None]).mean(0))) < 5 * se * p.sigma
    # payoff: w_{t0+D+1} = v z + N(0, sigma^2); it is the target of output t0 + D
    wp = y[:, p.t_out, OUT_W]
    assert abs(np.mean(wp * z) - p.v) < 5 * se * np.sqrt(p.v ** 2 + p.sigma ** 2)
    assert abs(np.var(wp - p.v * z) - p.sigma ** 2) < 0.02 * p.sigma ** 2
    assert np.array_equal(wp, x[:, tp, IN_W])
    w_other = np.delete(y[:, :, OUT_W], p.t_out, axis=1)
    assert np.max(np.abs((w_other * z[:, None]).mean(0))) < 5 * se * p.sigma
    # the only input-output correlation of the z mode: E[w_pay u_t0] = s = v mu
    assert abs(np.mean(wp * u0) - p.s) < 0.02 * p.s
    # derived constants
    assert np.isclose(p.beta_star, p.v * p.mu / (1 + p.mu ** 2))
    assert np.isclose(p.value_linear, p.v ** 2 * p.mu ** 2 / (1 + p.mu ** 2))


def test_process_rejects_delay_past_episode():
    with pytest.raises(ValueError):
        Process(v=1, D=14, dprime=1, sigma=0)


# ------------------------------------------------------------------ per-mode energy

def test_energy_equals_population_loss_of_aligned_network():
    """E(a, b, c) + (1/2) sum_t E[w_{t+1}^2] equals the Monte Carlo loss on the w output of a network that
    holds only the z mode."""
    p = Process(v=1.0, D=2, dprime=2.0, sigma=0.3)
    a, b, c = 0.7, 0.6, 0.9
    Wx = torch.zeros(1, 1, 4, dtype=torch.float64); Wx[0, 0, IN_U] = a
    Wh = torch.full((1, 1, 1), b, dtype=torch.float64)
    Wy = torch.zeros(1, 3, 1, dtype=torch.float64); Wy[0, OUT_W, 0] = c
    x, y, _ = sample([p], 400_000, torch.Generator().manual_seed(1), dtype=torch.float64)
    yhat, _ = rnn.forward(Wx, Wh, Wy, x)
    mc = float(0.5 * ((y[..., OUT_W] - yhat[..., OUT_W]) ** 2).sum(-1).mean())
    const = 0.5 * (p.T * p.sigma ** 2 + p.v ** 2)
    assert abs(mc - (modes.energy(a, b, c, p) + const)) < 0.01 * mc


def test_gradient_matches_finite_differences():
    p = Process(v=0.8, D=3, dprime=1.0, sigma=0.2)
    x0, h = np.array([0.3, 0.5, 0.4]), 1e-6
    g = np.array(modes.grad(*x0, p))
    fd = [(modes.energy(*(x0 + h * e), p) - modes.energy(*(x0 - h * e), p)) / (2 * h) for e in np.eye(3)]
    assert np.allclose(g, fd, rtol=1e-6, atol=1e-10)


def test_asymptotes():
    for sg in (0.0, 0.2):
        p = Process(v=1, D=0, dprime=2, sigma=sg)
        Minf, bstar = modes.asymptote(p)
        assert bstar == 0.0
        assert np.isclose(Minf, (1 + p.mu ** 2) / modes.lag_weights(p)[0])
        assert np.isclose(Minf, wiener_asymptote(p))
    assert np.isclose(modes.asymptote(Process(1, 0, 2, 0.0))[0], 1.0)
    # with delay, the exponential kernel of one mode keeps less than the unconstrained (Wiener) kernel
    p = Process(v=1, D=2, dprime=2, sigma=0.0)
    assert modes.asymptote(p)[0] < 0.5 < wiener_asymptote(p) == pytest.approx(1.0)
    # the per-mode asymptote does not depend on v
    assert np.isclose(modes.asymptote(Process(0.3, 2, 2, 0.2))[0], modes.asymptote(Process(3.0, 2, 2, 0.2))[0])


def test_split_time_known_curve():
    t = np.linspace(0, 10, 1001)
    assert modes.split_time(t, t / 10, 0.5) == pytest.approx(5.0, abs=1e-9)
    blip = np.zeros_like(t); blip[100] = 1.0           # one sample above threshold is not sustained
    assert np.isinf(modes.split_time(t, blip, 0.5))


# ------------------------------------------------------------------ trivial limits (simulation)

def _train(procs, **kw):
    lr = [learning_rate(p) for p in procs]
    return rnn.train(procs, lr=lr, threads=2, **kw)


@pytest.mark.parametrize('init', ['aligned', 'random'])
def test_no_memory_when_v_is_zero(init):
    procs = [Process(0.0, D, 2.0, 0.2) for D in (0, 1, 2)]
    r = _train(procs, init=init, steps=3000, log_every=50, seed=3)
    mem = np.abs(r['gain']) * procs[0].mu                # |E[yhat_payoff z]|
    # memory never grows above its initial value (plus 1e-3 for minibatch noise) and ends below it
    assert np.all(mem.max(1) <= np.maximum(mem[:, 0], 1e-3) * 1.1)
    assert np.all(mem[:, -1] <= np.maximum(mem[:, 0], 1e-4))
    for e, p in enumerate(procs):                        # theory: s = 0, so the gain decays to 0
        th = modes.integrate(p, 0.1, 0.1, 0.1, r['t'][e])
        assert abs(th['gain'][-1]) < abs(th['gain'][0])


def test_no_delay_effect_when_D_is_zero():
    """At D = 0 the payoff is read from the newest input: training or freezing W_h gives the same split time,
    and both match the closed form of Proca et al. Eq. (157) (b frozen at 0) within 10 %."""
    procs = [Process(v, 0, 2.0, 0.2) for v in (0.5, 1.0, 2.0)]
    kw = dict(init='aligned', steps=2500, log_every=2, seed=5)
    rt, rf = _train(procs, **kw), _train(procs, freeze_wh=True, **kw)
    for e, p in enumerate(procs):
        thr = 0.5 * modes.asymptote(p)[0]
        Tt = modes.split_time(rt['t'][e], rt['gain'][e] / p.beta_star, thr)
        Tf = modes.split_time(rf['t'][e], rf['gain'][e] / p.beta_star, thr)
        Tc = modes.closed_form_split(p, 0.1 ** 2, thr, b=0.0)
        assert abs(Tf / Tt - 1) < 0.05
        assert abs(Tt / Tc - 1) < 0.10
    # with no noise the D = 0 network reaches the ideal linear observer
    p = Process(1.0, 0, 2.0, 0.0)
    r = _train([p], init='random', steps=3000, log_every=50, seed=6)
    assert r['gain'][0, -1] / p.beta_star > 0.95


def test_theory_matches_aligned_simulation_in_regime():
    procs = [Process(2.0, 1, 2.0, 0.0), Process(1.0, 1, 2.0, 0.2), Process(4.0, 2, 2.0, 0.2)]
    r = _train(procs, init='aligned', steps=6000, log_every=2, seed=7)
    for e, p in enumerate(procs):
        thr = 0.5 * modes.asymptote(p)[0]
        th = modes.integrate(p, 0.1, 0.1, 0.1, r['t'][e])
        Ts = modes.split_time(r['t'][e], r['gain'][e] / p.beta_star, thr)
        Tt = modes.split_time(r['t'][e], th['M'], thr)
        assert abs(Ts / Tt - 1) < 0.10


# ------------------------------------------------------------------ collapse test on ground truth

def _grid():
    lv = np.log10(np.logspace(-1, 1, 15))
    D = np.arange(5)
    LV, DD = np.meshgrid(lv, D, indexing='ij')
    return LV.ravel(), DD.ravel()


def test_collapse_test_detects_a_combination():
    lv, D = _grid()
    x = lv - 0.6 * D                                     # T depends on v / 10^(0.6 D) only
    logT = 1 - 0.8 * x + 0.3 * x ** 2 + 0.1 * x ** 3     # nonlinear, so not separable
    r = collapse_test(lv, D, logT)
    assert r['shift']['rms'] < 1e-3 and r['geometric']['rms'] < 1e-3
    assert r['geometric']['log10_kappa'] == pytest.approx(0.6, abs=1e-3)
    assert r['separable']['rms'] > 0.05


def test_collapse_test_detects_separable_effects():
    lv, D = _grid()
    logT = 1 - 1.5 * lv + 0.4 * lv ** 2 + np.array([0, 0.5, 0.7, 1.6, 1.8])[D]   # additive, no interaction
    r = collapse_test(lv, D, logT)
    assert r['separable']['rms'] < 1e-9
    assert r['shift']['rms'] > 0.02 and r['value_only']['rms'] > 0.3
