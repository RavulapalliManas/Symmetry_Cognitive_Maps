"""Ground truth for analysis/diagnostics/planted_retention.py, stated before the first run.

1. planted_profile: at lag 4, Phi(s) = 0.5 + rho4 (B4 - 0.5) to 1e-12; rho4 = 0 gives s = 0 at every lag; the
   profile falls by exp(-1/TAU) per step and stops at RHO_CAP.
2. synth_codes, 200,000 steps at lag 4: the signal coordinate recovered with the network's rotation classifies
   the label with accuracy Phi(s) within 0.005; every nuisance coordinate and every input column correlates
   with the label below 0.02 in absolute value; at rho4 = 0 the signal coordinate does as well (chance).
3. End to end through retention_l4.estimate on a small fake cache (800 paths, one cue run each, lags 0..7,
   10 cells): planted rho4 = 0.8 gives rho4 above 0.55; the null gives |rho4| below 0.2 (about 3 SD at 480
   scored states).
"""
import numpy as np
import pytest
from scipy.stats import norm

from project7_retention.analysis.diagnostics import planted_retention as pr


def fake_cache(n_paths=800, lags=8, n_cells=10, seed=0):
    rng = np.random.default_rng(seed)
    tid = np.repeat(np.arange(n_paths), lags)
    lag = np.tile(np.arange(lags), n_paths)
    room = rng.integers(0, 2, n_paths)[tid]
    cellv = rng.integers(0, n_cells, len(tid))
    base = cellv * lags + lag                       # twins share base: base carries no label
    state = 2 * base + room
    ns = state.max() + 1
    label = np.zeros(ns, np.int64); label[1::2] = 1
    cell = np.repeat(np.arange(ns // 2), 2) // lags
    bvec = np.repeat(np.arange(ns // 2), 2)
    cs = dict(tid=tid, step=lag + 10, state=state, lag=lag, B=np.full(len(tid), 0.998), label=label, cell=cell,
              base=bvec)
    cs['B4'] = 0.998
    return cs


def test_profile():
    for r4 in (0.1, 0.2, 0.3):
        rho, s = pr.planted_profile([4], r4, 0.9976)
        assert abs(norm.cdf(s[0]) - (0.5 + r4 * (0.9976 - 0.5))) < 1e-12
        rho, _ = pr.planted_profile([4, 5, 6], r4, 0.9976)
        assert np.allclose(rho[1:] / rho[:-1], np.exp(-1 / pr.TAU))
    rho, s = pr.planted_profile(np.arange(10), 0.0, 0.9976)
    assert (s == 0).all()
    rho, _ = pr.planted_profile([0], 0.3, 0.9976)
    assert rho[0] == pr.RHO_CAP


@pytest.mark.parametrize('r4', [0.0, 0.2])
def test_bayes_accuracy_and_independence(r4):
    n = 200_000
    rng = np.random.default_rng(1)
    cs = dict(tid=np.arange(n), step=np.full(n, 14), lag=np.full(n, 4), state=np.zeros(n, np.int64),
              B=np.full(n, 0.9976), B4=0.9976)
    lab = rng.integers(0, 2, n)
    cs['state'] = 2 * rng.integers(0, 50, n) + lab
    cs['label'] = np.tile([0, 1], 50)
    cs['base'] = np.repeat(np.arange(50), 2)
    fx = pr.fixed_parts(cs, rng)
    H, x = pr.synth_codes(cs, r4, rng, fx)
    Z = H.astype(float) @ fx['Q'].T
    y = np.where(lab == 0, 1.0, -1.0)
    acc = np.mean(np.sign(Z[:, 0]) == y)
    _, s = pr.planted_profile([4], r4, 0.9976)
    assert abs(acc - norm.cdf(s[0])) < 0.005
    c = np.corrcoef(np.column_stack([y, Z[:, 1:51], x[:, :20]]).T)[0, 1:]
    assert np.abs(c).max() < 0.02


@pytest.mark.parametrize('r4,lo,hi', [(0.8, 0.55, 1.2), (0.0, -0.2, 0.2)])
def test_end_to_end(r4, lo, hi):
    cs = fake_cache()
    rng = np.random.default_rng(3)
    fx = pr.fixed_parts(cs, rng)
    H, x = pr.synth_codes(cs, r4, rng, fx)
    r = pr.score(cs, H, x, 20)
    assert r['n4'] >= 200
    assert lo < r['rho4'] < hi, r
