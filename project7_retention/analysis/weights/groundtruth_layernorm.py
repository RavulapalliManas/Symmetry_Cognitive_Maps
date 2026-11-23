#!/usr/bin/env python3
"""Ground truth of the dynamical half-life (jacobian_retention) on the trained cell class itself: train.build_net's
pRNN_th core, LayerNorm-ReLU cell, stepped through causal_geometry.prnn_functions, with a planted slow mode of known
per-step gain, a gated variant and two nulls (requested 21 November 2026 after Q1). Same estimator, same 10% rule.
History: the first construction (18:15Z, groundtruth_layernorm.json under superseded/) planted lam in W_hh without
LayerNorm's division by the preactivation spread, so its true gain was lam E[1/s_t], not lam; it failed the rule.
Each case now records that uncalibrated estimate against its prediction, then calibrates the scale.

usage: groundtruth_layernorm.py --out DIR      -> DIR/groundtruth_layernorm.json; exit 1 on any failure.
Peak memory: 20 paths x 200 x 500 x 8 B = 16 MB of states, one 500 x 500 eigendecomposition. Bound 0.5 GB.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from project7_retention.analysis.weights import jacobian_retention as jr  # noqa: E402


def ln_planted(lam, r_fast, rng, H=500, n_noise=5, u_scale=0.05, bias=6.0, gated=False, probe_fast=False):
    """The trained cell itself (train.build_net's pRNN_th core with its LayerNorm-ReLU cell, stepped through
    causal_geometry.prnn_functions) with a planted slow mode along a unit direction v.

    Input x = [1, xi] (xi ~ N(0, 1), n_noise dims). W_ih[:, 0] = c with mean 0 and std 1 (c orthogonal to the
    constant vectors), so LayerNorm's operating point is fixed; W_ih[:, 1:] ~ N(0, u_scale^2). Biases +bias (every
    unit active; gated: half the units at -bias, permanently off). W_hh = a lam v v^T + R, R = P G P scaled to
    spectral radius r_fast, P projecting out the ones vector, and for the gated net the active-unit indicator and
    c restricted to the active units, then c and v; v is orthogonal to the same vectors and supported on active
    units. The cell divides the preactivation by its spread s_t = std + 1e-4, so the per-step gain along v is
    a lam / s_t; `calibrate` sets a = 1 / E[1 / s_t] so that the gain is lam. Returns a dict with the core, the
    step, v, the probe q and set_scale(a)."""
    import torch
    from project7_retention.analysis import causal_geometry as cg
    from project7_retention.training import train
    n_in = 1 + n_noise
    core = train.build_net(1, n_noise, 5, H, 0).core.double()
    active = np.ones(H, bool)
    if gated:
        active[rng.permutation(H)[:H // 2]] = False
    base = [np.ones(H), active.astype(float)] if gated else [np.ones(H)]
    B = np.linalg.qr(np.stack(base, 1))[0]
    c = rng.standard_normal(H)
    c -= B @ (B.T @ c)
    c *= np.sqrt(H) / np.linalg.norm(c)                         # std 1 around mean 0
    extra = [c] + ([c * active] if gated else [])
    basis = np.linalg.qr(np.concatenate([B, np.stack(extra, 1)], 1))[0]
    g = rng.standard_normal(H) * active
    g -= basis @ (basis.T @ g)
    v = g / np.linalg.norm(g)
    full = np.linalg.qr(np.concatenate([basis, v[:, None]], 1))[0]
    P = np.eye(H) - full @ full.T
    R = P @ rng.standard_normal((H, H)) @ P
    R *= r_fast / np.abs(np.linalg.eigvals(R)).max()
    W_ih = np.concatenate([c[:, None], rng.standard_normal((H, n_noise)) * u_scale], 1)
    with torch.no_grad():
        core.rnn.cell.weight_ih.copy_(torch.from_numpy(W_ih))
        core.rnn.cell.bias.copy_(torch.from_numpy(np.where(active, bias, -bias)))

    def set_scale(a):
        with torch.no_grad():
            core.rnn.cell.weight_hh.copy_(torch.from_numpy(a * lam * np.outer(v, v) + R))
    set_scale(1.0)
    step, _ = cg.prnn_functions(core)
    if probe_fast:
        f = P @ (rng.standard_normal(H) * active)
        q = f / np.linalg.norm(f)
    else:
        q = v
    return dict(core=core, step=step, v=v, q=torch.from_numpy(q[:, None]), n_in=n_in, set_scale=set_scale)


def _simulate(step, X, H):
    import torch
    h = torch.zeros(X.shape[0], H, dtype=torch.float64)
    hs = []
    with torch.no_grad():
        for s in range(X.shape[1]):
            h = step(X[:, s], h)
            hs.append(h)
    return torch.stack(hs, 1)


def inv_spread(core, Hs, X, burn=10):
    """E[1 / s_t] over steps t >= burn, s_t = std(preactivation) + 1e-4 as the cell computes it (forward only)."""
    import torch
    Wi, Wh = core.rnn.cell.weight_ih.detach(), core.rnn.cell.weight_hh.detach()
    Hp = torch.cat([torch.zeros_like(Hs[:, :1]), Hs[:, :-1]], 1)
    x = X @ Wi.T + Hp @ Wh.T
    s = x.std(-1, unbiased=False) + 1e-4
    return float((1 / s[:, burn:]).mean())


def ln_case(name, lam, r_fast, rng, slow=True, n=20, T=200, max_lag=120, n_cal=4, **kw):
    """Uncalibrated net (a = 1): the estimate against the prediction lam E[1/s_t]; then a calibrated so the gain is
    lam (n_cal fixed-point steps of a = 1 / E[1/s_t]), new paths, the estimate against lam (the 10% rule)."""
    import torch
    net = ln_planted(lam, r_fast, rng, **kw)
    step, Q, H = net['step'], net['q'], net['q'].shape[0]
    newX = lambda: torch.from_numpy(np.concatenate([np.ones((n, T, 1)), rng.standard_normal((n, T, net['n_in'] - 1))], 2))  # noqa: E731
    anc = jr.cue_anchors(n, T, (5,), max_lag)
    X = newX()
    Hs = _simulate(step, X, H)
    g0 = inv_spread(net['core'], Hs, X)
    est0 = jr.estimate(step, Hs, X, torch.zeros_like(Hs[:, 0]), anc, Q)
    a = 1.0
    for _ in range(n_cal):
        a = 1.0 / inv_spread(net['core'], _simulate(step, X, H), X)
        net['set_scale'](a)
    X = newX()
    Hs = _simulate(step, X, H)
    g1 = inv_spread(net['core'], Hs, X)
    est = jr.estimate(step, Hs, X, torch.zeros_like(Hs[:, 0]), anc, Q)
    row = dict(case=name, lam=lam if slow else None, active_fraction=float((Hs > 0).double().mean()), scale=a,
               gain_calibrated=lam * a * g1 if slow else None,
               uncalibrated=dict(gain_predicted=lam * g0, T_abs=est0['T_abs'], T_rel=est0['T_rel'],
                                 known_T_abs=(np.log(2) / np.log(1 / (lam * g0))) if slow and lam * g0 < 1 else None)) | est
    if slow:
        k_rel, k_abs = jr.known_exponential(lam)
        row |= dict(known_T_rel=k_rel, known_T_abs=k_abs, err_rel=abs(est['T_rel'] / k_rel - 1),
                    err_abs=abs(est['T_abs'] / k_abs - 1))
        row['passed'] = bool(row['err_rel'] <= jr.TOL and row['err_abs'] <= jr.TOL)
    else:
        row['passed'] = bool(not np.isfinite(est['T_reported']))
    return row


def stage_groundtruth_ln(a):
    """Known-answer cases on the trained cell class (LayerNorm-ReLU): planted gains 0.9, 0.95, 0.97; 0.95 with half
    the units gated off; nulls (no slow mode; a slow mode the probe does not touch). DIR/groundtruth_layernorm.json;
    exit 1 on any failure. Peak memory: 20 paths x 200 x 500 x 8 B = 16 MB of states. Bound 0.5 GB."""
    from project7_retention import provenance
    out = Path(a.out)
    f = out / 'groundtruth_layernorm.json'
    if f.exists():
        raise FileExistsError(f'{f} exists; a result is never overwritten')
    t0 = time.time()
    rng = np.random.default_rng(20261122)
    rows = [ln_case(f'layernorm planted lam={lam}', lam, 0.3, rng) for lam in (0.9, 0.95, 0.97)]
    rows.append(ln_case('layernorm planted lam=0.95, half the units gated off', 0.95, 0.3, rng, gated=True))
    rows.append(ln_case('null: layernorm, spectral radius 0.4', 0.4, 0.4, rng, slow=False))
    rows.append(ln_case('null: layernorm, slow mode 0.97, probe fast direction', 0.97, 0.3, rng, slow=False, probe_fast=True))
    passed = all(r['passed'] for r in rows)
    doc = dict(passed=passed, cases=rows, tol=jr.TOL, slow_min=jr.SLOW_MIN, seconds=round(time.time() - t0, 1),
               peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, script_sha256=jr._sha(__file__),
               manifest=provenance.manifest(vars(a)))
    with open(f, 'x') as fh:
        json.dump(jr._jsonable(doc), fh, indent=1)
    for r in rows:
        print(r['case'], '| uncalibrated: gain pred', r['uncalibrated']['gain_predicted'], 'T_abs', r['uncalibrated']['T_abs'],
              'pred', r['uncalibrated']['known_T_abs'], '| calibrated scale', r['scale'], 'T_rel', r['T_rel'], 'known',
              r.get('known_T_rel'), 'T_abs', r['T_abs'], 'known', r.get('known_T_abs'), 'reported', r['T_reported'],
              'active', round(r['active_fraction'], 3), 'passed', r['passed'], flush=True)
    print('ALL PASSED' if passed else 'FAILED', flush=True)
    raise SystemExit(0 if passed else 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    stage_groundtruth_ln(ap.parse_args(argv))


if __name__ == '__main__':
    main()
