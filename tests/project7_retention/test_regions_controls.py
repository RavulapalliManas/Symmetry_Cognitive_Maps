"""Known-answer tests for project7_retention/analysis/regions/controls.py (the gates G1-G4 are the end-to-end
checks; they run in controls.gates and are reported in regions_20261122/controlled/gates.json)."""
from __future__ import annotations

import numpy as np

from project7_retention.analysis.regions import controls as K


def test_poisson_fit_recovers_coefficients():
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(4000), rng.normal(size=(4000, 2))])
    off = np.log(rng.uniform(0.5, 2.0, 4000))
    beta = np.array([0.3, 0.5, -0.4])
    y = rng.poisson(np.exp(X @ beta + off))
    b, dev = K.poisson_fit(X, y, off, ridge=0.0)
    assert np.allclose(b, beta, atol=0.05)
    b0, dev0 = K.poisson_fit(X[:, :1], y, off, ridge=0.0)
    assert dev0 > dev


def test_natural_spline_is_linear_outside_boundary_knots():
    knots = [0.0, 1.0, 2.0, 3.0]
    x = np.linspace(3.5, 6.0, 6)
    B = K.ns_basis(x, knots)
    assert B.shape == (6, 3)
    assert np.allclose(np.diff(B, 2, axis=0), 0, atol=1e-9)


def _ep(frac_sig, n_sig_null, boot_lo):
    sp = dict(fraction=frac_sig / 20, eligible=20, controlled=frac_sig, n_sig_null=n_sig_null)
    dec = dict(diff=boot_lo + 0.05, boot=list(np.linspace(boot_lo, boot_lo + 0.1, 100)))
    rep = dict(after=dict(p=0.01))
    return {reg: {'splitter_OUT': sp, 'splitter_IN': sp, 'decoding_OUT': dec, 'decoding_IN': dec, 'repetition': rep}
            for reg in ('CA1', 'PFC')}


def test_rule_verdicts():
    null = [1] * 100
    strong = {f'rat{i}': {'F': _ep(10, null, 0.05)} for i in range(3)}
    v = K.apply_rule(strong)
    assert v['CA1_OUT']['verdict'] == 'trajectory coding beyond the measured behaviour'
    mixed = {f'rat{i}': {'F': _ep(10, null, -0.2)} for i in range(3)}
    assert K.apply_rule(mixed)['CA1_OUT']['verdict'] == 'not established (mixed)'
    none = {f'rat{i}': {'F': _ep(1, null, -0.2)} for i in range(3)}
    assert K.apply_rule(none)['PFC_IN']['verdict'] == 'no evidence beyond the measured behaviour'
    two = {f'rat{i}': {'F': _ep(10, null, 0.05)} for i in range(2)}
    assert K.apply_rule(two)['CA1_OUT']['verdict'] == 'not enough rats'
    assert K.apply_rule(strong)['CA1_repetition']['verdict'] == 'repetition beyond speed and reward approach'
