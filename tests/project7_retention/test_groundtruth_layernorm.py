"""The dynamical half-life on the trained cell class (LayerNorm-ReLU, train.build_net): a planted gain of 0.95 is
recovered within 10%, with every unit active and with half the units gated off; a null gives no half-life."""
import numpy as np

from project7_retention.analysis.weights import groundtruth_layernorm as gl


def test_planted_gain_on_layernorm_cell():
    rng = np.random.default_rng(11)
    r = gl.ln_case('planted', 0.95, 0.3, rng, n=6, T=120, max_lag=100, H=200)
    assert r['passed'], r


def test_planted_gain_with_gated_units():
    rng = np.random.default_rng(12)
    r = gl.ln_case('gated', 0.95, 0.3, rng, n=6, T=120, max_lag=100, H=200, gated=True)
    assert r['passed'] and 0.4 < r['active_fraction'] < 0.6, r


def test_null_on_layernorm_cell():
    rng = np.random.default_rng(13)
    r = gl.ln_case('null', 0.4, 0.4, rng, slow=False, n=6, T=120, max_lag=100, H=200)
    assert r['passed'], r
