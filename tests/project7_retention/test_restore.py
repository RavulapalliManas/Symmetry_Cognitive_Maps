"""Known answers of analysis/weights/restore.py: the secant calibration finds the root of a monotone function, and the
edits add exactly the named rank-1 terms."""
import numpy as np
import torch

from project7_retention.analysis.weights import restore as rs


def test_calibrate_finds_target():
    c, y, hist = rs.calibrate(lambda c: 0.3 + 0.5 * c + 0.05 * c ** 2, 1.2)
    assert abs(y - 1.2) <= 0.02 * 1.2 and len(hist) <= rs.N_CAL


def test_edits_are_rank_one():
    from project7_retention.training import train
    core = train.build_net(7, 5, 5, 20, 0).core
    rng = np.random.default_rng(0)
    d = rng.standard_normal(20); d /= np.linalg.norm(d)
    w0 = rng.standard_normal(3)
    cols = [1, 2, 4]
    e = rs.edited(core, cols, d, w0, c_in=0.7, c_rec=-0.4)
    dWi = (e.rnn.cell.weight_ih - core.rnn.cell.weight_ih).detach().double().numpy()
    dWh = (e.rnn.cell.weight_hh - core.rnn.cell.weight_hh).detach().double().numpy()
    assert np.allclose(dWi[:, cols], 0.7 * np.outer(d, w0), atol=1e-6) and np.allclose(np.delete(dWi, cols, 1), 0)
    assert np.allclose(dWh, -0.4 * np.outer(d, d), atol=1e-6)
    assert torch.equal(core.rnn.cell.weight_hh, train.build_net(7, 5, 5, 20, 0).core.rnn.cell.weight_hh)
