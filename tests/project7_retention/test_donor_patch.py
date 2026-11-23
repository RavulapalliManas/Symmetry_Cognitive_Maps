"""Known answer of analysis/weights/donor_patch.py: on a linear network the forward of a replaced start state equals
W^(t - s0) applied to the start plus the input-driven part, i.e. the unpatched state plus W^(t - s0) (h' - h)."""
import numpy as np
import torch

from project7_retention.analysis.weights import donor_patch as dp
from project7_retention.analysis.weights import jacobian_retention as jr


def test_propagate_states_linear():
    rng = np.random.default_rng(3)
    H = 6
    W = rng.standard_normal((H, H)) * 0.4
    Wt = torch.from_numpy(W)
    step = lambda x, h: h @ Wt.T + x[:, :H]  # noqa: E731
    Hs, X, _ = jr.simulate(step, 2, 25, H, H, rng)
    starts = np.array([[0, 4], [1, 10]])
    hs = torch.from_numpy(rng.standard_normal((2, H)))
    anchors = [[(0, 6), (1, 12)], [(2, 15)]]
    got = dp.propagate_states(step, Hs, X, starts, hs, anchors)
    for i, (g, t) in ((0, (0, 6)), (1, (0, 12)), (2, (1, 15))):
        g_, h_t = got[i]
        assert g_ == g
        d0 = (hs[g] - Hs[starts[g, 0], starts[g, 1]]).numpy()
        expect = Hs[starts[g, 0], t].numpy() + np.linalg.matrix_power(W, t - starts[g, 1]) @ d0
        assert np.allclose(h_t.numpy(), expect)
