"""ideal_ratio.rho_curve pairs bins by causal bin index, not by the float mean lag."""
import numpy as np

from project7_retention.analysis import causal_geometry as cg
from project7_retention.analysis.weights import ideal_ratio as ir


def test_wide_bins_pair_by_index():
    lo, hi = next((lo, hi) for lo, hi in cg.bins() if hi > lo)
    ideal = [[1.0, 0.8, 600], [lo + 0.30, 0.6, 600]]
    net = [[1.0, 0.4, 1500], [lo + 0.31, 0.3, 1500]]
    rc, dropped = ir.rho_curve(net, ideal)
    assert dropped == 0 and len(rc) == 2
    assert np.allclose([c[1] for c in rc], [0.5, 0.5])


def test_small_ideal_dropped_and_l_half():
    rc, dropped = ir.rho_curve([[1.0, 0.05, 10], [2.0, 0.2, 10]], [[1.0, 0.05, 10], [2.0, 0.8, 10]])
    assert dropped == 1 and len(rc) == 1 and np.isclose(rc[0][1], 0.25)
    assert np.isclose(ir.l_half([[1.0, 1.0], [3.0, 0.0]]), 2.0)
    assert np.isinf(ir.l_half([[1.0, 0.9], [2.0, 0.6]]))
