import numpy as np


def test_exact_partition_frontier_and_limits():
    from project5_symmetry.analysis.predictive_benchmark import frontier
    f = frontier(.5, .1, 1., 0.)
    np.testing.assert_allclose([x['loss'] for x in f], [.25, .19666666666666666, .17])
    np.testing.assert_allclose([x['cost_bits'] for x in f], [0., .8112781244591328, 1.5])
    assert all(a['loss'] > b['loss'] for a, b in zip(f, f[1:]))
    for q, eta, contrast in [(0., .1, 1.), (.5, .5, 1.), (.5, .1, 0.)]:
        rows = frontier(q, eta, contrast, .05)
        assert len(rows) == 1
        np.testing.assert_allclose(rows[0]['loss'], .05**2 + contrast**2/4)
    np.testing.assert_allclose(frontier(1., 0., 1., 0.)[-1]['loss'], 0.)
