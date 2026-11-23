"""Known-answer tests of analysis/weights/pathways.py: the surgeries remove exactly the named pathway, and the
heading subspace recovers a planted direction that separates rotation partners."""
import numpy as np

from project7_retention.analysis.weights import pathways as pw


def test_surgeries_remove_the_named_pathway():
    rng = np.random.default_rng(0)
    H, n_in = 30, 8
    W_ih, W_hh = rng.standard_normal((H, n_in)), rng.standard_normal((H, H))
    Q = pw.random_orthonormal(rng, H, 3)
    s = pw.surgeries(W_ih, W_hh, Q, [6, 7], rng, n_ctrl=2)
    assert np.allclose(s['zero_in'][0][:, [6, 7]], 0) and np.allclose(s['zero_in'][0][:, :6], W_ih[:, :6])
    assert np.allclose(Q.T @ s['write_in'][0], 0)                 # input cannot write Q
    assert np.allclose(s['read_rec'][1] @ Q, 0)                   # recurrence does not read Q
    assert np.allclose(Q.T @ s['write_rec'][1], 0)                # recurrence cannot write Q
    for nm in ('rand_in_0', 'write_in_rand_1', 'read_rec_rand_0', 'write_rec_rand_1'):
        assert nm in s
    R = s['rand_in_0'][0]
    assert np.linalg.matrix_rank(W_ih) - np.linalg.matrix_rank(R) == 2


def test_top_subspace_energy_rule():
    rng = np.random.default_rng(1)
    U = pw.random_orthonormal(rng, 20, 2)
    D = U @ np.diag([10.0, 3.0]) @ rng.standard_normal((2, 50)) + 1e-6 * rng.standard_normal((20, 50))
    Q = pw.top_subspace(D)
    assert Q.shape[1] == 2
    assert np.allclose(np.linalg.norm(U.T @ Q), np.sqrt(2), atol=1e-4)
