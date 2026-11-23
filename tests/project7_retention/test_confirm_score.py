"""confirm_score: exact sign-flip against known values, Holm, null and missing pairs."""
import numpy as np

from project7_retention.analysis.weights import confirm_score as cs


def test_signflip_known_values():
    assert cs.signflip(np.ones(9)) == 1 / 512
    assert cs.signflip(-np.ones(9)) == 1.0
    assert cs.signflip([1, 2, 3, -4, 5]) == np.mean([sum(x) >= 7 for x in __import__('itertools').product(*[(a, -a) for a in (1, 2, 3, 4, 5)])])


def test_signflip_null_is_calibrated():
    rng = np.random.default_rng(0)
    p = np.array([cs.signflip(rng.normal(size=9)) for _ in range(800)])
    assert 0.03 < (p <= 0.05).mean() < 0.075


def test_holm():
    assert np.allclose(cs.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_missing_pair_counts_as_zero_and_direction():
    rho = {}
    for w in ('y3_wall_n1_r1', 'y3_odour_n1_r1'):
        for s in cs.SEEDS:
            rho['orig', w, s], rho['L', w, s], rho['E', w, s] = 0.3, 0.6, 0.1
    rho['L', 'y3_wall_n1_r1', 23] = np.nan
    r = cs.tests(rho)
    assert r[0]['missing_pairs'] == [23] and r[0]['diffs']['23'] == 0.0 and r[0]['p'] == 2 / 512
    assert r[2]['n_positive'] == 9 and r[2]['p'] == 1 / 512
