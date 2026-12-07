import numpy as np


def test_bits_known_probabilities_and_wrong_predictions():
    from project5_symmetry.analysis.overfolding_interpret import probability_bits
    y = np.array([0, 1, 0, 1])
    np.testing.assert_allclose(probability_bits(y, np.full(4, .5)), 1.)
    np.testing.assert_allclose(probability_bits(y, np.array([.25, .75, .25, .75])), -np.log2(.75))
    assert probability_bits(y, 1-y) > 20


def test_information_signal_and_absent_signal_on_held_out_paths():
    from project5_symmetry.analysis.overfolding_interpret import decoding_rows
    rng = np.random.default_rng(8)
    room = np.tile([0, 1], 1000)
    n = len(room)
    d = dict(room=room, cells=np.zeros(n, dtype=int), paths=np.repeat(np.arange(20), 100),
             silent=np.ones(n, dtype=bool), ceiling=np.ones(n), lag=np.ones(n, dtype=int),
             H=np.column_stack([2*room-1, rng.normal(size=n)]),
             memoryless=np.zeros((n, 2)), path_code=np.zeros((n, 2)))
    row = decoding_rows(d, 3, information=True)[0]
    for kind in ('linear', 'nonlinear'):
        assert row[kind]['information']['H']['bits_above_balanced_prior'] > .9
        assert abs(row[kind]['information']['memoryless']['bits_above_balanced_prior']) < 1e-8
        assert row[kind]['information']['gain_over_memoryless_bits'] > .9
    d['H'] = np.zeros((n, 2))
    null = decoding_rows(d, 3, information=True)[0]
    assert abs(null['linear']['information']['H']['bits_above_balanced_prior']) < 1e-8
