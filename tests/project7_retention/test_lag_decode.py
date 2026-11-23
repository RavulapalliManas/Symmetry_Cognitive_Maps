"""analysis/weights/lag_decode.py: the class balancing keeps only groups holding every class and equal counts per class."""
import numpy as np

from project7_retention.analysis.weights import lag_decode as ld


def test_balanced_equal_counts_within_complete_groups():
    rng = np.random.default_rng(0)
    label = np.array([0, 0, 0, 1, 1, 2, 3, 3, 0, 1, 2])
    group = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1])        # group 1 lacks class 3
    idx = ld.balanced(np.arange(len(label)), label, group, 4, rng)
    assert set(group[idx]) == {0}
    assert np.bincount(label[idx], minlength=4).tolist() == [1, 1, 1, 1]
