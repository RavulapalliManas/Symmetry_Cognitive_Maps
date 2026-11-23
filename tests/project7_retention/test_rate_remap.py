"""Planted known answers for analysis/rate_remap.py on real A2 states (registration predictions/T_rate_remap_A2.json):
rate-remap units satisfy P1 and P2; field-shift units fail P1; units with neither fail P2; the decoder units are the
planted informative units."""
from __future__ import annotations

import numpy as np
import pytest

from project7_retention.analysis import rate_remap as rr


@pytest.fixture(scope='module')
def res():
    import argparse
    return rr.stage_planted(argparse.Namespace(out=None))


def test_rate_remap_units_are_recovered(res):
    r = res['rate']
    assert r['P1'] and r['P2'], r
    assert r['decoder_units_special_frac'] > 0.9, r


def test_field_shift_units_fail_the_field_criterion(res):
    s = res['shift']
    assert not s['P1'], s
    assert s['fc_decoder_median'] < 0.3, s
    assert s['decoder_units_special_frac'] > 0.9, s


def test_no_remapping_gives_no_rate_difference_above_the_visit_shuffle(res):
    n = res['none']
    assert not n['P2'], n
    assert n['fc_decoder_median'] > 0.8, n


def test_visits_split_runs_and_paths():
    k = np.array([-1, 0, 0, 1, 1, -1, 1, 2, 2])
    p = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1])
    vid, lab = rr.visits(k, p)
    assert vid.tolist() == [-1, 0, 0, 1, 1, -1, 2, 3, 3]
    assert lab.tolist() == [0, 1, 1, 2]
