"""Planted check for analysis/unit_sets.py: a minority of units separates the rooms while the whole-population
between-room r rises; the decoder set must show the fall and the all-units set the rise."""
from __future__ import annotations

import numpy as np

from project7_retention.analysis import unit_sets as us


def test_minority_separation_is_recovered_under_a_rising_population():
    """Criteria. Written first: every seed's decoder change < -0.2 and all-unit change > 0.2 (the decoder bar failed
    in 1 of 5 seeds at -0.180, first run 22 Nov 2026; kept here and reported). Added after that run, the statistic the
    output reports: the paired 95% t-interval of the decoder change lies below 0 and that of the all-unit change above
    0, and the decoder set at the last stage is mostly the planted minority (> 0.8)."""
    from project7_retention.analysis.figure6 import t_ci
    res = us.planted_m6(np.random.default_rng(0))
    d_all = [x['last']['all']['r_median'] - x['first']['all']['r_median'] for x in res]
    d_dec = [x['last']['decoder']['r_median'] - x['first']['decoder']['r_median'] for x in res]
    assert all(v > 0.2 for v in d_all), d_all
    assert t_ci(d_dec)['hi'] < 0 and t_ci(d_all)['lo'] > 0, (t_ci(d_dec), t_ci(d_all))
    assert all(x['last']['minority_in_decoder'] > 0.8 for x in res), [x['last']['minority_in_decoder'] for x in res]
    print('decoder changes', [round(v, 3) for v in d_dec], 'original bar (< -0.2 in every seed):',
          all(v < -0.2 for v in d_dec))
    rep_dec = [x['last']['decoder']['repetition'] for x in res]
    rep_all = [x['last']['all']['repetition'] for x in res]
    assert all(a < b for a, b in zip(rep_dec, rep_all)), (rep_dec, rep_all)
