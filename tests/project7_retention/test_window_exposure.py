"""Hand cases for analysis/diagnostics/window_exposure.py, stated before the first run.

admissible_anchors: cue at 10, L = 8 -> anchors 13..17 (5); L = 2 -> anchors 10..11 (2); cue at 190, L = 8 ->
anchors 193..194 (2, the last anchor is 194); cue at 195, L = 8 -> none. p_linked: m = 0 -> 0; m = 195 -> 1;
m = 1 -> 32 / 195.
"""
from project7_retention.analysis.diagnostics import window_exposure as we


def test_anchors():
    assert we.admissible_anchors(10, 8) == 5
    assert we.admissible_anchors(10, 2) == 2
    assert we.admissible_anchors(190, 8) == 2
    assert we.admissible_anchors(195, 8) == 0


def test_p_linked():
    assert we.p_linked(0) == 0.0
    assert abs(we.p_linked(195) - 1.0) < 1e-12
    assert abs(we.p_linked(1) - 32 / 195) < 1e-12
