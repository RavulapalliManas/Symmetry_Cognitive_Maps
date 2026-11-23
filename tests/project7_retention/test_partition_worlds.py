"""Known-answer tests of pomdp/partition_worlds.py (written before any partition world was measured)."""
import json
from pathlib import Path

import numpy as np

from project7_retention.pomdp import layouts as L
from project7_retention.pomdp import partition_worlds as pw

PRED = Path(__file__).resolve().parents[2] / 'project7_retention' / 'predictions' / 'Y3.json'


def params(tag):
    p = dict(json.load(open(PRED))['entries'][tag]['document']['params'])
    p.pop('family')
    return p


def test_no_partition_rebuilds_the_y3_worlds_exactly():
    for tag in ('y3_wall_n1_r1', 'y3_odour_n1_r1'):
        doc = json.load(open(PRED))['entries'][tag]['document']
        w = pw.make_partition_arena(0, 1, **params(tag))
        assert w.spec_hash() == doc['spec_hash'] == L.make('arena', **params(tag)).spec_hash()


def test_partition_is_symmetric_and_the_axes_are_wall_except_the_doorways():
    """The quadrant (not the registered orbit-phase label, whose boundaries run along diagonals) can change only
    through a doorway: every passable cell on the axes is a doorway cell."""
    w = pw.make_partition_arena(1, 4, **params('y3_wall_n1_r1'))
    assert 'quarter_turn' in w.latents and w.params['family'] == pw.FAMILY
    floor, _ = pw.partition_cells(1, 4)
    assert {pw.quarter(x) for x in floor} == floor and len(floor) == 18 * 18 - 4 * 18 + 4 + 8
    axis = {(r, c) for (r, c) in floor if r in pw.AXIS or c in pw.AXIS}
    door = {(r, c) for r in (4,) for c in pw.AXIS}
    doors = set(door)
    for _ in range(3):
        door = {pw.quarter(x) for x in door}
        doors |= door
    assert axis == doors and len(doors) == 8
    cells = {(int(r), int(c)) for c, r in w.pose[:, :2]}
    assert cells == floor
