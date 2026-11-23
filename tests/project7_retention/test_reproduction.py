"""X0.1 regression tests: every reproduced Part 2.2 result stays reproduced.

One test per entry that passed X0.1 (the list is `project7_retention/reproduction/reproduced.json`,
written once by `compare.py --write-reproduced` from the X0.1 table). Each test reads the stored
analysis outputs again, through the same code as the X0.1 table (`compare.Outputs`), and checks:
  1. the per-seed values equal the values recorded at X0.1 (relative 1e-9), so a change in an
     analysis script or its inputs is detected;
  2. the frozen acceptance rule against the published value still passes (the prediction file's
     content hash is checked first).
The stored outputs live on cpu-angad (default ~/symm/results/project7/X0.1_20261119; override with
X01_RES). Where they are absent, every test skips.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
LIST = REPO / 'project7_retention' / 'reproduction' / 'reproduced.json'
PRED = REPO / 'project7_retention' / 'predictions'
RES = Path(os.environ.get('X01_RES', Path.home() / 'symm/results/project7/X0.1_20261119'))

ENTRIES = json.loads(LIST.read_text())['entries'] if LIST.exists() else []


@pytest.mark.skipif(not ENTRIES, reason='no X0.1 reproduced list in this copy')
@pytest.mark.parametrize('item', ENTRIES, ids=[f"{e['result']}:{e['entry']}" for e in ENTRIES])
def test_reproduced_result_still_holds(item):
    if not (RES / 'out').exists():
        pytest.skip(f'stored X0.1 outputs are not on this machine ({RES})')
    from project7_retention.analysis.pomdp_predictions import verify
    from project7_retention.reproduction.compare import Outputs, verdict
    pf = PRED / f"X0.1_{item['result']}.json"
    assert verify(pf)
    pub = json.loads(pf.read_text())['entries']['published']['document']['entries'][item['entry']]
    now = Outputs(RES).get(item['result'], item['entry'])
    if now is None:
        pytest.skip(f"outputs for {item['entry']} are not on this machine")
    if isinstance(now, dict):
        now = {str(k): v for k, v in now.items()}
        assert set(now) == set(item['values'])
        for s, v in item['values'].items():
            assert now[s] == pytest.approx(v, rel=1e-9, abs=1e-12)
        now = {int(k): v for k, v in now.items()}
    else:
        assert now == pytest.approx(item['values'], rel=1e-9, abs=1e-12)
    assert verdict(pub['rule'], pub, now) == 'PASS'
    assert np.isfinite(list(now.values()) if isinstance(now, dict) else now).all()
