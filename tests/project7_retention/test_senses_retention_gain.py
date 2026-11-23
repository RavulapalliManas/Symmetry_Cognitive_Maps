"""Tests of the gain-aware arm E scorer (senses_retention_gain.py). They need the V3y r2 bridge (cpu-angad) and are
skipped elsewhere. Planted case: the registered gain on y3_wall_n1_r1; the code-of-record input check rejects the
gained encoding and the gain-aware check accepts it. Recorded case: the checks on the trainer's arm E config give the
trainer's recorded variances exactly."""
import difflib
import json
import os
from pathlib import Path

import numpy as np
import pytest

BR = Path(os.environ.get('V3Y_BRIDGE', '~/symm/scratch/trees/V3y/project7_retention/training/bridge.py')).expanduser()
CHECKS = Path('~/symm/results/project7/y3arms_20261121/checks').expanduser()
ENTRIES = 'project7_retention/predictions/Y3_loss_arms_E_entries.json'
pytestmark = pytest.mark.skipif(not BR.exists() or not Path(ENTRIES).exists(), reason='needs the V3y bridge and the arm E entries')


def test_collect_gain_differs_from_the_code_of_record_only_in_the_check():
    import inspect
    from project7_retention.analysis import senses_retention_gain as g
    old = inspect.getsource(g.sr.collect).splitlines()
    new = g.COLLECT_GAIN_SOURCE.splitlines()
    changed = [(a, b) for a, b in zip(old, new) if a != b]
    assert len(old) == len(new) and len(changed) == 2
    assert changed[0][1].startswith('def collect_gain(') and g.CHECK_NEW in changed[1][1]


def test_planted_gain_record_check_rejects_and_gain_check_accepts():
    from project7_retention.analysis import senses_retention_gain as g
    sr = g.sr
    tw, w, lat, _ = sr.world_of('Y3', 'y3_wall_n1_r1', ENTRIES)
    assert {c.name: c.gain for c in g.bridge.layout(tw).obs if c.gain != 1.0} == {'wall': g.GAINS['n1_r1']}
    core = sr.untrained(tw, 20)
    arr, H = g.collect_gain(tw, w, lat, 'Y3', {20: core}, n_paths=100)
    assert len(arr['label']) > 0 and H[20].shape[1] == 500
    with pytest.raises(SystemExit):
        sr.collect(tw, w, lat, 'Y3', {20: core}, n_paths=100)


def test_arm_e_config_checks_pass_and_equal_the_trainer_record():
    from project7_retention.analysis import senses_retention_gain as g
    cfg = json.load(open(CHECKS / 'armE_wall_n1_r1_s20_config.json'))
    rec = json.load(open(CHECKS / 'r2_gain_check_result.json'))
    tw, _, _, _ = g.sr.world_of('Y3', 'y3_wall_n1_r1', ENTRIES)
    r = g.check(tw, 'y3_wall_n1_r1', cfg)
    assert r['PASS'] and r['a_gain'] and r['b_layout_equals_recorded'] and r['spec_hash_equal'] and r['c_variance']
    assert r['elementwise_equal_float32']
    assert np.array_equal(r['wall_var_gained'], rec['wall_var_gained'])
    assert np.array_equal(r['wall_var_ungained'], rec['wall_var_ungained'])
    assert abs(r['rel_err_float64_g2'] - rec['wall_rel_err_max']) < 1e-15
