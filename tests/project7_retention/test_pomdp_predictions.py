"""The prediction file: frozen once, and an edit after the freeze is detected."""
from __future__ import annotations

import json

import pytest

from project7_retention.analysis import pomdp_predictions as pp


def _inputs(tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'
    a.mkdir(), b.mkdir()
    (a / 'rooms.json').write_text(json.dumps(dict(spec_hash='h1', summaries=dict(side=dict(bound=0.7)))))
    (b / 'arena.json').write_text(json.dumps(dict(spec_hash='h2', summaries=dict(heading=dict(bound=1.0)))))
    return a, b


def test_freeze_writes_every_input_and_verifies(tmp_path):
    a, b = _inputs(tmp_path)
    path = pp.freeze('deciding_run', [a, b], tmp_path / 'predictions')
    doc = json.loads(path.read_text())
    assert sorted(doc['entries']) == ['arena', 'rooms']
    assert doc['entries']['rooms']['document']['summaries']['side']['bound'] == 0.7
    assert pp.verify(path) and pp.main(['--verify', str(path)]) == 0


def test_a_second_freeze_does_not_overwrite(tmp_path):
    a, b = _inputs(tmp_path)
    pp.freeze('deciding_run', [a], tmp_path / 'predictions')
    with pytest.raises(FileExistsError):
        pp.freeze('deciding_run', [a, b], tmp_path / 'predictions')


def test_an_edited_prediction_fails_the_check(tmp_path):
    a, _ = _inputs(tmp_path)
    path = pp.freeze('deciding_run', [a], tmp_path / 'predictions')
    doc = json.loads(path.read_text())
    doc['entries']['rooms']['document']['summaries']['side']['bound'] = 0.9
    path.write_text(json.dumps(doc))
    assert not pp.verify(path) and pp.main(['--verify', str(path)]) == 1


def test_one_tag_in_two_folders_is_an_error(tmp_path):
    a, b = _inputs(tmp_path)
    (b / 'rooms.json').write_text('{}')
    with pytest.raises(ValueError, match='occurs twice'):
        pp.collect([a, b])
