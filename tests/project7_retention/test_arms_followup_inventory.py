"""arms_followup.inventory reads arm attributes from config values, never from folder names."""
import json

import pytest
import torch

from project7_retention.analysis.arms_followup import inventory as inv


def _run(root, exp, folder, seed, cfg, scale=1.0):
    d = root / exp / folder / f'seed_{seed}'
    d.mkdir(parents=True)
    base = dict(world='w', spec_hash='h', seed=seed, hidden=4, path_len=200, tbptt=None, room_weight=0.0, policy='random_walk',
                n_steps=10, batch_size=8, anchors=32, init='seed', config_hash=folder)
    (d / 'config.json').write_text(json.dumps(base | cfg))
    for name in ('ckpt_0.pt', 'ckpt_10.pt'):
        torch.save({'model': {'a': torch.full((2,), scale)}}, d / name)
    return d


def test_arm_from_config_not_folder(tmp_path):
    _run(tmp_path, 'M1', 'misleading_w999', 20, dict(tbptt=50))
    _run(tmp_path, 'M3', 'x', 20, dict(room_weight=0.1, report={'n_classes': 2}))
    rows = inv.build(str(tmp_path))
    a = {r['experiment']: r for r in rows}
    assert a['M1']['arm'] == 'path200_window50' and a['M1']['mean_reach'] == 23.9
    assert a['M3']['arm'] == 'aux_w0.1' and a['M3']['loss_weight'] == 0.1 and a['M3']['has_report_head']


def test_unregistered_window_refused(tmp_path):
    _run(tmp_path, 'M1', 'x', 20, dict(tbptt=77))
    with pytest.raises(SystemExit):
        inv.build(str(tmp_path))


def test_equal_initial_weights_share_a_hash(tmp_path):
    _run(tmp_path, 'M7', 'a', 20, dict(hidden=4))
    _run(tmp_path, 'M7', 'b', 20, dict(hidden=4, room_weight=1.0))
    _run(tmp_path, 'M7', 'c', 21, dict(hidden=4), scale=2.0)
    rows = inv.build(str(tmp_path))
    assert len({r['ckpt_0_tensor_sha256'] for r in rows}) == 2


def test_count_check_fails_on_wrong_total(tmp_path):
    _run(tmp_path, 'N2', 'a', 0, dict(policy='rodent'))
    with pytest.raises(SystemExit):
        inv.main(['--runs-glob', str(tmp_path), '--out', str(tmp_path / 'out')])
