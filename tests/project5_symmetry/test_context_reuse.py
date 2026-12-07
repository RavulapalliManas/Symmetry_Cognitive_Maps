"""Boundary checks for paired context-dependent transfer, not circuit learning."""
import copy

import numpy as np
import pytest

from project5_symmetry.experiments import context_reuse as cr


@pytest.fixture
def paired():
    return cr.prepare(n_train=4, n_test=3, steps=12, seed=7)


def test_task_cue_is_explicit_and_crossed_with_room(paired):
    obs, act = cr.agent_inputs(paired)
    assert obs.shape[-1] == 149
    assert act.shape[-1] == 5
    assert np.all(obs[:, 1:, -2:] == 0)
    assert np.all(obs[:, 0, -2:].sum(axis=1) == 1)
    for path in np.unique(paired['path_id']):
        ids = np.flatnonzero(paired['path_id'] == path)
        assert set(zip(paired['room'][ids], paired['context'][ids])) == {
            (0, 0), (0, 1), (1, 0), (1, 1)}
    changed = copy.deepcopy(paired)
    changed['room'] = 1 - changed['room']
    changed['context'] = 1 - changed['context']
    for original, relabelled in zip(cr.agent_inputs(paired), cr.agent_inputs(changed)):
        np.testing.assert_array_equal(original, relabelled)
    for name, code in cr.oracle_codes(paired).items():
        np.testing.assert_array_equal(code, cr.oracle_codes(changed)[name])


def test_task_comparisons_have_identical_paths_and_sensory_histories(paired):
    for path in np.unique(paired['path_id']):
        ids = np.flatnonzero(paired['path_id'] == path)
        for key in ('act_enc', 'local_rc', 'heading'):
            for i in ids[1:]:
                np.testing.assert_array_equal(paired[key][ids[0]], paired[key][i])
        for i in ids[1:]:
            np.testing.assert_array_equal(paired['obs'][ids[0], :, :147], paired['obs'][i, :, :147])


def test_transfer_holds_out_complete_paths_and_room(paired):
    masks = cr.split_masks(paired)
    train_paths = set(paired['path_id'][masks['train']])
    assert np.all(paired['room'][masks['train']] == 0)
    assert np.all(paired['room'][masks['transfer']] == 1)
    for split in ('within', 'transfer'):
        assert train_paths.isdisjoint(paired['path_id'][masks[split]])
        assert masks[split].sum() == 2 * 3
    assert not np.any(masks['train'] & masks['transfer'])


def test_shared_code_transfers_but_conflict_needs_retained_cue(paired):
    rows = cr.evaluate(paired, cr.oracle_codes(paired), alpha=1e-8)
    scores = {(r['code'], r['task']): r for r in rows if r['split'] == 'transfer'}
    assert scores['context_blind', 'shared']['mse'] < 1e-10
    assert scores['retained_context_oracle', 'conflict']['mse'] < 1e-10
    blind = scores['context_blind', 'conflict']
    assert blind['mse'] > 0
    assert blind['mse'] == pytest.approx(blind['train_mean_mse'])


def test_readout_fit_does_not_use_test_targets(paired):
    codes = cr.oracle_codes(paired)
    targets = cr.target_values(paired)
    changed = targets.copy()
    changed[cr.split_masks(paired)['transfer']] += 100
    raw, changed_raw = [], []
    cr.evaluate(paired, codes, targets=targets, raw_rows=raw)
    cr.evaluate(paired, codes, targets=changed, raw_rows=changed_raw)
    np.testing.assert_array_equal([r['prediction'] for r in raw],
                                  [r['prediction'] for r in changed_raw])


def test_representation_alignment_rejects_reordered_episodes(paired, tmp_path):
    path = tmp_path / 'hidden.npz'
    hidden = cr.oracle_codes(paired)['context_blind']
    np.savez_compressed(path, hidden=hidden, episode_id=paired['episode_id'][::-1])
    with pytest.raises(ValueError, match='episode_id'):
        cr.load_representation(path, paired, max_mem_mb=64)


def test_resource_cap_applies_before_generation():
    with pytest.raises(ValueError, match='memory'):
        cr.prepare(n_train=10_000, n_test=10_000, steps=200, max_mem_mb=1)
