"""Decoder coverage and room ambiguity are prerequisites for replay interpretation."""
import json
from types import SimpleNamespace
import numpy as np
import pytest

from project5_symmetry.analysis.context_replay_decode import (
    candidate_local, coverage_report, cue_clamped_rollout, expand_candidates,
    fit_decoder, interpretation_status, run, split_paths,
)


def _data():
    npaths, steps = 8, 3
    paths = np.repeat(np.arange(npaths), 4)
    room = np.tile([0, 0, 1, 1], npaths)
    cue = np.tile([0, 1, 0, 1], npaths)
    local = np.zeros((len(paths), steps, 2), dtype=int)
    local[:, :, 1] = np.arange(steps) % 2
    heading = np.zeros((len(paths), steps), dtype=int)
    obs = np.zeros((len(paths), steps, 149))
    obs[np.arange(len(paths)), 0, 147 + cue] = 1
    data = dict(path_id=paths, room=room, is_train_path=paths < 2,
                episode_id=np.arange(len(paths)), local_rc=local, heading=heading, obs=obs)
    hidden = np.concatenate([local, np.eye(4)[heading],
                             np.broadcast_to(cue[:, None, None], (len(paths), steps, 1))], -1)
    return data, hidden.astype(float)


def test_whole_path_splits_are_disjoint_and_fit_uses_room_a():
    data, _ = _data()
    split = split_paths(data, seed=9)
    sets = [set(data['path_id'][split[k]]) for k in ('train', 'calibration', 'test')]
    assert not sets[0] & sets[1] and not sets[0] & sets[2] and not sets[1] & sets[2]
    assert np.all(data['room'][split['train']] == 0)
    assert np.all(data['room'][split['calibration']] == 0)
    assert np.all(data['room'][split['test']] == 0)


def test_train_only_fit_separates_states_and_preserves_room_ambiguity():
    data, hidden = _data()
    states = np.array([[0, 0, 0], [0, 1, 0]])
    split = split_paths(data)
    decoder = fit_decoder(data, hidden, split, states, alpha=1e-9)
    candidates = candidate_local(decoder, hidden[0, 1:])
    assert candidates == [[1], [0]]
    physical = {0: ['a0', 'b0'], 1: ['a1', 'b1']}
    assert expand_candidates(candidates, physical) == [['a1', 'b1'], ['a0', 'b0']]
    changed = hidden.copy()
    changed[split['test']] += 999
    second = fit_decoder(data, changed, split, states, alpha=1e-9)
    np.testing.assert_array_equal(decoder['ridge'].coef_, second['ridge'].coef_)
    assert decoder['radius'] == second['radius']


def test_ambiguous_or_out_of_support_output_uses_conservative_candidates():
    data, hidden = _data()
    hidden[:] = 0
    decoder = fit_decoder(data, hidden, split_paths(data), np.array([[0, 0, 0], [0, 1, 0]]))
    assert candidate_local(decoder, hidden[0, 1:]) == [[0, 1], [0, 1]]
    assert expand_candidates([[0, 1]], {0: ['a0', 'b0'], 1: ['a1', 'b1']}) == [
        ['a0', 'a1', 'b0', 'b1']]


def test_coverage_records_exclusions_and_withholds_interpretation():
    report = coverage_report([[[0], [0]], [[1], [1]]], [[0, 1], [1, 1]])
    assert report['n_points'] == 4 and report['n_covered_points'] == 3
    assert report['n_paths'] == 2 and report['n_covered_paths'] == 1
    assert interpretation_status(report) == 'withheld_candidate_coverage_failure'


def test_room_oracle_label_permutation_does_not_enter_the_decoder_targets():
    data, hidden = _data()
    split = split_paths(data)
    states = np.array([[0, 0, 0], [0, 1, 0]])
    first = fit_decoder(data, hidden, split, states)
    data['room'] = 1 - data['room']
    second = fit_decoder(data, hidden, split, states)
    np.testing.assert_array_equal(first['ridge'].coef_, second['ridge'].coef_)


def test_cue_clamp_preserves_existing_core_recurrence_for_supplied_views():
    import torch
    from project5_symmetry.analysis.run_replay import manual_rollout
    from utils.Architectures import pRNN_th
    from utils.thetaRNN import LayerNormRNNCellEager

    torch.manual_seed(3)
    core = pRNN_th(obs_size=149, act_size=5, k=1, hidden_size=8,
                   cell=LayerNormRNNCellEager, dropp=0, trunc=4,
                   neuralTimescale=2, predOffset=0, hidden_init_sigma=.1).eval()
    h0 = torch.zeros(8)
    acts = torch.zeros(3, 5)
    acts[:, 1] = 1
    views = torch.rand(3, 149)
    expected_views = views.clone()
    expected_views[:, 147:] = 0
    result = cue_clamped_rollout(core, h0, acts, supplied_views=views)
    assert torch.equal(result['hidden'], manual_rollout(core, expected_views, acts, h0))
    assert torch.count_nonzero(result['inputs'][:, 147:]) == 0
    assert torch.count_nonzero(views[:, 147:]) > 0
    predicted = cue_clamped_rollout(core, h0, acts)
    assert torch.count_nonzero(predicted['inputs'][:, 147:]) == 0
    assert predicted['mode'] == 'predictive_pixel_feedback_cue_clamped'


def test_runner_preserves_heldout_anchor_and_baseline_candidates(tmp_path):
    import torch
    from project5_symmetry.experiments.context_reuse import prepare
    from utils.Architectures import pRNN_th
    from utils.thetaRNN import LayerNormRNNCellEager

    data = prepare(n_train=2, n_test=4, steps=5, seed=2)
    cue = data['obs'][:, 0, 148] - data['obs'][:, 0, 147]
    hidden = np.concatenate([data['local_rc'] / 5., np.eye(4)[data['heading']],
                             np.broadcast_to(cue[:, None, None], (*data['heading'].shape, 1))], -1)
    torch.manual_seed(1)
    core = pRNN_th(obs_size=149, act_size=5, k=1, hidden_size=7,
                   cell=LayerNormRNNCellEager, dropp=0, trunc=5,
                   neuralTimescale=2, predOffset=0, hidden_init_sigma=.1).eval()
    destination = tmp_path / 'result'
    summary = run(data, hidden, SimpleNamespace(core=core), destination,
                  n_replays=1, replay_steps=3, alpha=1e-8)
    rows = [json.loads(line) for line in (destination / 'replay_rows.jsonl').read_text().splitlines()]
    assert {row['condition'] for row in rows} == {'wake', 'shuffled_wake', 'offline', 'no_signal'}
    assert all(row['path_id'] in summary['decoder']['test_path_ids'] for row in rows)
    assert all(len(row['queries']) == 2 for row in rows)
    assert all(len(row['candidate_local_ids']) == 3 for row in rows)
    baseline = next(row for row in rows if row['condition'] == 'no_signal')
    assert all(len(candidate) == 288 for candidate in baseline['candidate_physical_nodes'])
    assert baseline['outcome']['full_graph']['status'] != 'impossible'
    assert summary['physical_room_decodable'] is False
