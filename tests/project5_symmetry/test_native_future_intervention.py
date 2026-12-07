"""Ground-truth tests for the frozen native-output assay. Run on AWS."""
import numpy as np
import pytest
import torch

from project5_symmetry.analysis import native_future_intervention as assay


def test_signed_preference_recovers_planted_effect_and_null():
    rng = np.random.default_rng(71)
    correct = rng.normal(size=(3, 7)).astype(np.float32)
    donor = correct + 2
    np.testing.assert_allclose(assay.signed_preference(correct, correct, donor), 4)
    np.testing.assert_allclose(assay.signed_preference(donor, correct, donor), -4)
    np.testing.assert_allclose(assay.signed_preference((correct + donor) / 2, correct, donor), 0, atol=1e-6)
    np.testing.assert_array_equal(assay.signed_preference(donor, correct, correct), 0)


def test_common_motion_gate_uses_complete_input_not_action_labels():
    from project5_symmetry.analysis.stage2_subspace import World
    actions = np.array([2, 2, 0, 3, 2, 1], dtype=int)
    for mode, expected in [('translation', True), ('rotation', False)]:
        world = World(mode)
        state = int(np.flatnonzero(world.room == 0)[0])
        query = assay.paired_future(world, state, int(world.twin[state]), actions)
        assert query['common_motion'] is expected
        np.testing.assert_array_equal(query['states_correct'][0], state)
        np.testing.assert_array_equal(query['targets_correct'], world.views[query['states_correct'][1:-1]])


def test_native_rollout_matches_existing_replica_and_labels_controls():
    from project5_symmetry.analysis.run_spectrum import model_from_checkpoint
    from project5_symmetry.analysis.stage2_subspace import Net
    from utils.Architectures import pRNN_th
    from utils.thetaRNN import LayerNormRNNCellEager
    torch.manual_seed(3)
    model = pRNN_th(obs_size=147, act_size=5, k=3, hidden_size=8,
                    cell=LayerNormRNNCellEager, trunc=10, neuralTimescale=2,
                    predOffset=0, hidden_init_sigma=.1)
    meta = dict(obs_size=147, k=3, hidden_size=8, trunc=10)
    net = Net(model_from_checkpoint(dict(meta=meta, model=model.state_dict()), torch.device('cpu')))
    h = torch.rand(1, 8)
    motion = torch.rand(1, 3, 5)
    target = torch.rand(1, 3, 147)
    with torch.no_grad():
        got = assay.rollout(net, h, motion, target, 'native_masked')
        torch.testing.assert_close(got, net.rollout(h, motion))
        teacher = assay.rollout(net, h, motion, target, 'teacher_forced_reconstruction')
        expected = net.model.outlayer(net.cell(torch.cat([target[:, 0], motion[:, 0]], -1) @ net.Wih.T, h))
        torch.testing.assert_close(teacher[:, 0], expected)
        feedback = assay.rollout(net, h, motion, target, 'prediction_feedback')
        assert feedback.shape == target.shape
    with pytest.raises(ValueError, match='mode'):
        assay.rollout(net, h, motion, target, 'teacher_forced_forecast')


def test_manifest_keeps_initialization_and_missing_registered_networks(tmp_path):
    manifest = [dict(id='initial', checkpoint='missing0.pt', stage='initial',
                     condition='baseline', seed=20, mode='translation'),
                dict(id='trained', checkpoint='missing1.pt', stage='final',
                     condition='baseline', seed=20, mode='translation')]
    rows = assay.inventory(manifest)
    assert len(rows) == 2
    assert [row['stage'] for row in rows] == ['initial', 'final']
    assert all(row['status'] == 'missing_checkpoint' for row in rows)
    with pytest.raises(ValueError, match='duplicate'):
        assay.inventory([manifest[0], manifest[0]])


def test_recent_input_window_gate_preserves_exclusion_denominator():
    from project5_symmetry.analysis.stage2_subspace import World
    world = World('translation')
    state = next(int(s) for s in np.flatnonzero(world.room == 0) if world.next[s, 2] == s)
    twin = int(world.twin[state])
    states = np.array([[state] * 5, [twin] * 5])
    actions = np.array([[3, 3, 3, 3], [2, 3, 3, 3]])
    assert world.next[twin, 2] == twin
    eligible = np.zeros((2, 4), bool)
    eligible[:, 2] = True  # isolate the matcher, not the observer's evidence gate
    bank = dict(states=states, actions=actions, eligible=eligible,
                motion=np.stack([world.act_enc(s, a) for s, a in zip(states, actions)]))
    assert assay.recent_identical_inputs(world, bank, 0, 2, 1, 2) == 2
    pairs, counts = assay.matched_pairs(world, bank, range(2), 1, min_window=2)
    assert len(pairs) == counts['matched_pairs'] == 2
    pairs, counts = assay.matched_pairs(world, bank, range(2), 1, min_window=3)
    assert not pairs
    assert counts['no_donor_with_matching_recent_window'] == 2
    assert counts['anchors_total'] == 8


def test_candidate_and_random_controls_match_displacement_without_hiding_hybrids():
    hidden = torch.tensor([[1., 2., 3.]])
    donor = torch.tensor([[4., 8., 9.]])
    basis = torch.tensor([[1.], [0.], [0.]])
    states = assay.substitutions(hidden, donor, hidden + 1, basis, np.random.default_rng(19))
    torch.testing.assert_close(states['whole_twin'], donor)
    candidate = states['candidate_twin'] - hidden
    random = states['random_displacement_matched'] - hidden
    torch.testing.assert_close(candidate.norm(), random.norm())
    torch.testing.assert_close(random @ basis, torch.zeros(1, 1))
    torch.testing.assert_close((states['whole_twin_displacement_matched'] - hidden).norm(), candidate.norm())


def test_bank_only_stratification_balances_available_rooms_and_preserves_counts():
    from project5_symmetry.analysis.stage2_subspace import World
    world = World('translation')
    state = int(np.flatnonzero(world.room == 0)[0])
    twin = int(world.twin[state])
    # Stationary futures are an exact equal-target control in the real arena.
    bank = dict(states=np.array([[state] * 7, [twin] * 7]), actions=np.full((2, 6), 3))
    pairs = [(0, 0, 1, 0, None), (0, 1, 1, 1, None),
             (1, 0, 0, 0, None), (1, 1, 0, 1, None)]
    selected, counts = assay.stratified_pairs(world, bank, pairs, k=3, limit=2)
    assert [pair[0] for pair in selected] == [0, 1]
    assert sum(row['available'] for row in counts.values()) == 4
    assert counts['room0/different']['available'] == 0
    assert counts['room1/different']['available'] == 0
    assert counts['room0/equal']['selected'] == counts['room1/equal']['selected'] == 1


def test_legacy_imports_bank_and_analysis_preserve_caller_grad_state(tmp_path):
    from types import SimpleNamespace
    from utils.Architectures import pRNN_th
    from utils.thetaRNN import LayerNormRNNCellEager
    from project5_symmetry.analysis.stage2_subspace import World
    # This must hold after this module imported both legacy analysis dependencies.
    assert torch.is_grad_enabled()
    world = World('translation')
    args = SimpleNamespace(bank_seed=43, n_paths=4, steps=12, min_history=1,
                           n_fit=2, max_pairs=2, min_match_window=1, max_mem_mib=128, out=tmp_path)
    bank = assay.make_bank(world, args)
    assert torch.is_grad_enabled()
    with torch.no_grad():
        assay.make_bank(world, args)
        assert not torch.is_grad_enabled()
    meta = dict(obs_size=147, k=3, hidden_size=8, trunc=10, seed=7, mode='translation')
    torch.manual_seed(7)
    model = pRNN_th(obs_size=147, act_size=5, k=3, hidden_size=8,
                    cell=LayerNormRNNCellEager, trunc=10, neuralTimescale=2,
                    predOffset=0, hidden_init_sigma=.1)
    checkpoint = tmp_path / 'initial.pt'
    torch.save(dict(meta=meta, model=model.state_dict(), step=0), checkpoint)
    row = dict(id='grad_regression', checkpoint=str(checkpoint), condition='test',
               seed=7, mode='translation', stage='initial')
    assay.analyze_network(row, world, bank, args)
    assert torch.is_grad_enabled()
    parameter = torch.ones(1, requires_grad=True)
    parameter.square().sum().backward()
    torch.testing.assert_close(parameter.grad, torch.tensor([2.]))
