"""Limiting cases for the resolved-state compression setting."""
from collections import Counter

import pytest

from project5_symmetry.experiments.symmetry_compression import Config, evaluate, run_setting


def test_absent_context_payoff_merges_context_in_shared_correspondence():
    result = evaluate(Config(context_contrast=0.0, beta=0.1), 'shared')
    assert result['best']['labels'] == [0, 1, 0, 1]
    assert result['best']['loss'] == pytest.approx(0.0)
    assert result['best']['cost_bits'] == pytest.approx(1.0)
    assert result['best']['context_accuracy'] == pytest.approx(0.5)
    assert result['baselines']['constant']['loss'] == pytest.approx(1.0)


def test_context_required_zero_cost_limit_keeps_both_factors():
    result = evaluate(Config(context_contrast=1.0, beta=0.0), 'shared')
    assert result['best']['labels'] == [0, 1, 2, 3]
    assert result['best']['loss'] == pytest.approx(0.0)
    assert result['baselines']['local']['loss'] == pytest.approx(1.0)
    assert result['baselines']['constant']['loss'] == pytest.approx(2.0)


def test_context_permutation_changes_correspondence_with_matched_marginals():
    config = Config(context_contrast=0.0, beta=0.1)
    shared = evaluate(config, 'shared')
    permuted = evaluate(config, 'context_permuted')
    assert Counter(tuple(row['target']) for row in shared['process']) == Counter(
        tuple(row['target']) for row in permuted['process'])
    assert shared['baselines']['local']['loss'] == pytest.approx(0.0)
    assert permuted['baselines']['local']['loss'] == pytest.approx(1.0)
    assert permuted['baselines']['parity']['loss'] == pytest.approx(0.0)
    assert permuted['best']['labels'] == [0, 1, 1, 0]
    assert permuted['best']['objective'] == pytest.approx(shared['best']['objective'])


def test_code_constraint_and_raw_predictions_reproduce_loss():
    result = evaluate(Config(context_contrast=1.0, beta=0.0, max_codes=2), 'shared')
    assert result['best']['loss'] == pytest.approx(1.0)
    assert all(row['n_codes'] <= 2 for row in result['candidates'])
    for row in result['candidates']:
        recovered = sum(outcome['probability'] * sum(
            (target - prediction) ** 2
            for target, prediction in zip(outcome['target'], outcome['prediction']))
            for outcome in row['outcomes'])
        assert recovered == pytest.approx(row['loss'])


def test_complete_enumeration_and_existing_binary_reference_agree():
    report = run_setting(Config(context_contrast=0.25, beta=0.1, seed=7))
    assert len(report['conditions']['shared']['candidates']) == 15
    assert report['config']['seed'] == 7
    assert report['sampling'] == 'exact enumeration; seed is recorded but unused'
    reference = report['context_only_reference']
    assert reference[0]['loss'] == pytest.approx(
        report['conditions']['shared']['baselines']['local']['context_loss'])
    assert report == run_setting(Config(context_contrast=0.25, beta=0.1, seed=7))


@pytest.mark.parametrize('kwargs', [
    {'context_contrast': -1}, {'context_contrast': float('nan')},
    {'beta': -1}, {'beta': float('inf')}, {'max_codes': 0}, {'max_codes': 5},
])
def test_invalid_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs)
