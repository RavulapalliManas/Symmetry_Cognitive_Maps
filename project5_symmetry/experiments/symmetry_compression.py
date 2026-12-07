"""Exact resolved-state compression with shared or context-permuted targets.

The encoder sees (context C, local state X), both balanced binary variables.
Action A is balanced, independent, and known to the decoder. X' = X xor A.
The target is (2*X'-1, contrast*(2*C-1)). The matched control flips the
first target in context 1. This changes correspondence while preserving target
marginals; it does not remove intrinsic structure under a change of coordinates.

Minimize expected summed squared error + beta*H(Z), with at most max_codes
deterministic encoder outputs. Enumerate every partition of the four input
symbols. This is not a partial-observation maze, a recurrent learner, a general
stochastic rate-distortion solution, or a model of biological energy constraints.

Memory: 4 states x 2 actions x 2 targets x 8 bytes = 128 bytes of numeric
target payload. At most 4**4 assignments and 15 retained partitions, each with
8 raw outcomes. Standard-library implementation; intended job cap 256 MiB.
No training, checkpoint loading, sampling, or dataset storage is required.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import itertools
import json
import math
from pathlib import Path

from project5_symmetry.analysis.predictive_benchmark import frontier


@dataclass(frozen=True)
class Config:
    context_contrast: float = 1.0
    beta: float = 0.1
    max_codes: int = 4
    seed: int = 0

    def __post_init__(self):
        if not math.isfinite(self.context_contrast) or not 0 <= self.context_contrast <= 1:
            raise ValueError('context_contrast must be finite and in [0, 1]')
        if not math.isfinite(self.beta) or self.beta < 0:
            raise ValueError('beta must be finite and nonnegative')
        if type(self.max_codes) is not int or not 1 <= self.max_codes <= 4:
            raise ValueError('max_codes must be an integer in [1, 4]')


def evaluate(config: Config, correspondence: str) -> dict:
    """Return exhaustive deterministic references for one target correspondence."""
    if correspondence not in ('shared', 'context_permuted'):
        raise ValueError('correspondence must be shared or context_permuted')
    symbols = list(itertools.product(range(2), repeat=2))
    process = []
    for symbol, (context, local) in enumerate(symbols):
        for action in range(2):
            next_local = local ^ action
            target_local = next_local ^ (context if correspondence == 'context_permuted' else 0)
            process.append(dict(symbol=symbol, context=context, local=local,
                                action=action, next_local=next_local, probability=1 / 8,
                                target=[2 * target_local - 1,
                                        config.context_contrast * (2 * context - 1)]))

    def score(labels):
        # The input prior is uniform and action independent. Each group mean is
        # therefore the Bayes predictor for squared error, conditional on (Z,A).
        predictions = {}
        for label in set(labels):
            for action in range(2):
                targets = [row['target'] for row in process
                           if labels[row['symbol']] == label and row['action'] == action]
                predictions[label, action] = [sum(t[k] for t in targets) / len(targets)
                                              for k in range(2)]
        outcomes = []
        for row in process:
            prediction = predictions[labels[row['symbol']], row['action']]
            errors = [(t - p) ** 2 for t, p in zip(row['target'], prediction)]
            outcomes.append(dict(**row, code=labels[row['symbol']], prediction=prediction,
                                 local_squared_error=errors[0], context_squared_error=errors[1]))
        masses = [labels.count(label) / len(symbols) for label in set(labels)]
        cost = -sum(mass * math.log2(mass) for mass in masses)
        local_loss = sum(row['probability'] * row['local_squared_error'] for row in outcomes)
        context_loss = sum(row['probability'] * row['context_squared_error'] for row in outcomes)
        context_accuracy = sum(max(sum(labels[i] == label and symbols[i][0] == context
                                       for i in range(len(symbols))) for context in range(2))
                               for label in set(labels)) / len(symbols)
        return dict(labels=list(labels), n_codes=len(masses), cost_bits=cost,
                    local_loss=local_loss, context_loss=context_loss,
                    loss=local_loss + context_loss,
                    objective=local_loss + context_loss + config.beta * cost,
                    context_accuracy=context_accuracy, outcomes=outcomes)

    candidates = []
    for labels in itertools.product(range(4), repeat=4):
        # Restricted-growth labels count each partition once, independent of code names.
        if labels[0] != 0 or any(labels[i] > 1 + max(labels[:i]) for i in range(1, 4)):
            continue
        if len(set(labels)) <= config.max_codes:
            candidates.append(score(labels))
    best = min(candidates, key=lambda row: (row['objective'], row['cost_bits'], row['labels']))
    baselines = {name: score(labels) for name, labels in {
        'constant': (0, 0, 0, 0), 'local': (0, 1, 0, 1),
        'context': (0, 0, 1, 1), 'parity': (0, 1, 1, 0), 'full': (0, 1, 2, 3),
    }.items()}
    for baseline in baselines.values():
        baseline['feasible'] = baseline['n_codes'] <= config.max_codes
    return dict(correspondence=correspondence, process=process, candidates=candidates,
                baselines=baselines, best=best,
                tied_best_labels=[row['labels'] for row in candidates
                                  if abs(row['objective'] - best['objective']) <= 1e-12])


def run_setting(config: Config) -> dict:
    """Build a paired reference report without fitting or simulating a learner."""
    return dict(
        protocol='symmetry_compression_resolved_binary_v1', config=asdict(config),
        question='When does predictive payoff justify keeping context alongside local structure?',
        objective='E[sum_k (Y_k - E[Y_k|Z,A])**2] + beta*H(Z), entropy in bits',
        constraint='Z is a deterministic partition of (C,X), with at most max_codes outputs',
        inputs='Encoder receives resolved (C,X); decoder receives (Z,A); A is independent uniform',
        sampling='exact enumeration; seed is recorded but unused',
        resource_limits=dict(states=4, actions=2, targets=2, assignment_bound=4**4,
                             max_codes=config.max_codes, intended_memory_cap_mib=256),
        predictions=[
            'Without context payoff, the shared condition can merge matched local states across contexts.',
            'With nonzero context payoff, zero prediction error requires retaining both factors.',
            'An invertible context permutation changes encoder labels but leaves the optimal objective invariant.',
        ],
        falsifier='Any failed limiting-case test, or unequal optimum objectives across matched correspondences.',
        scope='Exact for this deterministic finite encoder family; no trained-model or maze optimality claim.',
        limitation='Entropy cost alone cannot select biological factorization or penalize an invertible coordinate change.',
        sources=[
            dict(url='https://arxiv.org/abs/2210.01768',
                 role='Motivates factorization under nonnegativity and energy constraints; those constraints are absent here.'),
            dict(url='https://arxiv.org/abs/1412.2859',
                 role='Motivates predictive compression; this setting assumes resolved finite states instead of inferring causal states.'),
        ],
        # Reuse the existing exact binary endpoint rather than derive another
        # one-channel frontier. Its 0/contrast target has the same variance as +/- contrast/2.
        context_only_reference=frontier(1.0, 0.0, 2 * config.context_contrast, 0.0),
        conditions={name: evaluate(config, name) for name in ('shared', 'context_permuted')},
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--context-contrast', type=float, default=1.0)
    parser.add_argument('--beta', type=float, default=0.1)
    parser.add_argument('--max-codes', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    config = Config(args.context_contrast, args.beta, args.max_codes, args.seed)
    report = run_setting(config)
    with args.out.open('x') as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(output=str(args.out), protocol=report['protocol'],
                          candidates={name: len(row['candidates'])
                                      for name, row in report['conditions'].items()})))


if __name__ == '__main__':
    main()
