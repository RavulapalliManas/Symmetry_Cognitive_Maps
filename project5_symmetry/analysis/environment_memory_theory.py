#!/usr/bin/env python3
"""Exact illustrative counterexample and framework diagram; no trained-network data.

Run from the repository root. All probability calculations enumerate the four
balanced outcomes of context C and independent noise N. Output is kept distinct
from empirical replots in replot_environment_memory.py.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path


def entropy(values: list[int]) -> float:
    return -sum((values.count(x) / len(values)) * math.log2(values.count(x) / len(values))
                for x in set(values))


def exact_example() -> dict:
    outcomes = list(itertools.product((0, 1), repeat=2))
    context = [c for c, _ in outcomes]
    noise = [n for _, n in outcomes]
    joint = [2 * c + n for c, n in outcomes]
    results = {
        'scope': 'Exact balanced two-context example; not trained RNN or animal data.',
        'assumptions': ['Initial cue reveals context; later sensory targets are constant.',
                        'Final action is rewarded iff it matches context.',
                        'Noise is independent of context; all four outcomes are equiprobable.'],
        'outcomes': [{'context': c, 'noise': n, 'probability': .25} for c, n in outcomes],
        'sensory_mse_blind': 0., 'sensory_mse_memory': 0.,
        'reward_blind': sum(c == 0 for c, _ in outcomes) / 4,
        'reward_memory': sum(c == c for c, _ in outcomes) / 4,
        'reward_noise_policy': sum(c == n for c, n in outcomes) / 4,
        'reward_target_mse_blind': sum((c - .5)**2 for c, _ in outcomes) / 4,
        'entropy_cue_bits': entropy(context), 'entropy_noise_bits': entropy(noise),
        'cue_context_information_bits': entropy(context),
        'noise_context_information_bits': entropy(context) + entropy(noise) - entropy(joint),
    }
    assert results['reward_blind'] == results['reward_noise_policy'] == .5
    assert results['reward_memory'] == results['cue_context_information_bits'] == 1.
    assert results['noise_context_information_bits'] == 0.
    assert results['reward_target_mse_blind'] == .25
    results['checks'] = 'All exact-enumeration assertions passed.'
    return results


def framework(out: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, ax = plt.subplots(figsize=(11.5, 5.1))
    ax.set(xlim=(0, 11.5), ylim=(0, 5.1)); ax.axis('off')
    boxes = [(.15, 3.05, 'Environment + inputs', 'Geometry, landmarks,\nheading and other senses'),
             (3.05, 3.05, 'Experienced history', 'What observations\nand actions expose'),
             (5.95, 3.05, 'Learned recurrent state', 'Prediction objective,\nconstraints and experience'),
             (8.85, 3.05, 'Readout + behavior', 'Which distinctions\nchange a choice')]
    for x, y, title, body in boxes:
        ax.add_patch(FancyBboxPatch((x, y), 2.5, 1.17, boxstyle='round,pad=0.08',
                                   facecolor='#eef3f7', edgecolor='#526779', lw=1.))
        ax.text(x+1.25, y+.88, title, ha='center', va='center', fontsize=10, weight='bold')
        ax.text(x+1.25, y+.40, body, ha='center', va='center', fontsize=9)
    for x in [2.7, 5.6, 8.5]:
        ax.add_patch(FancyArrowPatch((x, 3.63), (x+.25, 3.63), arrowstyle='-|>', mutation_scale=14,
                                    color='#34495e', lw=1.3))
    ax.add_patch(FancyArrowPatch((10.1, 3.), (4.3, 3.), connectionstyle='arc3,rad=-.35',
                                arrowstyle='-|>', mutation_scale=14, lw=1.4, color='#8c5418'))
    ax.text(7.2, 1.82, 'Policy changes the next evidence encountered', ha='center', color='#754816')
    ax.text(5.75, 4.8, 'Separate evidence, representation, access, and action',
            ha='center', va='center', fontsize=15, weight='bold')
    for x, title, detail in [(1.55, 'Available?', 'Exact observer / input controls'),
                              (4.35, 'Retained?', 'Held-out, lag-specific readouts'),
                              (7.15, 'Accessible?', 'Original versus replacement head'),
                              (9.95, 'Used?', 'Content-specific intervention')]:
        ax.text(x, 1.25, title, ha='center', fontsize=12, weight='bold', color='#1f4f73')
        ax.text(x, .78, detail, ha='center', fontsize=8.7)
    ax.text(5.75, .21, 'Intrinsic value changes sampling only when it enters action selection; sensory prediction alone is not a curiosity policy.',
            ha='center', fontsize=9)
    fig.subplots_adjust(left=.02, right=.98, bottom=.02, top=.98)
    for ext in ('pdf', 'png'):
        fig.savefig(out / f'00_framework.{ext}', dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    args = ap.parse_args(); root = args.root.resolve()
    figures = root / 'project5_symmetry/Report/images/environment_memory'
    output = root / 'outputs/environment_memory'; figures.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    result = exact_example()
    result['script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (output / 'theory_example.json').write_text(json.dumps(result, indent=2) + '\n')
    framework(figures)
    print(json.dumps({'checks': result['checks'], 'figure': str(figures / '00_framework.pdf'),
                      'results': str(output / 'theory_example.json')}))


if __name__ == '__main__':
    main()
