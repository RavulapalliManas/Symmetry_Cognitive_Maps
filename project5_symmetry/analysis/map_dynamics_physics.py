#!/usr/bin/env python3
"""Exact linear counterexamples for the map-dynamics research report.

These are constructed systems, not fits to trained networks or animal data.
Run from any directory; all paths default to the repository artifact owners.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def spectral_radius(matrix: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


def calculations(horizon: int = 40) -> tuple[dict, dict]:
    times = np.arange(horizon + 1)
    decay = .8
    cue = np.array([0., 1.])
    readout = np.array([1., 0.])
    gains = (0., 2.)
    impulse, singular, exact_errors = {}, {}, {}
    for gain in gains:
        matrix = np.array([[decay, gain], [0., decay]])
        powers = np.stack([np.linalg.matrix_power(matrix, int(t)) for t in times])
        analytic = np.stack([np.eye(2) if t == 0 else
                             np.array([[decay**t, t * gain * decay**(t-1)],
                                       [0., decay**t]]) for t in times])
        assert np.allclose(powers, analytic, rtol=1e-12, atol=1e-12)
        assert np.isclose(spectral_radius(matrix), decay)
        key = str(gain)
        impulse[key] = (powers @ cue @ readout).tolist()
        singular[key] = [float(np.linalg.svd(power, compute_uv=False)[0]) for power in powers]
        exact_errors[key] = float(np.max(np.abs(powers - analytic)))

    # Nilpotent matrices can have an unstable product: input order matters.
    first = np.array([[0., 2.], [0., 0.]])
    second = np.array([[0., 0.], [2., 0.]])
    states = [cue]
    for step in range(12):
        states.append((first if step % 2 == 0 else second) @ states[-1])
    switching_norm = np.linalg.norm(np.stack(states), axis=1)
    assert spectral_radius(first) == spectral_radius(second) == 0.
    assert np.allclose(second @ first, np.diag([0., 4.]))
    assert np.allclose(switching_norm, 2.**np.arange(13))

    # A conditional neural Jacobian is held fixed while feedback changes.
    feedback = np.linspace(0., 1.2, 241)
    radii = np.array([spectral_radius(np.array([[.8, .1], [k, .6]])) for k in feedback])
    threshold = (1. - .8) * (1. - .6) / .1
    assert np.isclose(threshold, .8)
    assert np.isclose(spectral_radius(np.array([[.8, .1], [threshold, .6]])), 1.)
    assert radii[0] < 1. < radii[-1]
    # Equal occupancy does not identify transitions or stationary currents.
    forward = np.zeros((4, 4))
    for state in range(4):
        forward[state, state] = .2
        forward[state, (state + 1) % 4] = .7
        forward[state, (state - 1) % 4] = .1
    reverse = forward.T
    stationary = np.full(4, .25)
    currents = []
    for kernel in (forward, reverse):
        assert np.allclose(kernel.sum(axis=1), 1.)
        assert np.allclose(stationary @ kernel, stationary)
        flux = stationary[:, None] * kernel
        currents.append(flux - flux.T)
    assert np.allclose(currents[0], -currents[1])
    assert np.isclose(currents[0][0, 1], .15)
    summary = {
        'scope': 'Exact constructed linear systems; no fitted RNN, animal, or new training evidence.',
        'nonnormal': {
            'matrix': '[[0.8, gain], [0, 0.8]]',
            'cue': cue.tolist(), 'decision_readout': readout.tolist(),
            'spectral_radius_all_gains': decay,
            'gain_2_peak_readout': float(max(impulse['2.0'])),
            'gain_2_peak_readout_steps': [int(t) for t, value in zip(times, impulse['2.0'])
                                          if np.isclose(value, max(impulse['2.0']))],
            'gain_2_peak_singular_gain': float(max(singular['2.0'])),
            'analytic_power_max_errors': exact_errors,
            'limitation': 'Transient amplification is not indefinite memory; noise can also amplify.'},
        'switching': {
            'matrices': [first.tolist(), second.tolist()], 'individual_spectral_radii': [0., 0.],
            'two_step_product': (second @ first).tolist(), 'two_step_spectral_radius': 4.,
            'limitation': 'This is an intentionally unstable linear counterexample, not a claim of RNN instability.'},
        'closed_loop': {
            'matrix': '[[0.8, 0.1], [feedback, 0.6]]', 'conditional_neural_derivative': .8,
            'stability_crossing_feedback': threshold,
            'radii_at_feedback_0_06_08_12': {
                str(k): spectral_radius(np.array([[.8, .1], [k, .6]])) for k in (0., .6, .8, 1.2)},
            'limitation': 'Two coupled scalar states; no biological or energetic interpretation is inferred.'},
        'density_vs_current': {
            'forward_kernel': forward.tolist(), 'reverse_kernel': reverse.tolist(),
            'stationary_distribution_both': stationary.tolist(),
            'forward_current': currents[0].tolist(), 'reverse_current': currents[1].tolist(),
            'directional_current_per_edge': .15,
            'limitation': 'A constructed Markov example; no offline replay or biological dissipation is measured.'},
        'checks': 'Analytic matrix powers, nilpotent spectra/product, switching trajectory, feedback threshold, stationary occupancy, and opposite currents passed.'}
    arrays = {'times': times, 'impulse': impulse, 'singular': singular,
              'switching_times': np.arange(13), 'switching_norm': switching_norm,
              'feedback': feedback, 'radii': radii, 'stationary': stationary,
              'forward': forward, 'reverse': reverse}
    return summary, arrays


def plot(arrays: dict, out: Path, dpi: int) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), layout='constrained')
    colors = ['#657582', '#20749a']
    for gain, color in zip(('0.0', '2.0'), colors):
        label = f'Coupling {float(gain):g}; eigenvalues both 0.8'
        axes[0, 0].plot(arrays['times'], arrays['impulse'][gain], color=color, lw=2, label=label)
        axes[0, 1].plot(arrays['times'], arrays['singular'][gain], color=color, lw=2, label=label)
    axes[0, 0].set(title='A  Same eigenvalues, different cue-to-readout response',
                   xlabel='Steps after cue', ylabel='Readout response to unit cue')
    axes[0, 0].legend(frameon=False, fontsize=8.5)
    axes[0, 1].axhline(1., color='#777777', lw=1., ls='--')
    axes[0, 1].set(title='B  Stable fixed point allows transient amplification',
                   xlabel='Propagation interval (steps)', ylabel='Largest singular value of matrix power')
    axes[1, 0].plot(arrays['switching_times'], arrays['switching_norm'], 'o-', color='#20749a', lw=2)
    axes[1, 0].set(yscale='log', title='C  Each step has eigenvalues zero; product grows',
                   xlabel='Alternating update (steps)', ylabel='State norm (log scale)')
    axes[1, 0].text(.04, .93, 'Two-step product eigenvalues: 0 and 4',
                    transform=axes[1, 0].transAxes, va='top', fontsize=9)
    axes[1, 1].plot(arrays['feedback'], arrays['radii'], color='#20749a', lw=2,
                    label='Coupled agent–environment system')
    axes[1, 1].axhline(.8, color='#657582', lw=1.5, label='Conditional neural derivative')
    axes[1, 1].axhline(1., color='#777777', lw=1., ls='--')
    axes[1, 1].axvline(.8, color='#777777', lw=1., ls=':')
    axes[1, 1].set(title='D  Feedback changes stability with neural derivative fixed',
                   xlabel='Feedback coupling', ylabel='Spectral radius / derivative')
    axes[1, 1].legend(frameon=False, fontsize=8.5, loc='upper left')
    fig.suptitle('Exact counterexamples: memory and stability require the relevant operator', fontsize=14)
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'11_operator_counterexamples.{ext}', dpi=dpi, facecolor='white')
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), layout='constrained')
    states = np.arange(4)
    axes[0].plot(states, arrays['stationary'], 'o-', color='#20749a', lw=2,
                 label='Forward-biased process')
    axes[0].plot(states, arrays['stationary'], 's--', color='#b16a22', lw=1.5,
                 markerfacecolor='none', label='Reverse-biased process')
    axes[0].set(title='A  Identical stationary occupancy', xlabel='State',
                ylabel='Stationary probability', xticks=states, ylim=(0., .36))
    axes[0].legend(frameon=False, fontsize=8.5, loc='lower center')
    for ax, key, title in zip(axes[1:], ('forward', 'reverse'),
                               ('B  Forward-biased transitions', 'C  Reverse-biased transitions')):
        im = ax.imshow(arrays[key], vmin=0., vmax=.7, cmap='Blues')
        ax.set(title=title, xlabel='Next state', ylabel='Current state',
               xticks=states, yticks=states)
        for row in states:
            for col in states:
                value = arrays[key][row, col]
                ax.text(col, row, f'{value:.1f}', ha='center', va='center',
                         color='white' if value > .4 else '#233746', fontsize=10)
    fig.colorbar(im, ax=axes[1:], label='Transition probability', shrink=.8)
    fig.suptitle('Exact Markov example: a state-density map does not specify directional flow', fontsize=14)
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'12_density_and_current.{ext}', dpi=dpi, facecolor='white')
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'project5_symmetry/Report/images/environment_memory')
    parser.add_argument('--derived', type=Path, default=ROOT / 'outputs/environment_memory')
    parser.add_argument('--dpi', type=int, default=200)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.derived.mkdir(parents=True, exist_ok=True)
    summary, arrays = calculations()
    plot(arrays, args.out, args.dpi)
    summary['script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    summary['artifact_sha256'] = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                for pattern in ('11_operator_counterexamples.*', '12_density_and_current.*')
                                for path in sorted(args.out.glob(pattern))}
    (args.derived / 'operator_counterexamples.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({'checks': summary['checks'], 'peak_response': summary['nonnormal']['gain_2_peak_readout'],
                      'feedback_threshold': summary['closed_loop']['stability_crossing_feedback']}))


if __name__ == '__main__':
    main()
