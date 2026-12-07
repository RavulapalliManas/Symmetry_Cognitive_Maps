"""Map-threshold, numerical-cell, and dynamical counterexample controls."""

import numpy as np
import pytest
import torch
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

from project5_symmetry.analysis.initialization_characterization import (
    FrozenRateRNN,
    clamped_probe,
    criterion_crossing,
    driven_probe,
    matrix_fingerprint,
)
from project5_symmetry.evaluation.metrics import srsa


def model(recurrent):
    n = len(recurrent)
    return FrozenRateRNN(
        {
            "encoder.weight": np.zeros((n, 14)),
            "encoder.bias": np.zeros(n),
            "core.Wxh": np.zeros((n, n)),
            "core.bias": np.zeros(n),
            "core.Whh": recurrent,
        }
    )


def test_strict_map_threshold_and_censored_emergence():
    assert criterion_crossing([0, 20, 60], [0.6, 0.6, 0.6]) is None
    assert criterion_crossing([0, 20, 60], [0.2, 0.61, 0.59]) == 20
    assert criterion_crossing([0, 20, 60], [0.2, 0.61, 0.59], consecutive=2) is None
    assert criterion_crossing([0, 20, 60], [0.2, 0.61, 0.62], consecutive=2) == 60


def test_canonical_srsa_agrees_with_independent_distance_definition():
    torch.set_num_threads(1)
    rng = np.random.default_rng(3)
    h = rng.normal(size=(32, 12))
    positions = rng.normal(size=(32, 2))
    independent = spearmanr(pdist(h, "cosine"), pdist(positions)).statistic
    assert srsa(h, positions, max_n=32) == pytest.approx(independent, abs=1e-5)


def test_ideal_map_passes_while_random_code_is_a_negative_control():
    rng = np.random.default_rng(9)
    p = rng.uniform(0, 8, size=(100, 2))
    place = np.exp(-np.sum((p[:, None] - p[None]) ** 2, axis=-1) / (2 * 1.5**2))
    assert srsa(place, p, max_n=100) > 0.6
    assert abs(srsa(rng.normal(size=place.shape), p, max_n=100)) < 0.2


def test_normalized_structure_and_nonnormal_gain_are_distinguished():
    persistent = matrix_fingerprint(np.eye(2))
    transient = matrix_fingerprint(np.array([[0.8, 4.0], [0, 0.8]]))
    assert persistent["normalized_nonnormality"] == 0.0
    assert transient["spectral_radius"] == pytest.approx(0.8)
    assert transient["operator_norm"] > 1.0
    assert transient["normalized_nonnormality"] > 0.0


def test_fixed_states_need_not_erase_initial_history():
    config = {
        "clamped_locations": [0],
        "clamped_steps": 64,
        "relative_fixed_point_residual_tolerance": 1e-5,
        "confirmation_steps": 5,
        "divergence_state_norm": 1e6,
    }
    fitting = {"endpoints": np.zeros(4, int)}
    testing = {"endpoints": np.zeros(4, int)}
    fit = np.ones((4, 1, 2))
    test = fit * 0.25
    observations = np.zeros((81, 8))
    frozen, _ = clamped_probe(
        model(np.eye(2)), fit, test, fitting, testing, observations, config
    )
    contract, _ = clamped_probe(
        model(np.eye(2) * 0.5), fit, test, fitting, testing, observations, config
    )
    assert frozen["clamped_final_near_fixed_fraction"] == 1.0
    assert frozen["clamped_history_spread_ratio"] == pytest.approx(1.0)
    assert contract["clamped_history_spread_ratio"] < 1e-10


def test_driven_transient_gain_can_exceed_one_with_stable_eigenvalues():
    net = model(np.array([[0.8, 4.0], [0, 0.8]]))
    config = {
        "perturbation_frame": 8,
        "same_input_perturbation_rows": 16,
        "perturbation_relative_rms": 0.01,
        "perturbation_rms_floor": 0.001,
        "jacobian_trajectories": 4,
    }
    metrics, _ = driven_probe(net, np.zeros((16, 24, 14)), np.ones((16, 24, 2)), config)
    assert metrics["driven_peak_operator_gain"] > 1.0


def test_reference_cell_has_correct_zero_drive_state_trajectory():
    net = model(np.eye(2) * 0.5)
    observed = net.encode(np.zeros((1, 4, 14)), np.ones((1, 2)))
    assert np.allclose(observed[0, :, 0], 0.5 ** np.arange(1, 5))
