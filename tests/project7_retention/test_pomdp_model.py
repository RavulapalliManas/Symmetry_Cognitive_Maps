"""Input checks of the shared interface: each one closes a path that gave a wrong number with
no error (independent review, 17 November 2026)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from project7_retention.analysis.pomdp_quantities import parse_value
from project7_retention.pomdp import oracle
from project7_retention.pomdp.channels import ActionCategorical, CategoricalChannel, TableChannel, speed_bit
from project7_retention.pomdp.model import Latent, World


def toy(start=None, legacy_start=False, sigma=0.0):
    """Four cells in a ring, one heading each is enough: 4 states, 'stay' and 'next'."""
    N = 4
    rows = np.arange(N)
    T = [sp.csr_matrix((np.ones(N), (rows, rows)), shape=(N, N)),
         sp.csr_matrix((np.ones(N), (rows, (rows + 1) % N)), shape=(N, N))]
    pose = np.stack([rows, np.zeros(N, int), np.zeros(N, int)], 1)
    lat = Latent('half', ('a', 'b'), rows // 2, rows % 2, 'function_of_pose')
    view = np.array([[0.0], [1.0], [0.0], [1.0]])
    return World('toy', dict(family='toy', sigma=sigma), ('stay', 'next'), T,
                 np.full(N, 1 / N) if start is None else start, pose, {'half': lat},
                 {'vision': TableChannel('vision', view, sigma)},
                 {'move': ActionCategorical('move', np.eye(2))}, legacy_start=legacy_start)


def test_legacy_start_needs_a_uniform_start():
    assert toy(legacy_start=True).sample_start(np.random.default_rng(0)) in range(4)
    with pytest.raises(ValueError, match='legacy_start'):
        toy(start=np.array([1.0, 0, 0, 0]), legacy_start=True)
    w = toy(start=np.array([1.0, 0, 0, 0]))
    assert {w.sample_start(np.random.default_rng(i)) for i in range(20)} == {0}


def test_oracle_refuses_action_probabilities_that_do_not_sum_to_one():
    w = toy()
    st = np.zeros((1, 3), np.int64)
    obs = w.observe(st, np.zeros((1, 2), np.int64), 0)
    oracle.run(w, (0.5, 0.5), st, obs, ks=(1,))
    for bad in ((0.25, 0.25), (1.5, -0.5)):
        with pytest.raises(ValueError, match='action probabilities'):
            oracle.run(w, bad, st, obs, ks=(1,))


def test_symbol_observations_must_be_valid_indices():
    ch = CategoricalChannel('c', np.array([[0.5, 0.5], [1.0, 0.0]]))
    assert ch.likelihood(np.array([1])).tolist() == [[0.5, 0.0]]
    for bad in (np.array([-1]), np.array([2]), np.array([1.9])):
        with pytest.raises(ValueError, match='symbol observations'):
            ch.likelihood(bad)
        with pytest.raises(ValueError, match='symbol observations'):
            speed_bit().likelihood(bad)


def test_the_hash_covers_noise_and_action_channels():
    a, b = toy(sigma=0.0), toy(sigma=0.5)
    b.params['sigma'] = 0.0                    # same params: only the channel differs
    assert a.spec_hash() != b.spec_hash() and a.spec_hash() == toy().spec_hash()
    c = toy()
    c.action_channels['move'] = ActionCategorical('move', np.array([[0.9, 0.1], [0.1, 0.9]]))
    assert a.spec_hash() != c.spec_hash()


def test_observation_noise_is_independent_of_the_path_draws_and_of_other_batches():
    w = toy(sigma=1.0)
    st = np.zeros((3, 50), np.int64)
    ac = np.zeros((3, 49), np.int64)
    one, again, other = (w.observe(st, ac, 0, batch=b)['vision'] for b in (0, 0, 1))
    assert np.array_equal(one, again) and not np.array_equal(one, other)
    first_path_draws = np.random.default_rng([0, 0]).standard_normal(one[0].shape)
    assert not np.allclose(one[0], first_path_draws)


@pytest.mark.parametrize('text, value', [('False', False), ('true', True), ('none', None), ('3', 3),
                                         ('0.5', 0.5), ('const', 'const')])
def test_command_line_values_parse_booleans(text, value):
    assert parse_value(text) is value or parse_value(text) == value
    assert type(parse_value(text)) is type(value)


@pytest.mark.parametrize('args', [('100', '0'), ('100', '1000', 'lag')])
def test_the_oracle_equals_an_independent_enumeration_on_random_worlds(args):
    """100 random worlds per mode, 3 short paths each: posterior, bound, the KL of lag_moved, the
    lag at every KL threshold, the secondary lag, value at k = 1 and 2, and next_payoff against
    explicit enumeration of every state and action path. The paths must put steps below, between
    and above the thresholds."""
    root = Path(__file__).resolve().parents[2]
    out = subprocess.run([sys.executable, str(Path(__file__).with_name('pomdp_independent_bruteforce.py')), *args],
                         cwd=root, env={**os.environ, 'PYTHONPATH': str(root)}, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    print(out.stdout)
    assert f'worlds {args[0]} ' in out.stdout and 'mismatches above 1e-9: 0' in out.stdout
    assert 'empty KL bands: 0' in out.stdout
