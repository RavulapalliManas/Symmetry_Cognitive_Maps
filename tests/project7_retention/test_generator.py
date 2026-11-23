"""The policy-stepped generator. Nothing else in project7_retention runs until these pass.

1. Random-walk mode reproduces generate_trajectories.collect_trajectory exactly, for a fixed seed.
2. It reproduces the stored training paths whose seed is recoverable: generate_dataset seeds each
   worker's Generator with the first index of its chunk, so traj_0000k (k below the worker count)
   is the first path drawn from default_rng(k). Runs where the store exists (cpu-angad).
3. The table generator equals the env generator state for state, for every policy.
4. PathSet renders the same tensors as the env generator.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from project5_symmetry.analysis import ceiling_exact as ce
from project5_symmetry.environments.compartment_arenas import make_compartment_env
from project5_symmetry.environments.generate_trajectories import collect_trajectory
from project7_retention.generate import PathSet, collect_path, table_path
from project7_retention.policies import Plan, RandomWalk, phase0_policies

T = 200
STORE = Path.home() / 'symm/data/compartment/translation'


@pytest.fixture(scope='module')
def env():
    return make_compartment_env('translation')


@pytest.fixture(scope='module')
def world():
    return ce.build_world(ce.make_world_env('translation'))


@pytest.mark.parametrize('seed', range(5))
def test_random_walk_reproduces_collect_trajectory(env, seed):
    old = collect_trajectory(env, T, rng=np.random.default_rng(seed))
    new = collect_path(env, T, RandomWalk(), np.random.default_rng(seed))
    for k in ('obs', 'act_enc', 'pos', 'heading'):
        assert np.array_equal(old[k], new[k]), k


@pytest.mark.skipif(not STORE.exists(), reason='training store not on this machine')
@pytest.mark.parametrize('k', range(4))
def test_random_walk_reproduces_stored_paths(env, k):
    d = np.load(STORE / f'traj_{k:05d}.npz')
    new = collect_path(env, T, RandomWalk(), np.random.default_rng(k))
    for key in ('obs', 'act_enc', 'pos', 'heading'):
        assert np.array_equal(d[key], new[key]), key


def _policies(world):
    plan = Plan(world)
    return [RandomWalk()] + phase0_policies(plan)


@pytest.mark.parametrize('seed', range(3))
def test_table_generator_equals_env_generator(env, world, seed):
    for policy in _policies(world):
        tr = collect_path(env, T, policy, np.random.default_rng([seed, 1]))
        st, ac = table_path(world, T, policy, np.random.default_rng([seed, 1]))
        idx = [world['index'][(int(p[0]), int(p[1]), int(h))] for p, h in zip(tr['pos'], tr['heading'])]
        assert np.array_equal(st, idx), policy.name
        assert np.array_equal(ac, tr['actions']), policy.name


def test_pathset_renders_env_tensors(env, world):
    ps = PathSet.generate(world, RandomWalk(), n=3, T=T, seed=7)
    for j in range(3):
        tr = collect_path(env, T, RandomWalk(), np.random.default_rng([7, j]))
        obs, act, pos, head = ps[j]
        assert np.array_equal(obs.numpy(), tr['obs'])
        assert np.array_equal(act.numpy(), tr['act_enc'])
        assert np.array_equal(pos.numpy(), tr['pos'].astype(np.float32))
        assert np.array_equal(head.numpy(), tr['heading'])
