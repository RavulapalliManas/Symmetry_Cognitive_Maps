"""Information, dynamics and split invariants for the new local pilot."""
import numpy as np
import pytest

from project5_symmetry.environments.local_worlds import (
    NAMES, N_STATES, OBS_DIM, make_world, adjacency_matrix, common_probes, sample,
)


@pytest.mark.parametrize('name', NAMES)
def test_connected_uniform_stationary_and_common_backbone(name):
    world = make_world(name)
    adjacency = adjacency_matrix(world.next_state)
    assert np.array_equal(adjacency, adjacency.T)
    seen, frontier = {0}, [0]
    while frontier:
        for j in np.flatnonzero(adjacency[frontier.pop()]):
            if int(j) not in seen: seen.add(int(j)); frontier.append(int(j))
    assert len(seen) == N_STATES
    transition = np.zeros((N_STATES, N_STATES))
    for i in range(N_STATES):
        for destination in world.next_state[i]: transition[i, destination] += .2
    assert np.allclose(transition.sum(0), 1.) and np.allclose(transition.sum(1), 1.)
    reference = common_probes(make_world('branching'), 2, 16, 123)
    assert np.array_equal(world.next_state[reference['states'][:, :-1], reference['actions']], reference['states'][:, 1:])


def test_retexturing_preserves_information_and_dynamics():
    left, right = make_world('one_door'), make_world('one_door_retextured')
    assert np.array_equal(left.next_state, right.next_state)
    assert np.array_equal(left.observation[:, :4], right.observation[:, :4])
    assert not np.array_equal(left.observation[:, 4:], right.observation[:, 4:])
    assert np.array_equal(left.observation @ left.observation.T, right.observation @ right.observation.T)


def test_forecast_alignment_and_no_future_actions_in_live_input():
    world = make_world('one_door')
    draw = sample(world, 8, 12, 3, np.random.default_rng(9), mask_rate=0)
    current = draw['states']; planned = draw['plan'].reshape(8, 12, 3, 5).argmax(-1)
    future = current.copy()
    for horizon in range(3):
        future = world.next_state[future, planned[..., horizon]]
        assert np.array_equal(draw['targets'].reshape(8, 12, 3, OBS_DIM)[:, :, horizon], world.observation[future])
    assert np.array_equal(draw['inputs'][:, 1:, OBS_DIM:OBS_DIM+5].argmax(-1), planned[:, :-1, 0])
    masked = sample(world, 8, 12, 3, np.random.default_rng(9), mask_rate=1)
    assert not masked['inputs'][..., :OBS_DIM].any()
    assert np.array_equal(masked['targets'], draw['targets'])
    assert np.array_equal(masked['plan'], draw['plan'])


def test_balanced_endpoints_reproducibility_and_split_disjointness():
    a = common_probes(make_world('one_door'), 3, 24, 100)
    b = common_probes(make_world('two_doors'), 3, 24, 100)
    c = common_probes(make_world('two_doors'), 3, 24, 101)
    assert np.array_equal(a['states'], b['states']) and np.array_equal(a['actions'], b['actions'])
    assert np.all(np.bincount(a['endpoints']) == 3)
    assert not np.array_equal(a['states'], c['states'])
    assert set(map(bytes, a['states'])).isdisjoint(set(map(bytes, c['states'])))


def test_world_id_and_labels_are_not_observed():
    world = make_world('one_door')
    # Multiple locations share the exact current observation: no coordinate ID.
    assert len(np.unique(world.observation, axis=0)) < N_STATES
    assert world.observation.shape == (N_STATES, 8)
    with pytest.raises(ValueError): make_world('missing')


def test_visual_and_transition_factorial_is_exact():
    two, one = make_world('two_doors'), make_world('one_door')
    sham, invisible = make_world('two_doors_looks_closed'), make_world('one_door_looks_open')
    assert np.array_equal(sham.next_state, two.next_state)
    assert np.array_equal(sham.observation, one.observation)
    assert np.array_equal(invisible.next_state, one.next_state)
    assert np.array_equal(invisible.observation, two.observation)
    assert not np.array_equal(two.next_state, one.next_state)
