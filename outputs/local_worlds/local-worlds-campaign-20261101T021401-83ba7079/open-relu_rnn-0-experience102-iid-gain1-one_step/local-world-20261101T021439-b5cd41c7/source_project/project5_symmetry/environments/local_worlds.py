"""Small controlled edge-wall worlds for local predictive-learning pilots.

This is a new range-sensor interface, not MiniGrid or the legacy pRNN task.
All worlds share 81 locations and a connected movement backbone. Inputs contain
local blocked-edge sensors, a four-colour tile, previous action and actual move.
Coordinates, world names, distances and goals are analyst metadata only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SIDE, N_STATES, OBS_DIM, INPUT_DIM, ACTIONS = 9, 81, 8, 14, 5
DELTAS = np.array([[1, 0], [0, 1], [-1, 0], [0, -1], [0, 0]])
OPPOSITE = np.array([2, 3, 0, 1, 4])
NAMES = ('open', 'two_doors', 'one_door', 'branching', 'looped_branching',
         'one_door_retextured', 'one_door_aliased', 'two_doors_looks_closed', 'one_door_looks_open')


@dataclass(frozen=True)
class World:
    name: str
    coordinates: np.ndarray
    next_state: np.ndarray
    observation: np.ndarray
    backbone: np.ndarray

    def contract(self):
        adjacency = adjacency_matrix(self.next_state)
        return {'name': self.name, 'states': N_STATES, 'edges': int(adjacency.sum()//2),
                'input_version': 'local_edge_sensor_v1', 'obs_dim': OBS_DIM, 'input_dim': INPUT_DIM,
                'observation': 'four reported allocentric blocked-edge bits; four one-hot tile colours; reported bits differ from transitions in the two visual-sham worlds',
                'motion': 'previous action one-hot (five); previous realized movement bit',
                'actions': ['east', 'north', 'west', 'south', 'stay'],
                'policy': 'uniform independent actions; symmetric transitions and uniform stationary occupancy',
                'limits': 'not egocentric vision, not legacy pRNN; no reward or coordinates supplied'}


def adjacency_matrix(table):
    matrix = np.zeros((N_STATES, N_STATES), dtype=np.float64)
    for state in range(N_STATES):
        matrix[state, table[state, :4]] = 1.
    np.fill_diagonal(matrix, 0.)
    return matrix


def _table(adjacency, coordinates):
    table = np.repeat(np.arange(N_STATES)[:, None], ACTIONS, axis=1)
    for i, (x, y) in enumerate(coordinates):
        for action, (dx, dy) in enumerate(DELTAS[:4]):
            xx, yy = x+dx, y+dy
            if 0 <= xx < SIDE and 0 <= yy < SIDE and adjacency[i, yy*SIDE+xx]:
                table[i, action] = yy*SIDE+xx
    return table


def make_world(name: str, seed: int = 1729) -> World:
    if name not in NAMES:
        raise ValueError(f'Unknown world {name!r}')
    coordinates = np.array([(x, y) for y in range(SIDE) for x in range(SIDE)])
    full = np.zeros((N_STATES, N_STATES), dtype=bool)
    for i, (x, y) in enumerate(coordinates):
        for dx, dy in DELTAS[:4]:
            xx, yy = x+dx, y+dy
            if 0 <= xx < SIDE and 0 <= yy < SIDE: full[i, yy*SIDE+xx] = True
    two, one = full.copy(), full.copy()
    for y in range(SIDE):
        i, j = y*SIDE+3, y*SIDE+4
        if y not in (2, 6): two[i, j] = two[j, i] = False
        if y != 6: one[i, j] = one[j, i] = False
    # All variants contain this identical spanning tree, enabling common paths.
    rng = np.random.default_rng(seed)
    tree = np.zeros_like(full); seen, stack = {0}, [0]
    while stack:
        current = stack[-1]
        choices = [int(j) for j in np.flatnonzero(one[current]) if j not in seen]
        if not choices: stack.pop(); continue
        following = int(rng.choice(choices)); seen.add(following)
        tree[current, following] = tree[following, current] = True
        stack.append(following)
    assert len(seen) == N_STATES
    looped = tree.copy()
    extra = np.argwhere(np.triu(one & ~tree, 1))
    for i, j in extra[rng.permutation(len(extra))[:12]]: looped[i, j] = looped[j, i] = True
    adjacency = {'open': full, 'two_doors': two, 'one_door': one, 'branching': tree,
                 'looped_branching': looped, 'one_door_retextured': one,
                 'one_door_aliased': one, 'two_doors_looks_closed': two, 'one_door_looks_open': one}[name]
    table, backbone = _table(adjacency, coordinates), _table(tree, coordinates)
    colours = np.random.default_rng(seed+1).integers(0, 4, N_STATES)
    if name == 'one_door_retextured': colours = np.array([2, 0, 3, 1])[colours]
    if name == 'one_door_aliased': colours = np.zeros_like(colours)
    visual_table = _table(one, coordinates) if name == 'two_doors_looks_closed' else (
        _table(two, coordinates) if name == 'one_door_looks_open' else table)
    blocked = (visual_table[:, :4] == np.arange(N_STATES)[:, None]).astype(np.float32)
    obs = np.column_stack([blocked, np.eye(4, dtype=np.float32)[colours]]).astype(np.float32)
    return World(name, coordinates, table, obs, backbone)


def agent_inputs(world: World, states, actions, mask=None):
    """At t: current observation, action t-1, movement on that arrival.

    Forecast actions are returned separately by sample(); never in live inputs.
    """
    batch, frames = states.shape
    inputs = np.zeros((batch, frames, INPUT_DIM), dtype=np.float32)
    inputs[..., :OBS_DIM] = world.observation[states]
    inputs[:, 0, OBS_DIM+4] = 1.  # reset: declared stay and no displacement
    inputs[:, 1:, OBS_DIM:OBS_DIM+5] = np.eye(ACTIONS, dtype=np.float32)[actions]
    inputs[:, 1:, -1] = states[:, 1:] != states[:, :-1]
    if mask is not None:
        inputs[..., :OBS_DIM] *= (~mask)[..., None]
    return inputs


def sample(world: World, batch: int, frames: int, horizon: int, rng, mask_rate=.15):
    if not 0 <= mask_rate <= 1 or min(batch, frames, horizon) < 1:
        raise ValueError('Invalid sampling dimensions or mask rate')
    states = np.empty((batch, frames+horizon), dtype=np.int32)
    states[:, 0] = rng.integers(N_STATES, size=batch)
    actions = rng.integers(ACTIONS, size=(batch, frames+horizon-1), dtype=np.int32)
    for t in range(actions.shape[1]): states[:, t+1] = world.next_state[states[:, t], actions[:, t]]
    inputs = agent_inputs(world, states[:, :frames], actions[:, :frames-1],
                          rng.random((batch, frames)) < mask_rate)
    plan = np.stack([np.eye(ACTIONS, dtype=np.float32)[actions[:, k:k+frames]] for k in range(horizon)], axis=2)
    targets = np.stack([world.observation[states[:, k+1:k+frames+1]] for k in range(horizon)], axis=2)
    return {'inputs': inputs, 'plan': plan.reshape(batch, frames, -1),
            'targets': targets.reshape(batch, frames, -1), 'states': states[:, :frames]}


def common_probes(world: World, repeats: int, frames: int, seed: int):
    """Balanced endpoints; identical valid physical paths in every world.

    Reverse paths on the common backbone. Self transitions become explicit stay
    actions, not inverted collisions. This is a diagnostic distribution, not the
    uniform training policy. Initial state is reset identically for every trial.
    """
    rng = np.random.default_rng(seed)
    states = np.empty((N_STATES*repeats, frames), dtype=np.int32)
    actions = np.full((len(states), frames-1), 4, dtype=np.int32)
    for row, endpoint in enumerate(np.repeat(np.arange(N_STATES), repeats)):
        reverse = [int(endpoint)]; reverse_actions = []
        for _ in range(frames-1):
            action = int(rng.integers(ACTIONS)); next_state = int(world.backbone[reverse[-1], action])
            reverse_actions.append(int(OPPOSITE[action]) if next_state != reverse[-1] else 4)
            reverse.append(next_state)
        states[row] = reverse[::-1]; actions[row] = reverse_actions[::-1]
    assert np.array_equal(world.next_state[states[:, :-1], actions], states[:, 1:])
    return {'inputs': agent_inputs(world, states, actions), 'states': states,
            'actions': actions, 'endpoints': states[:, -1]}
