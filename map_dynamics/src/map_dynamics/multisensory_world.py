"""Finite connected compartments with audited sensory access.

This is an abstract graph environment, not the legacy MiniGrid renderer. Each
room is a square grid. East/west mid-row portals connect neighboring rooms.
Closing the chain makes a periodic ring whose global room-shift action leaves
local coordinates and heading unchanged. Chain endpoints break this symmetry.

Only ``obs`` and ``actions`` are learner inputs. Actions at time t describe the
command executed from t-1 to t; time zero has no previous command. All other
arrays are analyst metadata or supervised targets. Commands are exogenous and
never selected using room labels. There is no reward, terminal, or action-mask
channel. Each generated episode has a fixed duration independent of its room.

Vision is nine occluded egocentric ray samples, not naturalistic RGB. Each site
reports wall occupancy and two repeated local landmarks. Odor consists of two
prescribed Gaussian source fields; it is not a diffusion simulation. Continuous
odor varies a source's strength across rooms. Transient odor exposes that same
field initially, then removes both odor channels. Complementary odor identifies
room parity, not complete room identity. No analyst room label is appended.

The other agent follows a scripted perimeter walk and supplies no cooperation
or social learning. Its fixed-room version and moving-object control emit
identical observations. The symmetric version translates the other agent's
initial room jointly with the observer. Its phase and state remain separate.

Peak bound: 2*E*T*(4*(32+4+1+R)+36) + 24*E + 2*N*(160+4*(1+R))
bytes, E=n_paths*R, N=R*side*side*4, plus one O(side) perimeter.
The conservative factor two covers returned arrays and temporary copies. The
generator rejects bounds above min(max_bytes, 512 MiB) before allocating data.
"""
from __future__ import annotations

import math

import numpy as np


_DIRECTIONS = ((0, 1), (1, 0), (0, -1), (-1, 0))
_SPLITS = {"train": 0, "validation": 1, "val": 1, "test": 2, "transfer": 3}
_DEFAULTS = dict(n_paths=24, steps=96, side=5, n_rooms=4, seed=0,
                 topology="ring", odor="none", social="none", cue_duration=3,
                 noise_std=0., max_bytes=512 * 1024**2)


def _config(config):
    c = {key: config.get(key, value) for key, value in _DEFAULTS.items()}
    for key, low, high in (("n_paths", 1, 4096), ("steps", 2, 2048),
                           ("side", 3, 15), ("n_rooms", 4, 16),
                           ("seed", 0, 2**31-1), ("cue_duration", 0, 2048),
                           ("max_bytes", 1, 512 * 1024**2)):
        if type(c[key]) is not int or not low <= c[key] <= high:
            raise ValueError(f"Invalid {key}; memory cap cannot exceed 512 MiB" if key == "max_bytes"
                             else f"Invalid {key}")
    if c["side"] % 2 != 1:
        raise ValueError("side must be odd so each doorway has a center row")
    for key, allowed in (("topology", {"ring", "chain"}),
                         ("odor", {"none", "repeated", "continuous", "transient", "complementary"}),
                         ("social", {"none", "symmetric", "informative", "moving_object"})):
        if c[key] not in allowed:
            raise ValueError(f"Invalid {key}")
    if not isinstance(c["noise_std"], (int, float)) or not math.isfinite(c["noise_std"]) or c["noise_std"] < 0:
        raise ValueError("Invalid noise_std")
    e, t, r = c["n_paths"]*c["n_rooms"], c["steps"], c["n_rooms"]
    n = r*c["side"]**2*4
    c["peak_bytes"] = 2*e*t*(4*(32+4+1+r)+36)+24*e+2*n*(160+4*(1+r))
    if c["peak_bytes"] > c["max_bytes"]:
        raise ValueError(f"memory bound {c['peak_bytes']} exceeds cap {c['max_bytes']}")
    return c


def describe(config: dict) -> dict:
    """Return a JSON-compatible contract without allocating a trajectory bank."""
    c = _config(config)
    side, rooms = c["side"], c["n_rooms"]
    return dict(schema="multisensory_connected_compartments_v1", config=c,
                obs_dim=32, action_dim=4, target_dim=1+rooms,
                input_keys=["obs", "actions"],
                channels={"vision": [0, 27], "odor": [27, 29], "other": [29, 32]},
                vision="left/front/right rays, distances 1/2/3; wall/landmark_A/landmark_B",
                landmarks=[[0, 0], [side-2, side-1]],
                odor_sources=[[1, 1], [side-2, side-2]],
                odor_formula="exp(-distance_squared/(2*(side/2)^2)); source0 amplitude varies by mode",
                odor_amplitudes={"repeated": "1", "continuous": ".25+.75*room/(n_rooms-1)",
                                 "transient": "continuous, time<cue_duration; otherwise both channels zero",
                                 "complementary": ".25+.75*(room%2)"},
                other_policy="one clockwise perimeter step per frame; independent of ego actions",
                other_anchor="symmetric: ego initial room; informative/moving_object: world room zero",
                other_sensor="same-room visibility plus egocentric local offsets divided by side-1",
                information_boundary="complementary odor gives parity; fixed agent may identify anchor encounters, not all rooms",
                action_names=["left", "right", "forward", "wait"],
                heading_convention="0=east,1=south,2=west,3=north; analyst metadata only",
                target_names=["local_goal", *[f"room_{i}_goal" for i in range(rooms)]],
                target_formula="local Gaussian at (.25*(side-1),.75*(side-1)); room channels onehot*field",
                start_distribution="uniform room-balanced twins; uniform local cell and heading per independent path",
                topology=c["topology"], graph="square grids joined by single-cell east/west portals",
                peak_bytes=c["peak_bytes"], max_bytes=c["max_bytes"])


def _move(state, action, c):
    room, row, col, heading = map(int, state)
    if action in (0, 1):
        return room, row, col, (heading+(-1 if action == 0 else 1)) % 4
    if action == 3:
        return room, row, col, heading
    dr, dc = _DIRECTIONS[heading]
    nr, nc = row+dr, col+dc
    side, rooms = c["side"], c["n_rooms"]
    if 0 <= nr < side and 0 <= nc < side:
        return room, nr, nc, heading
    if nr == side//2 and nc in (-1, side):
        destination = room+(-1 if nc == -1 else 1)
        if c["topology"] == "ring" or 0 <= destination < rooms:
            return destination % rooms, nr, nc % side, heading
    return room, row, col, heading


def _state_id(state, c):
    room, row, col, heading = map(int, state)
    return ((room*c["side"]+row)*c["side"]+col)*4+heading


def _perimeter(side):
    return ([(0, col) for col in range(side)]
            + [(row, side-1) for row in range(1, side)]
            + [(side-1, col) for col in range(side-2, -1, -1)]
            + [(row, 0) for row in range(side-2, 0, -1)])


def _other_features(state, other_room, other_rc, c):
    room, row, col, heading = map(int, state)
    if room != other_room:
        return 0., 0., 0.
    dr, dc = other_rc[0]-row, other_rc[1]-col
    fr, fc = _DIRECTIONS[heading]
    rr, rc = _DIRECTIONS[(heading+1) % 4]
    scale = c["side"]-1
    return 1., (dr*fr+dc*fc)/scale, (dr*rr+dc*rc)/scale


def _observe(state, c, time=0, other_room=-1, other_rc=(-1, -1)):
    room, row, col, heading = map(int, state)
    result = np.zeros(32, dtype=np.float32)
    side = c["side"]
    for ray, relative_heading in enumerate((-1, 0, 1)):
        cursor = (room, row, col, (heading+relative_heading) % 4)
        blocked = False
        for distance in range(3):
            destination = _move(cursor, 2, c)
            blocked = blocked or destination == cursor
            offset = (ray*3+distance)*3
            if blocked:
                result[offset] = 1
            else:
                result[offset+1] = destination[1:3] == (0, 0)
                result[offset+2] = destination[1:3] == (side-2, side-1)
            cursor = destination
    mode = c["odor"]
    if mode != "none" and not (mode == "transient" and time >= c["cue_duration"]):
        amplitude = (1. if mode == "repeated" else
                     .25+.75*(room % 2) if mode == "complementary" else
                     .25+.75*room/(c["n_rooms"]-1))
        denominator = 2*(side/2)**2
        result[27] = amplitude*math.exp(-((row-1)**2+(col-1)**2)/denominator)
        result[28] = math.exp(-((row-side+2)**2+(col-side+2)**2)/denominator)
    if c["social"] != "none":
        result[29:32] = _other_features(state, other_room, other_rc, c)
    return result


def _target(state, c):
    room, row, col, _ = map(int, state)
    side = c["side"]
    field = math.exp(-((row-.25*(side-1))**2+(col-.75*(side-1))**2)/(2*(side/3)**2))
    value = np.float32(field)
    result = np.zeros(1+c["n_rooms"], dtype=np.float32)
    result[0] = result[1+room] = value
    return result


def tables(config: dict, time: int = 0) -> dict:
    """Enumerate the noiseless no-agent world for an exact finite-state observer.

    Arrays use canonical room,row,column,heading ordering. A transient observer
    must select this table at the actual frame time. Social conditions require
    a joint-state observer and are deliberately refused by this ego-only API.
    """
    c = _config(config)
    if c["social"] != "none":
        raise ValueError("Social conditions require a joint-state observer")
    if c["noise_std"]:
        raise ValueError("Exact observation tables require zero noise")
    n = c["n_rooms"]*c["side"]**2*4
    result = dict(states=np.empty((n, 4), dtype=np.int32),
                  next=np.empty((n, 4), dtype=np.int32),
                  obs=np.empty((n, 32), dtype=np.float32),
                  target=np.empty((n, 1+c["n_rooms"]), dtype=np.float32))
    for index in range(n):
        cell, heading = divmod(index, 4)
        room_row, col = divmod(cell, c["side"])
        room, row = divmod(room_row, c["side"])
        state = (room, row, col, heading)
        result["states"][index] = state
        result["next"][index] = [_state_id(_move(state, action, c), c) for action in range(4)]
        result["obs"][index] = _observe(state, c, time)
        result["target"][index] = _target(state, c)
    return result


def symmetry_audit(config: dict) -> dict:
    """Exhaustively check all nonidentity cyclic room shifts, not just interiors.

    Social observation checks transform both ego and other-agent states. An
    anchored other-agent start distribution still breaks history equivalence.
    Targets intentionally need not be invariant; they are not sensory inputs.
    """
    c = _config(config)
    if c["noise_std"]:
        raise ValueError("Exact symmetry audit requires zero noise")
    base = tables({**c, "social": "none"})
    late = tables({**c, "social": "none"}, c["cue_duration"])["obs"]
    ids, states = np.arange(len(base["states"])), base["states"]
    block, rooms = c["side"]**2*4, c["n_rooms"]
    perimeter = _perimeter(c["side"])
    # The audit streams joint pairs, never an N*N joint observation array.
    checks = []
    for shift in range(1, rooms):
        twin = (ids+shift*block) % len(ids)
        transition = np.array_equal(base["next"][twin], twin[base["next"]])
        observation = np.array_equal(base["obs"], base["obs"][twin])
        post_cue = np.array_equal(late, late[twin])
        joint_observation = True
        if c["social"] != "none":
            for state in states:
                transformed = ((int(state[0])+shift) % rooms, *map(int, state[1:]))
                for other_room in range(rooms):
                    for rc in perimeter:
                        if _other_features(state, other_room, rc, c) != _other_features(
                                transformed, (other_room+shift) % rooms, rc, c):
                            joint_observation = False
        support = c["social"] in {"none", "symmetric"}
        checks.append(dict(shift=shift, transition_equivariant=bool(transition),
                           observation_invariant=bool(observation and joint_observation),
                           post_cue_observation_invariant=bool(post_cue and joint_observation),
                           initial_support_invariant=support))
    transition = all(x["transition_equivariant"] for x in checks)
    observation = all(x["observation_invariant"] for x in checks)
    support = all(x["initial_support_invariant"] for x in checks)
    return dict(scope="global_room_shift", states_checked=len(states),
                joint_states_checked=len(states)*rooms*len(perimeter) if c["social"] != "none" else 0,
                transition_equivariant=transition, observation_invariant=observation,
                post_cue_observation_invariant=all(x["post_cue_observation_invariant"] for x in checks),
                initial_support_invariant=support, exact_history_symmetry=transition and observation and support,
                preserved_shifts=[x["shift"] for x in checks if all(x[key] for key in
                    ("transition_equivariant", "observation_invariant", "initial_support_invariant"))],
                checks=checks, other_policy="fixed anchor, clockwise perimeter; phase advances independently of ego")


def generate(config: dict, split: str) -> dict:
    """Generate independent paths with balanced room-shift twins.

    The root seed, path index, and split determine the exogenous random stream.
    Modality changes cannot change paths. A changed topology keeps commands and
    starts fixed but may change realized states. Each path_id is a replicate
    family; its room-shift twins are not independent paths.
    """
    c = _config(config)
    if split not in _SPLITS:
        raise ValueError("Unknown split")
    paths, rooms, steps, side = c["n_paths"], c["n_rooms"], c["steps"], c["side"]
    episodes = paths*rooms
    data = dict(obs=np.zeros((episodes, steps, 32), dtype=np.float32),
                actions=np.zeros((episodes, steps, 4), dtype=np.float32),
                target=np.zeros((episodes, steps, 1+rooms), dtype=np.float32),
                room=np.empty((episodes, steps), dtype=np.int32),
                local_rc=np.empty((episodes, steps, 2), dtype=np.int32),
                heading=np.empty((episodes, steps), dtype=np.int32),
                state_id=np.empty((episodes, steps), dtype=np.int32),
                other_room=np.full((episodes, steps), -1, dtype=np.int32),
                other_rc=np.full((episodes, steps, 2), -1, dtype=np.int32),
                other_phase=np.full((episodes, steps), -1, dtype=np.int32),
                path_id=np.empty(episodes, dtype=np.int64),
                is_train=np.full(episodes, split == "train", dtype=bool),
                layout_id=np.full(episodes, int(c["topology"] == "chain"), dtype=np.int32),
                split=split, meta=describe(c))
    perimeter = _perimeter(side)
    for path in range(paths):
        rng = np.random.default_rng([0, _SPLITS[split], path, c["seed"]])
        row, col, heading = int(rng.integers(side)), int(rng.integers(side)), int(rng.integers(4))
        commands = rng.choice(4, steps-1, p=(.15, .15, .65, .05))
        phase = int(np.random.default_rng([1, _SPLITS[split], path, c["seed"]]).integers(len(perimeter)))
        for start_room in range(rooms):
            episode = path*rooms+start_room
            state = (start_room, row, col, heading)
            anchor = start_room if c["social"] == "symmetric" else 0
            data["path_id"][episode] = _SPLITS[split]*2**48+c["seed"]*4096+path
            for time in range(steps):
                if time:
                    state = _move(state, int(commands[time-1]), c)
                    data["actions"][episode, time, commands[time-1]] = 1
                other_phase = (phase+time) % len(perimeter)
                other_rc = perimeter[other_phase]
                data["obs"][episode, time] = _observe(state, c, time, anchor, other_rc)
                data["target"][episode, time] = _target(state, c)
                data["room"][episode, time], data["heading"][episode, time] = state[0], state[3]
                data["local_rc"][episode, time] = state[1:3]
                data["state_id"][episode, time] = _state_id(state, c)
                if c["social"] != "none":
                    data["other_room"][episode, time] = anchor
                    data["other_rc"][episode, time] = other_rc
                    data["other_phase"][episode, time] = other_phase
    if c["noise_std"]:
        rng = np.random.default_rng([2, _SPLITS[split], c["seed"]])
        # One episode at a time bounds noise temporaries independently of E.
        for episode in range(episodes):
            data["obs"][episode] += rng.normal(0, c["noise_std"], (steps, 32)).astype(np.float32)
    return data


def exact_history_reference(data: dict, config: dict) -> dict:
    """Filter the full permitted history under a uniform finite-world prior.

    This reference assumes the declared noiseless generative world, not a prior
    fitted to the diagnostic path bank. It reads only obs/actions. Each episode
    starts independently with uniform mass over room, local cell, and heading.
    Commands condition the transition; their likelihood is not multiplied into
    the posterior. Transient odor disappearance never resets the posterior.

    bayes_room_accuracy is max_c P(room=c | history), the conditional optimal
    expected classification accuracy. It is not a score against analyst labels.
    target_mean is the posterior mean of all target channels. The conditional
    context_goal_bayes_risk is squared-error Bayes risk, averaged over the R
    room-specific target channels; it excludes the shared local-field channel.

    Peak bound includes resident input arrays, two finite tables, float64
    target moments and streamed filter buffers, and E*T*(R+K+2)*8 output bytes.
    No E*T*N posterior bank or dense N*N transition matrix is allocated.
    Unsupported social/noisy worlds fail rather than use a privileged bound.
    """
    c = _config(config)
    if c["social"] != "none":
        raise ValueError("Social conditions require a joint-state history reference")
    if c["noise_std"]:
        raise ValueError("Exact history reference requires zero noise")
    obs, actions = data["obs"], data["actions"]
    if not isinstance(obs, np.ndarray) or not isinstance(actions, np.ndarray):
        raise TypeError("History inputs must be NumPy arrays")
    if (obs.ndim != 3 or obs.shape[-1] != 32 or min(obs.shape[:2]) < 1
            or actions.shape != (*obs.shape[:2], 4)):
        raise ValueError("Invalid history input shapes")
    episodes, steps = obs.shape[:2]
    rooms, targets = c["n_rooms"], 1+c["n_rooms"]
    states = rooms*c["side"]**2*4
    resident_bytes = sum(value.nbytes for value in data.values() if isinstance(value, np.ndarray))
    peak_bytes = (resident_bytes+2*states*(160+4*targets)+states*(96+8*targets)
                  +episodes*steps*(rooms+targets+2)*8)
    if peak_bytes > c["max_bytes"]:
        raise ValueError(f"history memory bound {peak_bytes} exceeds cap {c['max_bytes']}")
    table = tables(c)
    late_obs = (tables(c, c["cue_duration"])["obs"] if c["odor"] == "transient"
                else table["obs"])
    values = table["target"].astype(np.float64)
    squared_context_norm = np.sum(values[:, 1:]**2, axis=1)
    result = dict(room_posterior=np.empty((episodes, steps, rooms), dtype=np.float64),
                  bayes_room_accuracy=np.empty((episodes, steps), dtype=np.float64),
                  target_mean=np.empty((episodes, steps, targets), dtype=np.float64),
                  context_goal_bayes_risk=np.empty((episodes, steps), dtype=np.float64),
                  prior="uniform over room/local_cell/heading; independent episodes",
                  peak_bytes_bound=peak_bytes)
    room_labels = table["states"][:, 0]
    for episode in range(episodes):
        belief = np.full(states, 1/states, dtype=np.float64)
        if np.any(actions[episode, 0] != 0):
            raise ValueError("Initial arrival action must be zero")
        for time in range(steps):
            if not np.isfinite(obs[episode, time]).all():
                raise ValueError("Nonfinite history observation")
            if time:
                arrival = actions[episode, time]
                if (not np.all((arrival == 0) | (arrival == 1)) or arrival.sum() != 1):
                    raise ValueError("Arrival action must be one-hot")
                action = int(arrival.argmax())
                # Forward commands are not invertible at walls. Aggregate all
                # predecessor mass rather than overwriting colliding states.
                belief = np.bincount(table["next"][:, action], weights=belief, minlength=states)
            expected = late_obs if c["odor"] == "transient" and time >= c["cue_duration"] else table["obs"]
            belief *= np.all(expected == obs[episode, time], axis=1)
            mass = belief.sum()
            if mass <= 0:
                raise ValueError(f"Impossible history at episode {episode}, time {time}")
            belief /= mass
            posterior = np.bincount(room_labels, weights=belief, minlength=rooms)
            mean = belief @ values
            result["room_posterior"][episode, time] = posterior
            result["bayes_room_accuracy"][episode, time] = posterior.max()
            result["target_mean"][episode, time] = mean
            # Roundoff can make the subtraction negative at deterministic
            # posteriors. The mathematical conditional variance is nonnegative.
            risk = (belief @ squared_context_norm-mean[1:] @ mean[1:])/rooms
            result["context_goal_bayes_risk"][episode, time] = max(0., float(risk))
    return result
