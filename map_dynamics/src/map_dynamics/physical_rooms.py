"""Abstract repeated rooms with independent physical and lattice parameters.

The RGB sensor samples analytic walls and smooth landmarks without occlusion.
It is not a MiniGrid renderer or a natural-vision model. Each family contains
all room translations and both queries under the same forced action stream.

Peak bound before allocation: E*T*(157*4 + 3*8) + E*24 bytes for returned
arrays, plus an equal-size reserve and 1 MiB for paths/rendering. E=2*R*F,
T=steps+1, F<=96, R<=8, steps<=64. The ceiling is 512 MiB.
"""
from __future__ import annotations

import numpy as np


class PhysicalRooms:
    """Square rooms in a periodic horizontal chain, in physical length units."""

    def __init__(self, *, room_length=18., rooms=2, cell_size=1., layout_seed=0):
        if (not np.isfinite(room_length) or room_length < 8
                or float(room_length) % 2 != 0 or type(rooms) is not int
                or rooms not in (2, 4, 8) or cell_size not in (1., .5, .25)
                or type(layout_seed) is not int or layout_seed < 0):
            raise ValueError("Invalid physical room dimensions, resolution, count, or layout seed")
        self.room_length, self.rooms, self.cell_size = float(room_length), rooms, float(cell_size)
        self.layout_seed = layout_seed
        self.landmark_fractions = np.random.default_rng(layout_seed).uniform(.2, .8, (2, 2))
        self.landmark_centers = self.landmark_fractions*self.room_length
        self.origin = np.array([self.room_length/4, self.room_length/2])
        offsets = np.arange(-3, 4, dtype=np.float64)
        self.sensor_right, self.sensor_forward = np.meshgrid(offsets, offsets, indexing="xy")
        self.directions = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], dtype=np.int64)

    def describe(self):
        return {"renderer": "abstract_analytic_physical_RGB_v1", "occlusion": "none",
            "room_length": self.room_length, "rooms": self.rooms, "cell_size": self.cell_size,
            "lattice_shape": [int(self.rooms*self.room_length/self.cell_size),
                              int(self.room_length/self.cell_size)],
            "lattice_origin": self.origin.tolist(), "dt": 1., "movement_distance": 1.,
            "sensor_spacing": 1., "sensor_shape": [7, 7, 3], "portal_width": 2.,
            "cue_radius": 1., "cue_position_fraction": [.25, .5],
            "cue_timing": "frame0_only_at_the_cue_site", "cue_symbol": "initial_room/(rooms-1)",
            "landmark_count_per_room": 2, "landmark_width": 1.,
            "layout_seed": self.layout_seed, "landmark_fractions": self.landmark_fractions.tolist(),
            "landmark_centers": self.landmark_centers.tolist(), "wall_half_width": .1,
            "actions": ["turn_left", "turn_right", "forward", "wait"],
            "action_probabilities": [.15, .15, .6, .1],
            "heading_order": ["east", "south", "west", "north"],
            "signal_contract": "speed,heading_onehot4,previous_action_onehot4,previous_reward0",
            "target": "terminal_query_XOR_terminal_room_parity",
            "permitted_inputs": ["RGB", "signals"],
            "excluded_inputs": ["context", "positions", "family", "query_label", "target"],
            "information_benchmark": "exact_uniform_room_translation_prior",
            "observer_reset_prior": "uniform_room_translation_of_fixed_origin_and_east_heading",
            "observer_noise_model": "deterministic_sensor_and_perfect_single_cue_event",
            "resolution_control": "same_physical_actions_and_sensor_samples_skip_lattice_subcells"}

    def transition(self, position, heading, action):
        """Apply a physical action; walls block forward motion outside portals."""
        position = np.asarray(position, dtype=np.float64)
        if (position.shape != (2,) or not np.isfinite(position).all()
                or heading not in range(4) or action not in range(4)):
            raise ValueError("Invalid physical state or action")
        if action in (0, 1):
            return position.copy(), (heading + (-1 if action == 0 else 1)) % 4
        if action == 3:
            return position.copy(), heading
        indices = np.rint((position-self.origin)/self.cell_size).astype(np.int64)
        if not np.allclose(self.origin+indices*self.cell_size, position, rtol=0., atol=1e-12):
            raise ValueError("Position is outside the declared lattice")
        proposed = self.origin+(indices+self.directions[heading]*int(1/self.cell_size))*self.cell_size
        if not 0 < proposed[1] < self.room_length:
            return position.copy(), heading
        if proposed[0] % self.room_length == 0 and abs(proposed[1]-self.room_length/2) >= 1.:
            return position.copy(), heading
        low, high = sorted((position[0], proposed[0]))
        crosses_wall = (np.floor(low/self.room_length) != np.floor(high/self.room_length)
                        or low % self.room_length == 0 or high % self.room_length == 0)
        in_portal = abs(position[1]-self.room_length/2) < 1.
        if proposed[0] != position[0] and crosses_wall and not in_portal:
            return position.copy(), heading
        proposed[0] %= self.rooms*self.room_length
        return proposed, heading

    def render(self, position, heading):
        """Sample a fixed physical sensor; room identity never enters rendering."""
        position = np.asarray(position, dtype=np.float64)
        if position.shape != (2,) or not np.isfinite(position).all() or heading not in range(4):
            raise ValueError("Invalid rendering state")
        forward = self.directions[heading]
        right = self.directions[(heading+1) % 4]
        x = (position[0]+self.sensor_right*right[0]+self.sensor_forward*forward[0]) % self.room_length
        y = position[1]+self.sensor_right*right[1]+self.sensor_forward*forward[1]
        rgb = np.empty((7, 7, 3), dtype=np.float64)
        rgb[:] = [.05, .08, .1]
        for center, color in zip(self.landmark_centers, ([.7, .2, .1], [.1, .6, .7])):
            dx = (x-center[0]+self.room_length/2) % self.room_length-self.room_length/2
            intensity = np.exp(-.5*(dx*dx+(y-center[1])**2))
            rgb += intensity[..., None]*np.asarray(color)
        vertical_wall = (np.minimum(x, self.room_length-x) <= .1) & (abs(y-self.room_length/2) >= 1.)
        rgb[vertical_wall | (y <= .1) | (y >= self.room_length-.1)] = [.8, .8, .8]
        frame = np.clip(rgb, 0., 1.).astype(np.float32).reshape(147)
        frame[:6] = 0.  # Permanent reserved cue/query components in every condition.
        return frame

    def generate(self, *, nfamilies=8, steps=24, seed=0, role="training", cue=True,
                 max_mem_bytes=512*2**20):
        """Return separate observation arrays and analyst labels, with no inferred truth."""
        roles = {"training": 0, "fitting": 1, "validation": 2, "testing": 3}
        if (type(nfamilies) is not int or not 1 <= nfamilies <= 96
                or type(steps) is not int or not 1 <= steps <= 64 or role not in roles
                or type(seed) is not int or seed < 0 or type(cue) is not bool):
            raise ValueError("Invalid physical bank dimensions, role, seed, or cue condition")
        episodes, frames = nfamilies*self.rooms*2, steps+1
        returned_bytes = episodes*frames*(157*4+3*8)+episodes*24
        if not 0 < max_mem_bytes <= 512*2**20 or 2*returned_bytes+2**20 > max_mem_bytes:
            raise MemoryError("Physical trajectory bank exceeds its preallocation memory cap")
        rng = np.random.default_rng(np.random.SeedSequence([seed, roles[role]]))
        obs = np.empty((episodes, frames, 147), dtype=np.float32)
        signals = np.zeros((episodes, frames, 10), dtype=np.float32)
        positions = np.empty((episodes, frames, 2), dtype=np.float64)
        context = np.empty((episodes, frames), dtype=np.int64)
        family_ids = np.repeat(np.arange(nfamilies, dtype=np.int64), self.rooms*2)
        queries = np.tile(np.array([0, 1], dtype=np.int64), nfamilies*self.rooms)
        for family in range(nfamilies):
            actions = rng.choice(4, steps, p=[.15, .15, .6, .1])
            # Simulate one physical path. Translate it exactly into every room.
            path = np.empty((frames, 2), dtype=np.float64)
            headings = np.empty(frames, dtype=np.int64)
            path[0], headings[0] = self.origin, 0
            for time, action in enumerate(actions, 1):
                path[time], headings[time] = self.transition(path[time-1], int(headings[time-1]), int(action))
            base_frames = np.stack([self.render(position, int(heading)) for position, heading in zip(path, headings)])
            for room in range(self.rooms):
                for query in (0, 1):
                    index = family*self.rooms*2+room*2+query
                    positions[index] = path
                    positions[index, :, 0] = (path[:, 0]+room*self.room_length) % (self.rooms*self.room_length)
                    context[index] = np.floor(positions[index, :, 0]/self.room_length).astype(np.int64)
                    obs[index] = base_frames
                    if cue:
                        symbol = room/(self.rooms-1)
                        obs[index, 0, :3] = [symbol, 1-symbol, 1.]
                    obs[index, -1, 3:6] = [query, 1-query, 1.]
                    signals[index, np.arange(frames), 1+headings] = 1.
                    signals[index, 1:, 0] = np.any(path[1:] != path[:-1], axis=1)
                    signals[index, np.arange(1, frames), 5+actions] = 1.
        target = queries ^ (context[:, -1] % 2)
        return {"obs": obs, "signals": signals, "context": context, "positions": positions,
                "family": family_ids, "query": queries, "target": target}

    def context_beliefs(self, obs, signals, *, cue=True, max_mem_bytes=512*2**20):
        """Exact current-room posterior from the public reset prior and inputs.

        Translation equivariance permits one canonical path and R hypotheses.
        The initial cue weights hypotheses once. Deterministic actions permute
        them after portal crossings. No analyst labels enter this calculation.
        Peak: input arrays twice, E*T*R*8 posterior bytes, and 1 MiB reserve.
        """
        if (not isinstance(obs, np.ndarray) or not isinstance(signals, np.ndarray)
                or obs.ndim != 3 or obs.shape[-1] != 147 or signals.shape != (*obs.shape[:2], 10)
                or not 1 <= obs.shape[0] <= 96*8*2 or not 2 <= obs.shape[1] <= 65
                or not np.issubdtype(obs.dtype, np.floating)
                or not np.issubdtype(signals.dtype, np.floating) or type(cue) is not bool):
            raise ValueError("Invalid observation or signal bank")
        episodes, frames = obs.shape[:2]
        estimate = 2*(obs.nbytes+signals.nbytes)+episodes*frames*self.rooms*8+2**20
        if not 0 < max_mem_bytes <= 512*2**20 or estimate > max_mem_bytes:
            raise MemoryError("History observer exceeds its preallocation memory cap")
        if not np.isfinite(obs).all() or np.any((obs < 0) | (obs > 1)):
            raise ValueError("Invalid observation values")
        if not np.isfinite(signals).all():
            raise ValueError("Invalid signal values")
        posterior = np.zeros((episodes, frames, self.rooms), dtype=np.float64)
        translations = np.arange(self.rooms)
        for episode in range(episodes):
            weights = np.full(self.rooms, 1/self.rooms, dtype=np.float64)
            if cue:
                for room in range(self.rooms):
                    symbol = room/(self.rooms-1)
                    expected_cue = np.asarray([symbol, 1-symbol, 1.], dtype=np.float32)
                    if not np.array_equal(obs[episode, 0, :3], expected_cue):
                        weights[room] = 0.
                if weights.sum() == 0:
                    raise ValueError("Impossible initial cue observation")
                weights /= weights.sum()
            position, heading = self.origin.copy(), 0
            for time in range(frames):
                expected_signals = np.zeros(10, dtype=np.float32)
                if time:
                    action_code = signals[episode, time, 5:9]
                    action = int(action_code.argmax())
                    if not np.array_equal(action_code, np.eye(4, dtype=np.float32)[action]):
                        raise ValueError("Unrecognized previous-action signal")
                    previous = position
                    position, heading = self.transition(position, heading, action)
                    expected_signals[0] = np.any(position != previous)
                    expected_signals[5+action] = 1.
                expected_signals[1+heading] = 1.
                if not np.array_equal(signals[episode, time], expected_signals):
                    raise ValueError("Impossible heading, speed, reset, or reward signal")
                expected = self.render(position, heading)
                if time == 0 and cue:
                    # Initial symbols were checked against the declared likelihood above.
                    expected[:3] = obs[episode, time, :3]
                if time == frames-1:
                    query = obs[episode, time, 3]
                    if query not in (0., 1.):
                        raise ValueError("Unrecognized terminal query observation")
                    expected[3:6] = [query, 1-query, 1.]
                if not np.array_equal(obs[episode, time], expected):
                    raise ValueError("Impossible sensor observation under the declared history")
                current_room = int(position[0]//self.room_length)
                posterior[episode, time, (translations+current_room) % self.rooms] = weights
        return posterior
