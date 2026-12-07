"""Controlled routes and active evidence sampling on the existing MiniGrid tables.

Boundary: AgentInputs contains RGB and declared arrival signals only. Labels,
coordinates, route IDs, and observer beliefs remain analyst metadata. Active
signals are speed, axis heading, previous action (seven entries), previous
reward, and modeled energy. Energy is fixed within an episode in this version.
World arrays use N*(147*4 + 4*8 + 4*8) bytes, N<=1296. No dense N*N array.
"""
from __future__ import annotations

import copy
from collections import deque

import numpy as np

from map_dynamics.diagnostics import AgentInputs
from map_dynamics.transient import TransientTask, TrialBatch, TrialMetadata


class RouteTask(TransientTask):
    """Matched random routes constrained to cue and response waypoints."""
    def __init__(self, world, *, cue_step=0, cue_position=(4, 4), decision_position=(12, 7),
                 interference="none", interference_after=8, **kwargs):
        super().__init__(world, **kwargs)
        if type(cue_step) is not int or not 0 <= cue_step <= 16 or self.cue_duration != 1:
            raise ValueError("Series routes require one cue frame and nonnegative cue_step")
        if interference not in {"none", "distractor", "conflict"} or interference_after < 1:
            raise ValueError("Invalid interference protocol")
        self.cue_step, self.cue_position = cue_step, tuple(cue_position)
        self.decision_position = tuple(decision_position)
        self.interference, self.interference_after = interference, interference_after
        self._distances = {}
        for position in (self.cue_position, self.decision_position):
            self._distances[position] = self._distance(position)
        cue_states = np.flatnonzero(np.all(world.states[:, :2] == self.cue_position, axis=1))
        if not len(cue_states) or np.any(world.context[cue_states] != 0):
            raise ValueError("Cue position must be passable in the reference domain")
        self.effective_cue_reliability = float(self.cue_reliability_by_state[cue_states[0]])

    def contract(self):
        return {**super().contract(), "input_version": "series_forced_waypoints_v1",
                "cue_step": self.cue_step, "cue_position": list(self.cue_position),
                "decision_position": list(self.decision_position), "interference": self.interference,
                "interference_after": self.interference_after, "layout": self.world.layout}

    def _distance(self, position):
        goals = np.flatnonzero(np.all(self.world.states[:, :2] == position, axis=1)
                               & (self.world.context == 0))
        if not len(goals):
            raise ValueError("Waypoint must be passable in the reference domain")
        reverse = [[] for _ in self.world.states]
        for state, destinations in enumerate(self.world.next):
            if self.world.context[state] == 0:
                for destination in destinations:
                    if self.world.context[destination] == 0:
                        reverse[destination].append(state)
        distance = np.full(len(self.world.states), np.iinfo(np.int32).max, dtype=np.int32)
        distance[goals] = 0
        queue = deque(goals)
        while queue:
            destination = queue.popleft()
            for state in reverse[destination]:
                if distance[state] > distance[destination]+1:
                    distance[state] = distance[destination]+1
                    queue.append(state)
        return distance

    def _segment(self, start, position, steps, rng):
        distance = self._distances[position]
        if distance[start] > steps:
            raise ValueError("Route duration cannot reach the declared waypoint")
        states, actions = [], []
        current = start
        for remaining in range(steps, 0, -1):
            destinations = self.world.next[current]
            allowed = (self.world.context[destinations] == 0) & (distance[destinations] < remaining)
            probabilities = self.world.action_probs * allowed
            action = int(rng.choice(4, p=probabilities/probabilities.sum()))
            current = int(destinations[action])
            states.append(current)
            actions.append(action)
        return states, actions

    def batch(self, families, delay, seed):
        if type(families) is not int or not 1 <= families <= 96 or type(delay) is not int or not 0 <= delay <= 64:
            raise ValueError("Invalid bounded route batch")
        if self.interference != "none" and not self.interference_after < delay:
            raise ValueError("Interference must precede the response")
        rng = np.random.default_rng(seed)
        frames = self.cue_step+1+delay
        if frames > 65:
            raise ValueError("Route exceeds the declared frame limit")
        states = np.empty((families*4, frames), dtype=np.int64)
        signals = np.zeros((families*4, frames, 10), dtype=np.float32)
        context = np.tile([0, 0, 1, 1], families)
        query = np.tile([0, 1, 0, 1], families)
        heading = self.world.legacy.headings._matrix(self.heading).T
        for family in range(families):
            prefix, first_actions = self._segment(self.start, self.cue_position, self.cue_step, rng)
            cue_state = prefix[-1] if prefix else self.start
            suffix, last_actions = self._segment(cue_state, self.decision_position, delay, rng)
            path = np.array([self.start, *prefix, *suffix])
            actions = first_actions+last_actions
            row = family*4
            states[row:row+2] = path
            states[row+2:row+4] = self.world.twin[path]
            for index in range(row, row+4):
                positions = self.world.states[states[index], :2]
                signals[index, 1:, 0] = np.linalg.norm(np.diff(positions, axis=0), axis=1)
                signals[index, :, 1:5] = heading[self.world.states[states[index], 2]]
                signals[index, 1:, 5:9] = np.eye(4, dtype=np.float32)[actions]
        # Cue draws happen after route generation, so cue reliability cannot change routes.
        truth = np.repeat(rng.random(families) < self.effective_cue_reliability, 4)
        symbols = context ^ (~truth).astype(int)
        obs = self.world.views[states].copy()
        obs[:, :, :6] = 0
        obs[:, self.cue_step, 0] = self.cue_levels[symbols]
        obs[:, self.cue_step, 1] = self.cue_levels[1-symbols]
        obs[:, self.cue_step, 2] = 1
        if self.interference == "distractor":
            obs[:, self.cue_step+self.interference_after, :3] = [.25, .25, .5]
        elif self.interference == "conflict":
            obs[:, self.cue_step+self.interference_after, :3] = np.stack([1-context, context, np.ones(len(context))], -1)
        if delay:
            obs[:, -1, :3] = 1
        obs[:, -1, 3:6] = np.stack([query, 1-query, np.ones(len(query))], -1)
        target = query if self.rule == "shared_rule" else query ^ context
        return TrialBatch(AgentInputs(obs, signals), TrialMetadata(
            states, np.repeat(np.arange(families), 4), context, query, target, symbols))

    def context_beliefs(self, agent):
        if not isinstance(agent, AgentInputs):
            raise TypeError("Observer accepts AgentInputs only")
        result = np.full((*agent.obs.shape[:2], 2), .5)
        for row, obs in enumerate(agent.obs):
            symbol = int(obs[self.cue_step, 0] > obs[self.cue_step, 1])
            q = self.effective_cue_reliability if self.cue_contrast else .5
            result[row, self.cue_step:, symbol] = q
            result[row, self.cue_step:, 1-symbol] = 1-q
            if self.interference == "conflict":
                time = self.cue_step+self.interference_after
                correct_context = int(obs[time, 1] > obs[time, 0])
                result[row, time:, correct_context] = 1
                result[row, time:, 1-correct_context] = 0
        return result


class FixedHorizonCueTask(TransientTask):
    """Change cue age without changing route length, movement, or query timing.

    The delay argument is cue age at the final response. The underlying route
    always has horizon transitions. Repeated cue frames repeat one symbol draw.
    """
    def __init__(self, world, *, horizon=24, visibility="brief", **kwargs):
        if type(horizon) is not int or not 1 <= horizon <= 64 or visibility not in {"brief", "continuous"}:
            raise ValueError("Invalid fixed-horizon cue control")
        super().__init__(world, cue_duration=1, **kwargs)
        self.horizon, self.visibility, self.cue_step = horizon, visibility, 0

    def contract(self):
        return {**super().contract(), "input_version": "fixed_horizon_cue_age_v1",
                "horizon": self.horizon, "visibility": self.visibility,
                "cue_timing": "horizon_minus_delay_for_brief; every_frame_for_continuous"}

    def batch(self, families, delay, seed):
        if type(delay) is not int or not 0 <= delay <= self.horizon:
            raise ValueError("Cue age exceeds the fixed horizon")
        batch = super().batch(families, self.horizon, seed)
        self.cue_step = 0 if self.visibility == "continuous" else self.horizon-delay
        obs = batch.agent.obs.copy()
        obs[:, :, :3] = 0
        obs[:, -1, :3] = 1  # Response marker; a simultaneous cue replaces it.
        frames = slice(None) if self.visibility == "continuous" else slice(self.cue_step, self.cue_step+1)
        symbols = batch.analyst.cue_symbol
        obs[:, frames, 0] = self.cue_levels[symbols, None]
        obs[:, frames, 1] = self.cue_levels[1-symbols, None]
        obs[:, frames, 2] = 1
        return TrialBatch(AgentInputs(obs, batch.agent.motion), batch.analyst)

    def context_beliefs(self, agent):
        if not isinstance(agent, AgentInputs):
            raise TypeError("Observer accepts permitted inputs only")
        beliefs = np.full((*agent.obs.shape[:2], 2), .5)
        q = self.effective_cue_reliability if self.cue_contrast else .5
        for row, obs in enumerate(agent.obs):
            symbol = int(obs[self.cue_step, 0] > obs[self.cue_step, 1])
            beliefs[row, self.cue_step:, symbol] = q
            beliefs[row, self.cue_step:, 1-symbol] = 1-q
        return beliefs


class ActiveArena:
    """Agent-selected movement and responses; context follows physical state.

    Actions: left=0, right=1, forward=2, stay=3, response0=4,
    response1=5, claim_goal=6. All actions remain available at all states.
    Responses terminate at paired decision sites only. Goal claims terminate
    at paired goal sites only. Invalid attempts incur the ordinary step cost.
    """
    def __init__(self, world, *, cue_position=(7, 4), decision_position=(15, 8),
                 start_state=(10, 8, 0), cue_reliability=1., step_cost=.005,
                 checking_cost=0., max_steps=64, energy=1., goal_mode="checking",
                 food_position=(5, 8), other_position=(15, 5),
                 rule="context_specific_rule", evidence_after_step=None,
                 future_evidence="available"):
        if (not 0 <= cue_reliability <= 1 or not 0 <= energy <= 1
                or not 0 <= step_cost <= 1 or not 0 <= checking_cost <= 1
                or type(max_steps) is not int or not 1 <= max_steps <= 128
                or goal_mode not in {"checking", "needs"}):
            raise ValueError("Invalid active arena protocol")
        self.world, self.start_state = world, tuple(start_state)
        self.cue_position, self.decision_position = tuple(cue_position), tuple(decision_position)
        self.food_position, self.other_position = tuple(food_position), tuple(other_position)
        self.cue_reliability, self.step_cost, self.checking_cost = cue_reliability, step_cost, checking_cost
        self.max_steps, self.energy, self.goal_mode = max_steps, energy, goal_mode
        if (rule not in {"shared_rule", "context_specific_rule"}
                or future_evidence not in {"available", "absent"}
                or (evidence_after_step is not None and
                    (type(evidence_after_step) is not int or not 0 <= evidence_after_step <= max_steps))
                or (future_evidence == "absent" and evidence_after_step is None)):
            raise ValueError("Invalid active rule or evidence schedule")
        self.rule, self.evidence_after_step, self.future_evidence = rule, evidence_after_step, future_evidence
        self.start = self.index(self.start_state)
        if world.context[self.start] != 0:
            raise ValueError("Reference start must be in the upper domain")
        for position in (self.cue_position, self.decision_position, self.food_position, self.other_position):
            if not np.any(np.all(world.states[:, :2] == position, axis=1)):
                raise ValueError("Active site is not passable")
        self.rng = np.random.default_rng()
        self.done = True

    def index(self, state):
        matches = np.flatnonzero(np.all(self.world.states == state, axis=1))
        if len(matches) != 1:
            raise ValueError("State is not passable")
        return int(matches[0])

    def at(self, state, position):
        coordinates = tuple(self.world.states[state, :2])
        return coordinates in {position, (19-position[0], 19-position[1])}

    def contract(self):
        contract = {"version": "active_cue_goal_energy_v1", "layout": self.world.layout,
                **{key: getattr(self, key) for key in ("start_state", "cue_position", "decision_position",
                   "food_position", "other_position", "cue_reliability", "step_cost", "checking_cost",
                   "max_steps", "energy", "goal_mode")}, "actions": 7, "signals": 14,
                "energy_dynamics": "fixed_within_episode", "cue_sampling": "independent_at_reset_or_position_entry"}
        if self.rule != "context_specific_rule" or self.evidence_after_step is not None:
            contract.update(version="active_cue_goal_energy_evidence_v2", rule=self.rule,
                            evidence_after_step=self.evidence_after_step, future_evidence=self.future_evidence)
        return contract

    def cue_available(self, time):
        """A declared arrival-time gate, independent of latent state and actions."""
        return (self.future_evidence == "available" or self.evidence_after_step is None
                or time < self.evidence_after_step)

    def cue_event(self, time, encounter):
        cue = self._sample_cue() if encounter and self.cue_available(time) else None
        informative = cue is not None and self.cue_reliability != .5
        if informative:
            self.last_cue_time = time
        self.event = {"cue_encounter": bool(encounter),
                      "cue_encounter_time": time if encounter else None,
                      "cue_value": cue, "cue_informative": informative}
        return cue

    def emission(self, state, query, cue, action=None, speed=0., reward=0.):
        obs = self.world.views[state].copy()
        obs[:9] = 0
        if cue is not None:
            obs[:3] = [cue, 1-cue, 1]
        if self.at(state, self.decision_position) and self.goal_mode == "checking":
            obs[3:6] = [query, 1-query, 1]
        if self.goal_mode == "needs":
            if self.at(state, self.food_position):
                obs[6:9] = [1, 0, 1]
            elif self.at(state, self.other_position):
                obs[6:9] = [0, 1, 1]
        motion = np.zeros(14, dtype=np.float32)
        motion[0] = speed
        motion[1:5] = self.world.legacy.headings._matrix("axis").T[self.world.states[state, 2]]
        if action is not None:
            motion[5+action] = 1
        motion[-2:] = [reward, self.energy]
        return AgentInputs(obs, motion)

    def reset(self, *, seed=None, context=None, query=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        context = int(self.rng.integers(2)) if context is None else context
        self.query = int(self.rng.integers(2)) if query is None else query
        if context not in (0, 1) or self.query not in (0, 1):
            raise ValueError("Context and query are binary")
        self.state = self.start if context == 0 else int(self.world.twin[self.start])
        self.time, self.checks, self.done = 0, 0, False
        self.path_cost, self.last_cue_time = 0., None
        cue = self.cue_event(0, self.at(self.state, self.cue_position))
        return self.emission(self.state, self.query, cue), self.metadata()

    def _sample_cue(self):
        self.checks += 1
        return int(self.world.context[self.state]) ^ int(self.rng.random() >= self.cue_reliability)

    def transition(self, state, action):
        return int(self.world.next[state, action]) if action < 4 else state

    def payoff(self, state, action, cue_entry):
        reward = -self.step_cost-self.checking_cost*cue_entry
        terminal = False
        if self.goal_mode == "checking" and action in (4, 5) and self.at(state, self.decision_position):
            target = self.query if self.rule == "shared_rule" else self.query ^ int(self.world.context[state])
            reward += float(action-4 == target)
            terminal = True
        elif self.goal_mode == "needs" and action == 6:
            if self.at(state, self.food_position):
                reward += 1-self.energy
                terminal = True
            elif self.at(state, self.other_position):
                reward += self.energy
                terminal = True
        return reward, terminal

    def step(self, action):
        if self.done:
            raise RuntimeError("Call reset before stepping a finished episode")
        if type(action) not in (int, np.int64, np.int32) or not 0 <= action < 7:
            raise ValueError("Unknown active action")
        previous = self.state
        self.state = self.transition(previous, action)
        moved = not np.array_equal(self.world.states[previous, :2], self.world.states[self.state, :2])
        cue_entry = moved and self.at(self.state, self.cue_position)
        cue = self.cue_event(self.time+1, cue_entry)
        reward, terminated = self.payoff(self.state, action, cue_entry)
        self.path_cost += self.step_cost+self.checking_cost*cue_entry
        self.time += 1
        truncated = self.time >= self.max_steps and not terminated
        self.done = terminated or truncated
        return self.emission(self.state, self.query, cue, action, float(moved), reward), reward, terminated, truncated, self.metadata()

    def metadata(self):
        return {"state_id": self.state, "context": int(self.world.context[self.state]),
                "query": self.query, "steps": self.time, "checks": self.checks,
                **self.event, "path_cost": self.path_cost,
                "cue_age": None if self.last_cue_time is None else self.time-self.last_cue_time}

    def clone_state(self):
        return copy.deepcopy({"contract": self.contract(), "state": self.state, "query": self.query,
                              "time": self.time, "checks": self.checks, "done": self.done,
                              "path_cost": self.path_cost, "last_cue_time": self.last_cue_time,
                              "event": self.event,
                              "rng": self.rng.bit_generator.state})

    def restore_state(self, snapshot):
        if snapshot["contract"] != self.contract():
            raise ValueError("Active state contract differs")
        for key in ("state", "query", "time", "checks", "done", "path_cost", "last_cue_time", "event"):
            setattr(self, key, copy.deepcopy(snapshot[key]))
        self.rng.bit_generator.state = copy.deepcopy(snapshot["rng"])


class ActiveObserver:
    """Finite-state filter conditioned on chosen actions, never policy likelihoods.

    The known reset prior has two paired starts. Every candidate predicts all
    RGB/arrival channels, including cue absence, goal/query markers and feedback.
    Public protocol values are used; live latent environment state is not read.
    """
    def __init__(self, environment):
        self.env = ActiveArena(environment.world, **{key: value for key, value in environment.contract().items()
            if key in {"start_state", "cue_position", "decision_position", "food_position", "other_position",
                       "cue_reliability", "step_cost", "checking_cost", "max_steps", "energy", "goal_mode",
                       "rule", "evidence_after_step", "future_evidence"}})

    def reset(self, observation):
        self.time = 0
        self.belief = np.zeros(len(self.env.world.states))
        self.belief[[self.env.start, self.env.world.twin[self.env.start]]] = .5
        self._condition(observation, None)

    def _condition(self, observed, action):
        updated = np.zeros_like(self.belief)
        cue = int(observed.obs[0]) if observed.obs[2] == 1 else None
        query = int(observed.obs[3]) if observed.obs[5] == 1 else 0
        self.env.query = query
        for previous in np.flatnonzero(self.belief):
            state = previous if action is None else self.env.transition(previous, action)
            moved = not np.array_equal(self.env.world.states[previous, :2], self.env.world.states[state, :2])
            entry = self.env.at(state, self.env.cue_position) and (action is None or moved)
            if (entry and self.env.cue_available(self.time)) != (cue is not None):
                continue
            likelihood = 1.
            if cue is not None:
                likelihood = (self.env.cue_reliability if cue == self.env.world.context[state]
                              else 1-self.env.cue_reliability)
            reward = 0. if action is None else self.env.payoff(state, action, entry)[0]
            expected = self.env.emission(state, query, cue, action, float(moved), reward)
            if np.array_equal(expected.obs, observed.obs) and np.array_equal(expected.motion, observed.motion):
                updated[state] += self.belief[previous]*likelihood
        mass = updated.sum()
        if mass <= 0:
            raise ValueError("Active observation is impossible under the declared protocol")
        self.belief = updated/mass

    def step(self, action, observation):
        self.time += 1
        self._condition(observation, action)

    def context_belief(self):
        return np.array([self.belief[self.env.world.context == context].sum() for context in (0, 1)])
