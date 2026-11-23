"""Movement policies. Each one is asked for one action per step, given the current state.

Interface: `begin(rng, T)` once per path, before the start state is drawn; then `act(t, key, rng)`
with key = (col, row, heading) of the current state. Actions are MiniGrid's
0 left, 1 right, 2 forward, 3 stop (pickup on floor, a no-op), the four the paper's walk uses.

`RandomWalk` is the paper's policy. It keeps the interface of utils/agent.RandomActionAgent (fixed
action probabilities, act[t] taken after obs[t]) but draws its T actions from the run's Generator in
`begin`, because collect_trajectory draws all actions before the start state; RandomActionAgent
uses numpy's global generator and env.reset() placement, so it cannot reproduce the stored paths.

The scripted policies plan on the exact-filter tables of ceiling_exact.build_world (states, `nxt`).
"""
from __future__ import annotations

from collections import deque

import numpy as np

from project5_symmetry.analysis import ceiling_exact as ce
from project5_symmetry.environments.arena import PAPER_ACTION_PROBS

LEFT, RIGHT, FORWARD, STOP = 0, 1, 2, 3
WALK_P = np.asarray(PAPER_ACTION_PROBS[:4], float) / sum(PAPER_ACTION_PROBS[:4])
STEP = {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}   # heading -> (dcol, drow); 0=E 1=S 2=W 3=N


class RandomWalk:
    name = 'random_walk'

    def __init__(self, n_actions: int = 7):
        p = np.asarray(PAPER_ACTION_PROBS[:n_actions], dtype=np.float64)
        self.n, self.p = n_actions, p / p.sum()

    def begin(self, rng, T):
        self.actions = rng.choice(self.n, size=T, p=self.p)

    def act(self, t, key, rng):
        return int(self.actions[t])


class Plan:
    """Room labels, shortest-path distances and the two primitive moves the scripted policies use."""

    def __init__(self, world: dict):
        self.w = world
        self.index = world['index']
        self.nxt = world['nxt']
        self.room = ce.room_label(world)                       # 0 = A, 1 = B, 2 = corridor or door
        self.cells = {(int(c), int(r)) for c, r, _ in world['states']}
        self.dist_room = [self._bfs(self.room == k) for k in (0, 1)]
        self.exit_dist = self._bfs(self.room == 2)

    def _bfs(self, target):
        """Fewest left/right/forward actions from each state to any target state."""
        n = len(target)
        back = [[] for _ in range(n)]
        for a in (LEFT, RIGHT, FORWARD):
            for i, j in enumerate(self.nxt[a]):
                if i != j:
                    back[j].append(i)
        d = np.full(n, np.iinfo(np.int64).max // 2, np.int64)
        q = deque(np.flatnonzero(target).tolist())
        d[list(q)] = 0
        while q:
            j = q.popleft()
            for i in back[j]:
                if d[i] > d[j] + 1:
                    d[i] = d[j] + 1
                    q.append(i)
        return d

    def toward(self, room, s, rng):
        d = self.dist_room[room]
        options = [(d[self.nxt[a, s]], a) for a in (LEFT, RIGHT, FORWARD)]
        best = min(o[0] for o in options)
        return int(rng.choice([a for v, a in options if v == best]))

    def walk(self, s, rng, stay_in=None):
        """One paper random-walk action; with stay_in set, a forward step out of that room becomes stop."""
        a = int(rng.choice(4, p=WALK_P))
        if stay_in is not None and a == FORWARD and self.room[self.nxt[FORWARD, s]] != stay_in:
            return STOP
        return a

    def free(self, col, row):
        return (col, row) in self.cells


class Alternation:
    """Random walk inside a room for a set number of steps, then the shortest path to the other room.

    stay = (steps in A, steps in B), counted as room states per visit. The policy leaves when the
    remaining budget equals the shortest exit, so a visit lasts the set number of steps when the
    agent can still reach the door in time; forward steps out of the room are blocked until then.
    A path that starts in a room counts the start as the first step of a visit; a path that starts
    in the corridor travels to a room drawn at random.
    """

    def __init__(self, plan: Plan, stay=(15, 15), name=None):
        self.plan, self.stay = plan, tuple(int(x) for x in stay)
        self.name = name or f'alternate_T{self.stay[0]}' + ('' if self.stay[0] == self.stay[1] else f'_{self.stay[1]}')

    def begin(self, rng, T):
        self.region, self.count, self.mode, self.target = None, 0, None, None

    def act(self, t, key, rng):
        p = self.plan
        s = p.index[key]
        room = int(p.room[s])
        if room != self.region:
            self.region, self.count = room, 0
            if room < 2 and (self.mode is None or room == self.target):
                self.mode = 'dwell'
        if room < 2:
            self.count += 1
        if self.mode is None:
            self.mode, self.target = 'travel', int(rng.integers(2))
        if self.mode == 'dwell':
            if self.stay[room] - self.count <= p.exit_dist[s] - 1:
                self.mode, self.target = 'travel', 1 - room
            else:
                return p.walk(s, rng, stay_in=room)
        return p.toward(self.target, s, rng)


class HomeBase:
    """Paper random walk inside the home room; outside it, a step toward home with probability beta."""

    def __init__(self, plan: Plan, home: int = 0, beta: float = 0.25):
        self.plan, self.home, self.beta = plan, int(home), float(beta)
        self.name = f'home_base_{"AB"[self.home]}_beta{self.beta:g}'

    def begin(self, rng, T):
        pass

    def act(self, t, key, rng):
        p = self.plan
        s = p.index[key]
        if p.room[s] != self.home and rng.random() < self.beta:
            return p.toward(self.home, s, rng)
        return p.walk(s, rng)


class WallFollow:
    """Right-hand rule. From the start, walk forward to a wall and turn left so the wall is on the
    right; then turn right where the right cell is open (and step through), go forward where the
    front is open, and otherwise turn left. Deterministic after the start state."""

    name = 'wall_follow_right'

    def __init__(self, plan: Plan):
        self.plan = plan

    def begin(self, rng, T):
        self.attached, self.turned_right = False, False

    def act(self, t, key, rng):
        c, r, h = key
        free = self.plan.free
        dc, dr = STEP[h]
        rc, rr = STEP[(h + 1) % 4]
        front, right = free(c + dc, r + dr), free(c + rc, r + rr)
        if not self.attached:
            if front:
                return FORWARD
            self.attached = True
            return LEFT
        if self.turned_right:
            self.turned_right = False
            if front:
                return FORWARD
        if right:
            self.turned_right = True
            return RIGHT
        return FORWARD if front else LEFT


def phase0_policies(plan: Plan) -> list:
    """The scripted policies of Phase 0 (4.1), in report order."""
    out = [HomeBase(plan, home=0, beta=0.25), WallFollow(plan)]
    out += [Alternation(plan, (T, T)) for T in (5, 10, 15, 30, 60)]
    out.append(Alternation(plan, (60, 5), name='long_A60_short_B5'))
    return out
