"""Finite-state calculators and float observations for approximate symmetry.

State order is (row, column, heading). Actions are MiniGrid left/right/forward/stop.
The observer sees SpeedHD, not those primitive actions. It integrates hidden turns.
Memory: views S*147*8 bytes; paired-state dynamic programming < 12*S*S*8 bytes.
At S=500 this is below 24 MB. No trajectories or checkpoints accumulate here.
"""
from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import logsumexp

from project5_symmetry.environments.arena import PAPER_ACTION_PROBS
from project5_symmetry.environments.compartment_arenas import A0, B0, SIZE, make_compartment_env
from project5_symmetry.environments.hd_encodings import _matrix


@dataclass(frozen=True)
class Condition:
    name: str = 'baseline'
    dial: str = 'baseline'
    mode: str = 'translation'
    hd_mode: str = 'full'
    placement: str = 'centre'
    contrast: float = 0.
    epsilon: float = 0.
    q: float = 0.
    sigma: float = 0.

    def __post_init__(self):
        if not 0 <= self.q <= 1 or not 0 <= self.contrast <= 1:
            raise ValueError('q and contrast must lie in [0, 1]')
        if self.sigma < 0 or self.epsilon < 0:
            raise ValueError('sigma and epsilon must be nonnegative')


def conditions():
    grid = {'baseline': Condition()}
    for placement in ('corner', 'wall', 'centre'):
        for contrast in (.1, .25, .5, 1.):
            name = f'landmark_{placement}_c{contrast:g}'
            grid[name] = Condition(name, 'landmark', placement=placement, contrast=contrast)
    for d in (1, 3, 10, 30):
        for q in (.25, .5):
            name = f'tint_d{d}_q{q:g}'
            grid[name] = Condition(name, 'tint', epsilon=d*.05/np.sqrt(147), q=q, sigma=.05)
    return grid


def tint_value(epsilon, q, sigma, gate_known=False):
    """Noise-normalized MSE gap, conditional on a silent current observation.

Unobserved iid future gates give q**2, since E[target|B]-E[target|A]=q*epsilon.
The spec's q factor instead conditions both predictors on the future gate.
"""
    if sigma <= 0:
        raise ValueError('normalization requires positive noise variance')
    return (q if gate_known else q*q) * epsilon**2 / (4*sigma**2)


class Maze:
    def __init__(self, condition=Condition(), env=None):
        self.condition = condition
        env = env or make_compartment_env(condition.mode)
        env.reset(seed=0)
        inner = env.unwrapped
        self.states = np.array([(r, c, h) for c, r in sorted(inner.passable_positions)
                                for h in range(4)], dtype=int)
        self.index = {tuple(s): i for i, s in enumerate(self.states)}
        self.room = np.full(len(self.states), -1, dtype=int)
        self.local = np.full((len(self.states), 2), -1, dtype=int)
        self.twin = np.full(len(self.states), -1, dtype=int)
        self.views = []
        self.next = np.empty((len(self.states), 4), dtype=int)
        for i, (r, c, h) in enumerate(self.states):
            inner.agent_pos = np.array([c, r]); inner.agent_dir = int(h)
            self.views.append(env.observation(inner.gen_obs())['image'].reshape(-1) / 255.)
            for a in range(4):
                inner.agent_pos = np.array([c, r]); inner.agent_dir = int(h)
                inner.step(a)
                cc, rr = inner.agent_pos
                self.next[i, a] = self.index[(rr, cc, inner.agent_dir)]
            if hasattr(inner, 'room_a'):
                room = 0 if (r, c) in inner.room_a else 1 if (r, c) in inner.room_b else -1
                self.room[i] = room
                if room >= 0:
                    pos, hh = inner.group_action((r, c), h)
                    self.twin[i] = self.index[(*pos, hh)]
                    rr, cc = (r, c) if room == 0 else pos
                    self.local[i] = (rr - A0[0], cc - A0[1])
        self.views = np.asarray(self.views)
        self.heading_code = _matrix(condition.hd_mode).T[self.states[:, 2]]
        aa = np.flatnonzero(self.room == 0)
        self.pairs = np.column_stack([aa, self.twin[aa]])
        self.changed = np.zeros(len(self.states), dtype=bool)
        if condition.contrast:
            # Render one changed Floor identity, then interpolate *float* RGB views.
            # These placements are fixed before enumeration; no geometry is changed.
            from minigrid.core.world_object import Floor
            loc = {'corner': (0, 0), 'wall': (0, 3), 'centre': (2, 2)}[condition.placement]
            rr, cc = B0[0] + loc[0], B0[1] + loc[1]
            inner.grid.set(cc, rr, Floor('green'))
            for i, (r, c, h) in enumerate(self.states):
                inner.agent_pos = np.array([c, r]); inner.agent_dir = int(h)
                view = env.observation(inner.gen_obs())['image'].reshape(-1) / 255.
                self.changed[i] = np.any(np.abs(view - self.views[i]) > 1e-10)
                self.views[i] += condition.contrast * (view - self.views[i])
        self.silent = np.zeros(len(self.states), dtype=bool)
        for a, b in self.pairs:
            same = np.allclose(self.views[a], self.views[b], atol=1e-10)
            same &= np.array_equal(self.heading_code[a], self.heading_code[b])
            self.silent[[a, b]] = same
        self.probs = np.asarray(PAPER_ACTION_PROBS[:4], dtype=float)
        self.probs /= self.probs.sum()
        env.close()

    def sample(self, length, rng, probe=False):
        """Uniform starts and fresh iid cue gates/noise on every generated path."""
        actions = rng.choice(4, size=length, p=self.probs)
        states = np.empty(length+1, dtype=int)
        states[0] = rng.integers(len(self.states))
        for t, a in enumerate(actions):
            states[t+1] = self.next[states[t], a]
        return self.observe(states, actions, rng, probe)

    def observe(self, states, actions, rng, probe=False):
        c = self.condition
        gate = rng.random(len(states)) < c.q
        if probe:
            gate[:] = False
            previous, entered = -1, None
            for t, s in enumerate(states):
                room = self.room[s]
                if room >= 0 and room != previous and t > 0:
                    entered = t
                gate[t] = entered is not None and room >= 0 and t-entered < 10
                previous = room
        obs = self.views[states].copy()
        obs += (gate & (self.room[states] == 1))[:, None] * c.epsilon
        obs += rng.normal(0, c.sigma, obs.shape)
        act = np.column_stack([actions == 2, self.heading_code[states[:-1]]]).astype(np.float32)
        return dict(obs=obs.astype(np.float32), act_enc=act, state=np.asarray(states),
                    pos=self.states[states, 1::-1], heading=self.states[states, 2], cue_on=gate)

    def filter(self, obs, act, prior=None, return_beliefs=False, probe=False):
        """Posterior after obs[t], SpeedHD[t]. Never read true positions or cue gates.

The returned ceiling is max(P(A),P(B))/P(A or B), because evaluation conditions
on room-interior steps. Corridor posterior is not mislabeled as room A.
        Probe inputs augment the latent state with time since room entry (capped at
        ten). The observer gets the schedule, never the realized gate or true room.
"""
        original_n = len(self.states)
        b = np.full(original_n, 1/original_n) if prior is None else np.asarray(prior, float).copy()
        if b.shape != (original_n,) or np.any(b < 0) or b.sum() <= 0:
            raise ValueError('invalid initial distribution')
        b /= b.sum()
        state_ids = np.arange(original_n)
        transitions = self.next
        if probe:
            state_ids = np.repeat(state_ids, 11)
            age = np.tile(np.arange(11), original_n)
            transitions = self.next[state_ids]*11
            for a in range(4):
                destination = self.next[state_ids, a]
                entry = (self.room[destination] >= 0) & (self.room[destination] != self.room[state_ids])
                next_age = np.where(entry, 0, np.minimum(age+1, 10))
                transitions[:, a] += next_age
            expanded = np.zeros((original_n, 11)); expanded[:, 10] = b
            b = expanded.ravel()
        n = len(b)
        rooms = self.room[state_ids]
        views = self.views[state_ids]
        lb = np.full(n, -np.inf)
        np.log(b, out=lb, where=b > 0)
        c = self.condition
        result = []
        for t, (view, signal) in enumerate(zip(obs, act)):
            if t:
                weights = self.probs * ((np.arange(4) == 2) == bool(act[t-1, 0]))
                weights /= weights.sum()
                prediction = np.full(n, -np.inf)
                for a in range(4):
                    if weights[a]:
                        np.logaddexp.at(prediction, transitions[:, a], lb+np.log(weights[a]))
                lb = prediction
            match = np.all(np.isclose(self.heading_code[state_ids], signal[1:]), axis=1)
            delta = views - view
            shift = (rooms == 1)*c.epsilon
            if probe:
                delta = delta+((age < 10)*shift)[:, None]
                shift = np.zeros_like(shift)
            if c.sigma:
                ll0 = -.5*np.square(delta).sum(1)/c.sigma**2
                shifted = delta + shift[:, None]
                ll1 = -.5*np.square(shifted).sum(1)/c.sigma**2
                if c.q == 0:
                    ll = ll0
                elif c.q == 1:
                    ll = ll1
                else:
                    ll = np.logaddexp(np.log1p(-c.q)+ll0, np.log(c.q)+ll1)
            else:
                ok0 = np.all(np.abs(delta) < 1e-6, axis=1)
                ok1 = np.all(np.abs(delta+shift[:, None]) < 1e-6, axis=1)
                likelihood = (1-c.q)*ok0 + c.q*ok1
                ll = np.full(n, -np.inf)
                np.log(likelihood, out=ll, where=likelihood > 0)
            lb += ll; lb[~match] = -np.inf
            z = logsumexp(lb)
            if not np.isfinite(z):
                raise ValueError(f'impossible observation at step {t}; check rendering/noise/encoding')
            lb -= z
            b = np.exp(lb)
            mass = np.array([b[rooms == r].sum() for r in (0, 1)])
            state_belief = b.reshape(original_n, 11).sum(1) if probe else b
            result.append(state_belief.copy() if return_beliefs else
                          mass.max()/mass.sum() if mass.sum() else np.nan)
        return np.asarray(result)

    def value(self, k=5, loss_floor=None):
        """Exact paired-action enumeration, uniform over silent cell-heading pairs.

V uses float pixel MEAN squared error and the trainer's lags 0..k. V_future
uses the spec's lags 1..k. Future gates are marginalized before squaring.
This is the paired primitive-action estimand, not a general SpeedHD Bayes risk:
SpeedHD can hide turns and future compass inputs can themselves reveal room.
"""
        if k < 0 or (loss_floor is not None and loss_floor <= 0):
            raise ValueError('k must be nonnegative and loss_floor positive')
        c = self.condition
        means = self.views + (self.room == 1)[:, None]*c.q*c.epsilon
        # No S*S*147 allocation: squared distances from inner products.
        norm = np.square(means).sum(1)
        cost = np.maximum(norm[:, None]+norm[None, :]-2*means@means.T, 0)/(4*means.shape[1])
        in_b = self.room == 1
        cost_known = cost+c.q*(1-c.q)*c.epsilon**2/4*(in_b[:, None] != in_b[None, :])
        pairs = self.pairs[self.silent[self.pairs[:, 0]]]
        if not len(pairs):
            return dict(V=np.nan, V_future=np.nan, v=np.nan, n_silent=0,
                        f=float(self.changed[self.room == 1].mean()), V_gate_known=np.nan,
                        v_tint_noise=None, v_tint_noise_gate_known=None,
                        k=k, loss_floor=loss_floor, condition=asdict(c))
        values, known_values = [0.], [0.]
        future, future_known = cost, cost_known
        for _ in range(k):
            future = sum(p*future[self.next[:, a, None], self.next[None, :, a]]
                         for a, p in enumerate(self.probs))
            values.append(float(future[pairs[:, 0], pairs[:, 1]].mean()))
            future_known = sum(p*future_known[self.next[:, a, None], self.next[None, :, a]]
                               for a, p in enumerate(self.probs))
            known_values.append(float(future_known[pairs[:, 0], pairs[:, 1]].mean()))
        V = float(np.mean(values))
        return dict(V=V, V_future=float(np.mean(values[1:])) if k else 0.,
                    v=V/loss_floor if loss_floor is not None else np.nan,
                    n_silent=len(pairs), f=float(self.changed[self.room == 1].mean()),
                    V_gate_known=float(np.mean(known_values)),
                    v_tint_noise=tint_value(c.epsilon, c.q, c.sigma) if c.sigma else None,
                    v_tint_noise_gate_known=tint_value(c.epsilon, c.q, c.sigma, True) if c.sigma else None,
                    k=k, loss_floor=loss_floor, condition=asdict(c))
