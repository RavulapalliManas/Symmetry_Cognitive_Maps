"""Exact finite-state observers that bound multi-step view forecasts on a lattice world.

The world is the namespace from torus_study.build_world: states (S, 3) as
(x, y, heading), deterministic transitions next (S, 4) for actions 0-3, and
views (S, 147). The bank is a torus_study.make_bank dictionary. The observers
read only learner inputs (obs, motion, visible); bank['states'] is never read.

Evidence per frame: the view when visible, the heading one-hot, the realized
speed, and the action that produced the arrival (motion channels 0, 1-4, 5-8).
Starts are uniform over states, so a uniform prior at frame 0 is exact.

    history   Bayes filter over the full permitted history up to the anchor.
    current   Inputs at the anchor frame only; the prior is the exact marginal
              at that frame (uniform start propagated by the policy).

Future movement at the forecast steps is either supplied (`future='given'`, the
rollout of Levenstein et al. 2024, whose network receives "the prospective
sequence of future speed and head direction") or withheld (`future='withheld'`,
marginalized under the policy). With future movement given, the forecast of step
k also conditions on the motion inputs of steps 1..k, as a rollout network does.
A true-state oracle has zero error when future movement is given.

Memory: beliefs n_trajectories x S x 8 bytes (256 x 1296: 2.7 MB); forecasts
n x anchors x horizon x 147 x 8 bytes (256 x 5 x 5 x 147: 7.5 MB).
"""
from __future__ import annotations

import numpy as np


def _tables(world):
    position = world.states[:, :2]
    speed = np.abs(position[world.next] - position[:, None]).sum(-1)    # (S, 4)
    heading = world.states[world.next, 2]                                # (S, 4)
    lookup = {}
    view_id = np.empty(len(world.states), dtype=np.int64)
    for s, view in enumerate(world.views):
        view_id[s] = lookup.setdefault(view.tobytes(), len(lookup))
    return speed, heading, view_id, lookup


def _step(belief, world, actions):
    """Propagate (n, S) beliefs through one known action per row."""
    n, S = belief.shape
    out = np.zeros_like(belief)
    destination = world.next[:, actions].T                               # (n, S)
    np.add.at(out, (np.repeat(np.arange(n), S), destination.ravel()), belief.ravel())
    return out


def _transition(world, tables, belief, actions, motion_t, use_heading=True):
    """Exact one-step update: keep predecessors whose (speed, arrival heading) match, then move."""
    speed, heading, _, _ = tables
    ok = speed[:, actions].T == motion_t[:, :1]
    if use_heading:
        ok &= heading[:, actions].T == motion_t[:, 1:5].argmax(1)[:, None]
    return _step(belief * ok, world, actions)


def _view_likelihood(tables, obs_t, visible_t, S):
    _, _, view_id, lookup = tables
    like = np.ones((len(obs_t), S))
    for row, (view, shown) in enumerate(zip(obs_t, visible_t)):
        if shown:
            key = lookup.get(np.asarray(view, dtype=np.float32).tobytes())
            if key is None:
                raise ValueError('Observed view is not rendered by any state')
            like[row] = view_id == key
    return like


def _heading_likelihood(world, motion_t):
    return (world.states[None, :, 2] == motion_t[:, 1:5].argmax(1)[:, None]).astype(float)


def _normalize(belief):
    total = belief.sum(1, keepdims=True)
    if np.any(total <= 0):
        raise ValueError('Inputs have zero probability under the declared world model')
    return belief / total


def policy_matrix(world, probabilities):
    S = len(world.states)
    P = np.zeros((S, S))
    for a, p in enumerate(probabilities):
        np.add.at(P, (np.arange(S), world.next[:, a]), p)
    return P


def forecasts(world, bank, anchors, horizon, probabilities, future='given', heading=True, window=None):
    """Observer forecasts (n, anchors, horizon, 147) and anchor entropies (n, anchors), per observer.

    heading=False drops the allocentric heading channel from the evidence; turns remain
    known through the action identities, so heading is integrated but never observed.

    window=w limits the history observer to the inputs of frames anchor - w .. anchor,
    starting from the exact marginal at frame anchor - w - 1. window=0 reproduces the
    current observer; a window reaching frame 0 reproduces the full history. The gap
    this observer closes at small w is what a short input memory can earn without a map.
    """
    if future not in ('given', 'withheld'):
        raise ValueError("future must be 'given' or 'withheld'")
    if window is not None and window < 0:
        raise ValueError('window must be a non-negative number of frames')
    tables = _tables(world)
    obs, motion = bank['obs'], bank['motion']
    visible = bank.get('visible', np.ones(obs.shape[:2], bool))
    n, T = obs.shape[:2]
    S = len(world.states)
    actions = motion[:, :, 5:9].argmax(-1)                               # action arriving at frame t
    views = world.views.astype(np.float64)
    P = policy_matrix(world, probabilities)
    marginal = np.full(S, 1.0 / S)
    out = {name: (np.empty((n, len(anchors), horizon, 147)), np.empty((n, len(anchors))))
           for name in ('history', 'current')}

    def evidence(t):
        like = _view_likelihood(tables, obs[:, t], visible[:, t], S)
        return like * _heading_likelihood(world, motion[:, t]) if heading else like

    def forecast(belief, t):
        result = np.empty((n, horizon, 147))
        for k in range(horizon):
            if future == 'given':
                belief = _normalize(_transition(world, tables, belief, actions[:, t + k + 1], motion[:, t + k + 1], heading))
            else:
                belief = np.einsum('ns,st->nt', belief, P)
            result[:, k] = np.einsum('ns,sv->nv', belief, views)
        return result

    def entropy(belief):
        b = np.where(belief > 0, belief, 1.0)
        return -(belief * np.log2(b)).sum(1)

    def windowed(t, marginals):
        """Belief at frame t from the inputs of frames t - window .. t and the exact marginal before them."""
        t0 = t - window
        if t0 <= 0:
            b, first = _normalize(np.full((n, S), 1.0 / S) * evidence(0)), 1
        else:
            b, first = np.tile(marginals[t0 - 1], (n, 1)), t0
        for s in range(first, t + 1):
            b = _normalize(_transition(world, tables, b, actions[:, s], motion[:, s], heading) * evidence(s))
        return b

    marginals = [marginal]
    belief = _normalize(np.full((n, S), 1.0 / S) * evidence(0))
    for t in range(max(anchors) + 1):
        previous = marginal
        if t:
            belief = _normalize(_transition(world, tables, belief, actions[:, t], motion[:, t], heading) * evidence(t))
            marginal = np.einsum('s,st->t', marginal, P)
            marginals.append(marginal)
        if t in anchors:
            a = list(anchors).index(t)
            if t:
                local = _transition(world, tables, np.tile(previous, (n, 1)), actions[:, t], motion[:, t], heading)
            else:
                local = np.tile(marginal, (n, 1))
            local = _normalize(local * evidence(t))
            history = belief if window is None else windowed(t, marginals)
            for name, b in (('history', history), ('current', local)):
                out[name][0][:, a] = forecast(b, t)
                out[name][1][:, a] = entropy(b)
    return out


def targets(bank, anchors, horizon):
    obs = bank['obs']
    return np.stack([obs[:, a + 1:a + horizon + 1] for a in anchors], 1).astype(np.float64)


def cell_fields(world, bank, anchors, result, target):
    """Per-cell means over anchor samples: occupancy, entropies and forecast errors.

    Cells follow world.cells. Errors are mean squared errors over horizon and pixels.
    The map value of a cell is current-input error minus history error. Uses the
    analyst state labels in bank['states'] only to bin samples by cell.
    """
    cell = world.cell_of_state[bank['states'][:, list(anchors)]]           # (n, anchors)
    count = np.bincount(cell.ravel(), minlength=len(world.cells)).astype(float)

    def mean(values):
        total = np.bincount(cell.ravel(), weights=values.ravel(), minlength=len(world.cells))
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)

    error = {name: ((result[name][0] - target) ** 2).mean((-1, -2)) for name in ('history', 'current')}
    return {'occupancy': count / count.sum(),
            'history_entropy': mean(result['history'][1]), 'current_entropy': mean(result['current'][1]),
            'history_error': mean(error['history']), 'current_error': mean(error['current']),
            'map_value': mean(error['current'] - error['history'])}


def anchor_occupancy(world, probabilities, anchors):
    """Exact per-cell occupancy at the anchor frames from a uniform start under the policy."""
    P = policy_matrix(world, probabilities)
    marginal, total = np.full(len(world.states), 1.0 / len(world.states)), np.zeros(len(world.states))
    for t in range(max(anchors) + 1):
        if t:
            marginal = np.einsum('s,st->t', marginal, P)
        if t in anchors:
            total += marginal / len(anchors)
    return np.bincount(world.cell_of_state, weights=total, minlength=len(world.cells))
