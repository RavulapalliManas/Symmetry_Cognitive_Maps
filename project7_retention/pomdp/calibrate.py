"""Calibration: set one knob of a world so that one oracle measure equals a target.

    event_bound(world, probs, latent, flag)      the matching statistic, from the exact oracle
    exit_bound(world, probs, latent)             `event_bound` at the exit events
    calibrate(build, lo, hi, target, measure)    bisection on one monotone knob

Matching statistic. An event is a (path, step) at which one registry latent, the flag, holds one
value. `event_bound` is the mean, over the events, of the oracle's `bound` on the latent: the
posterior probability of the true value given everything observed up to and including that
step. An exit event is a step at which the world's `exited` flag is set: the arrival on a door
cell after a visit to a room (matched.py defines the flag). A cue step of lagged.py is a step at
which its `timer` holds 0. ACCEPT is the owner's acceptance bar on |bound - target|.

Replication unit. Steps of one path share a start, a policy draw and a belief, so they are not
independent. The standard error is taken over paths: the mean per path with at least one event,
then the standard deviation of those means (ddof = 1) over the square root of their number. It
is the standard error of `mean_over_paths`; `mean` pools the events and is reported with it.

Random numbers. Path j is drawn from default_rng([seed, j]) (World.sample_paths): the policy's
actions first, then the start state, then one draw per stochastic transition. Observations are
drawn by World.observe with the same seed, on streams that are independent of the path draws. Two
worlds with the same states in the same order therefore share actions and start states, and two
worlds that also share the transitions share the paths.

Peak memory (stated before launch): the sampled views, n x (T + 1) x 147 x 8 bytes (n = 400,
T = 200: 95 MB; n = 2,000: 473 MB), plus the oracle's working set (oracle.py: about 12 arrays of
min(n, chunk) x N x 8 bytes, 18 MB at n = 400, N = 460, and its no-observation marginals,
(T + 1) x N x 8 bytes). Keep n at or under 4,000 for a 1 GB ceiling at N = 460. A world with
more states passes a smaller `chunk` (lagged.py states the arithmetic).
"""
from __future__ import annotations

import numpy as np

from project5_symmetry.environments.arena import PAPER_ACTION_PROBS
from project7_retention.policies import RandomWalk
from project7_retention.pomdp import oracle

WALK = tuple(PAPER_ACTION_PROBS[:4])       # left, right, forward, stop: the paper's random walk
ACCEPT = 0.02                              # the owner's bar: a route is matched when |bound - target| <= ACCEPT


def event_mean(values: np.ndarray, event: np.ndarray) -> dict:
    """Statistics of values (n, T + 1) at the events (n, T + 1) bool, path as replication unit.

    Returns mean (over events), n_events, n_paths (paths with at least one event),
    mean_over_paths and se (over those paths; nan with fewer than two), values and path (per
    event, in path order)."""
    path = np.nonzero(event)[0]
    v = values[event]
    count = np.bincount(path, minlength=len(values))
    per_path = np.bincount(path, v, minlength=len(values))[count > 0] / count[count > 0]
    m = len(per_path)
    return dict(mean=float(v.mean()) if v.size else float('nan'), n_events=int(v.size), n_paths=m,
                mean_over_paths=float(per_path.mean()) if m else float('nan'),
                se=float(per_path.std(ddof=1) / np.sqrt(m)) if m > 1 else float('nan'),
                values=v, path=path)


def event_bound(world, probs, latent, flag, value=1, n=400, T=200, seed=0, policy=None, chunk=500) -> dict:
    """The matching statistic of the module docstring on n sampled paths of T steps: the bound on
    `latent` at the steps where the registry latent `flag` has the label `value`.

    probs: (N, A) or (A,) action probabilities of the policy, for the oracle. policy: the object
    that draws the actions; None is the paper's random walk, whose probabilities are WALK.
    chunk: paths the oracle filters at a time. Returns `event_mean` of the bound at the events,
    plus n, T and seed."""
    policy = RandomWalk() if policy is None else policy
    states, actions = world.sample_paths(policy, n, T, seed)
    obs = world.observe(states, actions, seed)
    bound = oracle.run(world, probs, states, obs, latents=[latent], ks=(1,), chunk=chunk)[latent]['bound']
    del obs
    out = event_mean(bound, world.latents[flag].label[states] == value)
    return dict(out, n=n, T=T, seed=seed)


def exit_bound(world, probs, latent='side', n=400, T=200, seed=0, policy=None) -> dict:
    """`event_bound` at the exit events. The world must declare the `exited` flag."""
    return event_bound(world, probs, latent, 'exited', 1, n, T, seed, policy)


def calibrate(build, lo, hi, target, measure, tol=0.005, max_iter=30) -> dict:
    """Bisection on one knob x in [lo, hi]: build(x) -> World, measure(world) -> float, monotone
    in x (either direction). Stops at the first x with |measure - target| <= tol.

    Returns knob, achieved (the measure at `knob`), converged (|achieved - target| <= tol),
    n_calls (number of worlds measured) and history: one dict per measured world with the
    bracket (lo, hi) it was drawn from, the knob and the measure, in call order.

    Raises ValueError when the target is not between measure(build(lo)) and measure(build(hi)):
    no knob in the bracket reaches it, and an end is never returned in its place. With
    max_iter exhausted the last midpoint is returned with converged = False."""
    if not lo < hi:
        raise ValueError('the bracket needs lo < hi')
    ends = [float(measure(build(x))) for x in (lo, hi)]
    history = [dict(lo=lo, hi=hi, knob=x, measure=m) for x, m in zip((lo, hi), ends)]
    if not min(ends) <= target <= max(ends):
        raise ValueError(f'target {target} is not bracketed: the measure is {ends[0]:.6g} at '
                         f'{lo} and {ends[1]:.6g} at {hi}')
    rising = ends[1] > ends[0]
    x, m = min(zip((lo, hi), ends), key=lambda e: abs(e[1] - target))
    for _ in range(max_iter):
        if abs(m - target) <= tol:
            break
        x = 0.5 * (lo + hi)
        m = float(measure(build(x)))
        history.append(dict(lo=lo, hi=hi, knob=x, measure=m))
        if (m < target) == rising:
            lo = x
        else:
            hi = x
    return dict(knob=x, achieved=m, converged=bool(abs(m - target) <= tol), n_calls=len(history),
                history=history)
