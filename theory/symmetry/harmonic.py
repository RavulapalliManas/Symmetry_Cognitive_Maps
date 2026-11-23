"""The head-direction harmonic quotient (theory/symmetry/NOTES.md, section 1), checked against the oracle.

Claim. Let G_arena be the rotation group of the arena (its landmark map and walls), acting on states
(cell, heading), and G_hd the rotations that leave the head-direction input unchanged:
(cos n theta, sin n theta) is unchanged by a rotation of 360 k / H degrees (H headings) exactly when
n k = 0 mod H. Under a rotation-invariant policy, two states are predictively equivalent (every future
stream of every channel has the same distribution) if they lie in one orbit of G_q = G_arena ∩ G_hd.
The check below also counts the converse: pairs that are equivalent without lying in one G_q orbit.

    groups(world)                 rotation steps of the arena, of the hd input, and their intersection
    rotation_perm(world, k)       the state permutation of a rotation by k heading steps
    check(world, h_max, probs)    bisimulation blocks (all channels, the oracle's definition of equal
                                  futures) against the G_q orbits: counts of agreeing and disagreeing pairs
    late_bound(world, ...)        the ideal observer's bound on the arena latent late in random-walk paths,
                                  against 1 / |G_q|

Memory: bisimulation keys N x (2 w + 1) int64 per round (w = nonzeros per row, 4): under 1 MB at N = 1,296;
pair counts by block are sums of squared class sizes, no pair arrays. late_bound: oracle.run on n paths,
about 12 x chunk x N x 8 bytes (n = 200, N = 1,296: 25 MB) plus the views n x (T + 1) x 147 x 8 (47 MB).
"""
from __future__ import annotations

import numpy as np

from project7_retention.pomdp import derived, oracle, symmetry_worlds as sw

WALK = sw.WALK


def _H(world) -> int:
    return int(world.pose[:, 2].max()) + 1


def rotation_perm(world, k: int) -> np.ndarray | None:
    """(N,) int: the state reached by rotating the arena by k heading steps, or None when that rotation
    does not map the cell set onto itself."""
    H, fam = _H(world), world.params['family']
    idx = {tuple(int(x) for x in p): i for i, p in enumerate(world.pose)}
    out = np.empty(world.N, np.int64)
    for i, (c, r, h) in enumerate(world.pose.tolist()):
        if fam == 'hex_arena':
            R = world.params['R']
            q, rr = sw.hex_rot(c - R, r - R, k)
            key = (q + R, rr + R, (h + k) % H)
        else:                                           # square arena: (c, r, h) -> (r, n + 1 - c, h - 1) per step
            n = int(world.pose[:, 0].max())
            for _ in range(k % 4):
                c, r, h = r, n + 1 - c, (h - 1) % 4
            key = (c, r, h)
        if key not in idx:
            return None
        out[i] = idx[key]
    return out


def _channel_invariant(world, g: np.ndarray, names) -> bool:
    return all(np.array_equal(world.channels[n].mean()[g], world.channels[n].mean()) for n in names)


def groups(world) -> dict:
    """Rotation steps k in 0..H-1. arena: the rotation keeps the cell set and every view (vision) and the
    transitions; hd: keeps the hd input (or no hd channel); quotient: both."""
    H = _H(world)
    nxt = world.deterministic_next()
    arena, hd = [], []
    for k in range(H):
        g = rotation_perm(world, k)
        if g is None:
            continue
        if all(np.array_equal(g[nxt[a]], nxt[a][g]) for a in range(world.A)) and \
                _channel_invariant(world, g, ['vision']):
            arena.append(k)
        if 'hd' not in world.channels or _channel_invariant(world, g, ['hd']):
            hd.append(k)
    return dict(H=H, arena=arena, hd=hd, quotient=sorted(set(arena) & set(hd)))


def orbits(world, steps) -> np.ndarray:
    """(N,) orbit id under the rotations `steps` (a group)."""
    base = np.arange(world.N)
    for k in steps:
        base = np.minimum(base, base[rotation_perm(world, k)])
    for k in steps:                                    # a second pass closes chains (the group is cyclic)
        base = np.minimum(base, base[rotation_perm(world, k)])
    return np.unique(base, return_inverse=True)[1].ravel()


def _same_pairs(a: np.ndarray, b: np.ndarray | None = None) -> int:
    """Number of unordered state pairs with equal a (and equal b when given)."""
    key = a if b is None else np.unique(np.stack([a, b], 1), axis=0, return_inverse=True)[1].ravel()
    c = np.bincount(key)
    return int((c * (c - 1) // 2).sum())


def check(world, h_max: int = 400, probs=WALK) -> dict:
    """Predictively equivalent states (probabilistic bisimulation of the policy chain, labels = the
    emission code of every state channel, inputs included) against the orbits of G_q."""
    gr = groups(world)
    label = derived.emission_code(world, derived.channel_names(world, include_inputs=True))
    bis = derived.bisimulation(world, probs, label, h_max=h_max)
    block = bis['rounds'][-1]
    orb = orbits(world, gr['quotient'])
    n_orbit, n_block, n_both = _same_pairs(orb), _same_pairs(block), _same_pairs(orb, block)
    return dict(groups=gr, order_quotient=len(gr['quotient']), N=world.N, converged=bool(bis['converged']),
                stable_round=int(bis['stable_round']), n_blocks=int(block.max()) + 1, n_orbits=int(orb.max()) + 1,
                pairs_same_orbit=n_orbit, pairs_same_block=n_block, pairs_both=n_both,
                orbit_pairs_split=n_orbit - n_both,      # predicted equivalent, found distinguishable
                extra_merges=n_block - n_both,           # equivalent without a G_q relation
                holds=bool(bis['converged'] and n_orbit == n_both == n_block))


def late_bound(world, latent: str, n: int = 200, T: int = 200, seed: int = 0, t_from: int = 150) -> dict:
    """Mean oracle bound on `latent` over steps t >= t_from of n random-walk paths, against 1 / |G_q ∩ G_latent|
    where G_latent is the latent's own orbit group (its K members)."""
    from project7_retention.policies import RandomWalk
    states, actions = world.sample_paths(RandomWalk(), n, T, seed)
    obs = world.observe(states, actions, seed)
    r = oracle.run(world, WALK, states, obs, latents=[latent], ks=(1,))[latent]
    K = world.latents[latent].K
    q = len(groups(world)['quotient'])
    pred = 1.0 / np.gcd(K, q) if q else 1.0
    late = r['bound'][:, t_from:]
    return dict(latent=latent, K=K, mean_late=float(late.mean()), sd_late=float(late.std()), n_steps=int(late.size),
                predicted_asymptote=float(pred), n=n, T=T, seed=seed, t_from=t_from)
