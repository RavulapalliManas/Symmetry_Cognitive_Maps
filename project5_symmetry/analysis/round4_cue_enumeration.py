#!/usr/bin/env python3
"""Round 4 manipulation pre-check (program/DESIGN_round4_cue_20261006.md): single-view room identification
under the room-B tint cue, by enumeration over every room-interior state of the rotated two-room maze.

Views: environments/overfolding.Maze(mode='rotation') renders (imported, not modified), cross-checked bit-for-bit
against the training store (obs at the stored (pos, heading)). For each tint and each room state s, N draws of
x = v_s + tint * [s in B] + sigma * z are classified by the Bayes posterior over all room-interior states
(uniform prior; equal-variance Gaussian likelihood), either from the view alone or from view + true heading
one-hot (full signal). Reported: accuracy pooled over states, worst state, and Phi(d'/2), the exact accuracy for
a pair of identical views.

Peak memory: N x S_room x 8 B per state (2000 x 288 x 8 = 4.6 MB) + views; < 200 MB with torch-free numpy.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

from project5_symmetry.environments.overfolding import Condition, Maze

SIGMA, NPIX = 0.05, 147


def dprime(t):
    return t * math.sqrt(NPIX) / SIGMA


def store_check(maze, store_dir, n_files):
    """Every stored obs equals the Maze render at its (pos, heading), as 8-bit values."""
    files = sorted(glob.glob(str(Path(store_dir) / 'traj_*.npz')))[:n_files]
    n, bad, maxerr = 0, 0, 0.0
    for f in files:
        z = np.load(f)
        for (c, r), h, o in zip(z['pos'], z['heading'], z['obs']):
            i = maze.index.get((int(r), int(c), int(h)))
            if i is None:
                bad += 1
                continue
            maxerr = max(maxerr, float(np.abs(o - maze.views[i]).max()))
            n += 1
    u8 = float(np.abs(maze.views * 255 - np.round(maze.views * 255)).max())
    return dict(files=len(files), steps_matched=n, steps_unmatched=bad, max_abs_err_store_vs_render=maxerr,
                max_render_dev_from_8bit=u8)


def identify(maze, tint, n_draws, rng, use_heading):
    rooms = maze.room
    idx = np.flatnonzero(rooms >= 0)
    means = maze.views[idx] + tint * (rooms[idx] == 1)[:, None]
    hd = maze.heading_code[idx]
    lab = rooms[idx]
    mnorm = (means ** 2).sum(1)
    correct, per_state = 0, []
    for k, s in enumerate(idx):
        x = means[k] + SIGMA * rng.standard_normal((n_draws, NPIX))
        # -||x - m||^2 / 2 sigma^2 up to a per-draw constant
        ll = (x @ means.T - 0.5 * mnorm[None, :]) / SIGMA ** 2
        if use_heading:
            ll[:, ~np.all(hd == hd[k], axis=1)] = -np.inf
        la, lb = logsumexp(ll[:, lab == 0], axis=1), logsumexp(ll[:, lab == 1], axis=1)
        ok = (lb > la) if lab[k] == 1 else (la > lb)
        per_state.append(float(ok.mean()))
        correct += int(ok.sum())
    per_state = np.array(per_state)
    return dict(accuracy=correct / (len(idx) * n_draws), worst_state=float(per_state.min()),
                n_states=int(len(idx)), n_room_A=int((lab == 0).sum()), n_room_B=int((lab == 1).sum()),
                n_draws_per_state=n_draws, n_total=int(len(idx) * n_draws),
                errors=int(len(idx) * n_draws - correct))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--store', required=True, help='compartment/rotation store (for the render cross-check)')
    ap.add_argument('--n-files', type=int, default=50)
    ap.add_argument('--n-draws', type=int, default=2000)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    maze = Maze(Condition(name='rotation', mode='rotation'))
    res = {'store_check': store_check(maze, a.store, a.n_files)}
    room = maze.room
    silent = maze.pairs[maze.silent[maze.pairs[:, 0]]]
    same_view = [np.array_equal(maze.views[i], maze.views[j]) for i, j in maze.pairs]
    res['pairs'] = dict(n_pairs=int(len(maze.pairs)), n_identical_view=int(sum(same_view)),
                        n_silent_view_and_heading=int(len(silent)))
    tints = {'nominal_dprime6_float': 6 * SIGMA / math.sqrt(NPIX)}
    tints['nominal_after_8bit'] = round(255 * tints['nominal_dprime6_float']) / 255
    tints['chosen_7of255'] = 7 / 255
    rng = np.random.default_rng(20261006)
    res['tints'] = {}
    for name, t in tints.items():
        d = dprime(t)
        res['tints'][name] = dict(tint=t, tint_x255=255 * t, d_prime=d, phi_half_dprime=float(norm.cdf(d / 2)),
                                  view_only=identify(maze, t, a.n_draws, rng, False),
                                  view_and_heading=identify(maze, t, a.n_draws, rng, True))
        print(name, json.dumps(res['tints'][name]), flush=True)
    res['n_room_states'] = int((room >= 0).sum())
    with open(a.out, 'x') as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res['store_check']), json.dumps(res['pairs']))


if __name__ == '__main__':
    main()
