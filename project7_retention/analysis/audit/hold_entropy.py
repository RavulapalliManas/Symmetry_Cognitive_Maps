#!/usr/bin/env python3
"""EXPLORATORY: is the hold-table latent's next value predictable from the current value and the action? (parent,
ledger "Hold vs world statistics", 22 Nov 2026). Same worlds, latents and held-out paths as hold_env.py (latch.world_of,
bridge.paths HELDOUT_STREAM, paths 1,400-2,399, T = 200). Plug-in conditional entropies in bits with the Miller-Madow
correction (+ (cells with counts - conditioning cells) / (2 n ln 2)), over transitions t -> t + 1 inside multi-class
alias groups (both states):
  H(L'|L)          persistence only
  H(L'|L,A)        latent and action
  H(L'|L,A,B)      plus the non-latent part of the state, B = the alias class (base) of the current state: what an
                   observer that knows everything but the latent knows (tracking by integration)
  H(L'|L,A,B,B')   plus the next state's alias class (a noiseless proxy for the next observation)
Beside them: P(L' != L) and H(L') (marginal of the next value).
CLI: hold_entropy.py --tags T ... --out FILE.json
Peak memory: the sampled paths (1,000 x 201 int32) and count tables: under 0.3 GB.
"""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

START, N_PATHS, T = 1400, 1000, 200


def cond_entropy(y, *xs):
    """H(y | xs) in bits, plug-in with Miller-Madow; xs are int arrays (empty: marginal)."""
    n = len(y)
    keys = list(zip(*xs)) if xs else [()] * n
    joint = Counter(zip(keys, y))
    marg = Counter(keys)
    h = 0.0
    for (k, _), c in joint.items():
        h -= c / n * math.log2(c / marg[k])
    return h + (len(joint) - len(marg)) / (2 * n * math.log(2))


def world_row(tag):
    from project7_retention.analysis.weights import latch as L
    from project7_retention.training import bridge
    tw, w, lat, lay, exp = L.world_of(tag)
    Lt = w.latents[lat]
    lab, base = np.asarray(Lt.label), np.asarray(Lt.base)
    size = np.bincount(base)
    st, ac = bridge.paths(w, N_PATHS, T, (bridge.HELDOUT_STREAM,), start=START)
    s0, s1 = st[:, :-1].ravel(), st[:, 1:].ravel()
    a = np.asarray(ac).reshape(len(st), -1)[:, :T]
    a = (a if a.ndim == 2 else a.argmax(-1)).ravel()
    keep = (size[base[s0]] >= 2) & (size[base[s1]] >= 2)
    l0, l1, b0, b1, a = lab[s0][keep], lab[s1][keep], base[s0][keep], base[s1][keep], a[keep]
    return dict(world=tag, experiment=exp, latent=lat, transitions=int(keep.sum()), values=int(lab.max() + 1),
                actions=int(w.A), p_change=float((l0 != l1).mean()), H_next=cond_entropy(l1),
                H_given_L=cond_entropy(l1, l0), H_given_L_A=cond_entropy(l1, l0, a),
                H_given_L_A_B=cond_entropy(l1, l0, a, b0), H_given_L_A_B_Bnext=cond_entropy(l1, l0, a, b0, b1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', nargs='+', required=True)
    ap.add_argument('--out', type=Path, required=True)
    x = ap.parse_args()
    if x.out.exists():
        raise FileExistsError(x.out)
    rows = [world_row(t) for t in x.tags]
    with open(x.out, 'x') as f:
        json.dump(dict(label='EXPLORATORY: latent predictability in the hold-table worlds', rows=rows), f, indent=1)
    for r in rows:
        print('%-20s n %7d p_change %.4f  H(L\')=%.3f  H(L\'|L)=%.4f  H(L\'|L,A)=%.4f  H(L\'|L,A,B)=%.4f  H(L\'|L,A,B,B\')=%.4f'
              % (r['world'], r['transitions'], r['p_change'], r['H_next'], r['H_given_L'], r['H_given_L_A'],
                 r['H_given_L_A_B'], r['H_given_L_A_B_Bnext']))


if __name__ == '__main__':
    main()
