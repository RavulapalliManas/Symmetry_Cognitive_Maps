#!/usr/bin/env python3
"""EXPLORATORY nuisance variants of planted_retention.py (registered in registration_c_exploratory.json before they
ran, after the registered design had shown shrinkage at every lag). planted_retention.py is not changed: this file
sets its nuisance constants or replaces its code generator, then calls its `levels` subcommand.

  iid      no base or run component: 499 nuisance units of independent N(0, 1) per step; signal noise per step only.
  norun    base and step components as registered, no run component in the nuisance (the signal keeps its run share).
  lowrank  nuisance of rank 20 + 20: base embedding G[base] W1 and run embedding R[run] W2 (G, R rank-20 Gaussian,
           W1, W2 random 20 x 499 scaled so each part has variance 0.5 per unit), plus independent step noise of SD
           0.1 per unit. The signal coordinate as registered.

Peak memory as planted_retention.py (bound 0.8 GB). CLI: planted_variants.py VARIANT levels ... (planted_retention's
levels arguments).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from project7_retention.analysis.diagnostics import planted_retention as pr  # noqa: E402

RANK = 20
_REGISTERED_FIXED = pr.fixed_parts


def lowrank_fixed(cs, rng):
    f = _REGISTERED_FIXED(cs, rng)
    nb = int(cs['base'].max()) + 1
    s = np.sqrt(0.5 / RANK)
    f.update(G=rng.standard_normal((nb, RANK)), W1=rng.standard_normal((RANK, pr.N_UNITS - 1)) * s,
             W2=rng.standard_normal((RANK, pr.N_UNITS - 1)) * s)
    return f


def lowrank_codes(cs, rho4, rng, fixed):
    n = len(cs['tid'])
    st = cs['state']
    y = np.where(cs['label'][st] == 0, 1.0, -1.0)
    _, s = pr.planted_profile(cs['lag'], rho4, cs['B4'])
    run = fixed['run']
    R = rng.standard_normal((run.max() + 1, RANK + 1))
    e = rng.standard_normal((n, pr.N_UNITS))
    sig = s * y + np.sqrt(1 - pr.RUN_SHARE) * e[:, 0] + np.sqrt(pr.RUN_SHARE) * R[run, 0]
    base = cs['base'][st]
    nuis = fixed['G'][base] @ fixed['W1'] + R[run, 1:] @ fixed['W2'] + 0.1 * e[:, 1:]
    H = (np.column_stack([sig, nuis]) @ fixed['Q']).astype(np.float32)
    return H, fixed['Ex'][base].astype(np.float32)


def apply(variant):
    if variant == 'iid':
        pr.NUIS_BASE, pr.NUIS_RUN, pr.NUIS_STEP, pr.RUN_SHARE = 0.0, 0.0, 1.0, 0.0
    elif variant == 'norun':
        pr.NUIS_RUN = 0.0
    elif variant == 'lowrank':
        pr.synth_codes = lowrank_codes
        pr.fixed_parts = lowrank_fixed
    else:
        raise SystemExit(f'unknown variant {variant}')


if __name__ == '__main__':
    v = sys.argv[1]
    apply(v)
    pr.main(sys.argv[2:])
