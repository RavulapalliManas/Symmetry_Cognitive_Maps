#!/usr/bin/env python3
"""J4 / B1: train every head-direction encoding on the annulus with C2 landmarks.

Registers the condition 'a2' (AnnulusC2Arena, environments/topology_arenas_c2.py) inside this
process only, then runs run_hd_invariance.main() unchanged. Shared code is not modified, and no
other script sees 'a2'. The init seed for 'a2' comes from its index in the extended CONDITIONS
tuple, after s1, s2, s4, so it cannot collide with their seeds.

Prediction declared before training (NETWORK_ANALYSES_PLAN.md, B1): b1 = 1 for every encoding;
the neural loop winds once per physical revolution under full and parity, and twice under axis
and const.
Usage: run_annulus_c2.py --seeds a2=6 --data-root <root>/symmetry --out <runs>/annulus_c2
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import project5_symmetry.experiments.run_ensemble_sweep as E  # noqa: E402
import project5_symmetry.experiments.run_hd_invariance as R  # noqa: E402
from project5_symmetry.environments.topology_arenas_c2 import make_annulus_c2_env  # noqa: E402

R.CONDITIONS = tuple(R.CONDITIONS) + ("a2",)
_build_env = E.build_env


def build_env(condition, size=18):
    if condition == "a2":
        if size != 18:
            raise ValueError("the annulus-C2 arena exists at size 18 only")
        return make_annulus_c2_env(F=E.F)
    return _build_env(condition, size)


E.build_env = build_env

if __name__ == "__main__":
    R.main()
