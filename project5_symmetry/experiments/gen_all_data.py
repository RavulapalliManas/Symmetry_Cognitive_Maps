#!/usr/bin/env python3
"""Generate every trajectory dataset the L40S session needs (GPU_PLAN.md), on CPU, before any GPU
time is paid for. Resumable: generate_dataset skips files that already exist.

Layout under --root (matches the drivers' --data-root expectations):
    symmetry/{s1,s2,s4}            run_hd_invariance.py  (J1, J2, J5)
    symmetry/a2                    annulus with C2 landmarks (J4)
    compartment/{translation,rotation}   run_multi.py --groups compartment (J3)

Measured 2026-10-02 on cpu-angad: 122 ms per trajectory, 3 KB compressed; 10,000 trajectories
are about 30 MB. Peak memory per worker: about 60 MB.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.environments.compartment_arenas import make_compartment_env  # noqa: E402
from project5_symmetry.environments.generate_trajectories import generate_dataset  # noqa: E402
from project5_symmetry.environments.topology_arenas_c2 import make_annulus_c2_env  # noqa: E402
from project5_symmetry.experiments.run_ensemble_sweep import build_env  # noqa: E402

T = 200


def count(d: Path) -> int:
    return len(list(d.glob("traj_*.npz")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--n-traj", type=int, default=10_000)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    root = Path(a.root)
    jobs = []
    for cond in ("s1", "s2", "s4"):
        jobs.append((root / "symmetry" / cond, build_env(cond, 18), None, None))
    jobs.append((root / "symmetry" / "a2", make_annulus_c2_env(), make_annulus_c2_env, {}))
    for mode in ("translation", "rotation"):
        jobs.append((root / "compartment" / mode, make_compartment_env(mode), make_compartment_env, {"mode": mode}))
    for d, env, factory, kw in jobs:
        generate_dataset(env, n_traj=a.n_traj, T=T, out_dir=str(d), n_workers=a.workers,
                         desc=d.name, env_factory=factory, factory_kwargs=kw)
        n = count(d)
        assert n == a.n_traj, f"{d}: {n} files, expected {a.n_traj}"
        print(f"OK {d}: {n} trajectories", flush=True)


if __name__ == "__main__":
    main()
