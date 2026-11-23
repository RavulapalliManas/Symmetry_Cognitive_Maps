#!/usr/bin/env python3
"""Build a fixed path set (state indices + actions) for one world and one policy, and save it with
its manifest and checksum.

The shared probe set is `--policy random_walk --n 10000 --T 200 --seed 20261011` in the world of
the network being probed. Path j uses default_rng([seed, j]). Balance across lag is imposed where
the paper imposes it, at selection: stage2_retention.collect keeps at most --bin-quota eligible
states per lag bin and scores on cell-balanced subsets. A probe set is built once and never changed;
PathSet.load refuses a file whose checksum differs from its manifest.

Memory: 10,000 x 201 int32 states + 10,000 x 200 int8 actions = 10 MB; build time ~1 min.

usage: pathsets.py --side 6 --policy random_walk --n 10000 --T 200 --seed 20261011 --out DIR/name.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis import ceiling_exact as ce  # noqa: E402
from project7_retention import provenance, worlds  # noqa: E402
from project7_retention.generate import PathSet  # noqa: E402
from project7_retention.policies import Plan, RandomWalk, phase0_policies  # noqa: E402

PROBE_SEED = 20261011


def policy_by_name(world, name):
    for p in [RandomWalk()] + phase0_policies(Plan(world)):
        if p.name == name:
            return p
    raise KeyError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--side', type=int, default=6)
    ap.add_argument('--policy', default='random_walk')
    ap.add_argument('--n', type=int, default=10_000)
    ap.add_argument('--T', type=int, default=200)
    ap.add_argument('--seed', type=int, default=PROBE_SEED)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f'{out} exists; path sets are never overwritten')
    world = ce.build_world(worlds.make_env(a.side))
    ps = PathSet.generate(world, policy_by_name(world, a.policy), a.n, a.T, a.seed,
                          meta=dict(side=a.side, world='twin_room_translation'))
    ps.save(out)
    provenance.write(out.with_suffix('.provenance.json'), vars(a))
    print(out, ps.digest(), flush=True)


if __name__ == '__main__':
    main()
