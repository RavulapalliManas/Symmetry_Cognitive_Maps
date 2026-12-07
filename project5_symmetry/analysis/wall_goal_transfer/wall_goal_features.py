"""Independent feature banks for source-only transfer at a wall."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist
import torch

from goal_transfer_checkpoint import N, PARAMS, XY, exact_inputs
from sensory_score import weights
from wall_manifold import mean_states
from wall_train import LAYOUTS, SEEDS, STAGES, SensoryPredictor, experience

KEYS = (158711301, 158711407, 158711489, 158711561)
HISTORIES = ("attempted", "feasible")
PAIR = {"blind": ("open", "transparent"), "visible": ("marker", "solid")}
SOURCE = np.flatnonzero(XY[:, 0] <= 9)
TARGET = np.flatnonzero(XY[:, 0] > 9)
OPEN = cdist(XY, XY, "cityblock")


def choice_design(layout):
    adjacency = OPEN == 1
    for row in LAYOUTS[layout]:
        i, j = (8 * 18 + row - 1, 9 * 18 + row - 1)
        adjacency[i, j] = adjacency[j, i] = False
    dist = shortest_path(adjacency, directed=False, unweighted=True)
    rng = np.random.default_rng(158683227)
    closed_both = np.isin(XY[:, 1], sorted(set.intersection(*(set(y) for y in LAYOUTS.values()))))
    pool = np.flatnonzero((XY[:, 0] >= 5) & (XY[:, 0] <= 9) & closed_both)
    assert len(pool) == 50
    goals = rng.permutation(pool)[:48]
    wall = np.exp(-.1 * dist[:, goals])
    open_field = np.exp(-.1 * OPEN[:, goals])
    np.testing.assert_array_equal(wall[SOURCE], open_field[SOURCE])
    assert np.all(np.max(open_field[TARGET] - wall[TARGET], axis=0) > .05)
    folds = np.stack([rng.permutation(SOURCE) for _ in range(2)])
    return dict(goals=goals, wall=wall, open_field=open_field, folds=folds, distance=dist)


def paired_banks(views, layout, blocking):
    banks = {}
    for k in KEYS:
        x, ids, hit, _ = experience(views, layout, blocking, np.random.default_rng(k),
                                    length=96, batch=384)
        assert np.count_nonzero(hit) and x[hit, 147].min() == 1
        feasible = x.copy()
        feasible[hit, 147] = 0
        banks[k] = (torch.from_numpy(x), torch.from_numpy(feasible), ids)
    return banks


@torch.inference_mode()
def reserve(banks, factors, recipe, roles):
    recurrent, inputs = factors
    rho, leak, scale = recipe
    out = []
    for k in roles:
        x, ids = banks[k]
        drive = (x @ inputs.T) * scale
        h = torch.zeros((x.shape[1], recurrent.shape[0]))
        z = torch.empty((*x.shape[:2], recurrent.shape[0]))
        for i, d in enumerate(drive):
            h = (1 - leak) * h + leak * ((h @ recurrent.T) * rho + d).tanh()
            z[i] = h
        out.append(mean_states(z[20:-1].numpy(), ids[20:-1]))
    return np.stack(out)


@torch.inference_mode()
def extract(checkpoints, out):
    torch.set_num_threads(2)
    out.mkdir(exist_ok=True)
    views, _ = exact_inputs("s1")
    lineage = []
    for layout in LAYOUTS:
        spec = choice_design(layout)
        np.savez_compressed(out / f"{layout}_design.npz", **spec)
        for vis, (permeable, blocking) in PAIR.items():
            tape = paired_banks(views, layout, blocking)
            for index, history in enumerate(HISTORIES):
                dest = out / f"{layout}_{vis}_{history}"
                dest.mkdir(exist_ok=True)
                banks = {k: (x[index], x[2]) for k, x in tape.items()}
                raw = np.stack([mean_states(x[20:-1].numpy(), ids[20:-1]) for x, ids in banks.values()])
                np.save(dest / "input.npy", raw)
                for draw, recipe in product((2978, 2979), range(len(PARAMS))):
                    factors = weights(draw)
                    a = reserve(banks, factors, PARAMS[recipe], KEYS[1:3])
                    np.save(dest / f"dev_{draw}_{recipe}.npy", a)
                for seed in SEEDS:
                    factors = weights(seed + 2000)
                    for recipe, config in enumerate(PARAMS):
                        a = reserve(banks, factors, config, KEYS)
                        np.save(dest / f"res_{seed}_{recipe}.npy", a)
                        # The held-out draws remain sealed: recipe selection reads only dev files.
                for seed, arm, stage in product(SEEDS, (permeable, blocking), STAGES):
                    ck = checkpoints / f"{layout}_{arm}_{seed}_{stage}.pt"
                    data = torch.load(ck, weights_only=True, map_location="cpu")
                    model = SensoryPredictor().eval()
                    model.load_state_dict(data["model"])
                    f = np.stack([mean_states(model.states(x)[20:-1].numpy(), ids[20:-1])
                                  for x, ids in banks.values()])
                    assert np.isfinite(f).all()
                    np.save(dest / f"{arm}_{seed}_{stage}.npy", f)
                    lineage.append(dict(layout=layout, vis=vis, history=history, arm=arm,
                                        seed=seed, step=stage, weights=data["weights"],
                                        bank_keys=KEYS))
                print(layout, vis, history, "ready", flush=True)
    (out / "lineage.json").write_text(json.dumps(lineage, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    extract(a.checkpoints, a.out)
