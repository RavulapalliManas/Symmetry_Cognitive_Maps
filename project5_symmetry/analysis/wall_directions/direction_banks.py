"""Protected feature and goal banks for the fresh doorway test."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from itertools import combinations

import numpy as np
import torch

from fresh_wall import SEEDS
from goal_transfer_checkpoint import PARAMS, XY, exact_inputs
from sensory_score import weights
from wall_goal_features import OPEN, SOURCE, TARGET, reserve
from wall_goal_score import match, readout, three_grams, wall_coefs
from wall_manifold import mean_states
from wall_train import LAYOUTS, SensoryPredictor, experience

KEYS = (159711301, 159711407, 159711489, 159711561)
SETS = ("fresh_centers", "fresh_mixtures", "original_fields")
DRAWS = (4098, 4099)


def digest(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def designs(previous):
    out = {}
    dist = previous["distance"]
    ordinary = set(map(int, previous["goals"]))
    blocked = np.isin(XY[:, 1], LAYOUTS["doorway"])
    relevant = (XY[:, 0] >= 3) & (XY[:, 0] <= 9) & blocked
    untouched = np.array([i for i in np.flatnonzero(relevant) if i not in ordinary])
    assert len(untouched) == 50
    for name, seed in zip(SETS, (159683227, 159683243, 159683251), strict=True):
        rng = np.random.default_rng(seed)
        if name == "fresh_centers":
            pick = rng.permutation(untouched)[:48]
            centers = np.column_stack([pick, pick])
            mixing = np.ones(48)
        elif name == "fresh_mixtures":
            pool = np.flatnonzero((XY[:, 0] >= 5) & (XY[:, 0] <= 9) & blocked)
            pairs = np.array([(i,j) for i,j in combinations(pool,2) if OPEN[i,j] >= 4])
            centers = rng.permutation(pairs)[:48]
            mixing = rng.uniform(.35, .65, len(centers))
        else:
            centers = np.repeat(previous["goals"][:,None], 2, axis=1)
            mixing = np.ones(48)
        y, z = [np.exp(-.1 * d[:, centers[:,0]]) * mixing +
                np.exp(-.1 * d[:, centers[:,1]]) * (1 - mixing) for d in (dist, OPEN)]
        np.testing.assert_array_equal(y[SOURCE], z[SOURCE])
        assert np.min(np.max(z[TARGET] - y[TARGET], axis=0)) > .01
        folds = np.stack([rng.permutation(SOURCE) for _ in range(2)])
        out[name] = dict(centers=centers, weights=mixing, wall=y, open_field=z, folds=folds)
        wall_coefs(out[name])
    return out


@torch.inference_mode()
def run(out, ck, previous):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    specs = designs(dict(np.load(previous)))
    for name, spec in specs.items():
        np.savez_compressed(out / (name + ".npz"), **spec)
    views, _ = exact_inputs("s1")
    banks, tapes = {}, []
    for k in KEYS:
        x, ids, stop, tape = experience(views, "doorway", "transparent",
                                      np.random.default_rng(k), length=96, batch=384)
        assert stop.sum() > 0
        tapes.append(dict(key=k, action_tape=tape, inputs=digest(x),
                          positions=digest(ids), stops=int(stop.sum())))
        banks[k] = torch.from_numpy(x), ids
    assert len({x["inputs"] for x in tapes}) == 4

    scores = {name: [] for name in specs}
    for draw in DRAWS:
        params = weights(draw)
        for i, recipe in enumerate(PARAMS):
            b, c = reserve(banks, params, recipe, KEYS[1:3])
            np.save(out/f"development_{draw}_{i}.npy", np.stack([b,c]))
            grams,_ = three_grams(b,b,c,c,"full")
            for name,spec in specs.items():
                scores[name].append(dict(recipe=i, draw=draw, loss=readout(grams,spec)["dev"]))
    tune = {name: min(range(len(PARAMS)), key=lambda i: np.mean(
        [row["loss"] for row in vals if row["recipe"]==i])) for name,vals in scores.items()}
    (out/"reservoir.json").write_text(json.dumps(dict(selected=tune, scores=scores, recipes=PARAMS),indent=2))
    print("source-only reservoir selection", tune, flush=True)

    lineage = []
    for seed in SEEDS:
        for i in sorted(set(tune.values())):
            np.save(out/f"reservoir_{seed}_{i}.npy", reserve(banks, weights(seed+3000), PARAMS[i], KEYS))
        parent = torch.load(ck/f"parent_{seed}.pt",weights_only=True,map_location="cpu")
        trained = []
        for arm in ("transparent","open"):
            model = SensoryPredictor().eval()
            init = torch.load(ck/f"doorway_{arm}_{seed}_0.pt",weights_only=True,map_location="cpu")
            final = torch.load(ck/f"doorway_{arm}_{seed}_600.pt",weights_only=True,map_location="cpu")
            assert init["weights"] == final["initial"] == parent["weights"]
            trained.append(final)
            model.load_state_dict(final["model"])
            f = np.stack([mean_states(model.states(x)[20:-1].numpy(), ids[20:-1])
                          for x, ids in banks.values()])
            assert np.isfinite(f).all()
            np.save(out/f"{arm}_{seed}.npy", f)
            lineage.append(dict(arm=arm, seed=seed, initial=init["weights"], trained=final["weights"],
                                action_tape=final["action_hash"]))
        assert trained[0]["action_hash"] == trained[1]["action_hash"]
        print(seed, "features complete", flush=True)
    (out/"lineage.json").write_text(json.dumps(dict(probe_banks=tapes, trained=lineage),indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("checkpoints", type=Path)
    p.add_argument("original_design", type=Path)
    a = p.parse_args()
    run(a.out,a.checkpoints,a.original_design)
