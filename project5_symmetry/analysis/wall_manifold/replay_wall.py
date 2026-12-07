"""Probe whether wall continuation weights change geometry under yoked histories."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from goal_transfer_checkpoint import exact_inputs
from wall_manifold import distance_metrics, geometry, mean_states
from wall_train import LAYOUTS, SEEDS, SensoryPredictor, experience, render

KEYS = (157_803_401, 157_803_523)
PAIR = {False: ("open", "transparent"), True: ("marker", "solid")}


@torch.inference_mode()
def score(root, out):
    torch.set_num_threads(2)
    views, _ = exact_inputs("s1")
    rows = []
    for layout, visible in product(LAYOUTS, PAIR):
        permeable, blocking = PAIR[visible]
        geom = geometry(layout)
        marker = render(layout) if visible else np.zeros(views.shape[:2])
        raw = np.c_[views.mean(1), marker.mean(1)]
        batches = []
        for bank, key in enumerate(KEYS):
            x, ids, hit, _ = experience(views, layout, blocking, np.random.default_rng(key),
                                        length=96, batch=128)
            assert hit.sum() > 0 and x[hit, 147].min() == 1
            common = x.copy()
            common[hit, 147] = 0
            batches.append((bank, ids[20:-1], x, common))
        for seed, arm, step in product(SEEDS, (permeable, blocking), (0, 600)):
            weights = torch.load(root / f"{layout}_{arm}_{seed}_{step}.pt",
                                 weights_only=True, map_location="cpu")
            model = SensoryPredictor().eval()
            model.load_state_dict(weights["model"])
            for bank, ids, x, common in batches:
                for history, inp in (("blocked_attempts", x), ("common_feasible", common)):
                    native = mean_states(model.states(torch.from_numpy(inp))[20:-1].numpy(), ids)
                    vals, _ = distance_metrics(native, geom, raw)
                    rows.append(dict(layout=layout, arm=arm, visibility=visible, step=step,
                                     seed=seed, bank=bank, history=history, **vals))
    d = pd.DataFrame(rows)
    assert d.shape[0] == 512
    for visible, (open_arm, block_arm) in PAIR.items():
        z = d[d.visibility.eq(visible) & d.step.eq(0)].pivot(
            index=["layout", "seed", "bank", "history"], columns="arm",
            values=["seam_rho", "seam_gap", "geodesic_partial"])
        np.testing.assert_array_equal(z.xs(open_arm, axis=1, level=1),
                                      z.xs(block_arm, axis=1, level=1))
    d.to_csv(out / "replay_metrics.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    score(a.checkpoints, a.out)
