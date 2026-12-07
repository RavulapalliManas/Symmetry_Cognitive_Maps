"""Exact finite differences of source-fitted cross-wall readouts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.spatial.distance import pdist

from pca_copy import PENALTIES
from wall_goal_features import SOURCE, TARGET
from wall_goal_score import coefficient, partitions, wall_coefs
from wall_train import LAYOUTS, SEEDS


def counterexample():
    u = np.tile([-1., 1.], 8)
    v = np.repeat(np.linspace(-1., 1., 8), 2)
    bias, stretch = .8, .36
    source = np.c_[u, v, np.zeros_like(u)]
    positive = np.c_[u, (1 + stretch) * v, np.full_like(u, np.sqrt(bias**2 + 4))]
    negative = np.c_[-u, (1 + stretch) * v, np.full_like(u, bias)]
    np.testing.assert_allclose(pdist(positive), pdist(negative), atol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(positive-source, axis=1),
                               np.linalg.norm(negative-source, axis=1), atol=1e-14)
    beta = np.linalg.solve(source.T @ source + .1*np.eye(3), source.T @ u)
    shape = [float(np.corrcoef(truth @ beta, u)[0,1]) for truth in (positive,negative)]
    np.testing.assert_allclose(shape, [1,-1], atol=1e-14)
    return dict(within_target_distance_equal=True, same_cell_distances_equal=True,
                target_readout_shape=shape)


def solve_feature(bank, ids, y, penalty, gain):
    s = bank[1, ids]
    avg = s.mean(0)
    b = s - avg
    t = bank[3,TARGET] - avg
    gram = b @ b.T
    c = t @ b.T
    alpha = solve(gram + np.trace(gram) / len(b) * penalty * np.eye(len(b)),
                  y-y.mean(0), assume_a="pos")
    return c, gain * alpha


def run(root, banks):
    rows = []
    error = 0.
    for layout in LAYOUTS:
        spec = dict(np.load(banks / f"{layout}_design.npz"))
        delta = wall_coefs(spec)
        y = spec["wall"][SOURCE,24:]
        p = banks / f"{layout}_blind_attempted"
        q = root / layout / "blind_attempted"
        for seed in SEEDS:
            t = np.load(q / f"seed_{seed}_predictions.npz")
            x = [np.load(p / f"{arm}_{seed}_600.npy") for arm in ("transparent","open")]
            for j,(tr,_,_) in enumerate(partitions(spec["folds"])):
                (c1, a1), (c0, a0) = [solve_feature(z, SOURCE[tr], y[tr],
                    PENALTIES[t["ridge"][i]], t["gains"][i]) for i,z in enumerate(x)]
                changed_cross = (c1-c0) @ ((a0+a1)/2)
                changed_fit = ((c0+c1)/2) @ (a1-a0)
                target_pred = t["predictions"][:2,j,TARGET]
                measured = (target_pred-y[tr].mean(0))*t["gains"][:2,None,None]
                observed = measured[0] - measured[1]
                error = max(error, float(np.max(np.abs(observed-changed_cross-changed_fit))))
                for i,g in enumerate(spec["goals"][24:]):
                    rows.append(dict(layout=layout, seed=seed, fold=j, goal=int(g),
                        delta_cross=coefficient(changed_cross, delta)[i],
                        delta_fit=coefficient(changed_fit, delta)[i],
                        observed=coefficient(observed, delta)[i]))
    assert error < 1e-8
    (root/"transport_checks.json").write_text(json.dumps(
        dict(max_decomposition_error=error, counterexample=counterexample()),indent=2))
    pd.DataFrame(rows).to_csv(root/"transport.csv",index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results",type=Path)
    p.add_argument("banks",type=Path)
    a=p.parse_args()
    run(a.results,a.banks)
