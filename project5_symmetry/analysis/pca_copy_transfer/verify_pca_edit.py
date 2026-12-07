"""Reconstruct a held-out edit from the source readout and raw positions."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import orthogonal_procrustes, solve

from pca_copy import PENALTIES


def verify(root):
    diffs = []
    for world, trained in (("s2", 3), ("s4", 5)):
        exp = np.load(root / "edit" / f"{world}_design.npz")
        ids, y = exp["ids"], exp["goals"][:, 0]
        train, cal, held = np.split(exp["splits"][0], exp["cuts"])
        for model, seed, step in ([("trained", j, 80000) for j in range(trained)] +
                                  [("reservoir", j, 0) for j in (10, 11, 12)]):
            old = np.load(root / "raw" / f"{world}_{model}_{seed}_{step}.npz")
            edit = np.load(root / "edit" / f"{world}_{model}_{seed}.npz")
            a, b, c = [old[f"features_{bank}"] for bank in "abc"]
            d = edit["features_d"]
            _, _, vh = np.linalg.svd(a - a.mean(0), full_matrices=False)
            proj = vh[:12].T
            source = b[ids[train, 0]]
            m = source.mean(0)
            x = source - m
            y0 = y[train].mean()
            vari = np.square(x).sum() / len(x)
            regularized = [(x.T @ x + r * vari * np.eye(x.shape[1])) for r in PENALTIES]
            weights = [solve(h, x.T @ (y[train]-y0), assume_a="pos") for h in regularized]
            cal_prediction = (c[ids[cal, 0]]-m) @ np.stack(weights).T + y0
            w = weights[np.square(cal_prediction - y[cal,None]).mean(0).argmin()]
            for ph in range(1, ids.shape[1]):
                fit_target = a[ids[train, ph]]
                fit_source = a[ids[train, 0]]
                t = (fit_target-fit_target.mean(0)) @ proj
                s = (fit_source-fit_source.mean(0)) @ proj
                q, _ = orthogonal_procrustes(t, s)
                patch = ((d[ids[held, ph]] - fit_target.mean(0)) @ proj) @ (q-np.eye(12))
                direct = y0 + (d[ids[held, ph]] - m) @ w + patch @ (proj.T @ w)
                from_scorer = edit["aligned"][0, held, ph, 0]
                np.testing.assert_allclose(direct, from_scorer, rtol=0, atol=3e-8)
                diffs.append(float(np.max(np.abs(direct-from_scorer))))
    print(json.dumps({"independent_rebuilds": len(diffs), "largest_prediction_gap": max(diffs)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    verify(parser.parse_args().out)
