"""Independent reconstruction from keyed rows and dual ridge."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np


def check(source, result):
    sums = defaultdict(lambda: np.zeros(3))
    n = defaultdict(int)
    selected = {}
    columns = ("pearson", "mse", "raw_mse")
    with gzip.open(result / "rows.csv.gz", "rt") as file:
        for row in csv.DictReader(file):
            if int(row["phase"]) % 2:
                key = (row["world"], int(row["seed"]), row["arm"], row["edit"])
                sums[key] += tuple(float(row[col]) for col in columns)
                n[key] += 1
                if (row["arm"]=="conflict_joint" and row["edit"]=="parity"
                        and int(row["phase"])==1 and int(row["goal"])==24):
                    selected[row["world"],int(row["seed"]),int(row["fold"])] = float(row["pearson"])
    worst = 0.
    for (world, seed, arm), group in ((k[:3], k[-1]) for k in sums):
        assert n[world, seed, arm, group] == 240 * (2 if world == "s4" else 1)
    with (result / "paired_contrasts.csv").open() as file:
        for row in csv.DictReader(file):
            key = (row["world"], int(row["seed"]), row["arm"])
            metric = columns.index(row["metric"])
            avg = lambda edit: sums[*key, edit][metric] / n[*key, edit]
            ref = (avg("native") if row["reference"] == "native" else
                   np.median([avg(f"sham{i:02d}") for i in range(16)]))
            error = abs(avg(row["edit"]) - ref - float(row["delta"]))
            worst = max(worst, error)
    assert worst < 3e-14
    dual_gap = 0.
    shape_gap = 0.
    for world in ("s4","s2"):
        design = np.load(source/"scoring"/f"{world}_design.npz")
        ids, goals = design["ids"],design["goal"]
        for seed in range(981,989):
            artifact = np.load(source/"scoring"/f"{world}_{seed}_conflict_joint_1000.npz")
            a,b,c,d,e = artifact["arrays"][:,ids]
            for fold, (split, ends) in enumerate(zip(design["splits"],design["cuts"],strict=True)):
                fit, _, held = np.split(split,ends)
                x, y = b[fit,0], goals[fit,24]
                state_mean = x.mean(axis=0)
                x = x - state_mean
                k = np.inner(x,x)
                scale = k.trace()/len(x)
                rel = (1e-4,1e-3,1e-2,1e-1)[artifact["penalty"][fold,24]]
                coef = np.linalg.solve(k + scale*rel*np.eye(len(x)),y-y.mean())
                delta = (a[:,::2].sum(axis=1)-a[:,1::2].sum(axis=1)
                         +e[:,::2].sum(axis=1)-e[:,1::2].sum(axis=1))/ids.shape[1]
                edited = d[held,1]+delta[held]
                pred = y.mean() + np.inner(edited-state_mean,x)@coef
                test = goals[held,24]
                expected = np.corrcoef(pred,test)[0,1]
                shape_gap = max(shape_gap,abs(expected-selected[world,seed,fold]))
                # Directly compare the recomputed predictions with a primal solve.
                reg = scale*rel*np.eye(x.shape[1])
                w = np.linalg.solve(np.inner(x.T,x.T)+reg, np.inner(x.T,y-y.mean()))
                reconstructed = y.mean() + np.inner(edited-state_mean,w)
                dual_gap = max(dual_gap,float(np.max(np.abs(pred-reconstructed))))
    assert dual_gap < 1e-9 and shape_gap < 1e-9
    result_data = {"seed_edit_aggregates":len(sums), "worst_seed_contrast_abs_error":worst,
                   "dual_primal_folds":160,"worst_reconstructed_prediction_delta":dual_gap,
                   "worst_reconstructed_shape_delta":shape_gap}
    (result/"independent_check.json").write_text(json.dumps(result_data,indent=2)+"\n")
    print(result_data)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("result",type=Path)
    a=p.parse_args()
    check(a.source,a.result)
