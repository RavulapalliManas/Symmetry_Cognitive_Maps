"""Seed-level transfer and held-out prediction of transfer from geometry."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["eligible", "source_matched", "source_raw", "wall_matched", "wall_raw",
           "open_matched", "open_raw", "wall_coef_matched", "wall_coef_raw", "shape", "gain", "cal_target"]
INDEX = ["layout", "vis", "history", "method", "step", "seed"]


def signflip(v):
    signs = np.array(list(product((-1,1), repeat=len(v))))
    tol = 1e-12
    return float((np.abs(signs @ v) >= abs(v.sum()) - tol).mean())


def paired(scores):
    p = scores.pivot(index=INDEX, columns="role", values=METRICS)
    blocks = p.eligible.eq(1).all(axis=1)
    r = pd.DataFrame(index=p.index)
    r["calibration_valid"] = blocks
    r["source_max"] = p.source_matched.max(axis=1)
    r["source_diff_res"] = p.source_matched.blocking - p.source_matched.reservoir
    r["source_diff_perm"] = p.source_matched.blocking - p.source_matched.permeable
    r["matched_source"] = blocks & (r.source_diff_res.abs() <= .08) & (
        r.source_diff_perm.abs() <= .08) & (r.source_max <= .75)
    for other in ("reservoir", "permeable"):
        for key in ("wall_matched", "wall_raw", "open_matched", "wall_coef_matched",
                    "wall_coef_raw", "shape"):
            r[f"{other}_{key}"] = p[key].blocking - p[key][other]
    return r.reset_index()


def predict(geometry, p):
    g = geometry.pivot(index=["layout", "vis", "history", "step", "seed"],
                       columns="role", values="detour_partial")
    g = (g.blocking - g.permeable).rename("g_delta").reset_index()
    s = p.query("step>0 and method=='full' and matched_source").merge(g)
    output = []
    for history, sub in s.groupby("history"):
        labels = sub[["layout", "vis", "step"]].astype(str).agg("|".join,axis=1)
        x = pd.get_dummies(labels, dtype=float).to_numpy()
        x = np.c_[x, sub.source_diff_perm]
        z = np.c_[x,sub.g_delta]
        for response in ("permeable_wall_coef_matched", "permeable_wall_matched"):
            err, alt, slopes = [], [], []
            y = sub[response].to_numpy()
            for seed in sorted(sub.seed.unique()):
                hold = sub.seed.to_numpy() == seed
                fit_x = np.linalg.lstsq(x[~hold],y[~hold],rcond=None)[0]
                fit_z = np.linalg.lstsq(z[~hold],y[~hold],rcond=None)[0]
                err.append(float(np.square(y[hold]-x[hold]@fit_x).mean()))
                alt.append(float(np.square(y[hold]-z[hold]@fit_z).mean()))
                slopes.append(float(fit_z[-1]))
            output.append(dict(history=history, response=response, rows=len(sub),
                               baseline_mse=float(np.mean(err)), augmented_mse=float(np.mean(alt)),
                               skill=float(1-np.mean(alt)/np.mean(err)), cv_slopes=slopes,
                               paired_seed_mse_improvement=np.subtract(err,alt).tolist()))
    return output


def main(root):
    score_files = sorted(root.glob("*/*/scores.csv"))
    assert len(score_files) == 8
    scores = []
    for file in score_files:
        df = pd.read_csv(file)
        assert not df.duplicated(INDEX + ["role","fold","goal"]).any()
        grp = df.groupby(INDEX+["role"])[METRICS]
        assert grp.size().eq(240).all()
        scores.append(grp.mean().reset_index())
    m = pd.concat(scores, ignore_index=True)
    p = paired(m)
    m.to_csv(root/"seed_means.csv", index=False)
    p.to_csv(root/"paired_seed_effects.csv", index=False)
    geometry = pd.concat([pd.read_csv(s.with_name("geometry.csv")) for s in score_files])
    status = pd.concat([pd.read_csv(s.with_name("graph_status.csv")) for s in score_files])
    coverage = status.assign(complete=status[["blocking","permeable","reservoir"]].eq("ok").all(axis=1))
    coverage.to_csv(root/"method_status.csv",index=False)
    primary = p.query("step==600 and vis=='blind' and history=='attempted' and method=='full'")
    report = []
    for l,v in primary.groupby("layout"):
        a = v[v.matched_source]
        effect = a.reservoir_wall_matched
        assert len(v)==8
        report.append(dict(layout=l,n=int(len(a)), max_abs_source_gap=float(a.source_diff_res.abs().max()),
                           max_abs_permeable_source_gap=float(a.source_diff_perm.abs().max()),
                           min_wall_error_difference=float(effect.min()), max_wall_error_difference=float(effect.max()),
                           median_wall_error_difference=float(effect.median()),
                           reservoir_better=int(effect.gt(0).sum()), p=signflip(effect.to_numpy()) if len(a)==8 else None,
                           median_permeable_wall_error_difference=float(a.permeable_wall_matched.median()),
                           median_wall_coef_difference=float(a.reservoir_wall_coef_matched.median())))
    for order, row in enumerate(sorted(report,key=lambda x:x["p"] if x["p"] is not None else 1.)):
        row["holm"] = min(1., max((x["p"] or 1.) * (2-i) for i,x in enumerate(
            sorted(report,key=lambda x:x["p"] if x["p"] is not None else 1.)[:order+1]))) if row["p"] is not None else None
    (root/"summary.json").write_text(json.dumps({"primary":report,"out_of_parent_geometry":predict(geometry,p)},
                                               indent=2,allow_nan=False))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root",type=Path)
    main(a.parse_args().root)
