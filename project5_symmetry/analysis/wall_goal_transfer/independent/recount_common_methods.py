"""Primal ridge and independent Gaussian solves for the six-way source match."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.optimize import brentq

from recount_transfer import PENALTIES, S, U, partitions, predict

ROLES = ("blocking", "reservoir")
METHODS = ("full", "PCA", "RBF")


def squared_distances(first, second):
    delta = first[:, None] - second[None, :]
    return np.einsum("ijk,ijk->ij", delta, delta)


def gaussian(features, truth, folds):
    a, b, c, d = features
    pair_d = squared_distances(a[S], a[S])
    sigma_squared = np.square(np.median(np.sqrt(pair_d[np.triu_indices(len(S), 1)])))
    scale = -0.5 / sigma_squared
    cy = truth[S, :24].var(0)
    dev=[]
    v_cal=[]
    v_pred=[]
    for fit, cal, test in folds:
        anchors = b[fit]
        gram = np.exp(scale * squared_distances(anchors, anchors))
        centering = np.eye(len(fit)) - 1/len(fit)
        centered = centering @ gram @ centering
        strength = np.mean(np.diag(centered)) * PENALTIES
        labels = centering @ truth[fit]
        weights = np.stack([solve(centered + value * np.eye(len(fit)), labels, assume_a="pos")
                            for value in strength])
        def apply(new):
            cross = np.exp(scale * squared_distances(new, anchors))
            return (cross - gram.mean(0)) @ centering @ weights + truth[fit].mean(0)
        calibration = apply(c[cal])
        dev.append(np.mean((calibration[:,:,:24] - truth[cal, :24])**2 / cy, axis=(1,2)))
        v_cal.append(calibration[:,:,24:])
        v_pred.append(apply(d)[:,:,24:])
    lam = int(np.argmin(np.mean(dev,axis=0)))
    return [c[lam] for c in v_cal], [d[lam] for d in v_pred]


def predictions(features, truth, folds, method):
    if method == "RBF":
        return gaussian(features, truth, folds)
    if method == "PCA":
        atlas = features[0,S]
        origin = atlas.mean(0)
        offsets = atlas - origin
        covariance = offsets.T @ offsets
        _, u = np.linalg.eigh(covariance)
        features = (features - origin) @ u[:,-12:]
    _, _, calibration, evaluated = predict(features, truth, folds)
    return calibration, evaluated


def verify(base, out):
    reference=pd.read_csv(base/"results"/"matched_methods.csv").set_index(["layout","seed","role","method"]).sort_index()
    rows=[]
    discrepancy=0.
    gates=[]
    for layout in ("end_detour","doorway"):
        spec=np.load(base/"banks"/f"{layout}_design.npz")
        folds=list(partitions(spec["folds"]))
        truth=spec["wall"]
        target=truth[U,24:]
        variance=truth[S,24:].var(0)
        open_property=spec["open_field"][U,24:]
        residual=[]
        for j in range(len(variance)):
            design=np.column_stack([np.ones(len(U)),open_property[:,j]])
            fit=np.linalg.lstsq(design,target[:,j],rcond=None)[0]
            residual.append(target[:,j] - design@fit)
        residual=np.column_stack(residual)
        geometry=base/"banks"/f"{layout}_blind_attempted"
        recipe=json.loads((base/"results"/layout/"blind_attempted"/"reservoir.json").read_text())["recipe"]
        for seed in range(1001,1009):
            banks=(np.load(geometry/f"transparent_{seed}_600.npy"), np.load(geometry/f"res_{seed}_{recipe}.npy"))
            fitted={}
            for (role,bank),method in product(zip(ROLES,banks),METHODS):
                calibration, evaluation=predictions(bank,truth,folds,method)
                offsets=np.array([truth[fit,24:].mean(0) for fit,_,_ in folds])
                observed=[truth[ca,24:]-mu for (_,ca,_),mu in zip(folds,offsets,strict=True)]
                predicted=[c-mu for c,mu in zip(calibration,offsets,strict=True)]
                def loss_factory(y,x):
                    def risk(g):
                        return np.mean([np.mean((v-g*u)**2/variance) for v,u in zip(y,x,strict=True)])
                    return risk
                loss=loss_factory(observed,predicted)
                fitted[role,method]=(loss,offsets,evaluation)
            common=max(f[0](1) for f in fitted.values())
            eligible=bool(common<=.70 and common<=min(f[0](0) for f in fitted.values()))
            batch=[]
            for (role,method),(loss,offset,evaluation) in fitted.items():
                gain=brentq(lambda g:loss(g)-common-1e-13,0,1,xtol=1e-14) if eligible else np.nan
                estimate=offset[:,None,:]+gain*(evaluation-offset[:,None,:])
                if eligible:
                    assert abs(loss(gain)-common)<2e-13
                error=(estimate-truth[None,:,24:])**2/variance
                source=np.mean([err[te].mean() for err,(_,_,te) in zip(error,folds,strict=True)])
                nmse=error[:,U,:].mean()
                coef=np.mean((estimate[:,U,:] * residual).sum(1) / np.square(residual).sum(0))
                ref=reference.loc[(layout,seed,role,method)]
                compare=np.array([common,source,nmse,coef],float)
                ref_values=ref[["calibration","source","target","coef"]].to_numpy(float)
                np.testing.assert_allclose(compare,ref_values,rtol=0,atol=3e-9,equal_nan=True)
                assert eligible==bool(ref["eligible"])
                discrepancy=max(discrepancy,float(np.nanmax(abs(compare-ref_values))))
                batch.append(dict(layout=layout,seed=seed,role=role,method=method,eligible=eligible,
                                  source=float(source),target=float(nmse),coef=float(coef),common=float(common)))
            held=[r["source"] for r in batch]
            passed=bool(eligible and max(held)<=.75 and max(held)-min(held)<=.08)
            assert all(passed==bool(reference.loc[(layout,seed,r["role"],r["method"]),"matched_all"])
                       for r in batch)
            rows.extend([dict(**r,matched_all=passed) for r in batch])
            gates.append(dict(layout=layout,seed=seed,max_source=max(held),
                              source_gap=max(held)-min(held),passed=passed))
    assert len(rows)==len(reference)==96
    summary=[]
    data=pd.DataFrame(rows)
    for layout,b in data[data["matched_all"]].groupby("layout"):
        p=b.pivot(index="seed",columns=["role","method"],values="target")
        q=b.pivot(index="seed",columns=["role","method"],values="coef")
        for method in METHODS:
            w=p["reservoir",method]-p["blocking",method]
            c=q["blocking",method]-q["reservoir",method]
            summary.append(dict(layout=layout,method=method,n=len(w),paired_res_minus_block_nmse=float(w.median()),
                                num_blocker_wins=int((w>0).sum()),blocker_median=float(p["blocking",method].median()),
                                reservoir_median=float(p["reservoir",method].median()),
                                paired_block_minus_res_wall_coef=float(c.median())))
    result=dict(rows_reconstructed=len(rows),max_abs_error=discrepancy,gates=gates,comparisons=summary,rows=rows)
    out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="rows"},indent=2))


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("base",type=Path)
    a.add_argument("out",type=Path)
    args=a.parse_args()
    verify(args.base,args.out)
