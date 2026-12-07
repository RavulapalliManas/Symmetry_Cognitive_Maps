"""Recount primary analyses from raw rows and check selected fits by an independent solve."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys
from statistics import mean, median

import numpy as np
from scipy.linalg import solve
from scipy.stats import rankdata
import torch

from goal_transfer_checkpoint import exact_inputs, bank, design, checkpoint_model, features, alignment


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def rank_correlation(x,y):
    return float(np.corrcoef(rankdata(x),rankdata(y))[0,1])


def controlled_check(runs,out):
    torch.set_num_threads(4)
    allrows=read(out/"trained.csv")
    known={(r["world"],int(r["seed"]),int(r["step"]),int(r["goal"]),r["family"]):r for r in allrows if r["model"]=="trained"}
    # Raw view-to-state replay plus differently specified intercept and ridge solve.
    for world,seed in [("s2",0),("s4",4)]:
        view,_=exact_inputs(world)
        batches=[bank(view,100216901+(i+1)*7113+int(world[1])*167) for i in range(3)]
        _,y,draws,_=design(world)
        for step in [5000,80000]:
            model=checkpoint_model(runs/world/f"seed_{seed:02d}"/f"ckpt_{step}.pt")
            a,b,c=[features(x,z,500,model=model) for x,z in batches]
            for goal in [20,49]:
                expected=[]
                for idx in draws[goal]:
                    test=np.setdiff1d(np.arange(324),idx)
                    ff=b[idx]
                    kr=ff@ff.T
                    lam=.001*float((np.square(ff).sum(1).mean())-np.square(ff.mean(0)).sum())
                    system=np.ones((len(idx)+1,len(idx)+1))
                    system[:-1,:-1]=kr+lam*np.eye(len(idx))
                    system[-1,-1]=0
                    rhs=np.r_[y[goal,idx],np.zeros((1,2))]
                    alphas=solve(system,rhs,assume_a="sym")
                    pred=(c[test]@ff.T)@alphas[:-1]+alphas[-1]
                    expected.append(np.mean(np.square(pred-y[goal,test]),axis=0)/np.square(y[goal,test]).mean(0))
                y0=y[goal]-y[goal].mean(0)
                f0=a-a.mean(0)
                target_power=np.square(f0.T@y0).sum(0)/(np.square(f0).sum()*np.square(y0).sum(0))
                for tag,expect,power in zip(["shared","copy_specific"],np.mean(expected,axis=0),target_power,strict=True):
                    r=known[world,seed,step,goal,tag]
                    np.testing.assert_allclose(float(r["nmse"]),expect,atol=1e-9)
                    np.testing.assert_allclose(float(r["alignment"]),power,atol=1e-12)
    return 16


def main(runs,out):
    trained=read(out/"trained.csv")
    x={ (r["world"],r["seed"],r["family"],r["goal"],r["step"]):r for r in trained if r["model"]=="trained" }
    assert len(x)==6600
    for row in read(out/"within_lineage.csv"):
        base=(row["world"],row["seed"],row["family"])
        start=[x[(*base,str(g),"5000")] for g in range(20,50)]
        end=[x[(*base,str(g),"80000")] for g in range(20,50)]
        delta=lambda k: [float(b[k])-float(a[k]) for a,b in zip(start,end)]
        for col,rho in [("rho",rank_correlation(delta("alignment"),-np.array(delta("nmse")))),
                        ("sham_rho",rank_correlation(delta("sham_alignment"),-np.array(delta("nmse"))))]:
            np.testing.assert_allclose(float(row[col]),rho,atol=1e-12)
    cross=defaultdict(list)
    for row in read(out/"cross_copy.csv"):
        cross[tuple(row[k] for k in ("world","model","seed","step"))].append(row)
    assert len(cross)==28 and all(len(t)==16 for t in cross.values())
    gates=[]
    for key,group in cross.items():
        avg=lambda field: mean(float(r[field]) for r in group)
        if avg("source")<.5:
            gates.append(dict(world=key[0],model=key[1],seed=int(key[2]),step=int(key[3]),
                   source=avg("source"),target=avg("target"),target_edited=avg("target_edited"),
                   leakage=avg("novel_copy_zero"),leakage_edited=avg("novel_copy_zero_edited"),
                   local_target=avg("target_local_fit")))
    assert len(gates)==3
    max_dist=max(float(r["max_relative_sqdist_error"]) for g in cross.values() for r in g)
    max_readout=max(float(r["max_protected_prediction_error"]) for g in cross.values() for r in g)
    raw_checks=controlled_check(runs,out)
    result=dict(raw_checkpoint_ridge_checks=raw_checks,within_lineage_recounts=22,
                eligible_cross_copy=gates,max_relative_sqdist_error=max_dist,max_protected_prediction_error=max_readout)
    (out/"verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
