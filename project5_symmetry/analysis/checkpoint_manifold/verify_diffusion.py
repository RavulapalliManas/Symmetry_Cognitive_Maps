"""Independent eigenproblem and CSV recount for section 147."""
import csv
import json
from pathlib import Path
from statistics import median
import sys
import numpy as np
from scipy.linalg import eig
from scipy.spatial.distance import pdist,squareform
from scipy.stats import rankdata
import torch

from goal_transfer_checkpoint import XY,bank,checkpoint_model,exact_inputs,features


def rank(x,y):
    a,b=rankdata(x),rankdata(y)
    a,b=a-a.mean(),b-b.mean()
    return a@b/(np.linalg.norm(a)*np.linalg.norm(b))


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def audit(runs,out):
    torch.set_num_threads(4)
    geo=read(out/"geometry.csv")
    expected={(r["world"],r["seed"],r["step"]):float(r["physical_far_a"])
              for r in geo if r["model"]=="trained" and r["k"]=="12"}
    observed=[]
    positions=pdist(XY)
    keep=positions>=4
    for world,seed in (("s2",0),("s4",4)):
        vision,_=exact_inputs(world)
        x,ids=bank(vision,100216901+7113+int(world[1])*167)
        for t in ("5000","80000"):
            model=checkpoint_model(runs/world/f"seed_{seed:02d}"/f"ckpt_{t}.pt")
            h=features(x,ids,500,model=model)
            d=squareform(pdist(h))
            np.fill_diagonal(d,np.inf)
            eps=np.partition(d,11,axis=1)[:,11]
            linked=(d<=eps[:,None]) | (d<=eps[None,:])
            a=np.where(linked,np.exp(-d**2/(eps[:,None]*eps[None,:])),0)
            degree=a.sum(1)
            walk=.5*(a/degree[:,None]+np.eye(len(a)))
            eigvals,rv=eig(walk)
            np.testing.assert_allclose(eigvals.imag,0,atol=1e-11)
            rid=np.argsort(eigvals.real)[-13:-1]
            rv=rv[:,rid].real.copy()
            rv/=np.sqrt(np.square(rv).T@degree)[None,:]
            z=rv*eigvals[rid].real**8
            value=float(rank(pdist(z)[keep],positions[keep]))
            np.testing.assert_allclose(value,expected[world,str(seed),t],atol=1e-11)
            observed.append(value)
    rmse=read(out/"held_out_rmse.csv")
    preds=read(out/"held_out_predictions.csv")
    for row in rmse:
        grp=[x for x in preds if (x["world"],x["seed"])==(row["world"],row["seed"])]
        assert len(grp)==60
        for code in ("baseline","diffusion","pca","shuffle"):
            e=sum((float(r["improvement"])-float(r["pred_"+code]))**2 for r in grp)/len(grp)
            np.testing.assert_allclose(e**.5,float(row[code]),atol=1e-12)
    values={w:median(expected[w,s,"80000"]-expected[w,s,"5000"]
                     for v,s,t in expected if v==w and t=="80000")
            for w in ("s1","s2","s4")}
    result={"independent_markov_eigen_checks":observed,"recounted_predictive_rows":len(rmse),
            "median_diffusion_paired_gains":values}
    (out/"verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    audit(*map(Path,sys.argv[1:]))
