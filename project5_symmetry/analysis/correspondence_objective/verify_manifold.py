"""Rebuild selected inductive coordinates and reference readouts independently."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import shortest_path

from source_manifold import nonlinear


def nystrom_reference(a, q, k=8):
    d=cdist(a,a)
    np.fill_diagonal(d, np.inf)
    ix=[np.argsort(row,kind="stable")[:k] for row in d]
    radii=np.array([d[i,sel[-1]] for i,sel in enumerate(ix)])
    weights=np.zeros_like(d)
    for i,nn in enumerate(ix):
        for j in nn:
            weights[i,j]=weights[j,i]=np.exp(-d[i,j]**2/(radii[i]*radii[j]))
    degree=weights.sum(1)
    markov=.5*(weights/degree[:,None]+np.eye(len(a)))
    values,raw=np.linalg.eig(markov)
    ii=np.argsort(values.real)
    use=ii[-2:-14:-1]
    values=values[use].real
    v=raw[:,use].real
    v/=np.sqrt((degree[:,None]*v**2).sum(0))
    proj=[]
    for z in q:
        distance=np.linalg.norm(a-z,axis=1)
        subset=np.argsort(distance,kind="stable")[:k]
        wt=np.exp(-distance[subset]**2/(max(1e-12,distance[subset[-1]])*radii[subset]))
        phi=np.average(v[subset], axis=0, weights=wt)
        proj.append(phi/(2*values-1)*values**8)
    return v*values**8, np.array(proj)


def verify(root, out):
    cases=pd.read_csv(out/"readout_cases.csv")
    raw_rows=0
    max_gap=0.
    upper=0.
    for world in ["s2","s4"]:
        spec=np.load(root/f"{world}_design.npz")
        a0=np.load(root/f"{world}_961_1000_shared.npz")["arrays"]
        tr,_,test=np.split(spec["splits"][0],spec["cuts"][0])
        x=a0[1,spec["ids"][tr,0]]
        q=a0[3,spec["ids"][test,1]]
        a,b=nystrom_reference(x,q)
        (ac,bc),n,_=nonlinear(x,q,"diffusion")
        assert n==1
        err=float(np.max(np.abs(b@a.T-bc@ac.T)))
        upper=max(upper,err)
        np.testing.assert_allclose(b@a.T,bc@ac.T,atol=2e-12)
        (z,train_again),n,_=nonlinear(x,x,"Isomap")
        np.testing.assert_allclose(z@z.T,train_again@z.T,atol=2e-10)
        for seed in range(961,969):
            baseline=pd.read_csv(root/f"{world}_{seed}_1000_transfer.csv")
            selected=cases[(cases.world==world)&(cases.seed==seed)&(cases.n_folds==10)&cases.method.eq("full")]
            paired=selected.merge(baseline,on=["arm","phase","repeat","goal"],validate="one_to_one",
                                  suffixes=("_source","_replication"))
            for score in ("shape","source_raw","target_raw"):
                err=float(np.max(np.abs(paired[score+"_source"]-paired[score+"_replication"])))
                max_gap=max(max_gap,err)
                np.testing.assert_allclose(paired[score+"_source"],paired[score+"_replication"],atol=2e-11)
            raw_rows+=len(paired)
    return {"native_rows_cross_rebuilt":raw_rows,"maximum_native_gap":max_gap,
            "nystrom_cross_gram_gap":upper,"isomap_in_sample_reconstruction":"passed"}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("replication",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    print(json.dumps(verify(a.replication,a.out),indent=2))
