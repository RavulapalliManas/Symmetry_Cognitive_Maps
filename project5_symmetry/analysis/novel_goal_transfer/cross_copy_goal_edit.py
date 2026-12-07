"""Section 146 amendment. Reflect target-copy geometry within a probe-null subspace."""
import argparse
import ast
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist
import torch

from goal_transfer_checkpoint import (
    XY, N, WORLDS, bank, exact_inputs, features, checkpoint_model, cell_id,
    fit_from_grams, reservoir_matrices, images, orbit_and_phase,
)


def goals(world, source, group):
    rng=np.random.default_rng(916740+int(world[1]))
    coords=images(XY[source],group)
    dist=np.square(coords[:,:,None,:]-coords[:,None,:,:]).sum(-1)+np.eye(coords.shape[1])*1e9
    eligible=coords[(dist>=25).all(axis=(1,2))]
    assert len(eligible)>=66, (world,len(eligible))
    centers=eligible[rng.permutation(len(eligible))[50:66],0]
    rng=np.random.default_rng(734505+int(world[1]))
    target_d2=np.square(XY[source][None,:,:]-centers[:,None,:]).sum(-1)
    target=np.exp(-target_d2/8)
    draws=[]
    for d2 in target_d2:
        near=np.flatnonzero(d2<=16)
        if len(near)<12:
            near=np.argsort(d2,kind="stable")[:12]
        far=np.setdiff1d(np.arange(len(source)),near)
        draws.append([np.r_[rng.choice(near,12,replace=False),rng.choice(far,12,replace=False)]
                      for _ in range(4)])
    return centers,target,np.array(draws)


def protected_readout(a,c,idx,phase,world):
    coords=(XY-9.5)/9
    y=np.c_[coords,np.eye(len(idx))[phase]]
    rng=np.random.default_rng(90935+int(world[1]))
    order=rng.permutation(idx.shape[1])
    cut=int(.8*len(order))
    train=idx[:,order[:cut]].reshape(-1)
    test=idx[:,order[cut:]].reshape(-1)
    f=a[train]-a[train].mean(0)
    yy=y[train]-y[train].mean(0)
    ridge=.001*np.mean(np.square(f).sum(1))
    if ridge<=0:
        raise ValueError("Constant features cannot protect a coordinate and copy readout")
    coef=f.T@np.linalg.solve(f@f.T+ridge*np.eye(len(train)),yy)
    pred=(c[test]-a[train].mean(0))@coef+y[train].mean(0)
    score=1-np.sum((pred[:,:2]-y[test,:2])**2,axis=0)/np.sum((y[test,:2]-y[test,:2].mean(0))**2,axis=0)
    acc=np.mean(pred[:,2:].argmax(1)==phase[test])
    u,s,_=np.linalg.svd(coef,full_matrices=False)
    return coef,u[:,s>s[0]*1e-10],score,acc


def reflection(z, center, u):
    zz=z-center
    return z - 2*(zz-(zz@u)@u.T)


def run_one(world, label, seed, checkpoint, features_abc):
    a,b,c=features_abc
    _,group=WORLDS[world]
    _,canonical=orbit_and_phase(XY,group)
    source=np.flatnonzero(canonical==0)
    idx=cell_id(images(XY[source],group).transpose(1,0,2))
    assert np.array_equal(idx[0],source)
    assert len(np.unique(idx))==N
    phase=np.empty(N,dtype=int)
    phase[idx]=np.arange(len(idx))[:,None]
    centers,targets,support=goals(world,source,group)
    coef,u,r2,acc=protected_readout(a,c,idx,phase,world)
    alt_b=b.copy()
    alt_c=c.copy()
    ds=0.
    dy=0.
    for copy in idx[1:]:
        center=a[copy].mean(0)
        alt_b[copy]=reflection(b[copy],center,u)
        alt_c[copy]=reflection(c[copy],center,u)
        orig=pdist(c[copy],metric="sqeuclidean")
        ds=max(ds,float(np.max(np.abs(pdist(alt_c[copy],metric="sqeuclidean")-orig))/max(1.,orig.max())))
        dy=max(dy,float(np.max(np.abs((alt_c[copy]-c[copy])@coef))))
    assert ds<1e-10 and dy<1e-9, (ds,dy)
    basegram=b@b.T
    basecross=c@b.T
    newgram=alt_b@alt_b.T
    newcross=alt_c@b.T
    new_cross_local=alt_c@alt_b.T
    rows=[]
    for i,(center,y,draws) in enumerate(zip(centers,targets,support,strict=True)):
        outcomes=[]
        for train in draws:
            test=np.setdiff1d(np.arange(len(source)),train)
            test_y=y[test]
            yfit=y[train,None]
            factor=np.mean(test_y**2)
            origin=idx[0,train]
            sfit=basegram[np.ix_(origin,origin)]
            native_source=fit_from_grams(sfit,basecross[np.ix_(idx[0,test],origin)],yfit)[:,0]
            local_error=np.mean((native_source-test_y)**2)/factor
            copy_out=[]
            for copy in idx[1:]:
                target_fit=copy[train]
                target_test=copy[test]
                orig_pred=fit_from_grams(sfit,basecross[np.ix_(target_test,origin)],yfit)[:,0]
                edit_pred=fit_from_grams(sfit,newcross[np.ix_(target_test,origin)],yfit)[:,0]
                local_pred=fit_from_grams(basegram[np.ix_(target_fit,target_fit)],
                                          basecross[np.ix_(target_test,target_fit)],yfit)[:,0]
                local_alt_pred=fit_from_grams(newgram[np.ix_(target_fit,target_fit)],
                                              new_cross_local[np.ix_(target_test,target_fit)],yfit)[:,0]
                np.testing.assert_allclose(local_pred,local_alt_pred,rtol=2e-8,atol=2e-9)
                copy_out.append([np.mean((orig_pred-test_y)**2)/factor,
                                 np.mean((edit_pred-test_y)**2)/factor,
                                 np.mean(orig_pred**2)/factor,
                                 np.mean(edit_pred**2)/factor,
                                 np.mean((local_pred-test_y)**2)/factor])
            outcomes.append((local_error,*np.mean(copy_out,axis=0)))
        m=np.mean(outcomes,axis=0)
        assert np.isfinite(m).all()
        rows.append(dict(world=world,model=label,seed=seed,step=checkpoint,goal=50+i,
                         x=int(center[0]),y=int(center[1]),source=m[0],target=m[1],target_edited=m[2],
                         novel_copy_zero=m[3],novel_copy_zero_edited=m[4],target_local_fit=m[5],
                         coordinate_r2_x=r2[0],coordinate_r2_y=r2[1],copy_accuracy=acc,
                         max_relative_sqdist_error=ds,max_protected_prediction_error=dy))
    return rows


def main(runs, output):
    torch.set_num_threads(4)
    with (output/"medium.csv").open() as f:
        recipes={(r["world"],r["model"]):ast.literal_eval(r["recipe"])
                 for r in csv.DictReader(f) if r["model"] in ("reservoir500","reservoir2000")}
    banks={}
    rows=[]
    for w in ("s2","s4"):
        v,_=exact_inputs(w)
        banks[w]=[bank(v,100216901+(i+1)*7113+int(w[1])*167) for i in range(3)]
        for seed in range(WORLDS[w][0]):
            for step in (5000,80000):
                model=checkpoint_model(runs/w/f"seed_{seed:02d}"/f"ckpt_{step}.pt")
                reps=[features(x,ids,500,model=model) for x,ids in banks[w]]
                rows+=run_one(w,"trained",seed,step,reps)
            print(f"Cross-copy trained {w} seed {seed} done",flush=True)
    for width in (500,2000):
        key=f"reservoir{width}"
        for seed in (10,11,12):
            rec,u,_=reservoir_matrices(width,seed)
            for world in banks:
                leak,rho,scale=recipes[world,key]
                reps=[features(x,ids,width,weights=(rec*rho,u,leak,scale),mode="reservoir")
                      for x,ids in banks[world]]
                rows+=run_one(world,key,seed,0,reps)
                print(f"Cross-copy {key} {world} seed {seed} done",flush=True)
    with (output/"cross_copy.csv").open("x",newline="") as f:
        write=csv.DictWriter(f,list(rows[0]))
        write.writeheader()
        write.writerows(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    main(args.runs,args.output)
