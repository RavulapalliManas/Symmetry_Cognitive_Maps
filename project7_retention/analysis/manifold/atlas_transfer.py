"""Can a shared, cross-location displacement restore cue-naive dynamics at matched report?"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import rh
from pose_atlas import inputs
from cue_trace import load as load_with_room_head


def impose_logit(x,v,value):
    # Nearest point in the nonnegative orthant at the requested contrast, by dual bisection.
    lo=torch.full_like(value,-1.0)
    hi=torch.full_like(value,1.0)
    for _ in range(12):
        lo=torch.where(((x+lo[:,None]*v).relu()@v)>value,2*lo,lo)
        hi=torch.where(((x+hi[:,None]*v).relu()@v)<value,2*hi,hi)
    for _ in range(35):
        mid=(lo+hi)/2
        too_big=((x+mid[:,None]*v).relu()@v)>value
        hi=torch.where(too_big,mid,hi)
        lo=torch.where(too_big,lo,mid)
    y=(x+((lo+hi)/2)[:,None]*v).relu()
    assert (y@v-value).abs().max()<4e-5 and y.min()>=0
    return y


def score(row,w,path):
    core,head=load_with_room_head(row)
    v=head["weight"][1]-head["weight"][0]
    step,_=rh.fns(core)
    source=np.load(path)
    z=torch.from_numpy(source["charts"][-1])
    a,b,n=z
    weight=((n-a)@v)/((b-a)@v)
    invalid=~torch.isfinite(weight) | (weight<0) | (weight>1)
    if invalid.any():
        return dict(infeasible_weight=weight.numpy(),invalid=invalid.numpy(),pose=source["pose"])
    chord=a+weight[:,:,None]*(b-a)
    checker=(w.world.pose[source["pose"],:2].sum(1)%2).astype(bool)
    data=[]
    for test in (checker,~checker):
        p=source["pose"][test]
        # A shared vector fitted on different cells and a separate trajectory.
        d=(n-chord)[~test,0].mean(0)
        c=chord[test,1]
        target=n[test,1]@v
        transfer=impose_logit(c+d,v,target)
        reference=[a[test,1],b[test,1],n[test,1]]
        variants=reference+[c,transfer]
        rng=torch.Generator().manual_seed(2026112525+int(row["seed"])+int(test[0]))
        # Null direction shams orthogonal to both the head and transferred direction.
        basis=torch.linalg.qr(torch.stack([v,d],1),mode="reduced")[0]
        for _ in range(8):
            r=torch.randn(c.shape,generator=rng)
            r-= (r@basis)@basis.T
            r=torch.nn.functional.normalize(r,dim=-1)
            # Match the actual feasible perturbation length after positivity and logit projection.
            goal=(transfer-c).norm(dim=-1)
            lo=torch.zeros_like(goal)
            hi=goal*4
            def clamp_at(length):
                return impose_logit(c+length[:,None]*r,v,target)
            assert (clamp_at(hi)-c).norm(dim=-1).ge(goal).all()
            for _ in range(18):
                m=(lo+hi)/2
                big=(clamp_at(m)-c).norm(dim=-1)>goal
                lo=torch.where(big,lo,m)
                hi=torch.where(big,m,hi)
            sham=clamp_at((lo+hi)/2)
            assert ((sham-c).norm(dim=-1)-goal).abs().max()<.001
            variants.append(sham)
        init=torch.stack(variants)
        h=init.clone()
        for _ in range(64):
            p=w.nxt[1,p]
            h=step(inputs(w,p,1).repeat(len(init),1),h.flatten(0,1)).reshape_as(h)
        dist=torch.stack([(h-r).norm(dim=-1) for r in h[:3]],-1)
        gap=(h[0]-h[1]).norm(dim=-1)
        data.append(dict(pose=p,normalized_distance=(dist/gap[None,:,None]).numpy(),
                         edit=(init-c).norm(dim=-1).numpy(),start_logit=(init@v+head["bias"][1]-head["bias"][0]).numpy(),
                         chord_weight=weight[test,1].numpy()))
    return {k:np.concatenate([r[k] for r in data],axis=0 if k in ("pose","chord_weight") else 1) for k in data[0]}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("index","movement","out"):
        p.add_argument(k,type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    w=rh.W()
    args.out.mkdir(exist_ok=True)
    with torch.inference_mode(),args.index.open() as f:
        for row in csv.DictReader(f):
            if row["door_lag"]=="door_gt50" and int(row["hidden"])==500 and float(row["room_weight"])==1:
                result=score(row,w,args.movement/(row["run"]+".npz"))
                with (args.out/(row["run"]+".npz")).open("xb") as g:
                    np.savez_compressed(g,**result)
                print(row["run"],flush=True)
