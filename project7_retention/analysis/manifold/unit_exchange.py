"""Sparse exchange of matched room activities on held-out locations."""
import csv
from pathlib import Path
import sys
import numpy as np
import torch
import rh
from cue_trace import load
from pose_atlas import inputs

def score(w,row,src):
    core,head=load(row)
    step,_=rh.fns(core)
    data=np.load(src)
    assert str(data["sha"])==row["checkpoint_sha256"]
    poses=data["pose"]
    xyz=w.world.pose[poses]
    charts=data["charts"][-1]
    check=xyz[:,:2].sum(1)%2==0
    records=[]
    for fold,test in enumerate([check,~check]):
        train=charts[:2,~test,0]
        order=np.argsort(-abs((train[1]-train[0]).mean(0)),kind="stable")
        held=charts[:2,test,1].copy()
        # Center each room and heading separately to isolate variation across physical locations.
        spatial=held.copy()
        for h in range(4):
            ix=xyz[test,2]==h
            spatial[:,ix]-=held[:,ix].mean(1,keepdims=True)
        spatial=np.square(spatial).sum((0,1))
        rng=np.random.default_rng(69001+fold)
        random=[rng.permutation(500) for _ in range(4)]
        a,b=torch.from_numpy(held)
        for direction,(origin,target) in enumerate([(a,b),(b,a)]):
            delta=target-origin
            gap=delta.norm(dim=1)
            assert gap.min()>0
            variants=[origin,target]
            labels=[(0,'none'),(500,'full')]
            space=[0.,1.]
            for n in (5,25,100):
                for name,ids in [('ranked',order[:n])]+[(f'random{i}',ids[:n]) for i,ids in enumerate(random)]:
                    x=origin.clone()
                    x[:,ids]=target[:,ids]
                    variants.append(x)
                    labels.append((n,name))
                    space.append(float(spatial[ids].sum()/spatial.sum()))
                    if name=='ranked':
                        fraction=(x-origin).norm(dim=1)/gap
                        dense=origin+fraction[:,None]*delta
                        assert ((dense-origin).norm(dim=1)-(x-origin).norm(dim=1)).abs().max()<1e-4
                        variants.append(dense)
                        labels.append((n,'dense_equal_norm'))
                        space.append(np.nan)
            init=torch.stack(variants)
            z=init.clone()
            p=poses[test]
            for _ in range(32):
                p=w.nxt[1,p]
                z=step(inputs(w,p,1).repeat(len(z),1),z.flatten(0,1)).reshape_as(z)
            dist=(z-z[1]).norm(dim=-1)/(z[1]-z[0]).norm(dim=-1)
            pred=torch.nn.functional.linear(init,head['weight'],head['bias']).argmax(-1)
            energy=(init-origin).square().sum(-1)/gap.square()
            for k,(count,method) in enumerate(labels):
                for i,pose in enumerate(p):
                    records.append((row['run'],fold,direction,int(pose),count,method,float(energy[k,i]),space[k],
                                    int(pred[k,i])==1-direction,float(dist[k,i])))
    return records

if __name__=='__main__':
    index,source,dest=map(Path,sys.argv[1:])
    torch.set_num_threads(3)
    w=rh.W()
    with torch.inference_mode(),index.open() as f,dest.open('x') as out:
        writer=csv.writer(out);writer.writerow('run fold direction pose count method energy spatial initial_target relative_distance'.split())
        for r in csv.DictReader(f):
            if r['door_lag']=='door_gt50' and int(r['hidden'])==500 and float(r['room_weight'])==1:
                writer.writerows(score(w,r,source/(r['run']+'.npz')))
                out.flush()
