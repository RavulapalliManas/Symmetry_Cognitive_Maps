"""Test chord-induced outcomes against reachable, cue-naive states in the original room interior."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import rh
from pose_atlas import bank,inputs,REPEATS
from project7_retention.analysis.symmetry_part1 import load_network


def measure(w,row,poses,states,actions):
    ck=Path(row["checkpoint"])
    core,_=load_network(ck.parent,80000)
    step,_=rh.fns(core)
    head=torch.load(ck,map_location="cpu",weights_only=False)["room_readout"]
    target=np.repeat(poses,REPEATS)
    n=len(target)
    # Nonnegative initialization from the native model convention.
    gen=torch.Generator().manual_seed(2026112518+int(row["seed"]))
    base=torch.rand(n,int(row["hidden"]),generator=gen)*float(core.rnn.hidden_init_sigma)
    h=base.repeat(3,1)
    for s,a in [(76,3)]*7+[(76,0),(79,0),(78,2),(74,2)]:
        x=inputs(w,np.array([s,w.perm[s]]),a).repeat_interleave(n,dim=0)
        h[:2*n]=step(x,h[:2*n])
    for s,a in list(zip(states,actions))+[(target,3)]:
        h=step(inputs(w,s,a).repeat(3,1),h)
    h=h.reshape(3,len(poses),REPEATS,-1)
    # Sources: average endpoints and two individual, matched walk histories.
    reps=[h.mean(2),h[:,:,0],h[:,:,7]]
    # Dimensions are source family, dose incl. cue-naive, pose and units.
    frac=torch.linspace(0,1,9)[:,None,None]
    source=torch.stack([torch.cat([(1-frac)*z[0]+frac*z[1],z[2:3]],0) for z in reps])
    syn=source.clone()
    records=[]
    last=None
    s=poses.copy()
    for t in range(1025):
        if t in (0,32,128,256,1020,1024):
            refs=syn[:,[0,8,9]]
            gap=(refs[:,1]-refs[:,0]).norm(dim=-1)
            dist=torch.stack([(syn-r[:,None]).norm(dim=-1) for r in refs.unbind(1)],-1)
            aligned=torch.nn.functional.linear(syn,head["weight"],head["bias"])
            records.append(dict(t=t,dist=dist.numpy(),gap=gap.numpy(),
                                logits=(aligned[...,1]-aligned[...,0]).numpy(),
                                center_neutral=syn[0,9].numpy().copy()))
        if t==1020:
            last=syn.clone()
        if t<1024:
            s=w.nxt[1,s]
            x=inputs(w,s,1).repeat(30,1)
            syn=step(x,syn.flatten(0,2)).reshape_as(syn)
    return dict(**{k:np.stack([r[k] for r in records]) for k in records[0]},
                period_error=(syn-last).norm(dim=-1).numpy(),start_mass=w.world.start[70],
                sigma=float(core.rnn.hidden_init_sigma))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("index",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True)
    w=rh.W()
    poses,states,actions=bank(w)
    torch.set_num_threads(4)
    with torch.inference_mode(),a.index.open() as f:
        for row in csv.DictReader(f):
            if row["door_lag"]=="door_gt50" and int(row["hidden"])==500 and float(row["room_weight"])==1:
                with (a.out/(row["run"]+".npz")).open("xb") as file:
                    np.savez_compressed(file,**measure(w,row,poses,states,actions))
                print(row["run"],flush=True)
