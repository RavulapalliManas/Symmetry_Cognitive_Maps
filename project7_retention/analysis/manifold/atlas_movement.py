"""Carry three context histories through matched, newly sampled legal movement."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import rh
from pose_atlas import bank,inputs,REPEATS
from cue_sites import route
from cue_trace import load as load_with_room_head
from project7_retention.analysis.symmetry_part1 import load_network


def measure(w,row,walks,poses,states,actions,key):
    if float(row["room_weight"]):
        core,head=load_with_room_head(row)
    else:
        assert rh.sha(Path(row["checkpoint"]))==row["checkpoint_sha256"]
        core,_=load_network(Path(row["checkpoint"]).parent,80000)
        head=None
    step,_=rh.fns(core)
    # Use individual paths 0 and 7 at each pose from a fresh bank.
    select=np.arange(len(poses))[:,None]*REPEATS+np.array([0,7])
    select=select.ravel()
    n=len(select)
    generator=torch.Generator().manual_seed(key+int(row["seed"]))
    h0=torch.rand(n,500,generator=generator)*float(core.rnn.hidden_init_sigma)
    h=h0.repeat(3,1)
    for s,a in [(76,3)]*7+[(76,0),(79,0),(78,2),(74,2)]:
        h[:2*n]=step(inputs(w,np.array([s,w.perm[s]]),a).repeat_interleave(n,dim=0),h[:2*n])
    target=np.repeat(poses,2)
    h=step_paths(w,step,h,states,actions,select)
    charts=[]
    logs=[]
    def record():
        # Observation at the terminal pose. Its action is a stay and consumes one step.
        nonlocal h
        h=step(inputs(w,target,3).repeat(3,1),h)
        charts.append(h.reshape(3,len(poses),2,-1).numpy().copy())
        if head is None:
            return
        l=torch.nn.functional.linear(h,head["weight"],head["bias"])
        logs.append((l[:,1]-l[:,0]).reshape(3,len(poses),2).numpy())
    record()
    mobility=[]
    for k,(ss,aa) in enumerate(walks):
        mobility.append(((w.world.pose[ss[:,select],:2]!=w.world.pose[target,:2]).any(-1)).mean())
        h=step_paths(w,step,h,ss,aa,select)
        if k in (3,15):
            record()
    # Synchronize by silently navigating to the first informative view with legal
    # paths of varying length. Separate trials share the action and visual history.
    outcomes=[]
    for i,s in enumerate(poses if head is not None else []):
        z=torch.from_numpy(charts[-1][:,i].copy()).reshape(6,500)
        # Each history has already consumed a stay at the start pose; it may now move.
        for p,a in route(w,int(s),72,True):
            assert w.tab["silent"][p]
            z=step(inputs(w,np.full(6,p),a),z)
        assert w.nxt[2,72]==76
        z=step(inputs(w,np.full(6,72),2),z)
        z=z.repeat(2,1)
        for _ in range(8):
            z=step(inputs(w,np.repeat([76,w.perm[76]],6),0),z)
        for p,a in [(79,0),(78,2),(74,2)]+[(70,3)]*17:
            z=step(inputs(w,np.full(12,p),a),z)
        l=torch.nn.functional.linear(z,head["weight"],head["bias"])
        outcomes.append((l[:,1]-l[:,0]).reshape(2,3,2).numpy())
    return dict(charts=charts,logit=logs,cued_logit=outcomes,mobility=mobility,pose=poses,
                sha=row["checkpoint_sha256"],key=key)


def step_paths(w,step,h,ss,aa,sel):
    for s,a in zip(ss[:,sel],aa[:,sel]):
        x=inputs(w,s,a)
        assert torch.equal(x,inputs(w,w.perm[s],a))
        h=step(x.repeat(3,1),h)
    return h


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("index",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--weight",type=int,default=1)
    p.add_argument("--key",type=int,default=2026112519)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    w=rh.W()
    poses,ss,aa=bank(w,key=args.key)
    walks=[bank(w,key=args.key+1+i,start=None)[1:] for i in range(16)]
    with torch.inference_mode(),args.index.open() as f:
        for row in csv.DictReader(f):
            if row["door_lag"]=="door_gt50" and int(row["hidden"])==500 and float(row["room_weight"])==args.weight:
                data=measure(w,row,walks,poses,ss,aa,args.key)
                with (args.out/(row["run"]+".npz")).open("xb") as g:
                    np.savez_compressed(g,**data)
                print(row["run"],flush=True)
