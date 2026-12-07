"""Locate cue-free mergers with a room chart; replay exact legal suffixes from a fresh incoming history."""
import csv
from pathlib import Path
import sys

import numpy as np
import torch
import rh
from pose_atlas import bank, inputs, REPEATS
from cue_trace import load


def stream(w,key):
    pose,ss,aa=bank(w,key=key)
    sel=(np.arange(len(pose))[:,None]*REPEATS+np.array([0,7])).ravel()
    terminal=np.repeat(pose,2)
    s=[ss[:,sel],terminal[None]]
    a=[aa[:,sel],np.full((1,len(sel)),3)]
    for k in range(16):
        _,st,ac=bank(w,key=key+1+k,start=None)
        s.append(st[:,sel]);a.append(ac[:,sel])
        if k in (3,15):
            s.append(terminal[None]);a.append(np.full((1,len(sel)),3))
    return pose,np.concatenate(s),np.concatenate(a)


def collect(w,core,head,row,bank_data,key,remember):
    step,_=rh.fns(core)
    poses,ss,aa=bank_data
    n=ss.shape[1]
    g=torch.Generator().manual_seed(key+int(row["seed"]))
    h=torch.rand(n,500,generator=g)*float(core.rnn.hidden_init_sigma)
    h=h.repeat(3,1)
    for s,a in [(76,3)]*7+[(76,0),(79,0),(78,2),(74,2)]:
        h[:2*n]=step(inputs(w,np.array([s,w.perm[s]]),a).repeat_interleave(n,dim=0),h[:2*n])
    probs=[];ds=[]
    keep=[]
    arrival=None
    for t,(s,a) in enumerate(zip(ss,aa)):
        if remember:
            keep.append(h.reshape(3,n,500).numpy().copy())
        x=inputs(w,s,a)
        assert torch.equal(x,inputs(w,w.perm[s],a))
        h=step(x.repeat(3,1),h)
        z=h.reshape(3,n,500)
        if t==16:
            arrival=z.numpy().copy()
        ds.append(torch.stack([(z[j]-z[k]).norm(dim=-1) for j,k in ((0,2),(1,2),(0,1))]).numpy())
        l=torch.nn.functional.linear(z[2],head["weight"],head["bias"])
        probs.append(torch.sigmoid(l[:,1]-l[:,0]).numpy())
    return np.stack(ds), np.stack(probs), keep, arrival


def probe(w,model,row,old_data,fresh_data,archive):
    core,head=model
    step,_=rh.fns(core)
    ds,prob,old,old_arrival=collect(w,core,head,row,old_data,2026112560,True)
    newd,newp,_,fresh=collect(w,core,head,row,fresh_data,2026112580,False)
    poses,ss,aa=old_data
    med=np.median(ds[-1,2])
    coll=np.min(ds[-1,:2],axis=0)<.01*med
    original=np.load(archive)["charts"][-1].reshape(3,-1,500)
    assert np.max(abs(np.linalg.norm(original[0]-original[2],axis=-1)-ds[-1,0]))<1e-4
    records=[]
    for j in np.flatnonzero(coll):
        side=ds[-1,:2,j].argmin()
        d=ds[:,side,j]/med
        def stable_at(cut):
            outside=np.flatnonzero(d>=cut)
            return int(outside[-1]+1) if len(outside) else 0
        t=stable_at(.01)
        for window in (16,64):
            a=max(0,t-window+1)
            p=int(ss[a,j])
            pose_ix=np.flatnonzero(poses==p)[0]
            # Fresh pre-update state at the same pose. Its arrival input is a
            # stay, so the current pose before the first replay step equals p.
            originals=torch.from_numpy(old[a][:,j].copy())
            replacements=torch.from_numpy(fresh[:,2*pose_ix].copy())
            h=torch.cat([originals,replacements,originals])
            for k in range(a,t+1):
                x=inputs(w,np.array([ss[k,j]]),aa[k,j])
                hold=inputs(w,np.array([p]),3)
                h=step(torch.cat([x.expand(6,-1),hold.expand(3,-1)]),h)
            z=h.reshape(3,3,500)
            out=(z[:,side]-z[:,2]).norm(dim=-1).numpy()/med
            assert abs(out[0]-d[t])<2e-4
            records.append((j,side,t,ss[t,j],window,a,ss[a,j],stable_at(.1),prob[t,j],*out))
    return dict(dist=ds,prob=prob,new_dist=newd,new_prob=newp,events=np.array(records).reshape(-1,12),
                poses=poses,states=ss,actions=aa,new_states=fresh_data[1],new_actions=fresh_data[2],
                schema="walk side first_final_1pct pose window start start_pose first_final_10pct pB original fresh_incoming hold")


if __name__=="__main__":
    index,archive,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    w=rh.W()
    old,new=(stream(w,k) for k in (2026112560,2026112580))
    with torch.inference_mode(),index.open() as f:
        for row in csv.DictReader(f):
            with (out/(row["run"]+".npz")).open("xb") as file:
                np.savez_compressed(file,**probe(w,load(row),row,old,new,archive/(row["run"]+".npz")))
            print(row["run"],flush=True)
