"""Test whether a held-out, location-independent room shift transfers input-order sensitivity."""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import rh
from input_history_replay import stimulus
from pose_atlas import bank, inputs, REPEATS
from project7_retention.analysis.symmetry_part1 import load_network

KEY=20261125289


def run(w,row,poses,states,actions,epoch):
    width=int(row['hidden'])
    take=(np.arange(len(poses))[:,None]*REPEATS+[0,1,7,8]).ravel()
    target=np.repeat(poses,4)
    core,_=load_network(Path(row['checkpoint']).parent,epoch)
    step,read=rh.fns(core)
    h=torch.zeros(2,width)
    for _ in range(8):
        h=step(inputs(w,np.array([76,w.perm[76]]),3),h)
    h=h.repeat_interleave(len(take),0)
    seq=[(np.full(len(take),s),a) for s,a in [(79,0),(78,2),(74,2)]]
    for s,a in seq+list(zip(states[:,take],actions[:,take]))+[(target,3)]:
        h=step(inputs(w,s,a).repeat(2,1),h)
    h=h.reshape(2,len(poses),4,width)
    gap=h[1]-h[0]
    parity=w.world.pose[poses,:2].sum(1)%2
    shift=torch.empty_like(gap)
    for p in range(2):
        for k in range(2):
            shift[parity==p,2*k:2*k+2]=gap[parity!=p,2*(1-k):2*(1-k)+2].mean((0,1))
    generator=torch.Generator().manual_seed(KEY+int(row['seed']))
    perm=torch.randperm(width,generator=generator)
    cycles=stimulus(w,target)
    blind=inputs(w,w.nxt[1,target],1)
    blind[:,:147]=0
    def effect(z):
        sides=[]
        for name in ('right','left'):
            state=z.reshape(-1,width)
            for x in cycles[name]*4: state=step(x,state)
            y=read(step(blind,state))
            sides.append((state.reshape_as(z),y.reshape(*z.shape[:-1],-1)))
        return tuple(a-b for a,b in zip(*sides))
    native=[effect(z) for z in h]
    raw={}
    for r in range(2):
        sign=1-2*r
        native_effect=[b-a for a,b in zip(native[r],native[1-r])]
        edits={'transfer':h[r]+sign*shift,'permuted':h[r]+sign*shift[...,perm]}
        edits['clipped']=edits['transfer'].clamp(min=0)
        for key,z in edits.items():
            edit_effect=effect(z)
            for name,actual,pred,base in zip(('state','view'),native_effect,edit_effect,native[r]):
                err=(pred-base-actual).double().square().sum(-1).numpy()
                denom=actual.double().square().sum(-1).numpy()
                raw[f'{r}_{key}_{name}_err']=err
                raw[f'{r}_{name}_den']=denom
            raw[f'{r}_{key}_negative']=(z<0).float().mean(-1).numpy()
        # Lookup of the exact target recovers its entire response by construction.
        assert (native[r][0]+native_effect[0]-native[1-r][0]).abs().max()<2e-5
    out=Path('input_transfer');out.mkdir(exist_ok=True)
    np.savez_compressed(out/f"{row['run']}_{epoch}.npz",xyz=w.world.pose[poses],key=KEY,**raw)


if __name__=='__main__':
    width=int(sys.argv[1])
    w=rh.W(); poses,states,actions=bank(w,key=KEY)
    torch.set_num_threads(2)
    with torch.inference_mode(),open('m7_door_width.csv') as f:
        for row in csv.DictReader(f):
            if row['door_lag']=='door_gt50' and int(row['hidden'])==width and float(row['room_weight'])==1:
                for epoch in (49850,80000): run(w,row,poses,states,actions,epoch)
                print(row['run'],flush=True)
