"""Intervene on one component of recurrent feedback and remove/restore sensory drive."""
import csv
from pathlib import Path

import numpy as np
import torch
import rh
from pose_atlas import inputs, bank, REPEATS
from input_history_replay import stimulus
from project7_retention.analysis.symmetry_part1 import load_network

KEY=20261125403

def run(row,w,poses,s,a,epoch):
    parent=Path(row['checkpoint']).parent
    core,_=load_network(parent,epoch)
    step,view=rh.fns(core)
    head=torch.load(parent/f'ckpt_{epoch}.pt',weights_only=False,map_location='cpu')['room_readout']
    take=(np.arange(len(poses))[:,None]*REPEATS+[0,8]).ravel()
    target=np.repeat(poses,2); n=len(target)
    h=torch.zeros(2,500)
    for _ in range(8):h=step(inputs(w,np.array([76,w.perm[76]]),3),h)
    h=h.repeat_interleave(n,0)
    seq=[(np.full(n,i),ac) for i,ac in ((79,0),(78,2),(74,2))]
    for p,ac in seq+list(zip(s[:,take],a[:,take]))+[(target,3)]:
        h=step(inputs(w,p,ac).repeat(2,1),h)
    z=h.reshape(2,len(poses),2,500)
    axis=torch.empty_like(z[0]);center=torch.empty_like(axis)
    parity=w.world.pose[poses,:2].sum(1)%2
    for p in range(2):
        for k in range(2):
            m=z[:,parity!=p,1-k].mean(1)
            axis[parity==p,k]=torch.nn.functional.normalize(m[1]-m[0],dim=0)
            center[parity==p,k]=m.mean(0)
    axis=axis.reshape(n,500).repeat(2,1);center=center.reshape(n,500).repeat(2,1)
    perm=torch.randperm(500,generator=torch.Generator().manual_seed(KEY+int(row['seed'])))
    null=axis[:,perm];null=torch.nn.functional.normalize(null-(axis*null).sum(1,keepdim=True)*axis,dim=1)
    assert (axis*null).sum(1).abs().max()<1e-5
    cycle=[x.repeat(2,1) for x in stimulus(w,target)['right']]
    blind=cycle[0].clone();goal=blind[:,:147].clone();blind[:,:147]=0
    zero=torch.zeros_like(blind)
    native={}; result={}; tags=['native','pulse','clamp','sham','offline','offline_clamp','off256']
    for tag in tags:
        state=h
        switch=256 if tag=='off256' else 16
        for t in range(1,switch+17):
            prev=state
            x=cycle[(t-1)%4]
            if t<=switch and tag in ('offline','offline_clamp','off256'):x=zero
            edit=t<=switch and (tag in ('clamp','sham','offline_clamp') or (tag=='pulse' and t==1))
            if edit:
                c=((state-center)*axis).sum(1,keepdim=True)
                state=state-c*(null if tag=='sham' else axis)
                if tag!='sham':assert (((state-center)*axis).sum(1)).abs().max()<1e-4
            state=step(x,state)
            if t not in (4,16,32,128,256,272):continue
            zz=state.reshape(2,n,500)
            if tag=='native':native[t]=zz
            ref=native[min(t,32)]
            gap=(ref[0]-ref[1]).norm(dim=1)
            report=torch.nn.functional.linear(zz,head['weight'],head['bias']).argmax(-1)
            # eval only at full cycles: the common query is the next right-turn image.
            pred=view(step(blind,state))
            out=dict(labels=report, distance=(zz[0]-zz[1]).norm(dim=1),
                     refgap=gap,error=(zz-ref).norm(dim=-1),motion=(prev-state).norm(dim=-1),
                     mse=(pred-goal).square().mean(1),
                     spread=(zz-zz.mean(1,keepdim=True)).square().sum(-1))
            for k,v in out.items():result[f'{tag}_{t}_{k}']=v.numpy()
            if tag=='off256' and t==256:result['endpoints']=zz.numpy()
    out=Path('feedback');out.mkdir(exist_ok=True)
    np.savez_compressed(out/f"{row['run']}_{epoch}.npz",**result,xyz=w.world.pose[poses])
if __name__=='__main__':
    torch.set_num_threads(3);w=rh.W();poses,s,a=bank(w,key=KEY)
    with open('m7_door_width.csv') as f,torch.inference_mode():
        for row in csv.DictReader(f):
            if row['door_lag']=='door_gt50' and int(row['hidden'])==500 and float(row['room_weight'])==1:
                for epoch in (49850,80000):run(row,w,poses,s,a,epoch)
                print(row['run'],flush=True)
