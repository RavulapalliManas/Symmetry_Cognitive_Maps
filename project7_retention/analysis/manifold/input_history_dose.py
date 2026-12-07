"""Trace relaxation after graded cross-room state edits on fresh walks."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import rh
from pose_atlas import bank, inputs, REPEATS
from input_history_replay import stimulus
from project7_retention.analysis.symmetry_part1 import load_network

KEY=20261125297


def run(w,row,poses,states,actions,common_suffix):
    core,_=load_network(Path(row['checkpoint']).parent,80000);step,_=rh.fns(core)
    # One walk per half, identical in the twins; the shift is estimated on opposite paths and cells.
    take=(np.arange(len(poses))[:,None]*REPEATS+[2,8]).ravel()
    target=np.repeat(poses,2); n=len(target)
    h=torch.zeros(2,500)
    for _ in range(8): h=step(inputs(w,np.array([76,w.perm[76]]),3),h)
    h=h.repeat_interleave(n,0)
    seq=[(np.full(n,i),a) for i,a in ((79,0),(78,2),(74,2))]
    for s,a in seq+list(zip(states[:,take],actions[:,take]))+[(target,3)]:
        h=step(inputs(w,s,a).repeat(2,1),h)
    z=h.reshape(2,len(poses),2,500); gap=z[1]-z[0]; shift=torch.empty_like(gap)
    parity=w.world.pose[poses,:2].sum(1)%2
    for p in range(2):
        for k in range(2): shift[parity==p,k]=gap[parity!=p,1-k].mean(0)
    cycles=stimulus(w,target)
    def trace(init):
        vals=[]
        for branch in ('right','left'):
            h=init.reshape(n,500)
            trajectory=[h]
            stream=cycles[branch]*4 + (cycles['right']*12 if common_suffix else [])
            for i,x in enumerate(stream,1):
                h=step(x,h)
                if i in (4,8,16,32,64): trajectory.append(h)
            vals.append(torch.stack(trajectory))
        return torch.stack(vals)
    native=[trace(q) for q in z]
    records={}
    for r in range(2):
        source,dest=native[r],native[1-r]
        dist=(dest-source).norm(dim=-1)
        assert dist.min()>1e-5
        effect=(dest[0]-dest[1])-(source[0]-source[1])
        records[f'den{r}']=effect.square().sum(-1).numpy()
        for dose in (0,25,50,75,100):
            pred=source if dose==0 else trace(z[r]+(1-2*r)*dose/100*shift)
            close=(pred-dest).norm(dim=-1)/dist
            records[f'target{r}_{dose}']=close.numpy()
            records[f'source{r}_{dose}']=((pred-source).norm(dim=-1)/dist).numpy()
            records[f'error{r}_{dose}']=((pred[0]-pred[1])-(dest[0]-dest[1])).square().sum(-1).numpy()
    out=Path('input_dose_suffix' if common_suffix else 'input_dose');out.mkdir(exist_ok=True)
    np.savez_compressed(out/(row['run']+'.npz'),key=KEY,poses=poses,**records)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--common-suffix',action='store_true')
    args=parser.parse_args()
    w=rh.W(); poses,s,a=bank(w,key=KEY);torch.set_num_threads(2)
    with torch.inference_mode(),open('m7_door_width.csv') as f:
        for row in csv.DictReader(f):
            if row['door_lag']=='door_gt50' and int(row['hidden'])==500 and float(row['room_weight'])==1:
                run(w,row,poses,s,a,args.common_suffix)
