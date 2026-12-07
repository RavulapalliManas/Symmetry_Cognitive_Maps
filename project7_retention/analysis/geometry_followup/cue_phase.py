"""Paired population trajectories in the report direction and its orthogonal cue direction."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import rh
from cue_revision import inputs
from cue_trace import load,states
from cue_transfer import null,sample
from cue_sites import signed_cue
from cue_interior import bounded_change,schedules


def trace(w,row,fit,test):
    core,head=load(row)
    step,_=rh.fns(core)
    weight=head['weight'][1]-head['weight'][0]
    v=torch.nn.functional.normalize(weight,dim=0)
    _,hi,lo,_=states(w,fit,row,core)
    axis=torch.nn.functional.normalize(signed_cue(null(hi-lo,v),len(fit)),dim=0)
    assert abs(axis@v)<1e-5
    _,high,low,_=states(w,test,row,core)
    d=high-low
    projections=bounded_change(d,v,'box_null')
    g=torch.randn(d.shape,generator=torch.Generator().manual_seed(5312))
    noise=torch.nn.functional.normalize(null(g,v),dim=1)*projections.norm(dim=-1,keepdim=True)
    z=torch.cat((low,high,low+projections,low+noise))
    n=len(test)
    tail=schedules(w)['pulse1'][1:]
    polarity=torch.tensor([-1.,1.,-1.,1.]).repeat_interleave(n)
    for time in range(len(tail)+1):
        if time:
            s,a=tail[time-1]
            poses=np.tile(np.repeat([s,w.perm[s]],n),2)
            z=step(inputs(w,poses,a==2).repeat(4,1),z)
        short,*rest=z.chunk(4)
        for method,state in zip(('four','bounded_null','random_null'),rest):
            displacement=state-short
            dx=((displacement@weight)*polarity).reshape(2,2,n)
            dy=((displacement@axis)*polarity).reshape(2,2,n)
            if time==0 and method!='four':
                assert dx.abs().max()<1e-4
            yield dict(method=method,time=time,report_shift=dx.numpy(),cue_shift=dy.numpy())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoints',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    torch.set_num_threads(4)
    w=rh.W()
    fit,test=sample(w,2026112511),sample(w,2026112512)
    rows=[r for r in csv.DictReader(args.checkpoints.open()) if r['door_lag']=='door_gt50' and int(r['hidden'])==500 and float(r['room_weight'])==1]
    args.output.mkdir(exist_ok=True)
    with torch.inference_mode():
        for row in rows:
            results=list(trace(w,row,fit,test))
            with (args.output/(row['run']+'.npz')).open('xb') as out:
                np.savez_compressed(out,**{k:np.array([r[k] for r in results]) for k in results[0]},
                                    key=2026112512,fit_key=2026112511,path_id=[r[0] for r in test],
                                    checkpoint_sha256=row['checkpoint_sha256'])
