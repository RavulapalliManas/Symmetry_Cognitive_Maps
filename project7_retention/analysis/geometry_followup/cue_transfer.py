"""Transfer population vectors from a separate bank of matched short/long histories."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import rh
from cue_trace import load,states
from cue_revision import bank,inputs
from cue_interior import schedules
from cue_forecast import forecast


def sample(w,key):
    draws=bank(w,key,120)
    records=[r for r in draws if r[3][-1]==72 and r[4][-1]==2][:80]
    assert len(records)==80
    return records


def null(x,v):
    return x-(x@v)[...,None]*v


def measure(w,row,fit,test):
    core,head=load(row)
    step,_=rh.fns(core)
    v=torch.nn.functional.normalize(head['weight'][1]-head['weight'][0],dim=0)
    h,high,low,_=states(w,fit,row,core)
    n=len(fit)
    means=null(high-low,v).reshape(2,2,n,-1).mean(2)
    common=means.mean((0,1))
    old=(means[1]-means[0]).mean(0)/2
    cue=(means[:,1]-means[:,0]).mean(0)/2
    interaction=(means[0,0]+means[1,1]-means[0,1]-means[1,0])/4
    room_dir=torch.nn.functional.normalize(null((h[1]-h[0]).mean(0),v),dim=0)
    cue_parallel=(cue@room_dir)*room_dir
    n=len(test)
    _,high,low,_=states(w,test,row,core)
    signs=torch.tensor([-1.,1.])
    cue_effect=signs[None,:,None]*cue
    prior_effect=signs[:,None,None]*old
    interaction_effect=(signs[:,None]*signs[None,:])[...,None]*interaction
    torch.testing.assert_close(means,common+cue_effect+prior_effect+interaction_effect)
    changes={'short':torch.zeros_like(means),'fitted':means,'cue':cue_effect,
             'reverse_cue':-cue_effect,'prior':prior_effect,'common':common,
             'interaction':interaction_effect,'without_cue':means-cue_effect,
             'cue_on_memory_axis':signs[None,:,None]*cue_parallel}
    def room(z):
        return torch.nn.functional.linear(z,head['weight'],head['bias']).reshape(2,2,n,2).diff(dim=-1)[...,0]
    for method in ['short','long','paired_null',*list(changes)[1:]]:
        if method=='long':
            z=high
        elif method=='paired_null':
            z=low+null(high-low,v)
        else:
            delta=changes[method].expand(2,2,-1)[:,:,None,:].expand(-1,-1,n,-1).reshape_as(low)
            z=low+delta
        initial=room(z)
        if method!='long':
            torch.testing.assert_close(initial,room(low),atol=1e-4,rtol=1e-5)
        for s,a in schedules(w)['pulse1'][1:]:
            poses=np.tile(np.repeat([s,w.perm[s]],n),2)
            z=step(inputs(w,poses,a==2),z)
        yield dict(method=method,at_cue=initial.numpy(),in_room=room(z).numpy(),
                   view=forecast(w,core,step,z,inputs,method=='short'),
                   cosine_cue_memory=float((cue@room_dir)/cue.norm()),
                   cosine_prior_memory=float((old@room_dir)/old.norm()),
                   norm_cue=float(cue.norm()),norm_prior=float(old.norm()),
                   norm_common=float(common.norm()),norm_interaction=float(interaction.norm()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoints',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    torch.set_num_threads(4)
    w=rh.W()
    fit,test=sample(w,2026112511),sample(w,2026112512)
    rows=[r for r in csv.DictReader(args.checkpoints.open()) if r['door_lag']=='door_gt50' and float(r['room_weight'])==1 and int(r['hidden'])==500]
    args.output.mkdir(exist_ok=True)
    with torch.inference_mode():
        for row in rows:
            res=list(measure(w,row,fit,test))
            with (args.output/(row['run']+'.npz')).open('xb') as f:
                np.savez_compressed(f,**{k:np.array([r[k] for r in res]) for k in res[0]},
                                    path_id=[r[0] for r in test],time=[r[1] for r in test],
                                    fit_path_id=[r[0] for r in fit],key=2026112512,fit_key=2026112511,
                                    checkpoint_sha256=row['checkpoint_sha256'])
