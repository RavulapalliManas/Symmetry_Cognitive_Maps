"""Trace three extra cue views using post-cue state exchange at fixed elapsed time."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import rh
from cue_revision import CUE, bank, prior, inputs
from cue_interior import bounded_change, schedules
from cue_forecast import forecast
from project7_retention.analysis.symmetry_part1 import load_network


def load(row):
    ck=Path(row['checkpoint'])
    assert rh.sha(ck)==row['checkpoint_sha256']
    c=torch.load(ck,map_location='cpu',weights_only=False)
    if row['run'].startswith('r3_'):
        from project5_symmetry.analysis.run_spectrum import model_from_checkpoint
        core=model_from_checkpoint(c,torch.device('cpu')).eval()
    else:
        core,_=load_network(ck.parent,80000)
    return core,c['room_readout']


def states(w,records,row,core):
    step,_=rh.fns(core)
    n=len(records)
    assert all(ss[-1]==72 and aa[-1]==2 for _,_,_,ss,aa in records)
    prefix=[(i,t,d,ss[:-1],aa[:-1]) for i,t,d,ss,aa in records]
    h=prior(w,prefix,core,step,int(row['seed']))
    initial=h[:,None].expand(2,2,n,-1).reshape(4*n,-1).clone()
    poses=lambda s:np.tile(np.repeat([s,w.perm[s]],n),2)
    here=inputs(w,poses(72),False)
    forward=inputs(w,poses(72),True)
    visible=inputs(w,poses(CUE),False)
    assert torch.equal(here[:n],here[n:2*n]) and torch.equal(forward[:n],forward[n:2*n])
    blind=visible.clone()
    blind[:,:147]=(visible[0,:147]+visible[n,:147])/2
    def drive(start,xs):
        for x in xs:
            start=step(x,start)
        return start
    high=drive(initial,[forward]+[visible]*4)
    return h,high,drive(initial,[here]*3+[forward,visible]),drive(initial,[forward]+[blind]*3+[visible])


def score(w,records,row):
    core,head=load(row)
    step,_=rh.fns(core)
    v=torch.nn.functional.normalize(head['weight'][1]-head['weight'][0],dim=0)
    n=len(records)
    _,high,physical,masked=states(w,records,row,core)
    poses=lambda s:np.tile(np.repeat([s,w.perm[s]],n),2)
    tail=schedules(w)['pulse1'][1:]
    assert len(tail)==20 and all(w.tab['silent'][s] for s,_ in tail)
    def room(z):
        lr=torch.nn.functional.linear(z,head['weight'],head['bias'])
        return (lr[:,1]-lr[:,0]).reshape(2,2,n)
    for short,low in [('physical',physical),('masked',masked)]:
        delta=high-low
        hd=(delta@v)[:,None]*v
        nul=delta-hd
        gen=torch.Generator().manual_seed(5312)
        g=torch.randn(nul.shape,generator=gen)
        g-=((g@v)[:,None]*v)
        noise=torch.nn.functional.normalize(g,dim=-1)*nul.norm(dim=-1,keepdim=True)
        changes={'short':torch.zeros_like(low),'long':delta,'head_only':hd,'null_only':nul,
                 'random_null':noise,'box_head':bounded_change(delta,v,'box_head'),
                 'box_null':bounded_change(delta,v,'box_null')}
        for method,change in changes.items():
            state=low+change
            if method in ('null_only','random_null','box_null'):
                torch.testing.assert_close(room(state),room(low),atol=1e-4,rtol=1e-5)
            if method in ('head_only','box_head'):
                torch.testing.assert_close(room(state),room(high),atol=1e-4,rtol=1e-5)
            if method.startswith('box'):
                assert (state>=torch.minimum(low,high)-1e-5).all()
                assert (state<=torch.maximum(low,high)+1e-5).all()
            before=room(state)
            for s,a in tail:
                state=step(inputs(w,poses(s),a==2),state)
            yield dict(short=short,method=method,at_cue=before.numpy(),in_room=room(state).numpy(),
                       forecast=forecast(w,core,step,state,inputs,method=='long'),
                       edit_length=change.norm(dim=-1).reshape(2,2,n).numpy(),
                       natural_length=delta.norm(dim=-1).reshape(2,2,n).numpy())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoints',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    torch.set_num_threads(4)
    w=rh.W()
    key=2026112511
    selected=bank(w,key,120)
    records=[r for r in selected if r[3][-1]==72 and r[4][-1]==2][:80]
    assert len(records)==80
    rows=[r for r in csv.DictReader(args.checkpoints.open()) if r['door_lag']=='door_gt50' and float(r['room_weight'])==1]
    args.output.mkdir(exist_ok=True)
    with torch.inference_mode():
        for row in rows:
            res=list(score(w,records,row))
            with (args.output/(row['run']+'.npz')).open('xb') as f:
                np.savez_compressed(f,**{k:np.array([r[k] for r in res]) for k in res[0]},
                                    path_id=[r[0] for r in records],time=[r[1] for r in records],
                                    delay=[r[2] for r in records],key=key,checkpoint_sha256=row['checkpoint_sha256'])
