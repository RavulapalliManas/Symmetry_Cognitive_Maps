"""Generalization of a report-null cue vector across held-out paths and cue poses."""
import argparse
import csv
from collections import deque
from pathlib import Path

import numpy as np
import torch
import rh
from cue_trace import load,states
from cue_transfer import sample,null
from cue_revision import prior,inputs,CUE
from cue_forecast import forecast


def route(w,start,end,silent):
    q=deque([(start,[])])
    seen={start}
    while q:
        s,path=q.popleft()
        if s==end:
            return path
        for a in (2,0,1):
            t=int(w.nxt[a,s])
            if t in seen or w.tab['label'][t]!=0 or (silent and not w.tab['silent'][t]):
                continue
            if w.nxt[a,w.perm[s]]!=w.perm[t]:
                continue
            q.append((t,path+[(s,a)]))
            seen.add(t)
    raise ValueError((start,end))


def sites(w):
    data={}
    for s in np.flatnonzero((w.tab['label']==0)&~w.tab['silent']):
        choices=[(p,a) for p in np.flatnonzero((w.tab['label']==0)&w.tab['silent'])
                 for a in (0,1) if w.nxt[a,p]==s and w.nxt[a,w.perm[p]]==w.perm[s]]
        if not choices:
            continue
        p,a=min(choices)
        assert w.nxt[1-a,s]==p
        data[int(s)]=(p,a,route(w,CUE,p,False),route(w,p,70,True)+[(70,3)]*17)
    assert list(data)==[76,80,84,89,91,93,95,97,99]
    return data


def signed_cue(delta,n):
    means=delta.reshape(2,2,n,-1).mean(2)
    return (means[:,1]-means[:,0]).mean(0)/2


def paired_states(w,step,h,s,routes):
    p,a,approach,retreat=routes
    n=h.shape[1]
    states=h.reshape(2*n,-1)
    for pose,action in approach:
        old=np.repeat([pose,w.perm[pose]],n)
        states=step(inputs(w,old,action==2),states)
    # Ends after a stay, so the next observation is still at the predecessor.
    quiet=inputs(w,np.repeat([p,w.perm[p]],n))
    assert torch.equal(quiet[:n],quiet[n:])
    for _ in range(40):
        states=step(quiet,states)
    z=states.reshape(2,1,n,-1).expand(2,2,n,-1).reshape(4*n,-1)
    silent=quiet.repeat(2,1)
    visual=inputs(w,np.tile(np.repeat([s,w.perm[s]],n),2))
    # For high exposure, turn toward the cue immediately. For low exposure, wait
    # three more steps before turning. Stop and turn both give speed zero.
    def drive(z,xs):
        for x in xs:
            z=step(x,z)
        return z
    low=drive(z,[silent]*4+[visual])
    high=drive(z,[silent]+[visual]*4)
    return low,high


def score(w,row,anchor,fit,test,locations):
    core,head=load(row)
    step,_=rh.fns(core)
    v=torch.nn.functional.normalize(head['weight'][1]-head['weight'][0],dim=0)
    _,long,short,_=states(w,anchor,row,core)
    reference=signed_cue(null(long-short,v),len(anchor))
    axis=torch.nn.functional.normalize(reference,dim=0)
    hist_fit=prior(w,fit,core,step,int(row['seed']))
    hist_test=prior(w,test,core,step,int(row['seed']))
    n=len(test)
    for s,routes in locations.items():
        fl,fh=paired_states(w,step,hist_fit,s,routes)
        local=signed_cue(null(fh-fl,v),len(fit))
        low,high=paired_states(w,step,hist_test,s,routes)
        d=high-low
        projection=(d@axis)[:,None]*axis
        signs=torch.tensor([-1.,1.,-1.,1.]).repeat_interleave(n)[:,None]
        g=torch.randn(d.shape,generator=torch.Generator().manual_seed(787))
        g=torch.nn.functional.normalize(null(g,v),dim=-1)*projection.norm(dim=-1,keepdim=True)
        variants={'short':low,'long':high,'insert_reference':low+signs*reference,
                  'insert_local':low+signs*local,'reverse_reference':low-signs*reference,
                  'remove_reference':high-projection,'random_removal':high-g}
        for method,z in variants.items():
            base=high if method in ('long','remove_reference','random_removal') else low
            assert ((z-base)@(head['weight'][1]-head['weight'][0])).abs().max()<1e-4
            for pose,action in routes[-1]:
                assert w.tab['silent'][pose]
                poses=np.tile(np.repeat([pose,w.perm[pose]],n),2)
                z=step(inputs(w,poses,action==2),z)
            logits=torch.nn.functional.linear(z,head['weight'],head['bias']).reshape(2,2,n,2)
            report=(logits[...,1]-logits[...,0]).numpy()
            view=forecast(w,core,step,z,inputs,method=='long')
            yield dict(site=s,method=method,report=report,view=view,
                       axis_cos=float((local@axis)/local.norm()),local_norm=float(local.norm()),
                       ref_norm=float(reference.norm()),
                       visual_cos=float(np.dot(w.view[w.perm[s]]-w.view[s],w.view[w.perm[CUE]]-w.view[CUE])/
                                      (np.linalg.norm(w.view[w.perm[s]]-w.view[s])*np.linalg.norm(w.view[w.perm[CUE]]-w.view[CUE]))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoints',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    torch.set_num_threads(4)
    w=rh.W()
    locations=sites(w)
    anchor,fit,test=(sample(w,k) for k in (2026112511,2026112512,2026112513))
    rows=[r for r in csv.DictReader(args.checkpoints.open()) if r['door_lag']=='door_gt50' and float(r['room_weight'])==1 and int(r['hidden'])==500]
    args.output.mkdir(exist_ok=True)
    with torch.inference_mode():
        for row in rows:
            res=list(score(w,row,anchor,fit,test,locations))
            with (args.output/(row['run']+'.npz')).open('xb') as f:
                np.savez_compressed(f,**{k:np.array([r[k] for r in res]) for k in res[0]},
                                    path_id=[r[0] for r in test],time=[r[1] for r in test],
                                    key=2026112513,ref_key=2026112511,fit_key=2026112512,
                                    checkpoint_sha256=row['checkpoint_sha256'])
