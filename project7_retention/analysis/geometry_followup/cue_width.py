"""Compare two box-constrained edits at the same fractional distance across widths."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import rh
from cue_revision import bank, prior, inputs
from cue_interior import schedules, edit_states
from project7_retention.analysis.symmetry_part1 import load_network


def get_cap(root,seed,rows,ids):
    caps=[]
    for row in rows:
        z=np.load(root/(row['run']+'.npz'))
        assert np.array_equal(ids,z['path_id'])
        mask=(z['site']=='before')&(z['method']=='box_head_equal')
        assert mask.sum()==1 and int(z['key'])==2026112509
        caps.append(z['edit_norm'][mask][0,0]/z['natural_norm'][mask][0].clip(1e-8))
    return torch.from_numpy(np.min(caps,axis=0))


def measure(w,records,row,route,cap):
    p=Path(row['checkpoint'])
    assert rh.sha(p)==row['checkpoint_sha256']
    core,_=load_network(p.parent,80000)
    head=torch.load(p,map_location='cpu',weights_only=False)['room_readout']
    step,_=rh.fns(core)
    h=prior(w,records,core,step,int(row['seed']))
    n=len(records)
    gap=(h[1]-h[0]).norm(dim=-1)
    for method in ('box_head','box_null'):
        change=edit_states(h,method,head['weight'])-h
        for intensity in (.5,1.):
            length=intensity*cap*gap
            amplitude=length/change[0].norm(dim=1).clamp_min(1e-12)
            assert amplitude.max()<1.0001
            start=h+change*amplitude[None,:,None]
            assert (start>=-1e-5).all()
            torch.testing.assert_close((start-h)[0].norm(dim=1),length,atol=1e-5,rtol=1e-5)
            z=start[:,None].expand(2,2,n,-1).reshape(4*n,-1).clone()
            for s,a in route:
                z=step(inputs(w,np.tile(np.repeat([s,w.perm[s]],n),2),a==2),z)
            logits=torch.nn.functional.linear(z,head['weight'],head['bias']).reshape(2,2,n,2)
            margin=logits[...,1]-logits[...,0]
            switch=torch.cat((margin[0,1],-margin[1,0]))
            congruent=torch.cat((-margin[0,0],margin[1,1]))
            yield dict(run=row['run'],width=row['hidden'],seed=row['seed'],method=method,
                       intensity=intensity,mean_fraction=float((intensity*cap).mean()),
                       switch=float((switch>0).float().mean()),congruent=float((congruent>0).float().mean()),
                       median_margin=float(switch.median()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoints',type=Path)
    p.add_argument('box',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    torch.set_num_threads(4)
    w=rh.W()
    records=bank(w,2026112509)
    ids=np.array([r[0] for r in records])
    route=schedules(w)['pulse1']
    with args.checkpoints.open() as f:
        rows=[r for r in csv.DictReader(f) if float(r['room_weight'])==1 and r['door_lag']=='door_gt50']
    with torch.inference_mode(),args.output.open('x') as f:
        writer=None
        for seed in range(20,25):
            group=[r for r in rows if int(r['seed'])==seed]
            assert {r['hidden'] for r in group}=={'250','500','1000'}
            cap=get_cap(args.box,seed,group,ids)
            for row in group:
                for rec in measure(w,records,row,route,cap):
                    if writer is None:
                        writer=csv.DictWriter(f,fieldnames=list(rec))
                        writer.writeheader()
                    writer.writerow(rec)
