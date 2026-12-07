"""Compare an intact traversal with a legal excursion that returns to the starting room."""
import argparse
import csv
from collections import deque
from pathlib import Path

import numpy as np
import torch
import rh
from cue_revision import bank, prior, inputs, CUE
from project7_retention.training import bridge
from project7_retention.analysis.symmetry_part1 import load_network


def route_to(w,start,end):
    queue=deque([(start,[])])
    seen={start}
    while queue:
        s,path=queue.popleft()
        if s==end:
            return path
        for a in (2,0,1):
            dest=w.nxt[a,s]
            if dest not in seen:
                queue.append((dest,path+[(s,a)]))
                seen.add(dest)
    raise ValueError((start,end))


def routes(w,side):
    start=[CUE,w.perm[CUE]][side]
    endpoint=[70,w.perm[70]]
    cross=route_to(w,start,endpoint[1-side])
    middle=[i for i,(s,_) in enumerate(cross) if w.tab['label'][s]==-1]
    k=middle[len(middle)//2]
    ret=cross[:k]+route_to(w,cross[k][0],endpoint[side])
    for name,route,target in [('cross',cross,1-side),('return',ret,side)]:
        ss=route+[(endpoint[target],3)]*17
        assert all(w.nxt[a,s]==t for (s,a),(t,_) in zip(ss,ss[1:]))
        yield name,ss,target


def run(w,records,row):
    path=Path(row['checkpoint'])
    assert rh.sha(path)==row['checkpoint_sha256']
    core,_=load_network(path.parent,80000)
    head=torch.load(path,map_location='cpu',weights_only=False)['room_readout']
    step,_=rh.fns(core)
    hs=prior(w,records,core,step,int(row['seed']))
    labels=bridge.label_of(w.world,'room')
    for old in (0,1):
        for kind,route,target in routes(w,old):
            state=hs[old]
            for t,(s,a) in enumerate(route):
                state=step(inputs(w,np.full(len(records),s),a==2),state)
                z=torch.nn.functional.linear(state,head['weight'],head['bias'])
                logit=z[:,1]-z[:,0]
                yield dict(run=row['run'],width=row['hidden'],seed=row['seed'],old=old,
                           route=kind,target=target,t=t,state=s,action=a,training_label=labels[s],
                           end=t==len(route)-1,entry=t==len(route)-17,
                           accuracy=float(((logit>0)==bool(target)).float().mean()),
                           median_margin=float((logit*(2*target-1)).median()),n=len(records))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(4)
    w=rh.W()
    records=bank(w,2026112508)
    rows=[r for r in csv.DictReader(args.checkpoints.open()) if r['door_lag']=='door_gt50' and float(r['room_weight'])==1]
    assert len(rows)==15
    with args.output.open('x') as out,torch.inference_mode():
        writer=None
        for row in rows:
            for rec in run(w,records,row):
                if writer is None:
                    writer=csv.DictWriter(out,fieldnames=list(rec))
                    writer.writeheader()
                writer.writerow(rec)
