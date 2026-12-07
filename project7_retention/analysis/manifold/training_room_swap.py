"""Counterfactual input-state swaps across checkpoints with exact unit-wise value matching."""
import csv,sys
from pathlib import Path
import numpy as np
import torch
import rh
from pose_atlas import bank,inputs,REPEATS
from project7_retention.analysis.symmetry_part1 import load_network

def get(row,w,t):
    core,_=load_network(Path(row['checkpoint']).parent,t)
    step,_=rh.fns(core)
    h=torch.zeros(2,int(row["hidden"])); x=inputs(w,np.array([76,w.perm[76]]),3)
    for _ in range(8):h=step(x,h)
    return step,h

def run(row,w,xs,n):
    epochs=[0,10,19356,31063,49850,80000]
    states={t:get(row,w,t) for t in epochs}
    rng=np.random.default_rng(72001+int(row['seed']))
    for t,(step,h) in states.items():
        d=h[1]-h[0]
        names=['native','init','before','final','random']
        donor=[d]+[states[k][1][1]-states[k][1][0] for k in (0,19356,80000)]+[torch.from_numpy(rng.standard_normal(500))]
        pairs=[]
        for v in donor:
            # Break zero-donor ties reproducibly, independently of recipient sign.
            sign=torch.where(v!=0,v,torch.tensor(1.))
            keep=sign*d>=0
            pair=torch.where(keep[None],h,h.flip(0))
            assert torch.equal(pair.sum(0),h.sum(0)) and torch.equal(abs(pair[1]-pair[0]),abs(d))
            pairs.append(pair)
        act=torch.stack(pairs)[:,:,None].expand(-1,-1,n,-1).reshape(-1,500)
        for k in range(37):
            if k in [0,1,4,8,20,36]:
                z=act.reshape(5,2,n,500).double()
                diff=z[:,1]-z[:,0]; base=diff[0]
                magnitude=diff.square().sum(-1).mean(-1).sqrt()
                alignment=(diff*base).sum(-1).mean(-1)/(magnitude*magnitude[0]).clamp_min(1e-30)
                for j,name in enumerate(names):
                    yield (row['seed'],t,k,name,float(magnitude[j]),float(magnitude[j]/d.norm()),float(alignment[j]))
            if k<36:
                act=step(xs[k].repeat(10,1),act)

if __name__=='__main__':
    index,out=map(Path,sys.argv[1:]);w=rh.W()
    q,s,a=bank(w,key=2026112579);sel=np.arange(len(q))*REPEATS
    seq=[(np.full(len(q),p),v) for p,v in [(79,0),(78,2),(74,2)]]+list(zip(s[:,sel],a[:,sel]))+[(q,3)]
    p=q.copy()
    for _ in range(16):
        p=w.nxt[1,p];seq.append((p,1))
    xs=[]
    for p,v in seq:
        x=inputs(w,p,v);assert torch.equal(x,inputs(w,w.perm[p],v));xs.append(x)
    torch.set_num_threads(3)
    with torch.inference_mode(),index.open() as f,out.open('x') as g:
        wr=csv.writer(g);wr.writerow('seed step delay donor gap retention native_cos'.split())
        for row in csv.DictReader(f):
            if row['door_lag']=='door_gt50' and int(row['hidden'])==500 and float(row['room_weight'])==1:
                wr.writerows(run(row,w,xs,len(q)))
