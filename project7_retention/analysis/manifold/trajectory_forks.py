"""Follow alternative interventions in the moving frame of the three actual histories."""
import csv,sys
from pathlib import Path
import numpy as np
import torch
import rh
from cue_trace import load
from pose_atlas import inputs


def record(w,r,file):
    core,_=load(r)
    step,_=rh.fns(core)
    bank=np.load(file)
    poses=bank['pose']
    chart=torch.from_numpy(bank['charts'][-1])
    parity=w.world.pose[poses,:2].sum(1)%2==0
    dist=np.zeros((2,len(poses),33,2,3),np.float32)
    plane=np.zeros((2,len(poses),33,2,3),np.float32)
    neutral=np.zeros((2,len(poses),33,2),np.float32)
    for test in (parity,~parity):
        rank=(chart[1,~test,0]-chart[0,~test,0]).mean(0).abs().argsort(descending=True)[:25]
        a,b,n=chart[:,test,1]
        for direction,(u,v) in enumerate([(a,b),(b,a)]):
            gap=v-u
            swap=u.clone();swap[:,rank]=v[:,rank]
            alpha=((swap-u)*gap).sum(-1)/gap.square().sum(-1)
            h=torch.stack([u,v,n,swap,u+alpha[:,None]*gap])
            p=poses[test]
            for t in range(33):
                z=h.double()
                g=z[1]-z[0]; length=g.norm(dim=-1); e=g/length[:,None]
                d=(z-z[0])/length[:,None]
                x=(d*e).sum(-1)
                perp=d[2]-x[2,:,None]*e
                height=perp.norm(dim=-1)
                f=perp/height.clamp_min(1e-12)[:,None]
                y=(d*f).sum(-1)
                off=(d-x[:,:,None]*e-y[:,:,None]*f).norm(dim=-1)
                for j in range(2):
                    dist[direction,test,t,j]=torch.stack([(d[j+3]-ref).norm(dim=-1) for ref in d[:3]],-1)
                    plane[direction,test,t,j]=torch.stack([x[j+3],y[j+3],off[j+3]],-1)
                neutral[direction,test,t]=torch.stack([x[2],height],-1)
                if t<32:
                    p=w.nxt[1,p]
                    h=step(inputs(w,p,1).repeat(5,1),h.flatten(0,1)).reshape_as(h)
    return dict(dist=dist,plane=plane,neutral=neutral,poses=poses)

if __name__=='__main__':
    index,source,out=map(Path,sys.argv[1:]);out.mkdir(exist_ok=True)
    w=rh.W();torch.set_num_threads(3)
    with torch.inference_mode(),index.open() as f:
        for r in csv.DictReader(f):
            if r['door_lag']=='door_gt50' and int(r['hidden'])==500 and float(r['room_weight'])==1:
                np.savez_compressed(out/(r['run']+'.npz'),**record(w,r,source/(r['run']+'.npz')))
