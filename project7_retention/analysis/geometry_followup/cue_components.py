"""Cross history, image and compass for the east-facing and side-facing cue."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import rh
from cue_revision import prior,inputs
from cue_trace import load,states
from cue_transfer import null,sample
from cue_sites import sites,signed_cue
from cue_forecast import forecast


def measure(w,row,fit,test,routes):
    core,head=load(row)
    step,_=rh.fns(core)
    weight=torch.nn.functional.normalize(head['weight'][1]-head['weight'][0],dim=0)
    _,fh,fl,_=states(w,fit,row,core)
    ref=signed_cue(null(fh-fl,weight),len(fit))
    ref=torch.nn.functional.normalize(ref,dim=0)
    h=prior(w,test,core,step,int(row['seed']))
    n=len(test)
    tile=lambda s:np.tile(np.repeat([s,w.perm[s]],n),2)
    for history in (84,89):
        p,_,approach,_=routes[history]
        pre=h.reshape(2*n,-1)
        for s,a in approach+[(p,3)]*40+[(p,0)]:
            pre=step(inputs(w,np.repeat([s,w.perm[s]],n),a==2),pre)
        initial=pre.reshape(2,1,n,-1).expand(2,2,n,-1).reshape(4*n,-1)
        for image in (84,89):
            for compass in (84,89):
                x=inputs(w,tile(compass))
                x[:,:147]=torch.from_numpy(w.view[tile(image)])
                masked=x.clone()
                masked[:,:147]=(x[0,:147]+x[n,:147])/2
                ts=[]
                for xs in ([masked]*3+[x],[x]*4):
                    z=initial
                    for obs in xs:
                        z=step(obs,z)
                    ts.append(z)
                vec=signed_cue(null(ts[1]-ts[0],weight),n)
                for condition,z in zip(['masked','full'],ts):
                    for s,a in routes[84][-1]:
                        z=step(inputs(w,tile(s),a==2),z)
                    yield dict(history=history,image=image,compass=compass,condition=condition,
                               view=forecast(w,core,step,z,inputs,False),
                               displacement=float(vec.norm()),component=float(vec@ref),
                               alignment=float((vec@ref)/vec.norm()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoints',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    torch.set_num_threads(4)
    w=rh.W()
    fit,test=sample(w,2026112511),sample(w,2026112514)
    rows=[r for r in csv.DictReader(args.checkpoints.open()) if r['door_lag']=='door_gt50' and float(r['room_weight'])==1 and int(r['hidden'])==500]
    args.output.mkdir(exist_ok=True)
    with torch.inference_mode():
        for row in rows:
            res=list(measure(w,row,fit,test,sites(w)))
            with (args.output/(row['run']+'.npz')).open('xb') as f:
                np.savez_compressed(f,**{k:np.array([r[k] for r in res]) for k in res[0]},
                                    path_id=[r[0] for r in test],time=[r[1] for r in test],
                                    key=2026112514,fit_key=2026112511,checkpoint_sha256=row['checkpoint_sha256'])
