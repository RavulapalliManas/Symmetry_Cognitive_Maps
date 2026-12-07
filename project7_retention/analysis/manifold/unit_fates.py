"""Separate displacement along the room axis from the transverse component of a partial exchange."""
from pathlib import Path
import csv,sys
import numpy as np
import torch
import rh
from cue_trace import load
from pose_atlas import inputs

def run(w,r,source):
    c,head=load(r)
    step,_=rh.fns(c)
    data=np.load(source)
    z=torch.from_numpy(data['charts'][-1])
    p=data['pose']
    mask=w.world.pose[p,:2].sum(1)%2==0
    for test in [mask,~mask]:
        axis=(z[1,~test,0]-z[0,~test,0]).mean(0)
        ix=torch.argsort(abs(axis),descending=True)[:25]
        a,b,n=z[:,test,1]
        for direction,(src,dst) in enumerate([(a,b),(b,a)]):
            gap=dst-src
            swap=src.clone()
            swap[:,ix]=dst[:,ix]
            projection=((swap-src)*gap).sum(1)/gap.square().sum(1)
            dense=src+projection[:,None]*gap
            assert (((swap-dense)*gap).sum(1)/gap.square().sum(1)).abs().max()<1e-5
            pos=p[test]
            h=torch.stack([src,dst,n,swap,dense])
            for _ in range(32):
                pos=w.nxt[1,pos]
                h=step(inputs(w,pos,1).repeat(5,1),h.flatten(0,1)).reshape_as(h)
            for label,state in zip(['ranked','projection_matched'],h[3:]):
                dist=(state-h[:3]).norm(dim=-1)/(h[0]-h[1]).norm(dim=-1)
                for j,pose in enumerate(pos):
                    yield (r['run'],direction,pose,label,*dist[:,j].tolist())
if __name__=='__main__':
    index,source,out=map(Path,sys.argv[1:])
    w=rh.W();torch.set_num_threads(3)
    with torch.inference_mode(),index.open() as f,out.open('x') as g:
        writer=csv.writer(g);writer.writerow('run direction pose method source_dist target_dist naive_dist'.split())
        for r in csv.DictReader(f):
            if r['door_lag']=='door_gt50' and int(r['hidden'])==500 and float(r['room_weight'])==1:
                writer.writerows(run(w,r,source/(r['run']+'.npz')))
