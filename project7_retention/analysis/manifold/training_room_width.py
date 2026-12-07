"""Fixed-age replication of the delayed room code at held-out network widths."""
import csv,sys
from pathlib import Path
import torch
import numpy as np
import rh
from pose_atlas import inputs,bank,REPEATS
from training_room_swap import get
index,out=map(Path,sys.argv[1:])
w=rh.W();torch.set_num_threads(3)
q,s,a=bank(w,key=2026112579);sel=np.arange(len(q))*REPEATS
seq=[(np.full(len(q),p),v) for p,v in [(79,0),(78,2),(74,2)]]+list(zip(s[:,sel],a[:,sel]))+[(q,3)]
p=q.copy()
for _ in range(16):
    p=w.nxt[1,p];seq.append((p,1))
with torch.inference_mode(),index.open() as f,out.open('x') as g:
    wr=csv.writer(g);wr.writerow('width seed step cue_gap late_gap correct'.split())
    for r in csv.DictReader(f):
        width=int(r['hidden'])
        if r['door_lag']!='door_gt50' or width==500 or float(r['room_weight'])!=1:continue
        for t in [0,19356,31063,49850,80000]:
            step,h=get(r,w,t);act=h.repeat_interleave(len(q),0)
            for pp,v in seq:
                x=inputs(w,pp,v);assert torch.equal(x,inputs(w,w.perm[pp],v))
                act=step(x.repeat(2,1),act)
            z=act.reshape(2,len(q),width)
            hd=torch.load(Path(r['checkpoint']).parent/f'ckpt_{t}.pt',map_location='cpu',weights_only=False)['room_readout']
            y=torch.nn.functional.linear(z,hd['weight'],hd['bias']).argmax(-1)
            wr.writerow([width,r['seed'],t,float((h[1]-h[0]).norm()),float((z[1]-z[0]).square().sum(-1).mean().sqrt()),float(((y[0]==0)&(y[1]==1)).float().mean())])
