"""Hand both literal hidden states at cue offset from one checkpoint to another."""
from pathlib import Path
import csv,sys
import torch
import numpy as np
import rh
from training_room_swap import get
from pose_atlas import inputs,bank,REPEATS
index,out=map(Path,sys.argv[1:])
w=rh.W();torch.set_num_threads(3)
q,s,a=bank(w,key=2026112579)
sel=np.arange(len(q))*REPEATS
trail=[(np.full(len(q),p),v) for p,v in [(79,0),(78,2),(74,2)]]+list(zip(s[:,sel],a[:,sel]))+[(q,3)]
p=q.copy()
for _ in range(16):
    p=w.nxt[1,p];trail.append((p,1))
with torch.inference_mode(),index.open() as f,out.open('x') as g:
    wr=csv.writer(g);wr.writerow('seed receiver donor condition pose pB_A pB_B pair_dist native_gap error_A error_B'.split())
    for row in csv.DictReader(f):
        if row['door_lag']!='door_gt50' or int(row['hidden'])!=500 or float(row['room_weight'])!=1:continue
        states={t:get(row,w,t) for t in (19356,80000)}
        for t,(step,h) in states.items():
            alt=80000 if t==19356 else 19356
            z=states[alt][1];n=len(q)
            initial=torch.stack([h,z,z.flip(0),z.mean(0).expand_as(z)])
            act=initial[:,:,None].expand(-1,-1,n,-1).reshape(-1,500)
            for pos,ac in trail:
                x=inputs(w,pos,ac)
                assert torch.equal(x,inputs(w,w.perm[pos],ac))
                act=step(x.repeat(8,1),act)
            hval=act.reshape(4,2,n,500)
            hd=torch.load(Path(row['checkpoint']).parent/f'ckpt_{t}.pt',map_location='cpu',weights_only=False)['room_readout']
            prob=torch.nn.functional.linear(hval,hd['weight'],hd['bias']).softmax(-1)[...,1]
            pair=(hval[:,1]-hval[:,0]).norm(dim=-1)
            err=(hval-hval[0]).norm(dim=-1)
            for i,kind in enumerate(['native','raw','reversed','identical']):
                for j,pose in enumerate(q):
                    wr.writerow([row['seed'],t,t if i==0 else alt,kind,pose,*prob[i,:,j].tolist(),float(pair[i,j]),float(pair[0,j]),*err[i,:,j].tolist()])
