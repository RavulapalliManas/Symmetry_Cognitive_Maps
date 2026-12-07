"""Factor a pair of cue responses into lower activity, response span and room polarity."""
from itertools import product
from pathlib import Path
import csv,sys
import torch
import numpy as np
import rh
from training_room_swap import get
from pose_atlas import inputs,bank,REPEATS

index,out=map(Path,sys.argv[1:3])
width=int(sys.argv[3]) if len(sys.argv)>3 else 500
key=int(sys.argv[4]) if len(sys.argv)>4 else 2026112587

w=rh.W();torch.set_num_threads(3)
q,s,a=bank(w,key=key);sel=np.arange(len(q))*REPEATS
seq=[(np.full(len(q),p),v) for p,v in [(79,0),(78,2),(74,2)]]+list(zip(s[:,sel],a[:,sel]))+[(q,3)]
p=q.copy()
for _ in range(16):
    p=w.nxt[1,p];seq.append((p,1))
with torch.inference_mode(),index.open() as f,out.open('x') as g:
    wr=csv.writer(g);wr.writerow('seed condition gain pose pB_A pB_B native_gap error_A error_B'.split())
    for row in csv.DictReader(f):
        if row['door_lag']!='door_gt50' or int(row['hidden'])!=width or float(row['room_weight'])!=1:continue
        _,early=get(row,w,19356);step,late=get(row,w,80000)
        delta=early[1]-early[0]
        gain=(late[1]-late[0]).norm()/delta.norm()
        low=early.min(0).values
        amp=low+gain*(early-low)
        midpoint=amp.mean(0)
        shift=early+(midpoint-early.mean(0))
        gen=torch.Generator().manual_seed(72003+int(row['seed']))
        names=['native','early','amplified','midpoint_only','reversed']
        pairs=[late,early,amp,shift,amp.flip(0)]
        if len(sys.argv)>4:
            _,initial=get(row,w,0)
            init_gap=initial[1]-initial[0]
            init_pair=low+(initial-initial.min(0).values)*((late[1]-late[0]).norm()/init_gap.norm())
            pairs.append(init_pair);names.append('initial_pattern')
        for sham in range(8):
            keep=torch.rand(len(delta),generator=gen)>.5
            pairs.append(torch.where(keep[None],amp,amp.flip(0)))
            names.append(f'sham{sham}')
        z=torch.stack(pairs)
        assert z.min()>=-1e-6 and torch.allclose(shift[1]-shift[0],delta,atol=1e-6)
        torch.testing.assert_close(shift.mean(0),midpoint)
        act=z[:,:,None].expand(-1,-1,len(q),-1).reshape(-1,width)
        for pp,v in seq:
            x=inputs(w,pp,v);assert torch.equal(x,inputs(w,w.perm[pp],v))
            act=step(x.repeat(2*len(z),1),act)
        state=act.reshape(len(z),2,len(q),width)
        hd=torch.load(row['checkpoint'],map_location='cpu',weights_only=False)['room_readout']
        prob=torch.nn.functional.linear(state,hd['weight'],hd['bias']).softmax(-1)[...,1]
        err=(state-state[0]).norm(dim=-1); gap=(state[0,0]-state[0,1]).norm(dim=-1)
        for i,name in enumerate(names):
            for j,p in enumerate(q):
                wr.writerow([row['seed'],name,float(gain),p,*prob[i,:,j].tolist(),float(gap[j]),*err[i,:,j].tolist()])
