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
matched='--match-length' in sys.argv[3:]
w=rh.W();torch.set_num_threads(3)
q,s,a=bank(w,key=2026112587);sel=np.arange(len(q))*REPEATS
seq=[(np.full(len(q),p),v) for p,v in [(79,0),(78,2),(74,2)]]+list(zip(s[:,sel],a[:,sel]))+[(q,3)]
p=q.copy()
for _ in range(16):
    p=w.nxt[1,p];seq.append((p,1))
with torch.inference_mode(),index.open() as f,out.open('x') as g:
    wr=csv.writer(g);wr.writerow('seed floor span polarity pose pB_A pB_B native_gap error_A error_B early_ties late_energy_on_ties'.split())
    for row in csv.DictReader(f):
        if row['door_lag']!='door_gt50' or int(row['hidden'])!=500 or float(row['room_weight'])!=1:continue
        _,early=get(row,w,19356);step,late=get(row,w,80000)
        pair=[early,late]
        factors=list(product(range(2),repeat=3));h=[]
        for floor,span,pol in factors:
            low=pair[floor].min(0).values
            distance=abs(pair[span][0]-pair[span][1])
            if matched:
                distance=distance*(late[1]-late[0]).norm()/distance.norm()
            highB=pair[pol][1]>pair[pol][0]
            h.append(torch.stack([low+(~highB)*distance,low+highB*distance]))
        z=torch.stack(h)
        assert z.min()>=0
        if not matched:torch.testing.assert_close(z[0],early)
        torch.testing.assert_close(z[-1],late)
        if matched:
            lengths=(z[:,1]-z[:,0]).norm(dim=-1)
            torch.testing.assert_close(lengths,lengths[-1].expand_as(lengths))
        ties=early[1]==early[0]
        energy=(late[1]-late[0]).square()
        tie_info=[int(ties.sum()),float(energy[ties].sum()/energy.sum())]
        act=z[:,:,None].expand(-1,-1,len(q),-1).reshape(-1,500)
        for pp,v in seq:
            x=inputs(w,pp,v);assert torch.equal(x,inputs(w,w.perm[pp],v))
            act=step(x.repeat(16,1),act)
        state=act.reshape(8,2,len(q),500)
        hd=torch.load(row['checkpoint'],map_location='cpu',weights_only=False)['room_readout']
        prob=torch.nn.functional.linear(state,hd['weight'],hd['bias']).softmax(-1)[...,1]
        err=(state-state[-1]).norm(dim=-1); gap=(state[-1,0]-state[-1,1]).norm(dim=-1)
        # Independent native API for one fresh path and all eight interventions in each seed.
        poses=np.array([pp[0] for pp,_ in seq]); acts=np.array([np.broadcast_to(v,pp.shape)[0] for pp,v in seq])
        obs=torch.from_numpy(w.view[poses]).expand(16,-1,-1)
        eff=torch.from_numpy(w.act(poses,acts==2)).expand(16,-1,-1)
        from project7_retention.analysis.symmetry_part1 import load_network
        core,_=load_network(Path(row['checkpoint']).parent,80000)
        native=core._forward_main_trajectory(obs,eff,state=z.reshape(16,500))[:,-1]
        assert (native.reshape(8,2,500)-state[:,:,0]).abs().max()<1e-4
        for i,parts in enumerate(factors):
            for j,p in enumerate(q):
                wr.writerow([row['seed'],*parts,p,*prob[i,:,j].tolist(),float(gap[j]),*err[i,:,j].tolist(),*tie_info])
