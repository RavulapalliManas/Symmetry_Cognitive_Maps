"""Reconstruct source states and amplified handoffs through the native trajectory API."""
import csv,sys
from pathlib import Path
import numpy as np
import torch
import rh
from pose_atlas import bank,REPEATS
from project7_retention.analysis.symmetry_part1 import load_network
root=Path(sys.argv[1]); w=rh.W();torch.set_num_threads(2)
poses,ss,aa=bank(w,key=2026112588)
maximum=0.;tested=0
with torch.inference_mode(),(root/'m7_door_width.csv').open() as f:
    for row in csv.DictReader(f):
        if row['door_lag']!='door_gt50' or float(row['room_weight'])!=1:continue
        width=int(row['hidden']);seed=int(row['seed'])
        path=root/f'training_room_gain_h{width}.csv'
        expected={(int(r['pose']),r['condition']):r for r in csv.DictReader(path.open()) if int(r['seed'])==seed}
        parent=Path(row['checkpoint']).parent
        cue=np.repeat(np.array([76,w.perm[76]])[:,None],8,axis=1)
        pair=[]
        for t in (19356,80000):
            core,_=load_network(parent,t)
            pair.append(core._forward_main_trajectory(torch.from_numpy(w.view[cue]),torch.from_numpy(w.act(cue,np.zeros_like(cue))),state=torch.zeros(2,width))[:,-1])
        early,late=pair
        displacement=early[1]-early[0]
        gain=(late[1]-late[0]).norm()/displacement.norm()
        mid=early.mean(0)+(gain-1)*abs(displacement)/2
        amp=torch.stack([mid-gain*displacement/2,mid+gain*displacement/2])
        initial=torch.cat([late,early,amp])
        head=torch.load(parent/'ckpt_80000.pt',map_location='cpu',weights_only=False)['room_readout']
        for i in (0,71,143):
            q=poses[i];p=q
            s=[79,78,74,*ss[:,i*REPEATS],q];a=[0,2,2,*aa[:,i*REPEATS],3]
            for _ in range(16):
                p=w.nxt[1,p];s.append(p);a.append(1)
            s=np.tile(s,(6,1));a=np.tile(a,(6,1))
            state=core._forward_main_trajectory(torch.from_numpy(w.view[s]),torch.from_numpy(w.act(s,a==2)),state=initial)[:,-1].reshape(3,2,width)
            prob=torch.nn.functional.linear(state,head['weight'],head['bias']).softmax(-1)[...,1]
            err=(state-state[0]).norm(dim=-1)
            for j,name in enumerate(['native','early','amplified']):
                r=expected[q,name]
                actual=np.r_[prob[j].numpy(),err[j].numpy()]
                wanted=[float(r[key]) for key in ['pB_A','pB_B','error_A','error_B']]
                maximum=max(maximum,float(np.max(abs(actual-wanted))))
                tested+=1
assert tested==135 and maximum<.001,(tested,maximum)
print(tested,maximum)
