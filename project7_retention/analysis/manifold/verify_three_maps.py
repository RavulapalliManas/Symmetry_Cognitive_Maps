"""Rebuild legal example histories through the native model and recalculate a causal reset independently."""
from pathlib import Path
import csv
import sys

import numpy as np
import torch
from scipy.optimize import brentq
from scipy.special import expit
import rh
from pose_atlas import bank, REPEATS
from cue_trace import load as load_with_room_head

index,move,transfer=map(Path,sys.argv[1:4])
key=int(sys.argv[4]) if len(sys.argv)>4 else 2026112519
torch.set_num_threads(2)
w=rh.W()
poses,start,act=bank(w,key=key)
walks=[bank(w,key=key+1+i,start=None)[1:] for i in range(16)]
max_state=max_dist=0.
for row in csv.DictReader(index.open()):
    if row["door_lag"]!="door_gt50" or int(row["hidden"])!=500 or float(row["room_weight"])!=1:
        continue
    core,head=load_with_room_head(row)
    v=(head["weight"][1]-head["weight"][0]).numpy().astype(float)
    data=np.load(move/(row["run"]+".npz"))
    frozen=np.load(transfer/(row["run"]+".npz"))
    chart=data["charts"][-1].astype(float)
    a,b,n=chart
    chord=a+(b-a)*(((n-a)@v)/((b-a)@v))[...,None]
    gen=torch.Generator().manual_seed(key+int(row["seed"]))
    init=torch.rand(len(poses)*2,500,generator=gen)*float(core.rnn.hidden_init_sigma)
    with torch.inference_mode():
        for j in (2,73,141):
            idx=j*REPEATS+7
            st=list(start[:,idx])+[poses[j]]
            aa=list(act[:,idx])+[3]
            for k,(s,actn) in enumerate(walks):
                st.extend(s[:,idx])
                aa.extend(actn[:,idx])
                if k in (3,15):
                    st.append(poses[j]);aa.append(3)
            for c in (0,1,2):
                pp=np.array(st) if c==2 else np.r_[[76]*8+[79,78,74],st]
                ac=np.array(aa) if c==2 else np.r_[[3]*7+[0,0,2,2],aa]
                if c==1:
                    pp=w.perm[pp]
                assert np.array_equal(w.nxt[ac[:-1],pp[:-1]],pp[1:])
                z=core._forward_main_trajectory(torch.from_numpy(w.view[pp][None]),
                                                torch.from_numpy(w.act(pp,ac==2)[None]),
                                                state=init[2*j+1:2*j+2])[:,-1].numpy()[0]
                max_state=max(max_state,np.max(abs(z-chart[c,j,1])))
            if "invalid" in frozen:
                assert ((np.sum((n-a)*v,axis=-1)/np.sum((b-a)*v,axis=-1)<0) |
                        (np.sum((n-a)*v,axis=-1)/np.sum((b-a)*v,axis=-1)>1)).any()
                continue
            checker=w.world.pose[poses,:2].sum(1)%2
            d=(n-chord)[checker!=checker[j],0].mean(0)
            raw=chord[j,1]+d
            target=n[j,1]@v
            def func(lam):
                return np.maximum(raw+lam*v,0)@v-target
            lam=brentq(func,-1000,1000)
            edited=np.maximum(raw+lam*v,0)
            init2=np.stack([a[j,1],b[j,1],n[j,1],chord[j,1],edited]).astype("float32")
            cycle=[]
            pos=poses[j]
            for _ in range(64):
                pos=w.nxt[1,pos];cycle.append(pos)
            pp=np.tile(cycle,(5,1))
            z=core._forward_main_trajectory(torch.from_numpy(w.view[pp]),
                                            torch.from_numpy(w.act(pp,np.zeros_like(pp))),
                                            state=torch.from_numpy(init2))[:,-1].numpy()
            dist=np.linalg.norm(z[:,None]-z[None,:3],axis=-1)/np.linalg.norm(z[0]-z[1])
            ix=np.flatnonzero(frozen["pose"]==poses[j])[0]
            max_dist=max(max_dist,np.max(abs(dist-frozen["normalized_distance"][:5,ix])))
assert max_state<1e-4 and max_dist<1e-4
print(f"All indexed 500-unit report models, 3 poses x 3 histories, max state error {max_state:.8f}; independent constrained reset and forward trajectories, max distance error {max_dist:.8f}")
