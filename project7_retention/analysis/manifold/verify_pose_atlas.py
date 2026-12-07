"""Reconstruct atlas states by the native trajectory API, then rebuild gap and translation independently."""
import csv
from pathlib import Path
import sys

import numpy as np
import torch
import rh
from project7_retention.analysis.symmetry_part1 import load_network

root, index, scores = map(Path,sys.argv[1:])
paths=np.load(root/"paths.npz")
w=rh.W()
torch.set_num_threads(2)
metrics=list(csv.DictReader(scores.open()))
rows=[r for r in csv.DictReader(index.open()) if r["door_lag"]=="door_gt50"]
for row in rows:
    data=np.load(root/(row["run"]+".npz"))
    means=data["centers"][0].astype(float)
    # Accumulate physical edge energies from explicit pairs of coordinates.
    physical=paths["xyz"]
    energy=[]
    for i, (x,y,a) in enumerate(physical):
        for j, (u,v,b) in enumerate(physical[:i]):
            if a==b and abs(x-u)+abs(y-v)==1:
                edge=means[:,:,i]-means[:,:,j]
                energy.extend((edge[0]*edge[1]).sum(-1))
    delta=means[:,1]-means[:,0]
    cross=[sum(a*b) for a,b in zip(delta[0],delta[1])]
    gap=np.sqrt(max(0,np.mean(cross))/np.mean(energy))
    expected=next(r for r in metrics if int(r["seed"])==int(row["seed"]) and int(r["width"])==int(row["hidden"]) and float(r["room_loss"])==float(row["room_weight"]) and r["stage"]=="arrival")
    assert abs(gap-float(expected["gap_edges"]))<1e-7
    if row["seed"]!="20":
        continue
    core,_=load_network(Path(row["checkpoint"]).parent,80000)
    for i in (0,67,143):
        n=12
        sl=slice(i*n,(i+1)*n)
        s0=np.array([76]*8+[79,78,74])
        a0=np.array([3]*7+[0,0,2,2])
        st=np.concatenate([np.tile(s0[:,None],(1,n)),paths["states"][:,sl],np.full((33,n),paths["poses"][i])]).T
        act=np.concatenate([np.tile(a0[:,None],(1,n)),paths["actions"][:,sl],np.full((33,n),3)]).T
        assert np.array_equal(w.nxt[act[:,:-1],st[:,:-1]],st[:,1:])
        with torch.inference_mode():
            for side, seq in enumerate((st,w.perm[st])):
                obs=torch.from_numpy(w.view[seq])
                eff=torch.from_numpy(w.act(seq,act==2))
                h=core._forward_main_trajectory(obs,eff,state=torch.zeros(n,int(row["hidden"])))
                for stage,k in enumerate((27,35,59)):
                    z=h[:,k].reshape(2,n//2,-1).mean(1).numpy()
                    assert np.max(abs(z-data["centers"][stage,:,side,i]))<8e-5
print("30 full-space arrival gaps and 6 native runs x 3 poses x 2 rooms x 3 stages x 2 folds reconstructed")
