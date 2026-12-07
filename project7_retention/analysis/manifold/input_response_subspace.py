"""Where does the late room-conditioned order response point in population space?"""
import csv
from pathlib import Path

import numpy as np
from atlas_metrics import finite_planes, lattice

base=Path('input_history_500_20261125271')
rows=[]
for file in sorted(base.glob('*_w1_*.npz')):
    seed,t=file.stem.split('_')[-2:]
    if int(t) not in (49850,80000):continue
    with np.load(file) as f:
        xyz=f['xyz']
        early=f['arrival_h'].astype(float)
        right=f['right16_h'].astype(float)
        left=f['left16_h'].astype(float)
    delta=(right[1]-left[1])-(right[0]-left[0])
    parity=xyz[:,:2].sum(1)%2
    _,ends=lattice(xyz)
    rng=np.random.default_rng(251125)
    pm=np.arange(len(xyz))
    for h in range(4):
        ids=np.flatnonzero(xyz[:,2]==h);pm[ids]=rng.permutation(ids)
    acc={k:0. for k in ['axis','pc1','pc3','pc10','tangent','shuffled_plane']}
    den=0.
    for side in (0,1):
        train=parity==side;test=~train
        for k in (0,1):
            y=delta[test,1-k]
            axis=(early[1]-early[0])[train,k].mean(0)
            axis/=np.linalg.norm(axis)
            _,_,axes=np.linalg.svd(delta[train,k],full_matrices=False)
            den+=(y*y).sum()
            acc['axis']+=np.square(y@axis).sum()
            for n in (1,3,10):
                acc[f'pc{n}']+=np.square(y@axes[:n].T).sum()
            for r in (0,1):
                planes=finite_planes(right[r,:,k],ends)
                for name,idx in [('tangent',np.arange(len(xyz))),('shuffled_plane',pm)]:
                    acc[name]+=np.square(np.einsum('pu,pud->pd',y,planes[idx[test]])).sum()/2
    rows.append(dict(seed=int(seed[1:]),step=int(t),**{k:v/den for k,v in acc.items()}))
with open('input_response_subspace.csv','w') as f:
    wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
