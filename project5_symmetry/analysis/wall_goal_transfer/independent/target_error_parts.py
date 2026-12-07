"""Descriptive bias/centered error decomposition on frozen audit predictions."""
from pathlib import Path
import sys
import numpy as np
import json

p=Path(sys.argv[1])
out=[]
for lay in ('end_detour','doorway'):
    t=p/'results'/lay/'blind_attempted'
    if len(list(t.glob('seed_*_predictions.npz')))!=8:
        continue
    spec=np.load(p/'banks'/f'{lay}_design.npz')
    labels=spec['wall'][:162,24:]; truth=spec['wall'][162:,24:]
    variance=labels.var(0)
    bias2,centered,shape,std_ratio=[],[],[],[]
    for seed in range(1001,1009):
        r=np.load(t/f'seed_{seed}_predictions.npz')
        folds=[]
        for tape in spec['folds']:
            seq=np.array_split(tape,5)
            for i in range(5):
                fit=np.concatenate([s for j,s in enumerate(seq) if j not in [i,(i+1)%5]])
                folds.append(labels[fit].mean(0))
        means=np.asarray(folds)[None,:,None,:]
        pred=means+(r['predictions'][:,:,162:,:]-means)*r['gains'][:,None,None,None]
        error=pred-truth
        shared=truth-truth.mean(0)
        z=pred-pred.mean(2,keepdims=True)
        pows=np.linalg.norm(z,axis=2)
        true_pows=np.linalg.norm(shared,axis=0)
        shape.append(np.mean(np.sum(z*shared,axis=2)/(pows*true_pows),axis=(1,2)))
        std_ratio.append(np.mean(pows/true_pows,axis=(1,2)))
        bias2.append(np.mean(np.mean(error,axis=2)**2/variance,axis=(1,2)))
        centered.append(np.mean(np.var(error,axis=2)/variance,axis=(1,2)))
    bias2,centered=np.array(bias2),np.array(centered)
    shape,std_ratio=np.array(shape),np.array(std_ratio)
    out.append(dict(layout=lay,role_median_shape=np.median(shape,axis=0).tolist(),
                    role_median_std_ratio=np.median(std_ratio,axis=0).tolist(),
                    reservoir_minus_blocking_median_shape=float(np.median(shape[:,2]-shape[:,0])),
                    reservoir_minus_blocking_positive_shape=int(sum(shape[:,2]>shape[:,0])),
                    role_median_bias2=np.median(bias2,axis=0).tolist(),
                    role_median_centered_nmse=np.median(centered,axis=0).tolist(),
                    reservoir_minus_blocking_median_bias2=float(np.median(bias2[:,2]-bias2[:,0])),
                    reservoir_minus_blocking_median_centered=float(np.median(centered[:,2]-centered[:,0])),
                    reservoir_minus_blocking_positive_bias2=int(sum(bias2[:,2]>bias2[:,0])),
                    reservoir_minus_blocking_positive_centered=int(sum(centered[:,2]>centered[:,0]))))
print(json.dumps(out,indent=2))
